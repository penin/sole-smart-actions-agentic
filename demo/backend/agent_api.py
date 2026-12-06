"""Agent endpoints (Assignment 2): simulated sign-in, chat turns, secure confirmation, simulated PIN, reset.

The browser never talks to an LLM provider and never sees API keys. A simulated sign-in returns a random session
token; the backend maps it to the customer, so tools always run with the backend's customer context. Confirmation
and authorisation are separate endpoints that the agent cannot call.
"""

from __future__ import annotations

import collections
import os
import secrets
import threading
import time
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator

from sole_smart_actions.mock_sole import SoleError

router = APIRouter(prefix="/api/agent")
_sessions: dict[str, str] = {}
_lock = threading.Lock()
_rate: dict[str, collections.deque] = collections.defaultdict(collections.deque)
Mode = Literal["PREDICTIVE_ONLY", "LLM_ONLY", "HYBRID_ALWAYS_LLM", "HYBRID_SELECTIVE_LLM"]


class SignIn(BaseModel):
    customer_id: str = Field(..., max_length=20)


class VoiceMeta(BaseModel):
    """How a command was entered (diagnostics only). No audio; the transcript the customer saw, nothing else."""
    model_config = {"extra": "forbid"}
    method: Literal["typed", "voice"] = "typed"
    asr_provider: str | None = Field(None, max_length=40)
    asr_model: str | None = Field(None, max_length=60)
    asr_device: str | None = Field(None, max_length=20)
    language_mode: str | None = Field(None, max_length=60)
    raw_transcript: str | None = Field(None, max_length=500)
    edited: bool | None = None
    audio_duration_s: float | None = Field(None, ge=0, le=120)
    audio_format: str | None = Field(None, max_length=60)
    timings_ms: dict[str, float] | None = None
    real_time_factor: float | None = Field(None, ge=0)
    compute_type: str | None = Field(None, max_length=20)
    detected_language: str | None = Field(None, max_length=10)
    language_probability: float | None = Field(None, ge=0, le=1)
    avg_logprob: float | None = Field(None, le=0)                 # model score, not a calibrated confidence
    no_speech_prob: float | None = Field(None, ge=0, le=1)
    prompt_used: bool | None = None
    quiet_audio: bool | None = None

    @field_validator("timings_ms")
    @classmethod
    def small(cls, v):
        if v is not None and (len(v) > 12 or any(len(k) > 30 for k in v)):
            raise ValueError("too many timing fields")
        return v


class Turn(BaseModel):
    text: str = Field(..., max_length=500)
    conversation_id: str | None = Field(None, max_length=40)
    mode: Mode | None = None
    language: Literal["auto", "en", "fj", "mixed"] = "auto"
    selected_contact_id: str | None = Field(None, max_length=20)
    none_of_these: bool = False                      # the customer rejected every offered contact
    selected_bucket_id: str | None = Field(None, max_length=20)             # a clicked source bucket option
    selected_recipient_bucket_id: str | None = Field(None, max_length=20)   # a clicked recipient bucket option
    budget_op: BudgetOp | None = None                # a control on the budget plan card
    input_meta: VoiceMeta | None = None              # typed or voice (diagnostics only)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class BudgetOp(BaseModel):
    """A control on the budget card. Validated again by the backend against the current plan version."""
    model_config = {"extra": "forbid"}
    plan_id: str = Field(..., max_length=20)
    version: int = Field(..., ge=1)
    op: Literal["set", "remove", "add", "set_income", "choose", "action"]
    line_id: str | None = Field(None, max_length=6)
    amount: str | None = Field(None, max_length=15)
    purpose: str | None = Field(None, max_length=40)
    bucket_id: str | None = Field(None, max_length=20)
    goal: str | None = Field(None, max_length=15)
    category_key: str | None = Field(None, max_length=60)
    action: Literal["setup_only", "fund_now", "fund_existing"] | None = None
    source_bucket_id: str | None = Field(None, max_length=20)


class Confirm(BaseModel):
    version: int = Field(..., ge=1)
    plan_hash: str | None = Field(None, max_length=40)     # the plan shown on the confirmation screen


class Authorize(BaseModel):
    simulated_pin: str = Field(..., pattern=r"^\d{4}$")
    conversation_id: str | None = Field(None, max_length=40)


class Cancel(BaseModel):
    conversation_id: str | None = Field(None, max_length=40)


def _assistant(request: Request):
    return request.app.state.assistant


def _customer(token: str | None) -> str:
    with _lock:
        cid = _sessions.get(token or "")
    if not cid:
        raise HTTPException(401, "Not signed in (simulated session missing or expired).")
    return cid


def _mock_only(request: Request) -> None:
    """The demo's simulated sign-in, confirmation, PIN and execution exist only for the standalone academic demo:
    refused unless the mock backend and mock authentication are configured outside production."""
    st = getattr(request.app.state, "integration_settings", None)
    if st is not None and not st.mock_execution_allowed():
        raise HTTPException(403, {"error": "MOCK_EXECUTION_DISABLED",
                                  "message": "Simulated execution is only available in the mock demo environment."})


def _sole(fn):
    try:
        return fn()
    except SoleError as exc:
        raise HTTPException(400, exc.to_dict())


@router.get("/config")
def config(request: Request):
    a = _assistant(request)
    d = a.describe()
    # Demo only: synthetic customers and their SIMULATED PINs (not credentials; never sent to the model).
    d["customers"] = [{**c, "simulated_demo_pin": a.bank.data[c["customer_id"]]["simulated_pin"]} for c in d["customers"]]
    sup = getattr(a, "support", None)
    d["support"] = ({"available": True, "mode": sup.mode, "kb_version": sup.kb.snapshot.version,
                     "kb_source": sup.kb.snapshot.source_kind, "admin_enabled": sup.settings.admin_enabled,
                     "retrieval_mode": sup.retrieval_mode, "available_retrieval_modes": sup.available_modes()}
                    if sup else {"available": False, "error": getattr(a, "support_error", None)})
    d["debug_visible"] = not _production()
    return d


@router.post("/session")
def sign_in(body: SignIn, request: Request):
    _mock_only(request)
    a = _assistant(request)
    if body.customer_id not in a.bank.data:
        raise HTTPException(404, "Unknown demo customer.")
    token = secrets.token_urlsafe(24)
    with _lock:
        _sessions[token] = body.customer_id
    return {"session_token": token, "customer_id": body.customer_id,
            "name": a.bank.data[body.customer_id]["profile"]["name"]}


def _rate_limit(request: Request, session: str) -> None:
    """Per-session sliding window on assistant messages (protects the LLM budget and the service)."""
    sup = getattr(_assistant(request), "support", None)
    limit = int(sup.settings.cfg.get("rate_limit", {}).get("messages_per_minute", 30)) if sup else 30
    now = time.monotonic()
    with _lock:
        hits = _rate[session]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= limit:
            raise HTTPException(429, {"error": "RATE_LIMITED", "message": "Too many messages. Please wait a moment."})
        hits.append(now)


def _production() -> bool:
    return (os.environ.get("APP_ENV") or "development").strip().lower() == "production"


@router.post("/message")
def message(body: Turn, request: Request, x_session: str | None = Header(None)):
    a = _assistant(request)
    cid = _customer(x_session)
    _rate_limit(request, x_session or "")
    selection = ({"contact_id": body.selected_contact_id} if body.selected_contact_id
                 else {"none_of_these": True} if body.none_of_these
                 else {"bucket_id": body.selected_bucket_id} if body.selected_bucket_id
                 else {"recipient_bucket_id": body.selected_recipient_bucket_id} if body.selected_recipient_bucket_id
                 else {"budget_op": body.budget_op.model_dump(exclude_none=True)} if body.budget_op
                 else None)
    try:
        out = a.handle(cid, body.text, conversation_id=body.conversation_id, mode=body.mode, language=body.language,
                       selection=selection, session_id=x_session[:8],
                       input_meta=body.input_meta.model_dump() if body.input_meta else None)
        if _production():
            # Internal debugging information (retrieval scores, prompts, tool calls, tokens) is not shown to customers.
            out = {**out, "trace": None}
        return out
    except SoleError as exc:
        raise HTTPException(400, exc.to_dict())
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/drafts/{draft_id}/confirm")
def confirm(draft_id: str, body: Confirm, request: Request, x_session: str | None = Header(None)):
    _mock_only(request)
    a = _assistant(request)
    cid = _customer(x_session)
    return _sole(lambda: a.confirm(cid, draft_id, body.version, plan_hash=body.plan_hash))


@router.post("/drafts/{draft_id}/authorize")
def authorize(draft_id: str, body: Authorize, request: Request, x_session: str | None = Header(None)):
    _mock_only(request)
    a = _assistant(request)
    cid = _customer(x_session)
    receipt = _sole(lambda: a.authorize(cid, draft_id, body.simulated_pin, body.conversation_id))
    if _production():
        receipt = {k: v for k, v in receipt.items() if k != "audit"}     # accounting audit: diagnostics only
    return receipt


@router.post("/drafts/{draft_id}/execute")
def execute(draft_id: str, body: Cancel, request: Request, x_session: str | None = Header(None)):
    """Confirmed empty bucket creation only (no money moves). Anything that moves money needs the PIN endpoint."""
    _mock_only(request)
    a = _assistant(request)
    cid = _customer(x_session)
    receipt = _sole(lambda: a.execute_confirmed(cid, draft_id, body.conversation_id))
    if _production():
        receipt = {k: v for k, v in receipt.items() if k != "audit"}
    return receipt


@router.get("/bucket-config")
def bucket_config(request: Request, response: Response):
    """Bucket taxonomy and presentation metadata (static; cacheable by version). Balances are never cached."""
    cfg = _assistant(request).bank.bucket_cfg.public()
    response.headers["Cache-Control"] = f"private, max-age={int(cfg['cache_seconds'])}"
    response.headers["ETag"] = f'"{cfg["version"]}"'
    return cfg


@router.post("/drafts/{draft_id}/cancel")
def cancel(draft_id: str, body: Cancel, request: Request, x_session: str | None = Header(None)):
    a = _assistant(request)
    cid = _customer(x_session)
    return _sole(lambda: a.cancel(cid, draft_id, body.conversation_id))


@router.post("/reset")
def reset(request: Request):
    """Restore the mock bank and conversations to the known synthetic state (demo / evaluation)."""
    _assistant(request).reset()
    return {"ok": True}
