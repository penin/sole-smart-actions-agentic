"""Agent endpoints (Assignment 2): simulated sign-in, chat turns, secure confirmation, simulated PIN, reset.

The browser never talks to an LLM provider and never sees API keys. A simulated sign-in returns a random session
token; the backend maps it to the customer, so tools always run with the backend's customer context. Confirmation
and authorisation are separate endpoints that the agent cannot call.
"""

from __future__ import annotations

import secrets
import threading
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from sole_smart_actions.mock_sole import SoleError

router = APIRouter(prefix="/api/agent")
_sessions: dict[str, str] = {}
_lock = threading.Lock()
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
    input_meta: VoiceMeta | None = None              # typed or voice (diagnostics only)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class Confirm(BaseModel):
    version: int = Field(..., ge=1)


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
    return d


@router.post("/session")
def sign_in(body: SignIn, request: Request):
    a = _assistant(request)
    if body.customer_id not in a.bank.data:
        raise HTTPException(404, "Unknown demo customer.")
    token = secrets.token_urlsafe(24)
    with _lock:
        _sessions[token] = body.customer_id
    return {"session_token": token, "customer_id": body.customer_id,
            "name": a.bank.data[body.customer_id]["profile"]["name"]}


@router.post("/message")
def message(body: Turn, request: Request, x_session: str | None = Header(None)):
    a = _assistant(request)
    cid = _customer(x_session)
    selection = ({"contact_id": body.selected_contact_id} if body.selected_contact_id
                 else {"none_of_these": True} if body.none_of_these else None)
    try:
        return a.handle(cid, body.text, conversation_id=body.conversation_id, mode=body.mode, language=body.language,
                        selection=selection, session_id=x_session[:8],
                        input_meta=body.input_meta.model_dump() if body.input_meta else None)
    except SoleError as exc:
        raise HTTPException(400, exc.to_dict())
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/drafts/{draft_id}/confirm")
def confirm(draft_id: str, body: Confirm, request: Request, x_session: str | None = Header(None)):
    a = _assistant(request)
    cid = _customer(x_session)
    return _sole(lambda: a.confirm(cid, draft_id, body.version))


@router.post("/drafts/{draft_id}/authorize")
def authorize(draft_id: str, body: Authorize, request: Request, x_session: str | None = Header(None)):
    a = _assistant(request)
    cid = _customer(x_session)
    return _sole(lambda: a.authorize(cid, draft_id, body.simulated_pin, body.conversation_id))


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
