"""Versioned integration API (/api/v1) for the Sole .NET application. Same agent as the demo (``SoleAssistant``).

    GET    /api/v1/health          liveness (no LLM, no auth)
    GET    /api/v1/ready           dependency readiness (503 if a required dependency is unavailable; no LLM call)
    GET    /api/v1/capabilities    what this deployment supports (no secrets)
    POST   /api/v1/sessions        start a conversation for the AUTHENTICATED customer
    DELETE /api/v1/sessions/{id}   end it (context, interactions, unconfirmed drafts, budget plans)
    POST   /api/v1/chat            a typed or transcribed message -> normalised structured response
    POST   /api/v1/interactions    a structured UI choice (validated, single-use; usually no LLM call)
    POST   /api/v1/transcribe      multipart audio -> text for the customer to review (never sent to the agent)

There is deliberately NO confirm / authorise / execute endpoint here and no field for a PIN: Sole's own application
confirms, authorises and executes. The demo's simulated execution endpoints live under /api/agent and are disabled
unless the mock backend and mock authentication are configured outside production.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import traceback
import uuid

from fastapi import APIRouter, File, Form, Header, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from sole_smart_actions.integration import contract as c
from sole_smart_actions.integration.auth import AuthError, build_authenticator
from sole_smart_actions.integration.config import IntegrationSettings
from sole_smart_actions.integration.normalize import Normalizer, iso
from sole_smart_actions.integration.state import CustomerLimiter, InMemorySessionStore, StateError, payload_hash
from sole_smart_actions.mock_sole import CustomerContext, SoleError
from sole_smart_actions.mock_sole.money import AmountError, fmt, to_cents

router = APIRouter(prefix="/api/v1", tags=["Sole Smart Actions v1"])
log = logging.getLogger("sole_smart_actions.api")
dev_log = logging.getLogger("sole_smart_actions.api.debug")       # stack traces (protected development logs only)


class ApiError(Exception):
    def __init__(self, code: str, message: str, status: int, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.status, self.retryable = code, message, status, retryable


def build_integration(assistant, asr=None, settings: IntegrationSettings | None = None):
    """Created once at startup and kept on app.state.integration."""
    from types import SimpleNamespace
    s = settings or IntegrationSettings.from_env()
    known = set(assistant.bank.data) if s.backend_mode == "mock" else set()
    try:
        auth = build_authenticator(s, known)
    except AuthError as exc:                       # misconfiguration: fail closed (every request refused)
        auth = SimpleNamespace(mode=s.auth_mode, ready=lambda: (False, exc.message),
                               authenticate=lambda h: (_ for _ in ()).throw(exc))
    store = InMemorySessionStore(s.session_ttl_seconds, s.interaction_ttl_seconds, s.max_sessions_per_customer,
                                 s.request_cache_size)
    return SimpleNamespace(settings=s, auth=auth, store=store,
                           limiter=CustomerLimiter(s.requests_per_minute, s.max_concurrent_per_customer),
                           normalizer=Normalizer(assistant.bank.bucket_cfg,
                                                 authoritative="mock_sole_backend" if s.backend_mode == "mock"
                                                 else "sole_backend"))


def _ig(request: Request):
    return request.app.state.integration


def _assistant(request: Request):
    return request.app.state.assistant


def error_response(code: str, message: str, status: int, request_id: str | None = None, retryable: bool = False):
    return JSONResponse(status_code=status, content={"request_id": request_id, "error": {
        "code": code, "message": message, "retryable": retryable}})


def _principal(request: Request, authorization: str | None):
    try:
        return _ig(request).auth.authenticate(authorization)
    except AuthError as exc:
        raise ApiError(exc.code, exc.message, exc.status, exc.status == 503) from None


def _telemetry(request: Request, endpoint: str, *, request_id=None, principal=None, started=0.0, out=None, env=None,
               error: str | None = None, status: int = 200) -> None:
    """One structured line per request. Never message text, tokens, PINs, audio or authentication material."""
    tr = (out or {}).get("trace") or {}
    t = tr.get("totals") or {}
    usage = t.get("usage") or {}
    rec = {"event": "api_request", "endpoint": endpoint, "request_id": request_id,
           "correlation_id": request.headers.get("x-correlation-id"), "status": status,
           "customer_ref": (principal.customer_id[-4:] if principal else None), "auth_mode": getattr(principal, "auth_mode", None),
           "response_type": (env or {}).get("response_type"), "language": (env or {}).get("language"),
           "latency_ms_total": round((time.perf_counter() - started) * 1000, 1) if started else None,
           "classifier_ms": tr.get("classifier_ms"), "llm_calls": t.get("llm_calls"),
           "tool_calls": len(tr.get("tool_calls") or []),
           "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
           "token_source": usage.get("source"),                                   # provider-reported vs estimated
           "estimated_cost": t.get("estimated_cost"),                             # pricing-table estimate
           "provider_reported_cost": t.get("provider_cost"),                      # only if the provider reports it
           "latency_ms": t.get("latency_ms"), "error_category": error}
    log.info(json.dumps({k: v for k, v in rec.items() if v is not None}, default=str))


def _diagnostics_visible(request: Request) -> bool:
    s = _ig(request).settings
    return s.diagnostics_enabled and not s.production


# ------------------------------------------------------------------ liveness, readiness, capabilities
@router.get("/health", response_model=c.Health)
def health():
    return {"status": "healthy", "service": "sole-smart-actions", "api_version": c.API_VERSION}


def readiness(request: Request) -> tuple[bool, dict]:
    a, ig = _assistant(request), _ig(request)
    s = ig.settings
    checks: dict[str, dict] = {}
    rt = getattr(request.app.state, "router", None)
    try:
        ok = rt is not None and rt.detector is not None
        models = {}
        if rt is not None:
            from sole_smart_actions.config import resolve
            models["goldfish_artifacts"] = resolve(rt.cfg["goldfish"]["artifacts"]).exists()
            models["english_default"] = rt.english_default
        checks["predictive_models"] = {"ok": bool(ok and models.get("goldfish_artifacts", True)), "required": True,
                                       "detail": "language router and classifier artefacts present (loaded lazily)",
                                       **models}
    except Exception as exc:                      # noqa: BLE001
        checks["predictive_models"] = {"ok": False, "required": True, "detail": type(exc).__name__}
    checks["agent"] = {"ok": a.orchestrator is not None, "required": True,
                       "detail": "agent orchestration initialised" if a.orchestrator else "agent not initialised"}
    prov = a.provider.describe() if a.provider else None
    llm_ok = a.provider is not None and not (s.production and prov and prov.get("mock"))
    checks["llm_provider"] = {"ok": llm_ok, "required": True, "detail": (
        a.provider_error or ("mock provider (scripted, not an LLM)" if prov and prov.get("mock") else "configured"
                             " (no call made)")), "provider": (prov or {}).get("provider"),
                              "model": (prov or {}).get("model")}
    backend_ok = s.backend_mode == "mock" and not s.production
    checks["backend"] = {"ok": backend_ok, "required": True, "mode": s.backend_mode, "detail": (
        "mock Sole backend (synthetic data)" if s.backend_mode == "mock" else
        "Sole backend adapter not implemented") + (" - not allowed in production" if s.production and
                                                   s.backend_mode == "mock" else "")}
    auth_ok, auth_detail = ig.auth.ready()
    checks["authentication"] = {"ok": auth_ok, "required": True, "mode": s.auth_mode, "detail": auth_detail}
    checks["conversation_state"] = {"ok": ig.store.healthy(), "required": True, "kind": getattr(ig.store, "kind", "?"),
                                    "detail": "in-memory: single instance only"}
    asr = getattr(request.app.state, "asr", None)
    speech = {"ok": False, "required": False, "enabled": bool(asr and asr.settings.enabled)}
    if asr and asr.settings.enabled:
        st = asr.client.status()                   # cached by the client; no audio processed
        speech.update(ok=bool(st.get("ready")), detail="speech service ready" if st.get("ready") else "unavailable")
    checks["speech_recognition"] = speech
    sup = getattr(a, "support", None)
    checks["customer_support"] = {"ok": sup is not None, "required": False,
                                  "detail": "FAQ retrieval loaded" if sup else (getattr(a, "support_error", None) or "off")}
    ready = all(v["ok"] for v in checks.values() if v.get("required"))
    return ready, checks


@router.get("/ready", response_model=c.Readiness, responses={503: {"model": c.Readiness}})
def ready(request: Request):
    ok, checks = readiness(request)
    body = {"status": "ready" if ok else "not_ready", "api_version": c.API_VERSION, "checks": checks}
    return body if ok else JSONResponse(status_code=503, content=body)


OPERATIONS = {"get_available_balance": "balance_enquiry", "get_customer_buckets": "bucket_enquiry",
              "get_recent_transactions": "transaction_history", "summarize_transactions": "spending_summary",
              "prepare_transfer": "p2p_transfer_draft", "prepare_bill_payment": "bill_payment_draft",
              "prepare_bucket_transfer": "internal_bucket_transfer_draft",
              "prepare_consolidated_payment": "consolidated_payment_draft",
              "get_savings_goal_status": "savings_progress", "calculate_payment_impact": "affordability_check",
              "prepare_bucket_creation": "bucket_creation_draft",
              "prepare_bucket_creation_with_funding": "bucket_creation_with_funding_draft",
              "calculate_budget_plan": "budget_planning", "prepare_budget_setup": "budget_setup_draft"}


@router.get("/capabilities")
def capabilities(request: Request):
    a, ig = _assistant(request), _ig(request)
    asr = getattr(request.app.state, "asr", None)
    speech = bool(asr and asr.settings.enabled)
    tools = set(a.registry.tools)
    sup = getattr(a, "support", None)
    return {"api_version": c.API_VERSION, "service": "sole-smart-actions",
            "languages": {"input": ["en", "fj", "mixed"], "response": a.policy.get("agent_response_languages", ["en"]),
                          "note": "iTaukei (fj) wording is pending fluent-speaker review"},
            "input_methods": ["text"] + (["speech"] if speech else []),
            "financial_operations": sorted(v for k, v in OPERATIONS.items() if k in tools),
            "execution": "drafts only: confirmation, PIN authorisation and execution happen in Sole's application",
            "customer_support": {"available": sup is not None, "faq_retrieval": sup.retrieval_mode if sup else None,
                                 "escalation": True},
            "response_types": c.RESPONSE_TYPES_V1, "interaction_actions": c.ACTION_TYPES,
            "speech_recognition": {"available": speech,
                                   "max_audio_seconds": asr.settings.max_audio_seconds if speech else None,
                                   "max_upload_mb": asr.settings.max_upload_mb if speech else None,
                                   "accepted_types": list(asr.settings.public().get("accepted_types", [])) if speech
                                   else []},
            "limits": {"max_message_chars": ig.settings.max_message_chars,
                       "requests_per_minute": ig.settings.requests_per_minute,
                       "session_ttl_seconds": ig.settings.session_ttl_seconds,
                       "interaction_ttl_seconds": ig.settings.interaction_ttl_seconds},
            "authentication": ig.settings.auth_mode, "money_format": "decimal string, 2 decimals, currency FJD",
            "timestamps": "ISO 8601 UTC"}


# ------------------------------------------------------------------ sessions
@router.post("/sessions", response_model=c.SessionResponse, status_code=201, responses=c.ERROR_RESPONSES)
def create_session(body: c.SessionCreate, request: Request, authorization: str | None = Header(None)):
    started = time.perf_counter()
    p = _principal(request, authorization)
    a, ig = _assistant(request), _ig(request)
    try:
        a.bank.profile(CustomerContext(p.customer_id))
    except SoleError:
        raise ApiError("CUSTOMER_NOT_AVAILABLE", "This customer cannot use Smart Actions.", 403) from None
    conv = a.store.new(p.customer_id, None if body.preferred_language == "auto" else body.preferred_language)
    s = ig.store.create(p.customer_id, conv.conversation_id, body.preferred_language, body.channel)
    _telemetry(request, "POST /sessions", principal=p, started=started, status=201)
    return {"session_id": s.session_id, "status": "active", "preferred_language": s.preferred_language,
            "channel": s.channel, "created_at": iso(s.created_at), "expires_at": iso(s.expires_at)}


@router.delete("/sessions/{session_id}", response_model=c.SessionEnded, responses=c.ERROR_RESPONSES)
def end_session(session_id: str, request: Request, authorization: str | None = Header(None)):
    p = _principal(request, authorization)
    a, ig = _assistant(request), _ig(request)
    s = ig.store.delete(p.customer_id, session_id)
    with s.lock:
        cancelled = a.bank.cancel_conversation_drafts(CustomerContext(p.customer_id), s.conversation_id)
        a.store.drop(p.customer_id, s.conversation_id)       # context, pending choices, budget plans
        s.interactions.clear()
    return {"session_id": s.session_id, "status": "ended", "cancelled_drafts": len(cancelled)}


# ------------------------------------------------------------------ chat and interactions
def _process(request: Request, p, session_id: str, request_id: str, payload: dict, work, endpoint: str):
    """Shared path: customer limits -> session ownership -> dedup -> one request per session -> agent -> envelope."""
    ig = _ig(request)
    started = time.perf_counter()
    s = ig.store.get(p.customer_id, session_id)
    h = payload_hash(payload)
    cached = ig.store.remembered(s, request_id, h)
    if cached is not None:
        return cached
    ig.limiter.enter(p.customer_id)
    try:
        if not s.lock.acquire(timeout=ig.settings.session_lock_wait_seconds):
            raise StateError("SESSION_BUSY", "This conversation is still processing a previous request.", 409, True)
        try:
            cached = ig.store.remembered(s, request_id, h)        # a concurrent duplicate finished meanwhile
            if cached is not None:
                return cached
            if s.turn >= ig.settings.max_turns_per_session:
                raise StateError("CONVERSATION_TOO_LONG", "This conversation is too long. Please start a new one.", 409)
            out = work(s)
            if out.get("conversation_id"):
                s.conversation_id = out["conversation_id"]
            err = _agent_error(out)
            if err is not None:
                _telemetry(request, endpoint, request_id=request_id, principal=p, started=started, out=out,
                           error=err.code, status=err.status)
                raise err
            s.turn += 1
            bank = _assistant(request).bank
            own = {b["bucket_id"]: bank.bucket_view(b) for b in bank.data.get(p.customer_id, {}).get("buckets", [])}
            env = ig.normalizer.envelope(out=out, request_id=request_id, session=s, store=ig.store,
                                         settings=ig.settings, include_diagnostics=_diagnostics_visible(request),
                                         own_buckets=own)
            ig.store.remember(s, request_id, h, env)
            _telemetry(request, endpoint, request_id=request_id, principal=p, started=started, out=out, env=env)
            return env
        finally:
            s.lock.release()
    finally:
        ig.limiter.leave(p.customer_id)


def _agent_error(out: dict) -> ApiError | None:
    r = out.get("response") or {}
    if r.get("type") != "ERROR":
        return None
    kinds = [e.get("kind", "") for e in (out.get("trace") or {}).get("errors") or []]
    if any(k.startswith("provider_") for k in kinds):
        return ApiError("LLM_PROVIDER_ERROR", r.get("message") or "The assistant is unavailable right now.", 502, True)
    if any(k == "llm_call_cap" for k in kinds):
        return ApiError("REQUEST_LIMIT_REACHED", r.get("message") or "The request could not be completed.", 502, True)
    return ApiError("AGENT_ERROR", r.get("message") or "The request could not be completed.", 502, True)


async def _run(request: Request, fn):
    try:
        return await asyncio.wait_for(run_in_threadpool(fn), timeout=_ig(request).settings.request_timeout_seconds)
    except asyncio.TimeoutError:
        raise ApiError("TIMEOUT", "The request took too long. Please try again.", 504, True) from None


def _handle(request: Request, p, s, text: str, *, language="auto", selection=None, input_meta=None) -> dict:
    a = _assistant(request)
    try:
        return a.handle(p.customer_id, text, conversation_id=s.conversation_id, language=language,
                        preferred_language=None if s.preferred_language == "auto" else s.preferred_language,
                        selection=selection, session_id=s.session_id[-8:], input_meta=input_meta)
    except SoleError as exc:
        raise ApiError(exc.code if exc.code != "UNAUTHENTICATED" else "CUSTOMER_NOT_AVAILABLE", exc.message, 403
                       if exc.code in ("UNAUTHENTICATED", "ACCOUNT_RESTRICTED") else 400) from None


@router.post("/chat", response_model=c.Envelope, responses=c.ERROR_RESPONSES)
async def chat(body: c.ChatRequest, request: Request, authorization: str | None = Header(None)):
    p = _principal(request, authorization)
    ig = _ig(request)
    if len(body.message) > ig.settings.max_message_chars:
        raise ApiError("MESSAGE_TOO_LONG", f"Messages can be at most {ig.settings.max_message_chars} characters.", 422)
    meta = {"method": "voice" if body.input_method == "speech" else "typed"}
    payload = body.model_dump()

    def work(s):
        return _handle(request, p, s, body.message, language=body.language, input_meta=meta)
    return await _run(request, lambda: _process(request, p, body.session_id, body.request_id, payload, work,
                                                "POST /chat"))


def _amount(v, what="amount") -> str:
    try:
        cents = to_cents(str(v))
    except (AmountError, ValueError, TypeError):
        raise ApiError("INVALID_AMOUNT", f"The {what} is not a valid amount.", 422) from None
    if cents <= 0:
        raise ApiError("INVALID_AMOUNT", f"The {what} must be greater than zero.", 422)
    return fmt(cents)


SELECT = {"select_recipient", "reject_recipients", "select_source_bucket", "select_destination_bucket", "select_biller",
          "select_option", "select_bucket_category", "select_existing_bucket", "create_new_bucket"}


def _interaction_request(meta: dict, action: str, d: dict) -> tuple[str, dict | None]:
    """(text shown as the customer's turn, internal selection). Only options the backend offered are accepted."""
    opts = meta.get("options") or {}
    if action in SELECT:
        oid = str(d.get("option_id") or (next(iter(opts)) if len(opts) == 1 else ""))
        if oid not in opts:
            raise ApiError("INVALID_OPTION", "That option was not offered.", 422)
        o = opts[oid]
        return (o.get("text") or o.get("label") or oid), o.get("selection")
    plan = meta.get("plan") or {}
    base = {"plan_id": plan.get("plan_id"), "version": plan.get("version")}

    def line():
        lid = str(d.get("line_id") or "")
        if lid not in opts:
            raise ApiError("INVALID_OPTION", "That budget line was not offered.", 422)
        return lid
    if action == "update_budget_allocation":
        lid, amt = line(), _amount(d.get("amount"))
        return f"{lid}: FJD {amt}", {"budget_op": {**base, "op": "set", "line_id": lid, "amount": amt}}
    if action == "remove_budget_line":
        lid = line()
        return f"Remove {lid}", {"budget_op": {**base, "op": "remove", "line_id": lid}}
    if action == "add_budget_line":
        purpose = str(d.get("purpose") or "").strip()[:40]
        if not purpose:
            raise ApiError("INVALID_REQUEST", "A purpose is required.", 422)
        amt = _amount(d.get("amount"))
        return f"Add {purpose}: FJD {amt}", {"budget_op": {**base, "op": "add", "purpose": purpose, "amount": amt}}
    if action in ("select_budget_bucket", "set_savings_goal"):
        lid = line()
        op = {**base, "op": "choose", "line_id": lid}
        if action == "select_budget_bucket":
            oid = str(d.get("option_id") or "")
            if oid != "new" and oid not in opts[lid].get("buckets", []):
                raise ApiError("INVALID_OPTION", "That bucket was not offered for this line.", 422)
            if oid != "new":
                op["bucket_id"] = oid
            if d.get("category_key"):
                if d["category_key"] not in opts[lid].get("categories", []):
                    raise ApiError("INVALID_OPTION", "That category was not offered for this line.", 422)
                op["category_key"] = d["category_key"]
        if d.get("goal") not in (None, "") or action == "set_savings_goal":
            op["goal"] = _amount(d.get("goal"), "savings goal")
        label = f"Savings goal FJD {op['goal']}" if op.get("goal") else ("New bucket" if "bucket_id" not in op
                                                                          else f"Use {op['bucket_id']}")
        return label, {"budget_op": op}
    if action == "setup_budget_buckets":
        return "Set up buckets only", {"budget_op": {**base, "op": "action", "action": "setup_only"}}
    if action == "fund_budget":
        src = str(d.get("source_option_id") or "")
        if src not in opts:
            raise ApiError("INVALID_OPTION", "Choose one of the offered funding buckets.", 422)
        scope = str(d.get("scope") or "all")
        if scope not in (meta.get("scopes") or []):
            raise ApiError("INVALID_OPTION", "That funding option is not available.", 422)
        return ("Set up and fund now" if scope == "all" else "Fund existing buckets only"), {
            "budget_op": {**base, "op": "action", "action": "fund_now" if scope == "all" else "fund_existing",
                          "source_bucket_id": src}}
    raise ApiError("ACTION_NOT_PERMITTED", "That action is not available here.", 422)


@router.post("/interactions", response_model=c.Envelope, responses=c.ERROR_RESPONSES)
async def interactions(body: c.InteractionRequest, request: Request, authorization: str | None = Header(None)):
    p = _principal(request, authorization)
    payload = body.model_dump()

    def work(s):
        i = _ig(request).store.take_interaction(s, body.interaction_id, body.action, consume=False)
        meta = i.actions[body.action]
        if body.action == "cancel_pending_operation":
            i.used = True
            return _cancel(request, p, s)
        text, selection = _interaction_request(meta, body.action, body.data)     # validated before it is used up
        i.used = True
        return _handle(request, p, s, text, selection=selection)
    return await _run(request, lambda: _process(request, p, body.session_id, body.request_id, payload, work,
                                                "POST /interactions"))


def _cancel(request: Request, p, s) -> dict:
    """Deterministic: cancel unconfirmed drafts and clear the pending task (no LLM call, nothing executed)."""
    from sole_smart_actions.agent.locales import render
    a = _assistant(request)
    conv, _ = a.store.get_or_create(p.customer_id, s.conversation_id)
    a.bank.cancel_conversation_drafts(CustomerContext(p.customer_id), conv.conversation_id)
    conv.clear_task()
    conv.clear_planning()
    lang = conv.preferred_language or "en"
    return {"conversation_id": conv.conversation_id, "trace": None,
            "response": {"type": "MESSAGE", "message": render("cancelled", lang)[0], "language": lang, "data": {}}}


# ------------------------------------------------------------------ speech to text
@router.post("/transcribe", response_model=c.Transcription, responses=c.ERROR_RESPONSES)
async def transcribe(request: Request, audio: UploadFile = File(...), request_id: str = Form(..., max_length=64),
                     language: str = Form("en", pattern=r"^(en|auto)$"),
                     authorization: str | None = Header(None)):
    """Audio -> text for the customer to REVIEW. The text is never submitted to the agent by this endpoint."""
    from sole_smart_actions.speech import AsrError, GuardError
    from sole_smart_actions.speech.client import ACCEPTED_TYPES
    p = _principal(request, authorization)
    started = time.perf_counter()
    asr = getattr(request.app.state, "asr", None)
    try:
        if asr is None or not asr.settings.enabled:
            raise ApiError("SPEECH_UNAVAILABLE", "Voice input is not available. Please type your message.", 503)
        ctype = (audio.content_type or "").split(";")[0].strip().lower()
        if ctype not in ACCEPTED_TYPES:
            raise ApiError("UNSUPPORTED_AUDIO", "This audio format is not supported.", 415)
        limit = int(asr.settings.max_upload_mb * 1024 * 1024)
        data = await audio.read(limit + 1)
        if len(data) > limit:
            raise ApiError("AUDIO_TOO_LARGE", "The recording is too large.", 413)
        if not data:
            raise ApiError("EMPTY_AUDIO", "The recording is empty.", 422)
        try:
            key = asr.guard.acquire(f"v1:{p.customer_id}", data)        # per-customer rate / duplicate / busy guard
        except GuardError as exc:
            raise ApiError(exc.code, exc.message, exc.status, exc.status in (429, 503)) from None
        try:
            result = await asyncio.wait_for(run_in_threadpool(asr.client.transcribe, data, audio.content_type or ctype,
                                                              language, None, None),
                                            timeout=asr.settings.timeout_seconds + 5)
        except asyncio.TimeoutError:
            raise ApiError("TIMEOUT", "Transcription took too long. Please try again.", 504, True) from None
        except AsrError as exc:
            raise ApiError(exc.code, exc.message, exc.status, exc.status >= 500) from None
        finally:
            asr.guard.release(key)
            data = b""
        dur = (result.get("audio") or {}).get("duration_s")
        if dur is not None and dur > asr.settings.max_audio_seconds + 0.5:
            raise ApiError("AUDIO_TOO_LONG", f"Recordings can be at most {asr.settings.max_audio_seconds:g} seconds.",
                           413)
        conf = result.get("confidence")
        _telemetry(request, "POST /transcribe", request_id=request_id, principal=p, started=started)
        return {"request_id": request_id, "text": result.get("text") or "", "empty": bool(result.get("empty")),
                "detected_language": (result.get("language") or {}).get("detected"),
                "duration_ms": int(round(dur * 1000)) if dur is not None else None,
                "confidence": conf if isinstance(conf, (int, float)) else None}
    finally:
        await audio.close()                       # spooled temporary file removed; audio never stored


# ------------------------------------------------------------------ errors (installed by main.create_app)
def install_error_handlers(app) -> None:
    from fastapi.exceptions import RequestValidationError

    def rid(request: Request):
        return getattr(request.state, "v1_request_id", None)

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return error_response(exc.code, exc.message, exc.status, rid(request), exc.retryable)

    @app.exception_handler(StateError)
    async def state_error(request: Request, exc: StateError):
        return error_response(exc.code, exc.message, exc.status, rid(request), exc.retryable)


def v1_validation_error(request: Request, exc) -> JSONResponse:
    fields = ", ".join(sorted({".".join(str(x) for x in e["loc"][1:]) or "body" for e in exc.errors()}))
    return error_response("INVALID_REQUEST", f"Invalid request ({fields}).", 422, None)


def v1_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    ref = uuid.uuid4().hex[:12]
    dev_log.error("unexpected error ref=%s %s", ref, "".join(traceback.format_exception(exc))[-4000:])
    return error_response("INTERNAL_ERROR", f"Something went wrong (reference {ref}).", 500, None, True)
