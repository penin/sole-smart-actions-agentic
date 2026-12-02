"""Voice input endpoints: the browser uploads recorded audio here; the backend forwards it to the private ASR service.

    GET  /api/asr/status       enabled? ready? model, limits, capabilities (no service URL or token)
    POST /api/asr/transcribe   raw audio body (Content-Type = the recorder's MIME type); signed-in session required;
                               optional ?lang=en (default) | auto (experimental language detection)

The transcript is returned to the browser only; it does not enter the agent until the customer submits it. Audio is
held in memory for the request and never stored or logged.
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool

from sole_smart_actions.speech import AsrError, GuardError
from sole_smart_actions.speech.client import ACCEPTED_TYPES

from agent_api import _customer

router = APIRouter(prefix="/api/asr")


def _asr(request: Request):
    return request.app.state.asr


def contact_prompt(request: Request, customer_id: str, limit: int = 12) -> str | None:
    """Short recognition context: ONLY the signed-in customer's own (synthetic) contact names. No amounts, no billers
    (a biller in the prompt was observed to be inserted into speech that did not contain it), no other customers."""
    try:
        contacts = request.app.state.assistant.bank.data[customer_id]["contacts"]
    except (AttributeError, KeyError):
        return None
    names = list(dict.fromkeys(c["name"] for c in contacts))[:limit]
    return ("Contacts: " + ", ".join(names) + ".") if names else None


@router.get("/status")
def status(request: Request):
    asr = _asr(request)
    out = {**asr.settings.public(), "service": None}
    if asr.settings.enabled:
        out["service"] = asr.client.status()
    out["ready"] = bool(asr.settings.enabled and out["service"] and out["service"].get("ready"))
    return out


@router.post("/transcribe")
async def transcribe(request: Request, lang: str | None = Query(None, pattern=r"^(en|auto)$"),
                     x_session: str | None = Header(None), content_type: str | None = Header(None),
                     x_capture_info: str | None = Header(None, max_length=500)):
    customer_id = _customer(x_session)                         # signed-in (simulated) session required
    asr = _asr(request)
    if not asr.settings.enabled:
        raise HTTPException(503, {"error": "ASR_DISABLED", "message": "Voice input is turned off. Please type your command."})
    base_type = (content_type or "").split(";")[0].strip().lower()
    if base_type not in ACCEPTED_TYPES:
        raise HTTPException(415, {"error": "UNSUPPORTED_AUDIO", "message": "This recording format is not supported."})
    limit = int(asr.settings.max_upload_mb * 1024 * 1024)
    if int(request.headers.get("content-length") or 0) > limit:
        raise HTTPException(413, {"error": "AUDIO_TOO_LARGE", "message": "The recording is too large."})
    t0 = time.perf_counter()
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise HTTPException(413, {"error": "AUDIO_TOO_LARGE", "message": "The recording is too large."})
    if not body:
        raise HTTPException(422, {"error": "EMPTY_AUDIO", "message": "The recording is empty."})
    receive_ms = (time.perf_counter() - t0) * 1000
    size = len(body)
    try:
        key = asr.guard.acquire(x_session or "", bytes(body))
    except GuardError as exc:
        raise HTTPException(exc.status, {"error": exc.code, "message": exc.message}) from None
    try:
        t1 = time.perf_counter()
        prompt = contact_prompt(request, customer_id) if asr.settings.prompt_mode == "contacts" else None
        result = await run_in_threadpool(asr.client.transcribe, bytes(body), content_type or "", lang, x_capture_info,
                                         prompt)
        service_ms = (time.perf_counter() - t1) * 1000
    except AsrError as exc:
        raise HTTPException(exc.status, {"error": exc.code, "message": exc.message}) from None
    finally:
        asr.guard.release(key)
        body.clear()
    result["backend_timings_ms"] = {"receive": round(receive_ms, 1), "service_round_trip": round(service_ms, 1)}
    result["upload_bytes"] = size
    result["audio"] = {**(result.get("audio") or {}), "declared_type": base_type}
    return result
