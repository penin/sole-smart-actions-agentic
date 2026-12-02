"""Self-hosted speech recognition service: faster-whisper (Whisper large-v3-turbo by default). Runs natively on Windows
(or Linux); independent of the banking backend so it can be deployed and scaled separately.

    .venv-asr\\Scripts\\python -m uvicorn asr_service.app:app --host 127.0.0.1 --port 8001   # scripts\\asr\\start_asr_service.ps1

Endpoints (called only by the Sole backend, which handles customers, sessions and rate limits):
    GET  /health      process alive
    GET  /ready       model loaded? model, device, compute type, language modes, limits
    POST /transcribe  raw audio bytes in the body (any browser container); ?lang=en (default) | auto (experimental
                      automatic language detection); optional header X-ASR-Prompt (short context, e.g. the customer's
                      synthetic contact names). Returns text, timings and model diagnostics; no audio is stored.

Configuration (environment, also read from the repository's .env by the start script): ASR_MODEL, ASR_DEVICE,
ASR_COMPUTE_TYPE, ASR_BEAM_SIZE, ASR_VAD_ENABLED, ASR_MAX_AUDIO_SECONDS, ASR_MAX_UPLOAD_MB, ASR_TIMEOUT_SECONDS,
ASR_MAX_CONCURRENT_REQUESTS, ASR_MAX_QUEUE, ASR_SERVICE_TOKEN (shared secret with the backend; required if set),
ASR_MODEL_CACHE_DIR (default: the Hugging Face cache, ~/.cache/huggingface/hub), ASR_DEBUG_SAVE_DIR (opt-in only).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from .audio import TARGET_RATE, AudioError, decode
from .engine import LANGUAGE_MODES, Engine, WhisperEngine

log = logging.getLogger("asr_service")
MAX_SECONDS = 60.0                 # hard ceiling for a single spoken command (Whisper itself windows 30 s)
MAX_PROMPT_CHARS = 300


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() not in ("0", "false", "no", "off")


class Settings:
    def __init__(self):
        self.model = os.environ.get("ASR_MODEL", "large-v3-turbo")
        self.device = os.environ.get("ASR_DEVICE", "auto")
        self.compute_type = os.environ.get("ASR_COMPUTE_TYPE", "auto")
        self.beam_size = max(1, int(env_float("ASR_BEAM_SIZE", 5)))
        self.vad = env_bool("ASR_VAD_ENABLED", True)
        self.cache_dir = os.environ.get("ASR_MODEL_CACHE_DIR") or None
        self.max_audio_seconds = min(env_float("ASR_MAX_AUDIO_SECONDS", 20), MAX_SECONDS)
        self.max_upload_bytes = int(env_float("ASR_MAX_UPLOAD_MB", 10) * 1024 * 1024)
        self.timeout_seconds = env_float("ASR_TIMEOUT_SECONDS", 60)
        self.max_concurrent = max(1, int(env_float("ASR_MAX_CONCURRENT_REQUESTS", 1)))
        self.max_queue = max(0, int(env_float("ASR_MAX_QUEUE", 2)))
        self.token = os.environ.get("ASR_SERVICE_TOKEN") or None
        # OPT-IN diagnostics only (consented test speech): saves uploads + model input. Off unless set.
        self.debug_save_dir = os.environ.get("ASR_DEBUG_SAVE_DIR") or None


class State:
    def __init__(self, engine: Engine, settings: Settings):
        self.engine, self.settings = engine, settings
        self.ready, self.load_error = False, None
        self.slots = asyncio.Semaphore(settings.max_concurrent)
        self.waiting = 0
        self.lock = threading.Lock()

    def load(self):
        try:
            self.engine.load()
            self.ready = True
            log.info("model %s ready on %s (%s)", self.engine.info.model, self.engine.info.device,
                     self.engine.info.compute_type)
        except Exception as exc:                       # reported by /ready; the process stays up
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.exception("model load failed")


def create_app(engine: Engine | None = None, settings: Settings | None = None, *, load_in_background: bool = True) -> FastAPI:
    settings = settings or Settings()
    engine = engine or WhisperEngine(settings.model, settings.device, settings.compute_type, settings.beam_size,
                                     settings.vad, settings.cache_dir)
    state = State(engine, settings)
    if not load_in_background:
        state.load()                                                       # tests / synchronous start-up

    @asynccontextmanager
    async def lifespan(app):
        if load_in_background:
            threading.Thread(target=state.load, daemon=True).start()      # /health answers while loading
        yield

    app = FastAPI(title="Sole ASR service (faster-whisper)", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.asr = state

    def check_token(token: str | None):
        if settings.token and not (token and hmac.compare_digest(token, settings.token)):
            raise HTTPException(401, {"error": "UNAUTHORIZED", "message": "Missing or invalid service token."})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(x_asr_token: str | None = Header(None)):
        check_token(x_asr_token)
        i = engine.info
        body = {"ready": state.ready, "error": state.load_error, "provider": i.provider, "model": i.model,
                "device": i.device, "compute_type": i.compute_type, "load_seconds": i.load_seconds,
                "language_modes": i.language_modes, "beam_size": settings.beam_size, "vad": settings.vad,
                "confidence_available": False,
                "limits": {"max_audio_seconds": settings.max_audio_seconds,
                           "max_upload_mb": round(settings.max_upload_bytes / 1048576, 1),
                           "timeout_seconds": settings.timeout_seconds, "max_concurrent": settings.max_concurrent,
                           "max_queue": settings.max_queue}}
        return JSONResponse(body, status_code=200 if state.ready else 503)

    @app.post("/transcribe")
    async def transcribe(request: Request, lang: str = Query("en"), x_asr_token: str | None = Header(None),
                         x_asr_prompt: str | None = Header(None), x_capture_info: str | None = Header(None)):
        check_token(x_asr_token)
        t0 = time.perf_counter()
        if not state.ready:
            raise HTTPException(503, {"error": "ASR_NOT_READY", "message": "The speech model is not ready."})
        if lang not in LANGUAGE_MODES:
            raise HTTPException(422, {"error": "UNSUPPORTED_LANGUAGE", "message": f"lang must be one of {LANGUAGE_MODES}."})
        prompt = (x_asr_prompt or "").strip()[:MAX_PROMPT_CHARS] or None
        if int(request.headers.get("content-length") or 0) > settings.max_upload_bytes:
            raise HTTPException(413, {"error": "AUDIO_TOO_LARGE", "message": "The recording is too large."})
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > settings.max_upload_bytes:
                raise HTTPException(413, {"error": "AUDIO_TOO_LARGE", "message": "The recording is too large."})
        receive_ms = (time.perf_counter() - t0) * 1000
        with state.lock:
            if state.waiting >= settings.max_concurrent + settings.max_queue:
                raise HTTPException(503, {"error": "ASR_BUSY", "message": "Speech recognition is busy. Try again."})
            state.waiting += 1
        try:
            t1 = time.perf_counter()
            try:
                audio = await asyncio.to_thread(decode, bytes(data), max_seconds=settings.max_audio_seconds)
            except AudioError as exc:
                raise HTTPException(422, {"error": exc.code, "message": exc.message}) from None
            decode_ms = (time.perf_counter() - t1) * 1000
            raw = bytes(data) if settings.debug_save_dir else None
            del data                                             # nothing kept (unless opt-in debug capture)
            t2 = time.perf_counter()
            async with state.slots:
                queue_ms = (time.perf_counter() - t2) * 1000
                t3 = time.perf_counter()
                try:
                    result = await asyncio.wait_for(
                        asyncio.to_thread(engine.transcribe, audio.samples, TARGET_RATE, lang, prompt),
                        settings.timeout_seconds)
                except asyncio.TimeoutError:
                    raise HTTPException(504, {"error": "ASR_TIMEOUT", "message": "Transcription timed out."}) from None
                except Exception as exc:
                    log.exception("inference failed")
                    raise HTTPException(500, {"error": "ASR_FAILED", "message": "The recording could not be transcribed.",
                                              "detail": type(exc).__name__}) from None
                inference_ms = (time.perf_counter() - t3) * 1000
        finally:
            with state.lock:
                state.waiting -= 1
        total_ms = (time.perf_counter() - t0) * 1000
        i = engine.info
        debug_id = None
        if raw is not None:
            from .debug_capture import save
            try:
                capture = json.loads(x_capture_info or "{}")
            except ValueError:
                capture = {"unparsed": (x_capture_info or "")[:300]}
            debug_id = await asyncio.to_thread(save, settings.debug_save_dir, raw, audio.samples, TARGET_RATE,
                                               audio.source_format, {
                                                   "text": result.text, "model": i.model, "device": i.device,
                                                   "compute_type": i.compute_type, "lang": lang,
                                                   "prompt_used": result.prompt_used,
                                                   "prompt_rejected": result.prompt_rejected,
                                                   "declared_type": request.headers.get("content-type"),
                                                   "source_format": audio.source_format,
                                                   "duration_s": audio.duration_s, "inference_ms": round(inference_ms, 1),
                                                   "segments": result.segments, "browser_capture": capture})
        segs = result.segments
        return {"text": result.text, "empty": not result.text.strip(), "provider": i.provider, "model": i.model,
                "device": i.device, "compute_type": i.compute_type,
                "language": {"requested": lang, "detected": result.language if lang == "auto" else None,
                             "probability": result.language_probability if lang == "auto" else None},
                "prompt_used": result.prompt_used and not result.prompt_rejected,
                "prompt_rejected": result.prompt_rejected, "vad": settings.vad, "confidence": None,
                "diagnostics": {"avg_logprob": round(sum(s["avg_logprob"] for s in segs) / len(segs), 3) if segs else None,
                                "max_no_speech_prob": max((s["no_speech_prob"] for s in segs), default=None),
                                "segments": segs},
                "audio": {"duration_s": audio.duration_s, "source_format": audio.source_format, "decoder": audio.decoder,
                          "sample_rate": TARGET_RATE, "channels": 1, "rms_dbfs": audio.rms_dbfs,
                          "peak_dbfs": audio.peak_dbfs, "quiet": audio.quiet},
                "timings_ms": {"receive": round(receive_ms, 1), "preprocess": round(decode_ms, 1),
                               "queue": round(queue_ms, 1), "inference": round(inference_ms, 1),
                               "total": round(total_ms, 1)},
                "real_time_factor": round(inference_ms / 1000 / audio.duration_s, 4) if audio.duration_s else None,
                "debug_capture_id": debug_id}

    return app


app = create_app() if os.environ.get("ASR_SERVICE_AUTOCREATE", "1") == "1" else None
