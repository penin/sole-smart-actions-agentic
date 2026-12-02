"""ASR provider interface and the faster-whisper client (HTTP to the self-hosted speech recognition service).

The main application only needs httpx here: no Whisper, CTranslate2 or CUDA packages. The model runs in the separate
service (asr_service/, its own venv).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import httpx

PROVIDERS = ("faster_whisper",)            # the only engine; browser speech recognition is not used anywhere
LANGUAGE_MODES = ("en", "auto")             # Whisper has no Fijian language code: "auto" is detection (experimental)
PROMPT_MODES = ("off", "contacts")          # contacts: the signed-in customer's synthetic contact names as context
# Containers browsers produce with MediaRecorder (plus WAV for tools). Checked against the bytes in the ASR service.
ACCEPTED_TYPES = ("audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg", "audio/aac", "audio/wav", "audio/x-wav",
                  "audio/wave", "audio/flac", "video/webm", "video/mp4", "application/octet-stream")


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class AsrSettings:
    enabled: bool = True
    provider: str = "faster_whisper"
    model: str = "large-v3-turbo"                      # informational here; the service loads its own ASR_MODEL
    service_url: str = "http://127.0.0.1:8001"
    service_token: str | None = None
    max_audio_seconds: float = 20.0
    max_upload_mb: float = 10.0
    timeout_seconds: float = 60.0
    language_mode: str = "en"                          # default request language: en | auto (experimental)
    prompt_mode: str = "contacts"                      # off | contacts
    max_concurrent: int = 1
    max_queue: int = 2
    rate_per_minute: int = 10                          # per signed-in session
    status_cache_seconds: float = 5.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "AsrSettings":
        from ..agent.settings import _load_dotenv
        _load_dotenv()
        provider = os.environ.get("ASR_PROVIDER", "faster_whisper")
        lang = {"english": "en", "en": "en", "auto": "auto"}.get(os.environ.get("ASR_LANGUAGE_MODE", "en").strip().lower(), "en")
        prompt = os.environ.get("ASR_PROMPT_MODE", "contacts").strip().lower()
        return cls(
            enabled=os.environ.get("ASR_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off"),
            provider=provider if provider in PROVIDERS else "faster_whisper",
            model=os.environ.get("ASR_MODEL", "large-v3-turbo"),
            service_url=os.environ.get("ASR_SERVICE_URL", "http://127.0.0.1:8001").rstrip("/"),
            service_token=os.environ.get("ASR_SERVICE_TOKEN") or None,
            max_audio_seconds=_float("ASR_MAX_AUDIO_SECONDS", 20), max_upload_mb=_float("ASR_MAX_UPLOAD_MB", 10),
            timeout_seconds=_float("ASR_TIMEOUT_SECONDS", 60), language_mode=lang,
            prompt_mode=prompt if prompt in PROMPT_MODES else "contacts",
            max_concurrent=max(1, int(_float("ASR_MAX_CONCURRENT_REQUESTS", 1))),
            max_queue=max(0, int(_float("ASR_MAX_QUEUE", 2))),
            rate_per_minute=max(1, int(_float("ASR_RATE_LIMIT_PER_MINUTE", 10))))

    def public(self) -> dict:
        """Safe to send to the browser (no URL, no token)."""
        return {"enabled": self.enabled, "provider": self.provider, "model": self.model,
                "max_audio_seconds": self.max_audio_seconds, "max_upload_mb": self.max_upload_mb,
                "timeout_seconds": self.timeout_seconds, "language_mode": self.language_mode,
                "prompt_mode": self.prompt_mode,
                "accepted_types": list(ACCEPTED_TYPES)}


class AsrError(Exception):
    """Customer-safe error with a stable code and HTTP status."""

    def __init__(self, code: str, message: str, status: int = 502):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


class AsrClient:
    """Provider interface: ``status()`` and ``transcribe(audio, content_type, lang, capture_info, prompt)``."""

    name = "base"

    def status(self) -> dict: ...

    def transcribe(self, audio: bytes, content_type: str, lang: str | None = None, capture_info: str | None = None,
                   prompt: str | None = None) -> dict: ...


class WhisperClient(AsrClient):
    name = "faster_whisper"

    def __init__(self, settings: AsrSettings, http: httpx.Client | None = None):
        self.s = settings
        self.http = http or httpx.Client(timeout=httpx.Timeout(settings.timeout_seconds + 5, connect=3.0))
        self._status: tuple[float, dict] | None = None

    def _headers(self, extra: dict | None = None) -> dict:
        h = dict(extra or {})
        if self.s.service_token:
            h["X-ASR-Token"] = self.s.service_token
        return h

    def status(self) -> dict:
        now = time.monotonic()
        if self._status and now - self._status[0] < self.s.status_cache_seconds:
            return self._status[1]
        try:
            r = self.http.get(f"{self.s.service_url}/ready", headers=self._headers(), timeout=3.0)
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            st = {"reachable": True, "ready": bool(body.get("ready")), **{k: body.get(k) for k in (
                "model", "device", "compute_type", "language_modes", "beam_size", "vad", "confidence_available",
                "limits", "error", "load_seconds")}}
        except httpx.HTTPError as exc:
            st = {"reachable": False, "ready": False, "error": type(exc).__name__}
        self._status = (now, st)
        return st

    def transcribe(self, audio: bytes, content_type: str, lang: str | None = None, capture_info: str | None = None,
                   prompt: str | None = None) -> dict:
        params = {"lang": lang if lang in LANGUAGE_MODES else self.s.language_mode}
        extra = {"Content-Type": content_type or "application/octet-stream"}
        if capture_info:
            extra["X-Capture-Info"] = capture_info[:500]           # browser microphone settings (diagnostics)
        if prompt:
            extra["X-ASR-Prompt"] = prompt[:300]                   # header, not URL: kept out of access logs
        try:
            r = self.http.post(f"{self.s.service_url}/transcribe", content=audio, params=params,
                               headers=self._headers(extra),
                               timeout=httpx.Timeout(self.s.timeout_seconds + 5, connect=3.0))
        except httpx.TimeoutException:
            raise AsrError("ASR_TIMEOUT", "Speech recognition took too long.", 504) from None
        except httpx.HTTPError:
            self._status = None
            raise AsrError("ASR_UNAVAILABLE", "Speech recognition is not available right now.", 503) from None
        if r.status_code == 200:
            return r.json()
        try:
            detail = r.json().get("detail") or {}
        except ValueError:
            detail = {}
        code = detail.get("error", "ASR_FAILED") if isinstance(detail, dict) else "ASR_FAILED"
        message = detail.get("message", "The recording could not be transcribed.") if isinstance(detail, dict) else \
            "The recording could not be transcribed."
        status = {401: 502, 413: 413, 422: 422, 503: 503, 504: 504}.get(r.status_code, 502)
        if r.status_code == 401:
            code, message = "ASR_MISCONFIGURED", "Speech recognition is not configured correctly."
        raise AsrError(code, message, status)
