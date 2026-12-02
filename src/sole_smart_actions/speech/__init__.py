"""Speech-to-text integration for the Sole backend (Windows side).

The browser records audio and uploads it to the Sole backend (``/api/asr/transcribe``). The backend checks the
session, size, type, rate and concurrency limits, then forwards the bytes to the private, self-hosted faster-whisper
service (``asr_service/``, its own venv; native Windows or Linux) and returns the text. The text only fills the command textbox; the
customer edits and submits it like typed text. No audio is stored, logged or sent to the LLM.
"""

from .client import AsrClient, AsrError, AsrSettings, WhisperClient
from .guard import AsrGuard, GuardError

__all__ = ["AsrClient", "AsrError", "AsrSettings", "WhisperClient", "AsrGuard", "GuardError"]
