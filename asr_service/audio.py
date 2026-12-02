"""Audio decoding and validation for the ASR service (in memory; nothing written to disk).

Browsers record different containers (WebM/Opus: Chrome, Edge, Firefox, Android; MP4/AAC: Safari; Ogg/Opus: Firefox
when requested; WAV from tools). They are decoded with PyAV (``faster_whisper.decode_audio``), which bundles the FFmpeg
libraries: no separate FFmpeg executable is needed. Output: 16 kHz mono float32, what Whisper expects. The decoded
signal is validated (not the browser's claimed type): empty, corrupted, too short, too long, silent, too quiet.

WAV can also be decoded with Python's wave module, which keeps the unit tests runnable without PyAV.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass

import numpy as np

TARGET_RATE = 16000


class AudioError(Exception):
    """A customer-safe audio problem with a stable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class DecodedAudio:
    samples: np.ndarray           # float32 mono at 16 kHz (not rescaled: Whisper's features are level-dependent)
    duration_s: float
    source_format: str            # what the bytes actually were (sniffed), not the browser's claim
    decoder: str                  # pyav | wave
    rms_dbfs: float
    peak_dbfs: float
    quiet: bool                   # speech level well below normal (likely a far or wrong microphone)


def sniff_format(data: bytes) -> str:
    head = data[:16]
    if head[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"\x1aE\xdf\xa3":
        return "webm/matroska"
    if head[:4] == b"OggS":
        return "ogg"
    if data[4:8] == b"ftyp":
        return "mp4"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:3] == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "mp3"
    return "unknown"


def _decode_wav(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data)) as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        raise AudioError("UNSUPPORTED_AUDIO", "Only 16-bit PCM WAV can be decoded without PyAV.")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != TARGET_RATE and len(x):
        t_new = np.arange(int(len(x) * TARGET_RATE / rate)) / TARGET_RATE
        x = np.interp(t_new, np.arange(len(x)) / rate, x).astype(np.float32)
    return x


def _decode_pyav(data: bytes) -> np.ndarray | None:
    try:
        from faster_whisper import decode_audio
    except ImportError:
        return None
    try:
        return np.asarray(decode_audio(io.BytesIO(data), sampling_rate=TARGET_RATE), dtype=np.float32)
    except Exception:
        raise AudioError("CORRUPTED_AUDIO", "The recording could not be decoded.") from None


def decode(data: bytes, *, max_seconds: float, min_seconds: float = 0.3, silence_rms: float = 0.0005,
           quiet_dbfs: float = -40.0, use_pyav: bool = True) -> DecodedAudio:
    if not data:
        raise AudioError("EMPTY_AUDIO", "The recording is empty.")
    fmt = sniff_format(data)
    x = _decode_pyav(data) if use_pyav else None
    decoder = "pyav"
    if x is None:
        if fmt != "wav":
            raise AudioError("UNSUPPORTED_AUDIO", f"Cannot decode {fmt} audio: PyAV is not installed in the ASR service.")
        x, decoder = _decode_wav(data), "wave"
    if x.size == 0:
        raise AudioError("EMPTY_AUDIO", "The recording contains no audio.")
    if not np.all(np.isfinite(x)):
        raise AudioError("CORRUPTED_AUDIO", "The recording contains invalid samples.")
    duration = x.size / TARGET_RATE
    if duration > max_seconds:
        raise AudioError("AUDIO_TOO_LONG", f"The recording is longer than {max_seconds:g} seconds.")
    if duration < min_seconds:
        raise AudioError("AUDIO_TOO_SHORT", "The recording is too short.")
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(np.square(x))))
    if rms < silence_rms:
        raise AudioError("NO_SPEECH", "No sound was detected in the recording.")
    db = lambda v: round(20 * np.log10(max(v, 1e-9)), 1)  # noqa: E731
    return DecodedAudio(samples=x, duration_s=round(duration, 3), source_format=fmt, decoder=decoder,
                        rms_dbfs=float(db(rms)), peak_dbfs=float(db(peak)), quiet=bool(db(rms) < quiet_dbfs))
