"""OPT-IN debug capture of recordings, for diagnosing recognition problems with consented test speech only.

Enabled only when ``ASR_DEBUG_SAVE_DIR`` is set (off by default; never enable it for customers). For each request it
writes, into that folder:

* ``<id>_upload.<ext>``       the bytes exactly as the browser uploaded them (WebM/Opus, MP4/AAC, ...)
* ``<id>_model_input.wav``    the exact 16 kHz mono waveform given to the model (16-bit PCM for listening)
* ``<id>.json``               transcript, model, timings, browser capture settings, and audio statistics
                              (duration, level, clipping, leading / trailing silence)

The folder must be git-ignored (``asr_debug_recordings/`` is). Delete the files when the investigation is over.
"""

from __future__ import annotations

import io
import json
import time
import wave
from pathlib import Path

import numpy as np

EXT = {"wav": "wav", "webm/matroska": "webm", "ogg": "ogg", "mp4": "m4a", "flac": "flac", "mp3": "mp3"}


def audio_stats(x: np.ndarray, rate: int) -> dict:
    """Level and silence facts that explain poor recognition (too quiet, clipped, cut-off starts)."""
    frame = int(0.02 * rate)
    n = len(x) // frame
    if n == 0:
        return {}
    rms = np.sqrt(np.mean(np.square(x[: n * frame].reshape(n, frame)), axis=1))
    peak = float(np.max(np.abs(x)))
    thresh = max(0.02 * float(rms.max()), 1e-4)
    voiced = np.where(rms > thresh)[0]
    lead = float(voiced[0] * 0.02) if voiced.size else None
    trail = float((n - 1 - voiced[-1]) * 0.02) if voiced.size else None
    dbfs = lambda v: round(20 * np.log10(max(v, 1e-9)), 1)  # noqa: E731
    return {"peak_dbfs": dbfs(peak), "speech_rms_dbfs": dbfs(float(np.median(rms[voiced])) if voiced.size else 0.0),
            "clipped_samples": int(np.sum(np.abs(x) >= 0.999)), "leading_silence_s": lead, "trailing_silence_s": trail,
            "voiced_fraction": round(float(voiced.size) / n, 3)}


def save(folder: str, raw: bytes, samples: np.ndarray, rate: int, source_format: str, info: dict) -> str:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    rid = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    (out / f"{rid}_upload.{EXT.get(source_format, 'bin')}").write_bytes(raw)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    (out / f"{rid}_model_input.wav").write_bytes(buf.getvalue())
    (out / f"{rid}.json").write_text(json.dumps({**info, "audio_stats": audio_stats(samples, rate)}, indent=1,
                                                ensure_ascii=False), encoding="utf-8")
    return rid
