"""Speech recognition engine behind one small interface: faster-whisper (plus a fake for tests).

Official references: https://github.com/SYSTRAN/faster-whisper (CTranslate2 implementation of OpenAI Whisper),
https://github.com/openai/whisper. Interface used (faster-whisper 1.2.1):

    model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    segments, info = model.transcribe(audio, language="en", beam_size=5, vad_filter=True,
                                      condition_on_previous_text=False, initial_prompt="Contacts: ...")

* ``language``: an ISO code Whisper supports, or ``None`` (automatic detection). Whisper has **no Fijian (fj)**
  language: the service only ever passes "en" or None; iTaukei / mixed speech can be tried with automatic detection
  and is experimental.
* ``initial_prompt``: optional short context (here: the signed-in customer's synthetic contact names). It biases
  spelling; it is not a vocabulary constraint and is never used to add words that were not spoken.
* Each request is independent (``condition_on_previous_text=False``; no context carried between recordings).
* Diagnostics per segment: avg_logprob, no_speech_prob, compression_ratio, and the detected language probability.
  These are model scores, not calibrated accuracy.
"""

from __future__ import annotations

import glob
import os
import site
import threading
import time
from dataclasses import dataclass, field

import numpy as np

LANGUAGE_MODES = ("en", "auto")          # what the service accepts; "auto" = Whisper's language detection (experimental)


@dataclass
class EngineInfo:
    provider: str
    model: str
    device: str
    compute_type: str
    language_modes: list[str] = field(default_factory=lambda: list(LANGUAGE_MODES))
    load_seconds: float | None = None


@dataclass
class Transcript:
    text: str
    language: str | None = None
    language_probability: float | None = None
    segments: list[dict] = field(default_factory=list)
    prompt_used: bool = False
    prompt_rejected: str | None = None       # why a prompted transcript was discarded (re-transcribed without prompt)


def _words(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z']+", text.lower())


def prompt_echo_reason(text: str, prompt: str | None, segments: list[dict]) -> str | None:
    """Whisper can repeat its prompt instead of transcribing (observed: an iTaukei clip transcribed as the list of
    contact names). A prompted transcript is rejected when:
      * it names more than one distinct contact from the prompt (a spoken command has one recipient), or
      * most of its words come from the prompt, or
      * it shows Whisper's repetition signature (compression ratio > 2.2, or a 3-word phrase repeated).
    The caller then re-transcribes WITHOUT the prompt, so names or amounts can never be introduced by the prompt."""
    if not prompt or not text.strip():
        return None
    body = prompt.split(":", 1)[-1]
    names = [n.strip().lower() for n in body.rstrip(".").split(",") if n.strip()]
    low = " ".join(_words(text))
    named = {n for n in names if n and n in low}
    if len(named) > 1:
        return f"more than one contact name from the prompt ({len(named)})"
    words = _words(text)
    prompt_words = set(_words(body))
    if len(words) >= 3 and sum(w in prompt_words for w in words) / len(words) > 0.6:
        return "transcript mostly repeats the prompt"
    if any(s.get("compression_ratio", 0) > 2.2 for s in segments):
        return "repetitive output (compression ratio)"
    trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    if len(trigrams) != len(set(trigrams)):
        return "repeated phrase"
    return None


class Engine:
    info: EngineInfo

    def load(self) -> None: ...

    def transcribe(self, samples: np.ndarray, sample_rate: int, lang: str | None, prompt: str | None) -> Transcript: ...


def add_nvidia_dll_dirs() -> list[str]:
    """Windows: make the pip-installed CUDA runtime DLLs (nvidia-cublas-cu12, nvidia-cudnn-cu12) loadable.
    No system-wide CUDA or cuDNN installation is needed. Harmless on Linux and when the packages are absent."""
    added = []
    if os.name != "nt":
        return added
    for sp in site.getsitepackages():
        for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            added.append(d)
    return added


def resolve_device(requested: str, compute_type: str) -> tuple[str, str]:
    import ctranslate2
    gpu = ctranslate2.get_cuda_device_count() > 0
    device = ("cuda" if gpu else "cpu") if requested == "auto" else requested
    if device == "cuda" and not gpu:
        raise RuntimeError("ASR_DEVICE=cuda but no CUDA device is available to CTranslate2")
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    supported = ctranslate2.get_supported_compute_types(device)
    if compute_type not in supported:
        raise RuntimeError(f"compute type {compute_type} is not supported on {device} (supported: {sorted(supported)})")
    return device, compute_type


class WhisperEngine(Engine):
    def __init__(self, model: str = "large-v3-turbo", device: str = "auto", compute_type: str = "auto",
                 beam_size: int = 5, vad: bool = True, cache_dir: str | None = None):
        self.model_name, self.requested_device, self.requested_compute = model, device, compute_type
        self.beam_size, self.vad, self.cache_dir = beam_size, vad, cache_dir
        self.info = EngineInfo("faster_whisper", model, device, compute_type)
        self._model = None
        self._lock = threading.Lock()                       # one transcription at a time per loaded model

    def load(self) -> None:
        add_nvidia_dll_dirs()
        from faster_whisper import WhisperModel
        device, compute = resolve_device(self.requested_device, self.requested_compute)
        t = time.perf_counter()
        self._model = WhisperModel(self.model_name, device=device, compute_type=compute, download_root=self.cache_dir)
        self.info.device, self.info.compute_type = device, compute
        self.info.load_seconds = round(time.perf_counter() - t, 2)

    def _run(self, samples: np.ndarray, lang: str | None, prompt: str | None) -> Transcript:
        kwargs = dict(language="en" if lang in (None, "en") else None, beam_size=self.beam_size,
                      condition_on_previous_text=False, initial_prompt=prompt or None, vad_filter=self.vad)
        if self.vad:
            # Gentler than the defaults so short commands are kept; a noise-only recording still yields no speech.
            kwargs["vad_parameters"] = {"threshold": 0.4, "min_speech_duration_ms": 120, "speech_pad_ms": 300}
        segs, info = self._model.transcribe(samples, **kwargs)
        segs = list(segs)
        return Transcript(
            text=" ".join(s.text.strip() for s in segs).strip(), language=info.language,
            language_probability=round(float(info.language_probability), 3) if info.language_probability is not None else None,
            segments=[{"start": round(s.start, 2), "end": round(s.end, 2), "avg_logprob": round(s.avg_logprob, 3),
                       "no_speech_prob": round(s.no_speech_prob, 3), "compression_ratio": round(s.compression_ratio, 2)}
                      for s in segs], prompt_used=bool(prompt))

    def transcribe(self, samples: np.ndarray, sample_rate: int, lang: str | None, prompt: str | None) -> Transcript:
        if self._model is None:
            raise RuntimeError("model not loaded")
        with self._lock:
            result = self._run(samples, lang, prompt)
            reason = prompt_echo_reason(result.text, prompt, result.segments)
            if reason:                                  # never let the prompt put words in the customer's mouth
                result = self._run(samples, lang, None)
                result.prompt_rejected = reason
        return result


class FakeEngine(Engine):
    """Deterministic engine for tests: returns a fixed text (or raises)."""

    def __init__(self, text: str = "send fifty dollars to jone", *, fail_load: bool = False, delay_s: float = 0.0):
        self.text, self.fail_load, self.delay_s = text, fail_load, delay_s
        self.info = EngineInfo("fake", "fake-model", "cpu", "int8")
        self.calls: list[tuple[str | None, str | None]] = []

    def load(self) -> None:
        if self.fail_load:
            raise RuntimeError("simulated model initialisation failure")

    def transcribe(self, samples, sample_rate, lang, prompt):
        self.calls.append((lang, prompt))
        if self.delay_s:
            time.sleep(self.delay_s)
        return Transcript(self.text, language="en", language_probability=0.99, prompt_used=bool(prompt),
                          segments=[{"start": 0.0, "end": 1.0, "avg_logprob": -0.2, "no_speech_prob": 0.01,
                                     "compression_ratio": 1.1}])
