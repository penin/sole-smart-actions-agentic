"""The standalone ASR service (asr_service/) with a FAKE engine: audio validation, readiness, limits, concurrency,
timeouts and structured responses. Runs in the MAIN venv without faster-whisper/PyAV (WAV is decoded in Python).
Real Whisper inference is measured separately (scripts/evaluate_asr.py); nothing here is about accuracy."""

import io
import os
import threading
import time
import wave

import numpy as np
import pytest

os.environ.setdefault("ASR_SERVICE_AUTOCREATE", "0")
from fastapi.testclient import TestClient  # noqa: E402

from asr_service import audio as audio_mod  # noqa: E402
from asr_service.app import Settings, create_app  # noqa: E402
from asr_service.engine import FakeEngine, prompt_echo_reason  # noqa: E402


def wav_bytes(seconds=1.0, rate=16000, channels=1, amplitude=0.3, freq=220.0) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    x = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    pcm = (np.repeat(x[:, None], channels, axis=1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def no_pyav(monkeypatch):
    monkeypatch.setattr(audio_mod, "_decode_pyav", lambda data: None)   # deterministic: WAV decoded in Python


def make(engine=None, **env):
    s = Settings()
    s.max_audio_seconds, s.max_upload_bytes, s.timeout_seconds = 5, 200_000, 2
    s.max_concurrent, s.max_queue, s.token = 1, 0, env.get("token")
    for k, v in env.items():
        setattr(s, k, v)
    return TestClient(create_app(engine or FakeEngine(), s, load_in_background=False))


# ---------------------------------------------------------------- audio
def test_decoding_resamples_to_16k_mono_and_reports_the_real_format():
    a = audio_mod.decode(wav_bytes(1.0, rate=44100, channels=2), max_seconds=5)
    assert a.source_format == "wav" and a.decoder == "wave" and abs(a.duration_s - 1.0) < 0.01
    assert a.samples.dtype == np.float32 and a.samples.ndim == 1 and len(a.samples) == pytest.approx(16000, abs=2)


@pytest.mark.parametrize("data,code", [
    (b"", "EMPTY_AUDIO"),
    (b"not audio at all" * 10, "UNSUPPORTED_AUDIO"),                       # without PyAV only WAV can be decoded
    (wav_bytes(0.1), "AUDIO_TOO_SHORT"),
    (wav_bytes(6.0), "AUDIO_TOO_LONG"),
    (wav_bytes(1.0, amplitude=0.0), "NO_SPEECH"),
])
def test_invalid_audio_is_rejected_before_inference(data, code):
    with pytest.raises(audio_mod.AudioError) as e:
        audio_mod.decode(data, max_seconds=5)
    assert e.value.code == code


def test_container_sniffing():
    assert audio_mod.sniff_format(b"\x1aE\xdf\xa3" + b"\0" * 12) == "webm/matroska"
    assert audio_mod.sniff_format(b"OggS" + b"\0" * 12) == "ogg"
    assert audio_mod.sniff_format(b"\0\0\0\x20ftypM4A " + b"\0" * 4) == "mp4"


# ---------------------------------------------------------------- service
def test_health_ready_and_structured_transcription():
    c = make(FakeEngine("au via vakauta e lima na dola vei jone"))
    assert c.get("/health").json() == {"status": "ok"}
    r = c.get("/ready").json()
    assert r["ready"] and r["model"] == "fake-model" and r["confidence_available"] is False
    out = c.post("/transcribe", content=wav_bytes(1.2), headers={"Content-Type": "audio/wav"}).json()
    assert out["text"] == "au via vakauta e lima na dola vei jone" and out["confidence"] is None
    assert out["language"] == {"requested": "en", "detected": None, "probability": None}
    assert out["prompt_used"] is False and out["diagnostics"]["avg_logprob"] == -0.2
    assert out["audio"]["quiet"] is False and out["audio"]["rms_dbfs"] < 0
    assert out["audio"]["sample_rate"] == 16000 and out["audio"]["source_format"] == "wav"
    assert {"receive", "preprocess", "queue", "inference", "total"} <= set(out["timings_ms"])
    assert out["real_time_factor"] is not None


def test_language_modes_prompt_and_no_fijian_code():
    eng = FakeEngine()
    c = make(eng)
    c.post("/transcribe", content=wav_bytes())                                   # default: English
    c.post("/transcribe?lang=auto", content=wav_bytes(), headers={"X-ASR-Prompt": "Contacts: Jone Ratu, Mere Tawake."})
    assert eng.calls == [("en", None), ("auto", "Contacts: Jone Ratu, Mere Tawake.")]
    bad = c.post("/transcribe?lang=fij", content=wav_bytes())                   # Whisper has no Fijian code
    assert bad.status_code == 422 and bad.json()["detail"]["error"] == "UNSUPPORTED_LANGUAGE"
    long = c.post("/transcribe", content=wav_bytes(), headers={"X-ASR-Prompt": "x" * 1000})
    assert long.status_code == 200 and len(eng.calls[-1][1]) == 300               # prompt length capped
    assert c.get("/ready").json()["language_modes"] == ["en", "auto"]


def test_quiet_recordings_are_flagged():
    out = make().post("/transcribe", content=wav_bytes(1.0, amplitude=0.005)).json()
    assert out["audio"]["quiet"] is True


def test_model_initialisation_failure_is_reported_and_transcription_refused():
    c = make(FakeEngine(fail_load=True))
    r = c.get("/ready")
    assert r.status_code == 503 and "simulated model initialisation failure" in r.json()["error"]
    t = c.post("/transcribe", content=wav_bytes())
    assert t.status_code == 503 and t.json()["detail"]["error"] == "ASR_NOT_READY"


def test_upload_size_limit_and_bad_audio_errors():
    c = make()
    big = c.post("/transcribe", content=b"\0" * 300_000)
    assert big.status_code == 413 and big.json()["detail"]["error"] == "AUDIO_TOO_LARGE"
    bad = c.post("/transcribe", content=b"garbage" * 50)
    assert bad.status_code == 422 and bad.json()["detail"]["error"] == "UNSUPPORTED_AUDIO"


def test_timeout():
    c = make(FakeEngine(delay_s=1.5), timeout_seconds=0.3)
    r = c.post("/transcribe", content=wav_bytes())
    assert r.status_code == 504 and r.json()["detail"]["error"] == "ASR_TIMEOUT"


def test_bounded_concurrency_refuses_instead_of_queueing_without_limit():
    c = make(FakeEngine(delay_s=0.6))
    codes = []

    def call():
        codes.append(c.post("/transcribe", content=wav_bytes()).status_code)

    threads = [threading.Thread(target=call) for _ in range(3)]
    for t in threads:
        t.start()
        time.sleep(0.05)
    for t in threads:
        t.join()
    assert sorted(codes) == [200, 503, 503]


def test_service_token_is_required_when_configured():
    c = make(token="s3cret")
    assert c.get("/ready").status_code == 401
    assert c.post("/transcribe", content=wav_bytes()).status_code == 401
    assert c.post("/transcribe", content=wav_bytes(), headers={"X-ASR-Token": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200                        # liveness stays open


def test_no_audio_is_written_to_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make().post("/transcribe", content=wav_bytes())
    assert list(tmp_path.iterdir()) == []


def test_opt_in_debug_capture_saves_upload_model_input_and_stats(tmp_path):
    c = make(debug_save_dir=str(tmp_path))
    r = c.post("/transcribe", content=wav_bytes(1.5), headers={"X-Capture-Info": '{"noiseSuppression": true}'}).json()
    rid = r["debug_capture_id"]
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [f"{rid}.json", f"{rid}_model_input.wav", f"{rid}_upload.wav"]
    import json as _json
    info = _json.loads((tmp_path / f"{rid}.json").read_text(encoding="utf-8"))
    assert info["browser_capture"] == {"noiseSuppression": True} and info["audio_stats"]["leading_silence_s"] is not None
    assert make().post("/transcribe", content=wav_bytes()).json()["debug_capture_id"] is None     # off by default


PROMPT = "Contacts: Jone Waqainabete, Jone Ratu, Mere Tawake, Sera Vakalala, Peni Rabuka."


@pytest.mark.parametrize("text,rejected", [
    ("Send $30 to Jone Waqainabete.", False),                         # one spoken recipient: kept
    ("Transfer $20 to Mere.", False),
    ("Check my balance.", False),
    ("Jone Ratu, Mere Tawake, Sera Vakalala, Jone Ratu, Mere Tawake, Sera Vakalala, Peni Rabuka.", True),   # observed
    ("Send money to Mere Tawake and Peni Rabuka", True),               # two contacts: never trust the prompt here
    ("send send send send send send", True),
])
def test_prompt_echo_guard(text, rejected):
    assert (prompt_echo_reason(text, PROMPT, []) is not None) is rejected
    assert prompt_echo_reason(text, None, []) is None                  # no prompt, nothing to guard


def test_repetition_signature_from_compression_ratio():
    assert prompt_echo_reason("Pay my bill", PROMPT, [{"compression_ratio": 2.6}]) is not None
