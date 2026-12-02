"""Backend voice-input endpoints with a MOCKED ASR client (no audio model): session checks, type and size limits,
rate limiting, duplicate prevention, busy handling, error mapping, and that nothing reaches the agent automatically."""

import threading
import time
import warnings

import pytest

from sole_smart_actions.speech import AsrError, AsrGuard, AsrSettings, GuardError
from sole_smart_actions.speech.client import WhisperClient


class FakeAsr:
    def __init__(self, text="send fifty dollars to johnny", error=None, delay=0.0):
        self.text, self.error, self.delay, self.calls = text, error, delay, []

    def status(self):
        return {"reachable": True, "ready": True, "model": "large-v3-turbo", "device": "cuda", "compute_type": "float16",
                "language_modes": ["en", "auto"]}

    def transcribe(self, audio, content_type, lang=None, capture_info=None, prompt=None):
        self.calls.append((len(audio), content_type, lang))
        self.capture_info, self.prompt = capture_info, prompt
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return {"text": self.text, "empty": False, "provider": "faster_whisper", "model": "large-v3-turbo",
                "device": "cuda", "language": {"requested": lang, "detected": None, "probability": None},
                "confidence": None, "audio": {"duration_s": 2.0, "source_format": "webm/matroska"},
                "timings_ms": {"preprocess": 10, "inference": 50, "total": 70}, "real_time_factor": 0.03}


def make_client(fake, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from fastapi.testclient import TestClient
        from main import build_asr, create_app
    from sole_smart_actions.agent.settings import Settings
    from sole_smart_actions.execution import SoleAssistant
    s = AsrSettings(**{"rate_per_minute": 10, **settings})
    return TestClient(create_app(assistant=SoleAssistant(Settings(provider="mock")), asr=build_asr(client=fake, settings=s)))


@pytest.fixture()
def session():
    def sign_in(c):
        return c.post("/api/agent/session", json={"customer_id": "CUST-001"}).json()["session_token"]
    return sign_in


AUDIO = b"\x1aE\xdf\xa3" + b"fake webm bytes" * 20


def post(c, token, body=AUDIO, ctype="audio/webm;codecs=opus", lang=None):
    url = "/api/asr/transcribe" + (f"?lang={lang}" if lang else "")
    return c.post(url, content=body, headers={"X-Session": token or "", "Content-Type": ctype})


def test_status_exposes_limits_but_no_url_or_token():
    with make_client(FakeAsr(), service_token="secret") as c:
        s = c.get("/api/asr/status").json()
    assert s["ready"] and s["provider"] == "faster_whisper" and s["max_audio_seconds"] == 20
    assert "secret" not in str(s) and "8001" not in str(s) and "service_url" not in s


def test_transcription_returns_text_only_and_does_not_call_the_agent(session):
    fake = FakeAsr()
    with make_client(fake) as c:
        tok = session(c)
        r = post(c, tok)
        assert r.status_code == 200 and r.json()["text"] == "send fifty dollars to johnny"
        assert r.json()["upload_bytes"] == len(AUDIO) and "service_round_trip" in r.json()["backend_timings_ms"]
        assert fake.calls == [(len(AUDIO), "audio/webm;codecs=opus", None)]
        assert c.app.state.assistant.bank.drafts == {}                     # nothing submitted, nothing prepared


@pytest.mark.parametrize("ctype", ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus", "audio/wav"])
def test_browser_containers_are_accepted(session, ctype):
    with make_client(FakeAsr()) as c:
        assert post(c, session(c), ctype=ctype).status_code == 200


def test_session_type_size_and_empty_checks(session):
    with make_client(FakeAsr(), max_upload_mb=0.001) as c:
        tok = session(c)
        assert post(c, None).status_code == 401
        assert post(c, tok, ctype="text/plain").json()["detail"]["error"] == "UNSUPPORTED_AUDIO"
        assert post(c, tok, body=b"\0" * 5000).json()["detail"]["error"] == "AUDIO_TOO_LARGE"
        assert post(c, tok, body=b"").json()["detail"]["error"] == "EMPTY_AUDIO"


@pytest.mark.parametrize("error,status,code", [
    (AsrError("ASR_UNAVAILABLE", "x", 503), 503, "ASR_UNAVAILABLE"),
    (AsrError("ASR_TIMEOUT", "x", 504), 504, "ASR_TIMEOUT"),
    (AsrError("CORRUPTED_AUDIO", "x", 422), 422, "CORRUPTED_AUDIO"),
])
def test_asr_errors_are_passed_on_safely(session, error, status, code):
    with make_client(FakeAsr(error=error)) as c:
        r = post(c, session(c))
    assert r.status_code == status and r.json()["detail"]["error"] == code


def test_rate_limit_per_session(session):
    with make_client(FakeAsr(), rate_per_minute=2) as c:
        tok = session(c)
        codes = [post(c, tok, body=AUDIO + bytes([i])).status_code for i in range(3)]
    assert codes == [200, 200, 429]


def test_disabled_voice_input(session):
    with make_client(FakeAsr(), enabled=False) as c:
        assert c.get("/api/asr/status").json()["ready"] is False
        assert post(c, session(c)).json()["detail"]["error"] == "ASR_DISABLED"


def test_concurrent_and_duplicate_requests_are_bounded(session):
    fake = FakeAsr(delay=0.5)
    with make_client(fake, max_concurrent=1, max_queue=0) as c:
        tok = session(c)
        codes = []

        def call(body):
            codes.append(post(c, tok, body=body).status_code)

        ts = [threading.Thread(target=call, args=(AUDIO,)), threading.Thread(target=call, args=(AUDIO,)),
              threading.Thread(target=call, args=(AUDIO + b"x",))]
        for t in ts:
            t.start()
            time.sleep(0.05)
        for t in ts:
            t.join()
    assert sorted(codes) == [200, 409, 503]                 # one runs, the duplicate and the overflow are refused
    assert len(fake.calls) == 1


def test_guard_releases_slots_and_window():
    now = [0.0]
    g = AsrGuard(max_concurrent=1, max_queue=0, rate_per_minute=2, clock=lambda: now[0])
    k = g.acquire("s", b"a")
    with pytest.raises(GuardError):
        g.acquire("s", b"b")                                 # busy
    g.release(k)
    g.acquire("s", b"b")
    g.release(("s", ""))
    with pytest.raises(GuardError) as e:
        g.acquire("s", b"c")
    assert e.value.code == "RATE_LIMITED"
    now[0] = 61
    g.release(("s", ""))
    g.acquire("s", b"c")


def test_unreachable_service_is_reported_not_raised():
    client = WhisperClient(AsrSettings(service_url="http://127.0.0.1:9"))
    assert client.status()["reachable"] is False
    with pytest.raises(AsrError) as e:
        client.transcribe(AUDIO, "audio/webm")
    assert e.value.code == "ASR_UNAVAILABLE" and e.value.status == 503


def test_voice_metadata_is_accepted_with_the_message_and_validated(session):
    with make_client(FakeAsr()) as c:
        tok = session(c)
        ok = c.post("/api/agent/message", headers={"X-Session": tok}, json={
            "text": "Send $50 to Jone Ratu", "input_meta": {"method": "voice", "raw_transcript": "send fifty dollars to johnny",
                                                          "asr_model": "large-v3-turbo", "timings_ms": {"inference": 50.5, "capture": 5400},
                                                          "language_mode": "none (model has no language input)",
                                                          "audio_duration_s": 5.4, "audio_format": "audio/webm;codecs=opus",
                                                          "real_time_factor": 0.007}})
        assert ok.status_code == 200 and ok.json()["trace"]["input"]["edited"] is True
        bad = c.post("/api/agent/message", headers={"X-Session": tok}, json={
            "text": "hi", "input_meta": {"method": "voice", "audio_base64": "AAAA"}})
        assert bad.status_code == 422                                      # no extra fields (e.g. audio) accepted


def test_browser_capture_settings_are_forwarded_for_diagnostics(session):
    fake = FakeAsr()
    with make_client(fake) as c:
        tok = session(c)
        r = c.post("/api/asr/transcribe", content=AUDIO, headers={
            "X-Session": tok, "Content-Type": "audio/webm", "X-Capture-Info": '{"sampleRate": 48000, "echoCancellation": true}'})
    assert r.status_code == 200 and fake.capture_info == '{"sampleRate": 48000, "echoCancellation": true}'


def test_contextual_prompt_contains_only_the_signed_in_customers_contact_names(session):
    fake = FakeAsr()
    with make_client(fake) as c:
        tok = c.post("/api/agent/session", json={"customer_id": "CUST-002"}).json()["session_token"]
        assert post(c, tok).status_code == 200
    assert fake.prompt == "Contacts: Jone Ratu, Ana Lesuma."                 # CUST-002's contacts only
    assert "Mere" not in fake.prompt and "$" not in fake.prompt               # no other customer, no amounts
    off = FakeAsr()
    with make_client(off, prompt_mode="off") as c:
        assert post(c, session(c)).status_code == 200
    assert off.prompt is None


def test_language_parameter_accepts_only_whisper_modes(session):
    fake = FakeAsr()
    with make_client(fake) as c:
        tok = session(c)
        assert post(c, tok, lang="auto").status_code == 200
        assert post(c, tok, lang="fij_Latn").status_code == 422           # no Fijian code exists in Whisper
    assert fake.calls[0][2] == "auto"
