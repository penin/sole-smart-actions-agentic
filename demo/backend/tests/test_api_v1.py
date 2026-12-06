"""Integration API (/api/v1): contract, authentication, isolation, sessions, interactions, deduplication, concurrency,
failures, speech, and the execution boundary. Deterministic doubles only: the MOCK LLM provider (a script, not an LLM),
a fake speech service and the mock Sole backend with synthetic data."""

from __future__ import annotations

import datetime as dt
import threading
import time
import warnings

import pytest

from sole_smart_actions.agent.providers.base import LLMProvider, ProviderError
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.integration.config import ConfigError, IntegrationSettings
from sole_smart_actions.integration.normalize import Normalizer
from sole_smart_actions.speech import AsrSettings, AsrError

H1 = {"Authorization": "Bearer mock:CUST-001"}
H2 = {"Authorization": "Bearer mock:CUST-002"}
H3 = {"Authorization": "Bearer mock:CUST-003"}


class FakeAsr:
    def __init__(self, error=None):
        self.error, self.calls = error, 0

    def status(self):
        return {"reachable": True, "ready": True}

    def transcribe(self, audio, content_type, lang=None, capture_info=None, prompt=None):
        self.calls += 1
        if self.error:
            raise self.error
        return {"text": "Send fifty dollars to Jone", "empty": False, "language": {"detected": "en"},
                "confidence": None, "audio": {"duration_s": 3.2}}


def make(settings: IntegrationSettings | None = None, provider_settings=None, asr_enabled=True, assistant=None,
         asr_error=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from fastapi.testclient import TestClient
        from main import build_asr, create_app
    a = assistant or SoleAssistant(provider_settings or Settings(provider="mock"))
    fake = FakeAsr(asr_error)
    asr = build_asr(client=fake, settings=AsrSettings(enabled=asr_enabled, max_upload_mb=0.01, rate_per_minute=30))
    app = create_app(assistant=a, asr=asr, integration_settings=settings or IntegrationSettings())
    return TestClient(app), a, fake


@pytest.fixture
def api():
    client, a, fake = make(IntegrationSettings(session_lock_wait_seconds=0.05))
    with client as c:
        c.fake_asr, c.assistant = fake, a
        yield c


def session(c, h=H1, **body):
    r = c.post("/api/v1/sessions", json=body or {"preferred_language": "auto", "channel": "sole-pwa"}, headers=h)
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def chat(c, sid, msg, rid, h=H1, **kw):
    return c.post("/api/v1/chat", json={"session_id": sid, "request_id": rid, "message": msg, **kw}, headers=h)


def act(c, sid, env, action, rid, h=H1, **data):
    iid = next(a["interaction_id"] for a in env["actions"] if a["type"] == action)
    return c.post("/api/v1/interactions", json={"session_id": sid, "request_id": rid, "interaction_id": iid,
                                                "action": action, "data": data}, headers=h)


# ---------------------------------------------------------------- liveness, readiness, capabilities
def test_health_ready_and_capabilities_without_secrets(api):
    assert api.get("/api/v1/health").json() == {"status": "healthy", "service": "sole-smart-actions", "api_version": "v1"}
    r = api.get("/api/v1/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"
    assert r.json()["checks"]["speech_recognition"]["required"] is False
    cap = api.get("/api/v1/capabilities").json()
    assert {"budget_plan", "transfer_draft", "recipient_selection"} <= set(cap["response_types"])
    assert "speech" in cap["input_methods"] and cap["languages"]["input"] == ["en", "fj", "mixed"]
    assert {"p2p_transfer_draft", "budget_planning", "bucket_creation_draft"} <= set(cap["financial_operations"])
    text = str(cap).lower()
    assert "key" not in text.replace("monkey", "") and "secret" not in text and "token" not in text


def test_readiness_is_503_when_a_required_dependency_is_missing(api):
    orch = api.assistant.orchestrator
    api.assistant.orchestrator = None
    try:
        r = api.get("/api/v1/ready")
        assert r.status_code == 503 and r.json()["checks"]["agent"]["ok"] is False
    finally:
        api.assistant.orchestrator = orch


def test_optional_speech_does_not_block_readiness():
    client, a, _ = make(asr_enabled=False)
    with client as c:
        r = c.get("/api/v1/ready")
        assert r.status_code == 200 and r.json()["checks"]["speech_recognition"]["ok"] is False
        assert "speech" not in c.get("/api/v1/capabilities").json()["input_methods"]


# ---------------------------------------------------------------- authentication and sessions
def test_sessions_require_authentication_and_never_trust_body_identity(api):
    assert api.post("/api/v1/sessions", json={}).status_code == 401
    assert api.post("/api/v1/sessions", json={}, headers={"Authorization": "Bearer CUST-001"}).status_code == 401
    assert api.post("/api/v1/sessions", json={}, headers={"Authorization": "Bearer mock:CUST-999"}).status_code == 403
    r = api.post("/api/v1/sessions", json={"customer_id": "CUST-002"}, headers=H1)
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"
    body = api.post("/api/v1/sessions", json={"preferred_language": "fj"}, headers=H1).json()
    assert body["status"] == "active" and body["preferred_language"] == "fj" and body["expires_at"].endswith("Z")


def test_another_customers_session_looks_unknown(api):
    sid = session(api)
    r = chat(api, sid, "What is my balance?", "x1", h=H2)
    assert r.status_code == 404 and r.json()["error"]["code"] == "SESSION_NOT_FOUND"
    assert api.delete(f"/api/v1/sessions/{sid}", headers=H2).status_code == 404
    assert chat(api, sid, "What is my balance?", "x2").status_code == 200


def test_session_expiry(api):
    sid = session(api)
    store = api.app.state.integration.store
    store.clock = lambda: time.time() + 10_000
    try:
        r = chat(api, sid, "What is my balance?", "e1")
        assert r.status_code == 410 and r.json()["error"]["code"] == "SESSION_EXPIRED"
    finally:
        store.clock = time.time


def test_ending_a_session_cancels_unconfirmed_drafts_but_not_completed_ones(api):
    sid = session(api)
    env = chat(api, sid, "Send $50 to Mere from my Disposable bucket", "d1").json()
    draft_id = env["data"]["draft"]["draft_id"]
    r = api.delete(f"/api/v1/sessions/{sid}", headers=H1).json()
    assert r["status"] == "ended" and r["cancelled_drafts"] == 1
    assert api.assistant.bank.drafts[draft_id].status == "cancelled"
    assert chat(api, sid, "hi", "d2").status_code == 404


# ---------------------------------------------------------------- conversations and structured responses
def test_multi_turn_recipient_bucket_and_draft_with_no_execution_path(api):
    sid = session(api)
    env = chat(api, sid, "Send $50 to Jone", "m1").json()
    assert env["status"] == "clarification_required" and env["response_type"] == "recipient_selection"
    assert {o["id"] for o in env["data"]["options"]} == {"CON-101", "CON-102"}
    env = act(api, sid, env, "select_recipient", "m2", option_id="CON-102").json()
    assert env["response_type"] == "source_bucket_selection"
    opt = next(o for o in env["data"]["options"] if o["id"] == "BKT-101")
    assert opt["presentation"] == {"background_class": "bg-pink", "icon_class": "bi-cash-coin", "fallback": False}
    assert opt["bucket"]["held"] == "30.00" and opt["bucket"]["available_balance"] == "150.75"
    env = act(api, sid, env, "select_source_bucket", "m3", option_id="BKT-101").json()
    d = env["data"]["draft"]
    assert env["status"] == "draft_ready" and env["response_type"] == "transfer_draft" and env["requires_confirmation"]
    assert (d["operation"], d["amount"], d["fee"], d["total_deduction"], d["currency"]) == ("transfer", "50.00", "0.25",
                                                                                           "50.25", "FJD")
    assert d["recipient"]["name"] == "Jone Ratu" and d["source_bucket"]["subcategory_id"] == "disposable.disposable"
    assert env["authorization"]["type"] == "sole_native_confirmation" and env["authorization"]["pin_required"]
    dt.datetime.fromisoformat(d["expires_at"].replace("Z", "+00:00"))
    # the external API has no confirm / authorise / execute path and no PIN field
    paths = api.get("/openapi.json").json()["paths"]
    assert not [p for p in paths if p.startswith("/api/v1") and any(w in p for w in ("confirm", "authori", "execute"))]
    assert chat(api, sid, "1234", "m4", pin="1234").status_code == 422
    assert not api.assistant.bank.executions


def test_balance_buckets_and_savings_are_structured(api):
    sid = session(api)
    env = chat(api, sid, "What is my balance?", "b1").json()
    assert env["response_type"] == "available_balance" and env["status"] == "completed"
    assert env["data"]["balance"]["available_balance"] == "1250.75"
    env = chat(api, sid, "How are my savings going?", "b2").json()
    assert env["response_type"] == "savings_buckets"
    rows = env["data"]["savings"]["savings_buckets"]
    assert all("presentation" in b and "display" not in b for b in rows)
    assert {b["name"] for b in rows} == {"New Car Fund", "Emergency Fund"}


@pytest.mark.parametrize("text,lang", [("Au via vakauta e $50 vei Mere", "fj"), ("Au via send taka e $50 vei Mere", "fj")])
def test_fijian_and_mixed_requests(api, text, lang):
    sid = session(api)
    env = chat(api, sid, text, "f1").json()
    assert env["language"] == lang and env["status"] in ("clarification_required", "draft_ready")


def test_consolidation_draft(api):
    sid = session(api, h=H3)
    env = chat(api, sid, "Send $60 to Jone Ratu.", "c1", h=H3).json()
    d = env["data"]["draft"]
    assert env["response_type"] == "consolidated_payment_draft" and d["operation"] == "consolidated_payment"
    assert d["total_deduction"] == "60.25" and len(d["movements"]) == 1


def test_bucket_creation_draft_needs_no_pin_and_cancel_is_deterministic(api):
    sid = session(api)
    env = chat(api, sid, "Create a Netflix bucket", "n1").json()
    d = env["data"]["draft"]
    assert env["response_type"] == "bucket_creation_draft" and env["authorization"]["pin_required"] is False
    assert d["new_buckets"][0]["subcategory_id"] == "subscriptions.streaming_services_eg_netflix"
    env = act(api, sid, env, "cancel_pending_operation", "n2").json()
    assert env["response_type"] == "message" and api.assistant.bank.drafts[d["draft_id"]].status == "cancelled"
    assert env["diagnostics"] is None                     # cancel ran without the agent (no trace, no LLM)


def test_budget_plan_and_structured_edits(api):
    sid = session(api)
    env = chat(api, sid, "I get paid $800 every fortnight. I want to set aside $200 for rent, $100 for groceries, "
                         "$50 for electricity, $80 for tithe and $100 for savings.", "p1").json()
    b = env["data"]["budget"]
    assert env["status"] == "planning" and env["response_type"] == "budget_plan"
    assert (b["total_allocated"], b["unallocated"], b["percent_allocated"]) == ("530.00", "270.00", "66.25")
    env = act(api, sid, env, "update_budget_allocation", "p2", line_id="L2", amount="150").json()
    assert env["data"]["budget"]["total_allocated"] == "580.00"
    env = act(api, sid, env, "select_budget_bucket", "p3", line_id="L5", option_id="BKT-105").json()
    assert env["data"]["budget"]["ready"] is True
    bad = act(api, sid, env, "update_budget_allocation", "p4", line_id="L2", amount="-5")
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "INVALID_AMOUNT"
    env = act(api, sid, env, "setup_budget_buckets", "p5").json()      # still valid: the bad request used nothing
    assert env["response_type"] == "budget_allocation_draft" and env["data"]["draft"]["operation"] == "budget_allocation"


def test_customer_support(api):
    sid = session(api)
    env = chat(api, sid, "How do I top up my Sole wallet?", "s1").json()
    assert env["response_type"] in ("support_answer", "support_escalation") and not env["requires_confirmation"]


# ---------------------------------------------------------------- interaction validation
def test_invalid_used_stale_expired_and_foreign_interactions(api):
    sid = session(api)
    env = chat(api, sid, "Send $50 to Jone", "i1").json()
    r = act(api, sid, env, "select_recipient", "i2", option_id="CON-999")
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_OPTION"
    r = api.post("/api/v1/interactions", headers=H1, json={
        "session_id": sid, "request_id": "i3", "interaction_id": env["actions"][0]["interaction_id"],
        "action": "select_source_bucket", "data": {"option_id": "BKT-101"}})          # an action that was not offered
    assert r.status_code == 422 and r.json()["error"]["code"] == "ACTION_NOT_PERMITTED"
    sid2 = session(api)
    iid = env["actions"][0]["interaction_id"]
    r = api.post("/api/v1/interactions", json={"session_id": sid2, "request_id": "i4", "interaction_id": iid,
                                               "action": "select_recipient", "data": {"option_id": "CON-102"}}, headers=H1)
    assert r.status_code == 404
    assert act(api, sid, env, "select_recipient", "i5", option_id="CON-102").status_code == 200
    r = act(api, sid, env, "select_recipient", "i6", option_id="CON-101")
    assert r.status_code == 409 and r.json()["error"]["code"] == "INTERACTION_USED"
    sid = session(api)
    env2 = chat(api, sid, "Send $20 to Jone", "i7").json()
    chat(api, sid, "What is my balance?", "i8")
    r = act(api, sid, env2, "select_recipient", "i9", option_id="CON-101")
    assert r.status_code == 409 and r.json()["error"]["code"] == "INTERACTION_STALE"
    sid = session(api)
    env3 = chat(api, sid, "Send $20 to Jone", "i10").json()
    store = api.app.state.integration.store
    store.clock = lambda: time.time() + 3600
    try:
        sess = store._sessions[sid]
        sess.expires_at = time.time() + 99_999
        r = act(api, sid, env3, "select_recipient", "i11", option_id="CON-101")
        assert r.status_code == 410 and r.json()["error"]["code"] == "INTERACTION_EXPIRED"
    finally:
        store.clock = time.time


# ---------------------------------------------------------------- deduplication and concurrency
def test_duplicate_request_ids(api):
    sid = session(api)
    a = chat(api, sid, "Send $50 to Mere from my Disposable bucket", "dup-1").json()
    drafts = len(api.assistant.bank.drafts)
    b = chat(api, sid, "Send $50 to Mere from my Disposable bucket", "dup-1").json()
    assert a == b and len(api.assistant.bank.drafts) == drafts           # no second draft, no second agent turn
    r = chat(api, sid, "Send $70 to Mere from my Disposable bucket", "dup-1")
    assert r.status_code == 409 and r.json()["error"]["code"] == "DUPLICATE_REQUEST_ID"


def test_concurrent_requests_on_one_session_do_not_interleave(api):
    sid = session(api)
    real = api.assistant.handle

    def slow(*a, **k):
        time.sleep(0.4)
        return real(*a, **k)
    api.assistant.handle = slow
    codes = []
    try:
        ts = [threading.Thread(target=lambda i=i: codes.append(chat(api, sid, "What is my balance?", f"cc{i}").status_code))
              for i in range(2)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    finally:
        api.assistant.handle = real
    assert sorted(codes) in ([200, 409], [200, 429])


def test_rate_limit_is_per_customer_not_per_session():
    client, a, _ = make(IntegrationSettings(requests_per_minute=3))
    with client as c:
        codes = [chat(c, session(c), "What is my balance?", f"rl{i}").status_code for i in range(4)]
        assert codes[:3] == [200, 200, 200] and codes[3] == 429


def test_timeout_is_reported_without_details():
    client, a, _ = make(IntegrationSettings(request_timeout_seconds=1))
    with client as c:
        sid = session(c)
        real = a.handle
        a.handle = lambda *x, **k: (time.sleep(1.5), real(*x, **k))[1]
        r = chat(c, sid, "What is my balance?", "t1")
        a.handle = real
        assert r.status_code == 504 and r.json()["error"] == {"code": "TIMEOUT", "message": r.json()["error"]["message"],
                                                              "retryable": True}


# ---------------------------------------------------------------- failures
class DownProvider(LLMProvider):
    name = "down"

    def complete(self, request):
        raise ProviderError("server", "upstream unavailable", retryable=True)

    def describe(self):
        return {"provider": "down", "model": "none", "mock": False}


def test_llm_provider_failure_is_a_502_with_a_safe_message():
    a = SoleAssistant(Settings(provider="mock"), provider=DownProvider())
    client, _, _ = make(assistant=a)
    with client as c:
        r = chat(c, session(c), "Send $50 to Mere from my Disposable bucket", "l1")
        assert r.status_code == 502 and r.json()["error"]["code"] == "LLM_PROVIDER_ERROR" and r.json()["error"]["retryable"]
        assert "upstream" not in r.text


def test_backend_failure_response_body(api):
    from fastapi.testclient import TestClient
    sid = session(api)
    real = api.assistant.handle
    api.assistant.handle = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("password=hunter2"))
    try:
        quiet = TestClient(api.app, raise_server_exceptions=False)
        r = chat(quiet, sid, "What is my balance?", "bf2")
        assert r.status_code == 500 and r.json()["error"]["code"] == "INTERNAL_ERROR" and "hunter2" not in r.text
    finally:
        api.assistant.handle = real


def test_validation_errors_use_the_error_contract(api):
    r = api.post("/api/v1/chat", json={"message": "hi"}, headers=H1)
    assert r.status_code == 422 and set(r.json()) == {"request_id", "error"} and r.json()["error"]["code"] == "INVALID_REQUEST"
    sid = session(api)
    r = chat(api, sid, "x" * 501, "v1")
    assert r.status_code == 422 and r.json()["error"]["code"] == "MESSAGE_TOO_LONG"


# ---------------------------------------------------------------- speech
def test_transcription_returns_text_for_review_only(api):
    sid = session(api)
    turns = api.app.state.integration.store._sessions[sid].turn
    r = api.post("/api/v1/transcribe", headers=H1, data={"request_id": "a1", "language": "en"},
                 files={"audio": ("rec.webm", b"\x1aE\xdf\xa3" + b"0" * 100, "audio/webm")})
    assert r.status_code == 200 and r.json() == {"request_id": "a1", "text": "Send fifty dollars to Jone", "empty": False,
                                                 "detected_language": "en", "duration_ms": 3200, "confidence": None}
    assert api.app.state.integration.store._sessions[sid].turn == turns          # never submitted to the agent
    r = api.post("/api/v1/transcribe", headers=H1, data={"request_id": "a2"},
                 files={"audio": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415 and r.json()["error"]["code"] == "UNSUPPORTED_AUDIO"
    r = api.post("/api/v1/transcribe", headers=H1, data={"request_id": "a3"},
                 files={"audio": ("big.webm", b"0" * 20_000, "audio/webm")})
    assert r.status_code == 413
    assert api.post("/api/v1/transcribe", data={"request_id": "a4"},
                    files={"audio": ("rec.webm", b"0" * 10, "audio/webm")}).status_code == 401


def test_transcription_unavailable_and_service_errors():
    client, _, _ = make(asr_enabled=False)
    with client as c:
        r = c.post("/api/v1/transcribe", headers=H1, data={"request_id": "u1"},
                   files={"audio": ("rec.webm", b"0" * 10, "audio/webm")})
        assert r.status_code == 503 and r.json()["error"]["code"] == "SPEECH_UNAVAILABLE"
    client, _, _ = make(asr_error=AsrError("ASR_UNAVAILABLE", "Voice input is unavailable.", 503))
    with client as c:
        r = c.post("/api/v1/transcribe", headers=H1, data={"request_id": "u2"},
                   files={"audio": ("rec.webm", b"0" * 10, "audio/webm")})
        assert r.status_code == 503 and r.json()["error"]["retryable"]


# ---------------------------------------------------------------- configuration, auth modes, execution boundary
def test_mock_auth_is_refused_in_production():
    with pytest.raises(ConfigError):
        IntegrationSettings(env="production", auth_mode="mock").validate()


def test_unconfigured_jwt_fails_closed_and_demo_execution_is_disabled():
    client, _, _ = make(IntegrationSettings(auth_mode="jwt"))
    with client as c:
        assert c.get("/api/v1/ready").status_code == 503
        r = c.post("/api/v1/sessions", json={}, headers={"Authorization": "Bearer anything"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "AUTH_UNAVAILABLE"
        assert c.post("/api/v1/sessions", json={}, headers=H1).status_code == 503
        assert c.post("/api/agent/session", json={"customer_id": "CUST-001"}).status_code == 403
        assert c.post("/api/agent/drafts/DRF-1/authorize", json={"simulated_pin": "2468"}).status_code == 403


@pytest.fixture(scope="module")
def rsa_keys(tmp_path_factory):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = tmp_path_factory.mktemp("jwt") / "pub.pem"
    pub.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,
                                                  serialization.PublicFormat.SubjectPublicKeyInfo))
    return key, str(pub)


def token(key, **over):
    import jwt
    now = int(time.time())
    claims = {"iss": "https://id.test.invalid", "aud": "smart-actions", "sub": "user-1", "exp": now + 300,
              "scope": "smart_actions", "sole_customer_id": "CUST-001", **over}
    return {"Authorization": "Bearer " + jwt.encode({k: v for k, v in claims.items() if v is not None}, key,
                                                    algorithm="RS256")}


def test_jwt_mode_verifies_signature_issuer_audience_expiry_scope_and_customer(rsa_keys):
    key, pub = rsa_keys
    s = IntegrationSettings(auth_mode="jwt", jwt_issuer="https://id.test.invalid", jwt_audience="smart-actions",
                            jwt_public_key_file=pub)
    client, _, _ = make(s)
    with client as c:
        assert c.get("/api/v1/ready").status_code == 200
        r = c.post("/api/v1/sessions", json={}, headers=token(key))
        assert r.status_code == 201
        sid = r.json()["session_id"]
        assert chat(c, sid, "What is my balance?", "j1", h=token(key)).status_code == 200
        assert chat(c, sid, "What is my balance?", "j2", h=token(key, sole_customer_id="CUST-002")).status_code == 404
        from cryptography.hazmat.primitives.asymmetric import rsa
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cases = [(token(other), 401), (token(key, aud="someone-else"), 401), (token(key, iss="https://evil"), 401),
                 (token(key, exp=int(time.time()) - 3600), 401), (token(key, scope="other"), 403),
                 (token(key, sole_customer_id=None), 403), (H1, 401)]
        for h, code in cases:
            assert c.post("/api/v1/sessions", json={}, headers=h).status_code == code


def test_diagnostics_only_when_enabled():
    client, _, _ = make(IntegrationSettings(diagnostics_enabled=False))
    with client as c:
        env = chat(c, session(c), "What is my balance?", "g1").json()
        assert env.get("diagnostics") is None
    client, _, _ = make(IntegrationSettings(diagnostics_enabled=True))
    with client as c:
        env = chat(c, session(c), "What is my balance?", "g2").json()
        assert env["diagnostics"]["llm_calls"] is not None


def test_presentation_metadata_is_validated():
    from sole_smart_actions.mock_sole.buckets import load_bucket_config
    n = Normalizer(load_bucket_config())
    assert n.presentation({"background_class": "bg-<script>", "icon_class": "bi-cart"})["fallback"] is True
    assert n.presentation({"background_class": "bg-pink", "icon_class": "javascript:x"})["icon_class"] == "bi-wallet2"
    assert n.present({"display": {"background_class": "bg-pink", "icon_class": "bi-cart"}, "category_key": "groceries.groceries"}) \
        == {"presentation": {"background_class": "bg-pink", "icon_class": "bi-cart", "fallback": False},
            "category_id": "groceries", "subcategory_id": "groceries.groceries"}


def test_openapi_documents_every_public_endpoint(api):
    paths = api.get("/openapi.json").json()["paths"]
    for p in ("/api/v1/health", "/api/v1/ready", "/api/v1/capabilities", "/api/v1/sessions", "/api/v1/sessions/{session_id}",
              "/api/v1/chat", "/api/v1/interactions", "/api/v1/transcribe"):
        assert p in paths


def test_docs_are_disabled_when_configured_off():
    client, _, _ = make(IntegrationSettings(docs_enabled=False))
    with client as c:
        # (the demo's single-page-app fallback may still answer these paths with index.html, never with the spec)
        assert '"openapi"' not in c.get("/openapi.json").text[:300]
        assert "swagger-ui" not in c.get("/docs").text.lower()
        assert c.get("/api/v1/health").status_code == 200
