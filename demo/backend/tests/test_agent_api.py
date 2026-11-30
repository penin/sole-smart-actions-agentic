"""Agent API: simulated session, chat turns, secure confirmation flow, isolation, reset, no secrets (mock provider)."""

import json

import pytest


def sign_in(client, customer="CUST-001"):
    r = client.post("/api/agent/session", json={"customer_id": customer}).json()
    return {"X-Session": r["session_token"]}


@pytest.fixture(autouse=True)
def reset(client):
    client.post("/api/agent/reset")


def test_config_has_modes_provider_and_no_secrets(client):
    c = client.get("/api/agent/config").json()
    assert c["modes"] == ["PREDICTIVE_ONLY", "LLM_ONLY", "HYBRID_ALWAYS_LLM", "HYBRID_SELECTIVE_LLM"]
    assert c["provider"]["mock"] is True and c["default_mode"] == "HYBRID_ALWAYS_LLM"
    text = json.dumps(c).lower()
    assert "api_key\"" not in text and "sk-" not in text


def test_requires_a_session(client):
    assert client.post("/api/agent/message", json={"text": "hi"}).status_code == 401
    assert client.post("/api/agent/message", json={"text": "hi"}, headers={"X-Session": "forged"}).status_code == 401


def test_transfer_confirm_authorize_once(client):
    h = sign_in(client)
    out = client.post("/api/agent/message", json={"text": "Send $50 to Mere"}, headers=h).json()
    resp = out["response"]
    assert resp["type"] == "NAVIGATE_TO_TRANSFER_CONFIRMATION" and resp["ui_action"] == "OPEN_TRANSFER_CONFIRMATION"
    d = resp["data"]["draft"]
    assert (d["recipient_name"], d["amount"], d["fee"], d["total"]) == ("Mere Tawake", "50.00", "0.25", "50.25")
    early = client.post(f"/api/agent/drafts/{d['draft_id']}/authorize", json={"simulated_pin": "2468"}, headers=h)
    assert early.status_code == 400 and early.json()["detail"]["error"] == "CONFIRMATION_REQUIRED"
    assert client.post(f"/api/agent/drafts/{d['draft_id']}/confirm", json={"version": d["version"]}, headers=h).status_code == 200
    bad = client.post(f"/api/agent/drafts/{d['draft_id']}/authorize", json={"simulated_pin": "1111"}, headers=h)
    assert bad.status_code == 400 and bad.json()["detail"]["error"] == "AUTHORIZATION_FAILED"
    r1 = client.post(f"/api/agent/drafts/{d['draft_id']}/authorize",
                     json={"simulated_pin": "2468", "conversation_id": out["conversation_id"]}, headers=h).json()
    r2 = client.post(f"/api/agent/drafts/{d['draft_id']}/authorize", json={"simulated_pin": "2468"}, headers=h).json()
    assert r1["total"] == "50.25" and r2["duplicate_request"] and r1["transaction_id"] == r2["transaction_id"]
    bal = client.post("/api/agent/message", json={"text": "How much money do I have?", "mode": "HYBRID_SELECTIVE_LLM"},
                      headers=h).json()
    assert bal["response"]["data"]["balance"]["available_balance"] == "1200.50" and bal["trace"]["totals"]["llm_calls"] == 0


def test_other_customers_cannot_touch_a_draft(client):
    h1, h2 = sign_in(client), sign_in(client, "CUST-002")
    d = client.post("/api/agent/message", json={"text": "Send $50 to Mere"}, headers=h1).json()["response"]["data"]["draft"]
    for path, body in [("confirm", {"version": 1}), ("authorize", {"simulated_pin": "1357"}), ("cancel", {})]:
        r = client.post(f"/api/agent/drafts/{d['draft_id']}/{path}", json=body, headers=h2)
        assert r.status_code == 400 and r.json()["detail"]["error"] == "DRAFT_NOT_FOUND"


def test_contact_selection_round_trip(client):
    h = sign_in(client)
    first = client.post("/api/agent/message", json={"text": "Send $50 to Jone"}, headers=h).json()
    options = first["response"]["data"]["options"]
    ratu = next(o for o in options if o["name"] == "Jone Ratu")
    second = client.post("/api/agent/message", json={"text": "Jone Ratu", "conversation_id": first["conversation_id"],
                                                     "selected_contact_id": ratu["contact_id"]}, headers=h).json()
    assert second["response"]["data"]["draft"]["recipient_name"] == "Jone Ratu"
    assert second["response"]["data"]["draft"]["amount"] == "50.00"


def test_all_modes_selectable_and_validated(client):
    h = sign_in(client)
    for mode in ["PREDICTIVE_ONLY", "LLM_ONLY", "HYBRID_ALWAYS_LLM", "HYBRID_SELECTIVE_LLM"]:
        r = client.post("/api/agent/message", json={"text": "Show my recent transactions", "mode": mode}, headers=h)
        assert r.status_code == 200 and r.json()["trace"]["mode"] == mode
    assert client.post("/api/agent/message", json={"text": "x", "mode": "YOLO"}, headers=h).status_code == 422
    assert client.post("/api/agent/message", json={"text": "  "}, headers=h).status_code == 422


def test_pin_format_is_validated_and_never_echoed(client):
    h = sign_in(client)
    r = client.post("/api/agent/drafts/DRF-X/authorize", json={"simulated_pin": "not-a-pin"}, headers=h)
    assert r.status_code == 422 and "not-a-pin" not in r.text
