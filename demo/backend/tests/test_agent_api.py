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
    out = client.post("/api/agent/message", json={"text": "Send $50 to Mere from my Disposable bucket"}, headers=h).json()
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
    d = client.post("/api/agent/message", json={"text": "Send $50 to Mere from my Disposable bucket"}, headers=h1).json()["response"]["data"]["draft"]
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
    assert second["response"]["type"] == "BUCKET_SELECTION_REQUIRED"            # buckets: then the source bucket
    opt = next(o for o in second["response"]["data"]["bucket_options"] if o["name"] == "Disposable")
    assert opt["display"] == {"background_class": "bg-pink", "icon_class": "bi-cash-coin"}   # from the backend config
    third = client.post("/api/agent/message", json={"text": "Disposable", "conversation_id": first["conversation_id"],
                                                    "selected_bucket_id": opt["bucket_id"]}, headers=h).json()
    d = third["response"]["data"]["draft"]
    assert d["recipient_name"] == "Jone Ratu" and d["amount"] == "50.00" and d["source_bucket"]["name"] == "Disposable"
    assert d["destination_bucket"]["default_destination"] is True and "balance" not in d["destination_bucket"]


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


def test_bucket_config_endpoint_is_cacheable_by_version(client):
    r = client.get("/api/agent/bucket-config")
    body = r.json()
    assert r.status_code == 200 and len(body["rows"]) == 43 and r.headers["etag"] == f'"{body["version"]}"'
    assert "max-age" in r.headers["cache-control"] and "balance" not in json.dumps(body)


def test_consolidated_payment_round_trip_and_production_hides_the_audit(client, monkeypatch):
    h = sign_in(client, "CUST-003")
    out = client.post("/api/agent/message", json={"text": "Send $60 to Jone Ratu."}, headers=h).json()
    r = out["response"]
    assert r["type"] == "NAVIGATE_TO_CONSOLIDATED_PAYMENT_CONFIRMATION" and r["data"]["draft"]["composite"] is True
    d = r["data"]["draft"]
    bad = client.post(f"/api/agent/drafts/{d['draft_id']}/confirm", json={"version": 1, "plan_hash": "other"}, headers=h)
    assert bad.status_code == 400 and bad.json()["detail"]["error"] == "DRAFT_CHANGED"
    assert client.post(f"/api/agent/drafts/{d['draft_id']}/confirm", json={"version": 1, "plan_hash": d["plan_hash"]},
                       headers=h).status_code == 200
    monkeypatch.setenv("APP_ENV", "production")
    receipt = client.post(f"/api/agent/drafts/{d['draft_id']}/authorize", json={"simulated_pin": "8642"}, headers=h).json()
    assert receipt["composite"] is True and receipt["total_wallet_deduction"] == "60.25" and "audit" not in receipt


SALARY = ("I get paid $800 every fortnight. I want to set aside $200 for rent, $100 for groceries, $50 for electricity, "
          "$80 for tithe and $100 for savings.")


def test_budget_card_controls_and_one_pin_funding_round_trip(client):
    h = sign_in(client, "CUST-005")
    out = client.post("/api/agent/message", json={"text": SALARY}, headers=h).json()
    r, conv = out["response"], out["conversation_id"]
    assert r["type"] == "BUDGET_PLAN_PREVIEW" and r["ui_action"] == "SHOW_BUDGET_PLAN"
    b = r["data"]["budget"]
    op = {"plan_id": b["plan_id"], "version": b["version"], "op": "set", "line_id": "L2", "amount": "150"}
    out = client.post("/api/agent/message", json={"text": "groceries: FJD 150.00", "conversation_id": conv,
                                                  "budget_op": op}, headers=h).json()
    b = out["response"]["data"]["budget"]
    assert b["total_allocated"] == "580.00" and b["version"] == op["version"] + 1
    bad = client.post("/api/agent/message", json={"text": "x", "conversation_id": conv,
                                                  "budget_op": {**op, "op": "delete_everything"}}, headers=h)
    assert bad.status_code == 422                                   # unknown operations are rejected by the schema
    act = {"plan_id": b["plan_id"], "version": b["version"], "op": "action", "action": "fund_now",
           "source_bucket_id": "BKT-501"}
    out = client.post("/api/agent/message", json={"text": "Set up and fund now", "conversation_id": conv,
                                                  "budget_op": act}, headers=h).json()
    r = out["response"]
    assert r["type"] == "NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION" and r["ui_action"] == "OPEN_BUDGET_SETUP_CONFIRMATION"
    d = r["data"]["draft"]
    assert d["requires_pin"] is True and d["total_allocated"] == "580.00"
    no_pin = client.post(f"/api/agent/drafts/{d['draft_id']}/execute", json={}, headers=h)
    assert no_pin.status_code == 400 and no_pin.json()["detail"]["error"] == "PIN_REQUIRED"
    assert client.post(f"/api/agent/drafts/{d['draft_id']}/confirm", json={"version": d["version"],
                                                                           "plan_hash": d["plan_hash"]},
                       headers=h).status_code == 200
    no_pin = client.post(f"/api/agent/drafts/{d['draft_id']}/execute", json={}, headers=h)
    assert no_pin.status_code == 400 and no_pin.json()["detail"]["error"] == "PIN_REQUIRED"
    rc = client.post(f"/api/agent/drafts/{d['draft_id']}/authorize", json={"simulated_pin": "1593",
                                                                           "conversation_id": conv}, headers=h).json()
    assert rc["type"] == "bucket_setup" and {b["name"] for b in rc["created_buckets"]} == {"Rent", "Tithe"}
    assert rc["new_wallet_balance"] == "1400.00" and rc["audit"]["reconciled"]


def test_empty_bucket_creation_needs_confirmation_only(client):
    h = sign_in(client)
    out = client.post("/api/agent/message", json={"text": "Create a Netflix bucket"}, headers=h).json()
    d = out["response"]["data"]["draft"]
    assert out["response"]["type"] == "NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION" and d["requires_pin"] is False
    early = client.post(f"/api/agent/drafts/{d['draft_id']}/execute", json={}, headers=h)
    assert early.status_code == 400 and early.json()["detail"]["error"] == "CONFIRMATION_REQUIRED"
    client.post(f"/api/agent/drafts/{d['draft_id']}/confirm", json={"version": d["version"]}, headers=h)
    other = client.post(f"/api/agent/drafts/{d['draft_id']}/execute", json={}, headers=sign_in(client, "CUST-002"))
    assert other.status_code == 400 and other.json()["detail"]["error"] == "DRAFT_NOT_FOUND"
    rc = client.post(f"/api/agent/drafts/{d['draft_id']}/execute", json={"conversation_id": out["conversation_id"]},
                     headers=h).json()
    assert rc["created_buckets"][0]["name"] == "Netflix" and rc["pin_used"] is False and rc["total_fees"] == "0.00"
