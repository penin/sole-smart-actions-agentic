"""Customer support API: knowledge-base administration (access control, edits, approval, import / export, retrieval
test, website review queue, knowledge gaps), support answers through /api/agent/message, production trace stripping,
rate limiting. Every test app has its own temporary copy of the PUBLIC demo knowledge base."""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def make_app(registry, tmp_path, **env):
    from sole_smart_actions.agent.settings import Settings
    from sole_smart_actions.execution import SoleAssistant
    from sole_smart_actions.support import KnowledgeBaseService, SupportService, SupportSettings
    shutil.copy(ROOT / "knowledge_base" / "demo" / "sole_faq_public_demo.json", tmp_path / "kb.json")
    e = {"SUPPORT_KB_PATH": str(tmp_path / "kb.json"), "SUPPORT_RUNTIME_DIR": str(tmp_path / "rt"),
         "SUPPORT_ACADEMIC_DEMO_MODE": "true", "APP_ENV": "development", "SUPPORT_RETRIEVAL_MODE": "tfidf", **env}
    sup = SupportService(KnowledgeBaseService(SupportSettings.load(env=e)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from main import create_app
    return create_app(registry, assistant=SoleAssistant(Settings(provider="mock"), support=sup))


@pytest.fixture
def admin(registry, tmp_path):
    from fastapi.testclient import TestClient
    with TestClient(make_app(registry, tmp_path)) as c:
        yield c


def session(c):
    return {"X-Session": c.post("/api/agent/session", json={"customer_id": "CUST-001"}).json()["session_token"]}


A = "/api/support/admin"


# ------------------------------------------------------------------ access control
def test_admin_is_refused_from_the_network(registry, tmp_path):
    from fastapi.testclient import TestClient
    with TestClient(make_app(registry, tmp_path), client=("10.1.2.3", 5000)) as c:
        assert c.get(f"{A}/status").status_code == 403
        assert c.post(f"{A}/faqs", json={"question": "x?", "answer": "y", "category": "z"}).status_code == 403


def test_admin_is_disabled_in_production_by_default(registry, tmp_path):
    from fastapi.testclient import TestClient
    with TestClient(make_app(registry, tmp_path, APP_ENV="production")) as c:
        assert c.get(f"{A}/status").status_code == 404


def test_admin_token_when_configured_and_customer_sessions_grant_nothing(registry, tmp_path):
    from fastapi.testclient import TestClient
    with TestClient(make_app(registry, tmp_path, SUPPORT_ADMIN_TOKEN="s3cret-token")) as c:
        h = session(c)
        assert c.get(f"{A}/status", headers=h).status_code == 401
        assert c.get(f"{A}/status", headers={"X-Admin-Token": "wrong"}).status_code == 401
        r = c.get(f"{A}/status", headers={"X-Admin-Token": "s3cret-token"})
        assert r.status_code == 200 and "s3cret" not in r.text


# ------------------------------------------------------------------ administration
def test_status_has_the_summary_statistics(admin):
    s = admin.get(f"{A}/status").json()
    st = s["stats"]
    for k in ("total", "approved", "draft", "blocked", "categories", "languages", "last_kb_update", "last_index_rebuild"):
        assert k in st
    assert "pending_review" in s["website"] and "last_successful_check" in s["website"] and "open_groups" in s["gaps"]
    assert s["support"]["mode"] == "academic_demo"


def test_create_approve_and_the_assistant_answers_without_restart(admin):
    h = session(admin)
    q = "Can I schedule a recurring transfer?"
    before = admin.post("/api/agent/message", json={"text": q}, headers=h).json()["response"]
    assert before["type"] == "SUPPORT_ESCALATION"
    r = admin.post(f"{A}/faqs", json={"question": q, "answer": "Not yet; each transfer is confirmed on its own.",
                                      "category": "transfers", "aliases": ["repeat transfer"],
                                      "sources": [{"id": "staff", "title": "Support team"}]})
    assert r.status_code == 200
    fid = r.json()["id"]
    assert admin.post(f"{A}/faqs/{fid}/status", json={"status": "approved", "note": "checked"}).status_code == 200
    after = admin.post("/api/agent/message", json={"text": q}, headers=h).json()["response"]
    assert after["type"] == "SUPPORT_ANSWER" and after["data"]["support"]["faq_ids"] == [fid]
    detail = admin.get(f"{A}/faqs/{fid}").json()
    assert [x["action"] for x in detail["history"]] == ["approve", "create"]


def test_edit_search_filter_and_deactivate(admin):
    lst = admin.get(f"{A}/faqs", params={"status": "blocked"}).json()
    assert lst["count"] >= 1 and all(i["status"] == "blocked" for i in lst["items"])
    found = admin.get(f"{A}/faqs", params={"q": "password"}).json()["items"]
    assert found and found[0]["id"] == "FAQ-906"
    r = admin.put(f"{A}/faqs/FAQ-906", json={"answer": "[Synthetic demo answer] Use Forgot Password on the sign-in screen."})
    assert r.status_code == 200 and admin.get(f"{A}/faqs/FAQ-906").json()["record"]["version"] == 2
    assert admin.post(f"{A}/faqs/FAQ-906/status", json={"status": "retired"}).status_code == 200
    test = admin.post(f"{A}/test-retrieval", json={"question": "How do I reset my password?"}).json()
    assert all(h["faq_id"] != "FAQ-906" for h in test["hits"])


def test_invalid_input_and_invalid_import_are_rejected(admin):
    assert admin.post(f"{A}/faqs", json={"question": "Only a question?"}).status_code == 422
    assert admin.post(f"{A}/faqs", json={"question": "Q?", "answer": "A", "category": "x", "unknown": 1}).status_code == 422
    r = admin.post(f"{A}/import", json={"document": {"entries": [{"id": "nope"}]}, "mode": "merge"})
    assert r.status_code == 422 and r.json()["detail"]["errors"]


def test_export_import_and_rebuild(admin):
    doc = admin.get(f"{A}/export").json()
    assert doc["schema_version"] == 2 and len(doc["entries"]) >= 15
    r = admin.post(f"{A}/import", json={"document": doc, "mode": "merge"}).json()
    assert r["added"] == [] and r["updated"] == []
    assert admin.post(f"{A}/rebuild").json()["ok"] is True


def test_retrieval_test_reports_similarity_not_probability(admin):
    r = admin.post(f"{A}/test-retrieval", json={"question": "How do I add a contact?", "threshold": 0.9}).json()
    assert r["decision"] == "escalate" and "not a probability" in r["score_note"]
    r = admin.post(f"{A}/test-retrieval", json={"question": "How do I add a contact?"}).json()
    assert r["hits"][0]["faq_id"] == "FAQ-908" and r["hits_full"][0]["answer"]


def test_simulated_website_update_review_and_publish(admin):
    assert admin.post(f"{A}/website/check", json={"simulation": "v1"}).json()["result"]["baseline_run"]
    run = admin.post(f"{A}/website/check", json={"simulation": "v2"}).json()["result"]
    assert run["status"] == "ok" and run["review_items_added"]
    items = admin.get(f"{A}/website/review", params={"status": "pending"}).json()["items"]
    item = next(i for i in items if i["proposed_faq"] and "recurring" in i["proposed_faq"]["question"])
    r = admin.post(f"{A}/website/review/{item['id']}/approve", json={"publish": True}).json()
    assert r["faq_id"]
    h = session(admin)
    out = admin.post("/api/agent/message", json={"text": "Can I schedule a recurring transfer?"}, headers=h).json()
    assert out["response"]["data"]["support"]["faq_ids"] == [r["faq_id"]]
    other = next(i for i in items if i["id"] != item["id"])
    assert admin.post(f"{A}/website/review/{other['id']}/reject", json={"status": "dismissed"}).json()["status"] == "rejected"


def test_knowledge_gap_listing_conversion_and_dismissal(admin):
    h = session(admin)
    for q in ["Why hasn't my RIA money arrived?", "Why is my RIA deposit delayed?", "Can I buy airtime with Sole?"]:
        admin.post("/api/agent/message", json={"text": q}, headers=h)
    gaps = admin.get(f"{A}/gaps").json()["items"]
    assert gaps[0]["count"] == 2                                       # grouped, most frequent first
    airtime = next(g for g in gaps if "airtime" in g["representative"])
    r = admin.post(f"{A}/gaps/{airtime['id']}/convert", json={"question": "Can I buy airtime with Sole?",
                   "answer": "Not in this demonstration.", "category": "general", "approve": True}).json()
    assert r["approved"] and r["id"]
    assert admin.post(f"{A}/gaps/{gaps[0]['id']}/status", json={"status": "dismissed"}).json()["status"] == "dismissed"
    assert admin.get(f"{A}/gaps").json()["summary"]["open_groups"] == 0


# ------------------------------------------------------------------ customer side
def test_support_answer_shape_and_no_admin_data_in_customer_config(admin):
    h = session(admin)
    r = admin.post("/api/agent/message", json={"text": "How do I add a contact?"}, headers=h).json()["response"]
    assert r["type"] == "SUPPORT_ANSWER" and r["ui_action"] == "SHOW_SUPPORT_ANSWER"
    s = r["data"]["support"]
    assert s["grounded"] and s["sources"][0]["faq_id"] == "FAQ-908" and s["demo_content"] is True
    cfg = admin.get("/api/agent/config").json()
    assert cfg["support"]["available"] and "faq" not in str(cfg["support"]).lower().replace("kb_", "")


def test_production_hides_the_trace(registry, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("APP_ENV", "production")
    with TestClient(make_app(registry, tmp_path, APP_ENV="production")) as c:
        out = c.post("/api/agent/message", json={"text": "How do I add a contact?"}, headers=session(c)).json()
        assert out["trace"] is None and out["response"]["type"] in ("SUPPORT_ANSWER", "SUPPORT_ESCALATION")
        assert c.get("/api/agent/config").json()["debug_visible"] is False


def test_message_rate_limit(admin):
    h = session(admin)
    codes = [admin.post("/api/agent/message", json={"text": "hi"}, headers=h).status_code for _ in range(32)]
    assert codes.count(429) >= 1 and codes[0] == 200


# ------------------------------------------------------------------ retrieval modes (development switch)
def _embeddings_available():
    from sole_smart_actions.support.semantic import EmbeddingModel, EmbeddingUnavailable
    try:
        EmbeddingModel.get("sentence-transformers/all-MiniLM-L6-v2", {"allow_download": False}).load()
        return True
    except EmbeddingUnavailable:
        return False


def test_retrieval_mode_switch_is_development_only_and_reported(admin, registry, tmp_path):
    r = admin.post(f"{A}/settings", json={"retrieval_mode": "tfidf", "threshold": None, "top_k": None}).json()
    assert r["retrieval"]["mode"] == "tfidf" and r["runtime_overrides"]["retrieval_mode"] == "tfidf"
    assert admin.post(f"{A}/settings", json={"retrieval_mode": "vector-db"}).status_code == 422
    t = admin.post(f"{A}/test-retrieval", json={"question": "How do I add funds to my account?"}).json()
    assert t["retrieval_mode"] == "tfidf" and t["resolution"]["kind"] == "independent"
    assert t["diagnostics"]["tfidf"] and "TF-IDF" in t["score_note"]
    from fastapi.testclient import TestClient
    (tmp_path / "p").mkdir()
    with TestClient(make_app(registry, tmp_path / "p", APP_ENV="production", SUPPORT_ADMIN_ENABLED="true")) as c:
        assert c.post(f"{A}/settings", json={"retrieval_mode": "semantic"}).status_code == 403


@pytest.mark.skipif(not _embeddings_available(), reason="embedding model not available locally")
def test_hybrid_mode_from_the_admin_page_is_used_by_the_assistant(admin):
    s = admin.post(f"{A}/settings", json={"retrieval_mode": "hybrid", "threshold": None, "top_k": None}).json()
    assert s["runtime_overrides"]["retrieval_mode"] == "hybrid"
    t = admin.post(f"{A}/test-retrieval", json={"question": "How do I fund my wallet?", "retrieval_mode": "semantic"}).json()
    assert t["retrieval_mode"] == "semantic" and "embeddings" in t["score_note"]
    h = session(admin)
    out = admin.post("/api/agent/message", json={"text": "How do I fund my wallet?"}, headers=h).json()
    lk = out["trace"]["support"]["lookups"][0]
    assert lk["retrieval_mode"] == "hybrid" and out["response"]["data"]["support"]["faq_ids"] == ["FAQ-910"]
    assert lk["diagnostics"]["semantic"] and lk["diagnostics"]["hybrid"]


# ------------------------------------------------------------------ bilingual administration
def test_itaukei_version_edit_approve_and_audit_text(admin):
    r = admin.put(f"{A}/faqs/FAQ-910/translations/fj", json={
        "question": "Au na vakacuruma vakacava na ilavo?", "answer": "[test] Dolava na Deposit.",
        "aliases": ["Au na deposit taka vakacava na ilavo?"], "source_type": "ai_translation", "provenance": "test"})
    assert r.status_code == 200 and r.json()["status"] == "draft"
    assert admin.post(f"{A}/faqs/FAQ-910/translations/fj/status", json={"status": "approved"}).json()["status"] == "approved"
    rec = admin.get(f"{A}/faqs/FAQ-910").json()["record"]
    fj = rec["translations"]["fj"]
    assert fj["status"] == "approved" and fj["eligible"] and fj["source_type_label"].startswith("AI translation")
    # editing approved text sends it back to review
    r = admin.put(f"{A}/faqs/FAQ-910/translations/fj", json={"answer": "[test] Dolava na Deposit ka muria."}).json()
    assert r["needs_reapproval"] is True
    # unknown language / blocked record
    assert admin.put(f"{A}/faqs/FAQ-910/translations/xx", json={"answer": "x"}).status_code == 422
    admin.post(f"{A}/faqs/FAQ-910/status", json={"status": "blocked"})
    assert admin.post(f"{A}/faqs/FAQ-910/translations/fj/status", json={"status": "approved"}).status_code == 409
    found = admin.get(f"{A}/faqs", params={"q": "vakacuruma"}).json()["items"]
    assert any(i["id"] == "FAQ-910" for i in found)                          # admin search covers iTaukei text
    stats = admin.get(f"{A}/status").json()["stats"]["translations"]["fj"]
    assert stats["total"] >= 1 and "by_source_type" in stats
