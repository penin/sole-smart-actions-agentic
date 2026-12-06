"""Customer support (RAG): knowledge base management, retrieval, gate, agent integration, grounding, escalation,
knowledge gaps, cache and website monitoring. Every test uses its own temporary copy of the PUBLIC demo knowledge base
(knowledge_base/demo/sole_faq_public_demo.json) and its own runtime folder; the private FAQ file is never touched."""

from __future__ import annotations

import json
import os
import shutil
import socket
import time
from pathlib import Path

import pytest

from sole_smart_actions.agent.providers.mock import ScriptedProvider
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.support import KnowledgeBaseError, KnowledgeBaseService, SupportService, SupportSettings, classify
from sole_smart_actions.support.gaps import sanitize
from sole_smart_actions.support.website import FixtureFetcher, UrlRejected, WebsiteMonitor, approve_review_item, validate_url
from sole_smart_actions.support.website.extract import html_to_text, pdf_to_text, qa_pairs

ROOT = Path(__file__).resolve().parents[1]
DEMO_KB = ROOT / "knowledge_base" / "demo" / "sole_faq_public_demo.json"
SIM = ROOT / "knowledge_base" / "demo" / "website_simulation"


@pytest.fixture
def env(tmp_path):
    shutil.copy(DEMO_KB, tmp_path / "kb.json")
    return {"SUPPORT_KB_PATH": str(tmp_path / "kb.json"), "SUPPORT_RUNTIME_DIR": str(tmp_path / "rt"),
            "SUPPORT_ACADEMIC_DEMO_MODE": "true", "APP_ENV": "development", "SUPPORT_RETRIEVAL_MODE": "tfidf"}


def service(env, **over) -> SupportService:
    e = {**env, **{k: v for k, v in over.items() if k.isupper()}}
    kb = KnowledgeBaseService(SupportSettings.load(env=e))
    return SupportService(kb)


@pytest.fixture
def sup(env):
    return service(env)


def assistant(sup, provider=None):
    return SoleAssistant(Settings(provider="mock"), provider=provider, support=sup)


# ------------------------------------------------------------------ knowledge base management
def test_public_demo_kb_is_valid_and_contains_no_internal_sources(sup):
    snap = sup.kb.snapshot
    assert snap.source_kind == "private" or snap.source_kind == "public_demo"
    assert len(snap.records) >= 15 and not snap.warnings
    assert "semi" not in snap.header["sources"]                      # the internal e-mail source is excluded
    assert all(r.synthetic for r in snap.records if int(r.id.split("-")[1]) >= 900)


def test_production_mode_uses_approved_records_only(env):
    prod = service(env, SUPPORT_ACADEMIC_DEMO_MODE="false")
    r = prod.lookup("How do I reset my password?")
    assert r.mode == "production" and r.decision == "escalate" and not r.hits
    demo = service(env)
    assert demo.lookup("How do I reset my password?").hits[0].faq_id == "FAQ-906"


def test_add_edit_approve_deactivate_with_versions_and_history(sup):
    kb = sup.kb
    res = kb.add({"question": "Can I schedule a recurring transfer?", "answer": "Not yet; each transfer is sent on its own.",
                  "category": "transfers", "sources": [{"id": "staff", "title": "Support team"}]}, "tester")
    fid = res["id"]
    rec = kb.snapshot.by_id[fid]
    assert rec.status == "draft" and rec.version == 1 and rec.created_at
    kb.set_status(fid, "approved", "tester")
    assert kb.snapshot.by_id[fid].status == "approved" and kb.snapshot.by_id[fid].reviewed_by == "tester"
    up = kb.update(fid, {"answer": "Not yet. Recurring transfers are planned."}, "tester")
    rec = kb.snapshot.by_id[fid]
    assert rec.version == 3 and rec.status == "draft" and up["needs_reapproval"]     # edited content needs re-approval
    hist = kb.history(fid)
    assert [h["action"] for h in hist][:3] == ["edit", "approve", "create"]
    assert hist[0]["previous"]["answer"] == "Not yet; each transfer is sent on its own."   # previous version retained
    kb.set_status(fid, "retired", "tester")
    assert fid not in [h.faq_id for h in sup.lookup("recurring transfer schedule").candidates]


def test_new_approved_faq_is_available_immediately_without_restart(env):
    sup = service(env, SUPPORT_ACADEMIC_DEMO_MODE="false")
    assert sup.lookup("Can I schedule a recurring transfer?").decision == "escalate"
    fid = sup.kb.add({"question": "Can I schedule a recurring transfer?", "answer": "Not yet.", "category": "transfers"})["id"]
    sup.kb.set_status(fid, "approved")
    r = sup.lookup("Can I schedule a recurring transfer?")
    assert r.decision == "answer" and r.hits[0].faq_id == fid and not r.hits[0].demo_content


def test_blocked_records_are_never_returned_even_in_demo_mode(sup):
    r = sup.lookup("What is the GroupWealth minimum balance?")
    assert all(h.faq_id != "FAQ-903" for h in r.hits)
    assert r.decision == "escalate" and r.withheld_match["faq_id"] == "FAQ-903"


def test_sensitive_drafts_need_approval_even_in_demo_mode(sup):
    rec = sup.kb.snapshot.by_id["FAQ-907"]                            # security / account recovery
    assert sup.kb.is_sensitive(rec)
    ok, why = sup.kb.eligibility(rec)
    assert not ok and "sensitive" in why


def test_invalid_update_is_rejected_and_the_file_is_unchanged(sup, env):
    before = Path(env["SUPPORT_KB_PATH"]).read_text(encoding="utf-8")
    with pytest.raises(KnowledgeBaseError):
        sup.kb.add({"question": "x", "answer": "", "category": "bills"})
    with pytest.raises(KnowledgeBaseError):
        sup.kb.import_document({"entries": [{"id": "BAD", "question": "?"}]})
    assert Path(env["SUPPORT_KB_PATH"]).read_text(encoding="utf-8") == before


def test_invalid_file_on_disk_keeps_the_last_valid_index(sup, env):
    version = sup.kb.snapshot.version
    Path(env["SUPPORT_KB_PATH"]).write_text('{"entries": [ this is not json', encoding="utf-8")
    report = sup.kb.reload()
    assert not report.ok and sup.kb.last_error
    assert sup.kb.snapshot.version == version and sup.lookup("How do I add a contact?").decision == "answer"


def test_external_file_change_is_validated_and_reloaded(sup, env):
    path = Path(env["SUPPORT_KB_PATH"])
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["entries"].append({"id": "FAQ-950", "category": "cards", "question": "Does Sole have a debit card?",
                           "answer": "Not in this demonstration.", "status": "approved"})
    time.sleep(0.01)
    path.write_text(json.dumps(doc), encoding="utf-8")
    sup.kb._last_check = 0
    assert sup.kb.check_for_changes()
    assert sup.lookup("Does Sole have a debit card?").hits[0].faq_id == "FAQ-950"


def test_import_merge_creates_backup_and_drafts_and_export_roundtrip(sup):
    doc = sup.kb.export()
    doc["entries"][0]["answer"] += " (updated)"
    doc["entries"][0]["status"] = "approved"
    res = sup.kb.import_document(doc, "merge")
    assert res["updated"] == [doc["entries"][0]["id"]]
    assert list((sup.kb.runtime / "backups").glob("*.json"))                   # the previous file was backed up
    assert sup.kb.snapshot.by_id[doc["entries"][0]["id"]].status == "draft"      # imported approvals are not trusted


def test_duplicate_and_conflict_detection(sup):
    checks = sup.kb.check_candidate(sup.kb.snapshot.by_id["FAQ-906"].model_copy(update={"id": "FAQ-990"}))
    assert any(d["id"] == "FAQ-906" for d in checks["possible_duplicates"])
    assert any("FAQ-903" in c["ids"] for c in sup.kb.conflicts())


def test_concurrent_writes_do_not_lose_updates(sup):
    import threading
    errors = []

    def add(i):
        try:
            sup.kb.add({"question": f"Concurrent question number {i} about wallets?", "answer": "A.", "category": "test"})
        except Exception as exc:                    # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=add, args=(i,)) for i in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert sum(1 for r in sup.kb.snapshot.records if r.category == "test") == 5


# ------------------------------------------------------------------ gate: instructions vs actions
@pytest.mark.parametrize("text,kind", [
    ("How do I send $50 to Jone?", "instruction"), ("Send $50 to Jone", "action"),
    ("How do I pay my EFL bill?", "instruction"), ("Pay $50 to EFL", "action"),
    ("How do I check my balance?", "instruction"), ("Check my balance", "action"), ("What is my balance?", "action"),
    ("Can I pay my EFL bill and still have $100 left?", "action"), ("What is the fee for sending $50?", "action"),
    ("Can I pay for my family's groceries in Fiji while overseas?", "instruction"),
    ("Where is my RIA transfer from yesterday?", "account_specific"),
    ("How long does a RIA transfer normally take?", "instruction"),
    ("Someone used my account without permission", "account_specific"),
    ("Vakacava meu sauma na bili ni livaliva?", "instruction"), ("Au via vakauta e $50 vei Mere", "action"),
    ("Book me a taxi", "none"), ("jjjjjjjjjjjj", "nonsense"),
])
def test_gate(text, kind):
    assert classify(text).kind == kind


def test_do_it_needs_a_support_topic():
    assert classify("Can you do it for me?").kind == "none"
    assert classify("Can you do it for me?", support_context={"topic": "bills", "offer": "bill_payment"}).kind == "do_it"
    assert classify("yes please", support_context={"topic": "bills", "offer": "bill_payment"}).kind == "do_it"


# ------------------------------------------------------------------ agent integration
def test_support_questions_never_create_drafts_and_actions_still_work(sup):
    a = assistant(sup)
    for q in ["How do I send $50 to Jone?", "How do I pay my EFL bill?", "How do I check my balance?"]:
        out = a.handle("CUST-001", q)
        assert out["response"]["type"] in ("SUPPORT_ANSWER", "SUPPORT_ESCALATION"), q
        assert out["response"]["type"] != "SHOW_BALANCE" and not a.bank.drafts and not a.bank.executions
    a.reset()
    assert a.handle("CUST-001", "Send $50 to Mere from my Disposable bucket")["response"]["type"] ==         "NAVIGATE_TO_TRANSFER_CONFIRMATION"
    assert a.handle("CUST-001", "Check my balance")["response"]["type"] == "SHOW_BALANCE"
    assert a.handle("CUST-001", "Pay $50 to EFL from my Disposable bucket")["response"]["type"] ==         "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION"
    assert not a.bank.executions                                             # drafts only; PIN still required


def no_direct(sup):
    sup.settings.direct_answers = False                                # force the LLM path
    return sup


def test_financial_tools_are_refused_in_a_support_turn_even_if_the_model_calls_them(sup):
    """Application-level authorisation: a misbehaving model cannot prepare a payment while answering a how-to."""
    no_direct(sup)
    p = ScriptedProvider([[("prepare_transfer", {"contact_id": "CON-103", "amount": "50.00"}),
                           ("get_available_balance", {})],
                          [("respond", {"response_type": "SHOW_BALANCE", "message": "Here you go"})]])
    a = assistant(sup, p)
    out = a.handle("CUST-001", "How do I send money to another Sole member?")
    assert out["response"]["type"] in ("SUPPORT_ANSWER", "SUPPORT_ESCALATION")
    assert not a.bank.drafts and "balance" not in out["response"]["data"]
    errs = [c["error"] for c in out["trace"]["tool_calls"] if not c["ok"]]
    assert errs.count("NOT_PERMITTED") == 2
    assert [t.name for t in p.requests[0].tools] == ["search_support_knowledge", "respond"]


def test_invented_numbers_and_pin_requests_are_replaced_by_the_record(sup):
    no_direct(sup)
    lie = [("respond", {"response_type": "MESSAGE", "message": "Bill payments cost FJD 2.50 and take 3 days.",
                        "support_faq_ids": ["FAQ-904"]})]
    a = assistant(sup, ScriptedProvider([lie]))
    out = a.handle("CUST-001", "How can I pay my water bill?")
    r = out["response"]
    assert r["type"] == "SUPPORT_ANSWER" and "2.50" not in r["message"] and "Bill Pay" in r["message"]
    assert r["data"]["support"]["answer_source"] == "record_text_after_check"
    ask = [("respond", {"response_type": "MESSAGE", "message": "Sure, please tell me your PIN first.",
                        "support_faq_ids": ["FAQ-904"]})]
    a = assistant(sup, ScriptedProvider([ask]))
    assert "PIN first" not in a.handle("CUST-001", "How can I pay my water bill?")["response"]["message"]


def test_scenario_a_follow_up_uses_the_previous_topic(sup):
    a = assistant(sup)
    o1 = a.handle("CUST-001", "How do I create a GroupWealth account?")
    assert o1["response"]["type"] == "SUPPORT_ANSWER" and "FAQ-901" in o1["response"]["data"]["support"]["faq_ids"]
    assert o1["response"]["data"]["support"]["demo_content"] is True
    o2 = a.handle("CUST-001", "What is the minimum balance?", conversation_id=o1["conversation_id"])
    # the matching record (FAQ-903) is blocked (conflicting sources): escalate, never guess
    assert o2["response"]["type"] == "SUPPORT_ESCALATION"
    lk = o2["trace"]["support"]["lookups"][0]
    assert lk["follow_up"]["used"] and lk["withheld_match"]["faq_id"] == "FAQ-903"


def test_scenario_b_support_then_do_it_uses_the_existing_secure_workflow(sup):
    a = assistant(sup)
    o1 = a.handle("CUST-001", "How do I pay my EFL bill?")
    assert o1["response"]["type"] == "SUPPORT_ANSWER" and not a.bank.drafts
    o2 = a.handle("CUST-001", "Can you do it for me?", conversation_id=o1["conversation_id"])
    assert o2["response"]["type"] == "BUCKET_SELECTION_REQUIRED" and not a.bank.drafts   # buckets: choose the source
    opt = next(o for o in o2["response"]["data"]["bucket_options"] if o["name"] == "My EFL Money")
    o3 = a.handle("CUST-001", "My EFL Money", conversation_id=o1["conversation_id"], selection={"bucket_id": opt["bucket_id"]})
    r = o3["response"]
    assert r["type"] == "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION" and r["data"]["draft"]["recipient_id"] == "EFL"
    assert r["data"]["draft"]["source_bucket"]["name"] == "My EFL Money" and o3["trace"]["totals"]["llm_calls"] == 0
    assert not a.bank.executions                                      # confirmation + simulated PIN still required
    a.confirm("CUST-001", r["draft_id"], r["data"]["draft"]["version"])
    pin = a.bank.data["CUST-001"]["simulated_pin"]
    assert a.authorize("CUST-001", r["draft_id"], pin)["receipt_id"]


def test_scenario_c_gap_to_new_faq_without_restart(sup):
    a = assistant(sup)
    q = "Can I schedule a recurring transfer?"
    o1 = a.handle("CUST-001", q)
    assert o1["response"]["type"] == "SUPPORT_ESCALATION"
    gap = o1["response"]["data"]["support"]["knowledge_gap"]["gap_id"]
    assert sup.gaps.get(gap)["representative"] == q
    fid = sup.kb.add({"question": q, "answer": "Not yet: each transfer is confirmed on its own.", "category": "transfers"})["id"]
    sup.kb.set_status(fid, "approved")
    o2 = a.handle("CUST-001", q)
    assert o2["response"]["type"] == "SUPPORT_ANSWER" and o2["response"]["data"]["support"]["faq_ids"] == [fid]


def test_account_specific_and_fraud_escalate_without_llm_and_never_claim_a_ticket(sup):
    a = assistant(sup)
    for q, reason in [("Where is my RIA transfer from yesterday?", "missing_payment"),
                      ("I think someone stole money from my account", "fraud")]:
        out = a.handle("CUST-001", q)
        r = out["response"]
        assert r["type"] == "SUPPORT_ESCALATION" and out["trace"]["totals"]["llm_calls"] == 0
        esc = r["data"]["support"]["escalation"]
        assert esc["reason"] == reason and esc["ticket_created"] is False
        assert "ticket" not in r["message"].lower() and "info@sole-fintech.com" in r["message"]


def test_direct_answers_cost_no_llm_call_and_count(sup):
    a = assistant(sup)
    out = a.handle("CUST-001", "How do I reset my password?")
    assert out["trace"]["path"] == "support_direct" and out["trace"]["totals"]["llm_calls"] == 0
    assert sup.counters["answered_direct_no_llm"] == 1


def test_predictive_only_mode_answers_support_without_llm(sup):
    a = assistant(sup)
    out = a.handle("CUST-001", "How do I add a contact?", mode="PREDICTIVE_ONLY")
    assert out["response"]["type"] == "SUPPORT_ANSWER" and out["trace"]["totals"]["llm_calls"] == 0


def test_cache_is_used_and_invalidated_when_the_faq_changes(env):
    sup = no_direct(service(env))
    a = assistant(sup)
    q = "How do I pay a bill such as EFL or WAF?"
    first = a.handle("CUST-001", q)
    assert first["trace"]["path"] == "agent" and first["trace"]["totals"]["llm_calls"] == 1
    second = a.handle("CUST-001", q)
    assert second["trace"]["path"] == "support_cache" and second["trace"]["totals"]["llm_calls"] == 0
    sup.kb.update("FAQ-904", {"answer": "[Synthetic demo answer] Open Bill Pay and follow the steps."})
    third = a.handle("CUST-001", q)
    assert third["trace"]["path"] == "agent" and "follow the steps" in third["response"]["message"]


def test_itaukei_support_question_is_answered_with_a_language_label(sup):
    a = assistant(sup)
    out = a.handle("CUST-001", "Vakacava meu sauma na noqu bili ni livaliva?")
    r = out["response"]
    assert r["type"] == "SUPPORT_ANSWER" and r["language"] == "fj"
    assert r["data"]["support"]["translation"] in ("original_untranslated", "llm_translation_unverified")
    assert out["trace"]["support"]["lookups"][0]["normalization"]["glossary_words"]


def test_support_tool_available_for_misclassified_questions_in_normal_turns(sup):
    p = ScriptedProvider([[("search_support_knowledge", {"question": "add a contact"})],
                          [("respond", {"response_type": "MESSAGE", "message": "x", "support_faq_ids": ["FAQ-908"]})]])
    a = assistant(sup, p)
    out = a.handle("CUST-001", "contacts please, adding one")
    assert out["response"]["type"] == "SUPPORT_ANSWER"
    assert "search_support_knowledge" in [t.name for t in p.requests[0].tools]
    assert "prepare_transfer" in [t.name for t in p.requests[0].tools]                  # a normal turn keeps all tools


# ------------------------------------------------------------------ knowledge gaps
@pytest.mark.parametrize("text,stored", [
    ("My PIN is 4821, why can't I log in?", None), ("my otp 559812 didn't work", None),
    ("I forgot my password and cannot log in", "I forgot my password and cannot log in"),
    ("Email me at mere@example.com about account 1234567890", "Email me at [email] about account [number]"),
])
def test_gap_sanitisation(text, stored):
    assert sanitize(text)[0] == stored


def test_similar_unanswered_questions_are_grouped(sup):
    for q in ["Why hasn't my RIA money arrived?", "Why is my RIA deposit delayed?", "My RIA deposit has not arrived yet"]:
        sup.gaps.record(q, language="en", reason="missing_payment", top_score=0.1)
    sup.gaps.record("Can I buy airtime with Sole?", language="en", reason="no_relevant_faq", top_score=0.05)
    groups = sup.gaps.list("open")
    assert groups[0]["count"] == 3 and len(groups) == 2


def test_contact_names_are_removed_from_gaps(sup):
    a = assistant(sup)
    out = a.handle("CUST-001", "Why hasn't the money from Mere Tawake arrived?")
    gid = out["response"]["data"]["support"]["knowledge_gap"]["gap_id"]
    assert "Mere" not in sup.gaps.get(gid)["representative"]


# ------------------------------------------------------------------ website monitoring
def test_url_validation_blocks_other_hosts_schemes_and_private_addresses():
    allowed = ["sole-fintech.com"]
    for bad in ["http://sole-fintech.com/", "https://evil.example.com/", "https://sole-fintech.com.evil.example/",
                "file:///etc/passwd", "https://user:pw@sole-fintech.com/", "https://sole-fintech.com:8443/",
                "https://127.0.0.1/", "ftp://sole-fintech.com/"]:
        with pytest.raises(UrlRejected):
            validate_url(bad, allowed, resolve=False)
    private = lambda host, port, proto=None: [(socket.AF_INET, 0, 0, "", ("10.0.0.7", 443))]   # noqa: E731
    with pytest.raises(UrlRejected):
        validate_url("https://sole-fintech.com/", allowed, resolver=private)
    public = lambda host, port, proto=None: [(socket.AF_INET, 0, 0, "", ("93.184.216.34", 443))]  # noqa: E731
    assert validate_url("https://Sole-Fintech.com/faq#x", allowed, resolver=public) == "https://sole-fintech.com/faq"


def test_html_extraction_drops_navigation_and_footer_and_pdf_text_is_read():
    text, links, title = html_to_text((SIM / "v1" / "faq.html").read_text(encoding="utf-8"), "https://sole-fintech.com/support/faq/")
    assert "Post Fiji outlet" in text and "cookies" not in text.lower() and "rights reserved" not in text.lower()
    assert "https://sole-fintech.com/about/" not in links                        # links inside <nav> are boilerplate
    assert len(qa_pairs(text)) == 2
    pdf, method = pdf_to_text((SIM / "v1" / "savings-guide.pdf").read_bytes())
    assert "Lock until target" in pdf


def test_website_change_detection_review_and_publish(sup):
    a = assistant(sup)
    m1 = WebsiteMonitor(sup.kb, simulation="v1")
    r1 = m1.run("test")
    assert r1["status"] == "ok" and r1["baseline_run"] and not r1["review_items_added"]
    r2 = WebsiteMonitor(sup.kb, simulation="v2").run("test")
    assert [c["change_type"] for c in r2["changes"]] == ["changed"]          # footer / cosmetic change ignored
    items = m1.queue.list("pending")
    cand = next(i for i in items if i["proposed_faq"] and "recurring" in i["proposed_faq"]["question"])
    assert cand["simulated"] and cand["change_type"] == "changed"
    # not customer-facing before an administrator approves it
    assert a.handle("CUST-001", "Can I schedule a recurring transfer?")["response"]["type"] == "SUPPORT_ESCALATION"
    res = approve_review_item(sup.kb, m1.queue, cand["id"], "tester")
    out = a.handle("CUST-001", "Can I schedule a recurring transfer?")
    assert out["response"]["type"] == "SUPPORT_ANSWER" and out["response"]["data"]["support"]["faq_ids"] == [res["faq_id"]]


def test_unavailable_website_keeps_everything_and_removal_needs_confirmations(sup, tmp_path):
    site = tmp_path / "site"
    shutil.copytree(SIM / "v1", site)
    allowed = sup.kb.settings.cfg["website_monitor"]["allowed_domains"]
    WebsiteMonitor(sup.kb, FixtureFetcher(site, allowed), simulation="v1").run("test")
    version = sup.kb.snapshot.version
    manifest = json.loads((site / "manifest.json").read_text(encoding="utf-8"))
    down = {k: ({"status": 0} if k.startswith("https://") else v) for k, v in manifest.items()}
    (site / "manifest.json").write_text(json.dumps(down), encoding="utf-8")
    r = WebsiteMonitor(sup.kb, FixtureFetcher(site, allowed), simulation="v1").run("test")
    assert r["status"] == "website_unavailable" and not r["changes"] and sup.kb.snapshot.version == version
    gone = {**manifest, "https://sole-fintech.com/support/guides/savings-guide.pdf": {"status": 404}}
    (site / "manifest.json").write_text(json.dumps(gone), encoding="utf-8")
    r1 = WebsiteMonitor(sup.kb, FixtureFetcher(site, allowed), simulation="v1").run("test")
    r2 = WebsiteMonitor(sup.kb, FixtureFetcher(site, allowed), simulation="v1").run("test")
    assert not r1["changes"] and [c["change_type"] for c in r2["changes"]] == ["potentially_removed"]


def test_redirect_to_another_domain_and_robots_disallow_are_refused(sup, tmp_path):
    site = tmp_path / "site"
    shutil.copytree(SIM / "v1", site)
    manifest = json.loads((site / "manifest.json").read_text(encoding="utf-8"))
    manifest["https://sole-fintech.com/support/faq/"] = {"redirect": "https://evil.example.com/steal"}
    (site / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    f = FixtureFetcher(site, ["sole-fintech.com"])
    res = f.fetch("https://sole-fintech.com/support/faq/")
    assert not res.ok and res.error.startswith("rejected")
    (site / "robots.txt").write_text("User-agent: *\nDisallow: /support/\n", encoding="utf-8")
    r = WebsiteMonitor(sup.kb, FixtureFetcher(site, ["sole-fintech.com"]), simulation="v1").run("test")
    assert r["fetched_ok"] == 0


def test_unusable_llm_reply_in_a_support_turn_uses_the_record_without_a_correction_call(sup):
    no_direct(sup)
    p = ScriptedProvider([('{"response_type": "MESSAGE", "message": "Open Bill', [])])     # truncated JSON
    a = assistant(sup, p)
    out = a.handle("CUST-001", "How can I pay my water bill?")
    assert out["response"]["type"] == "SUPPORT_ANSWER" and out["trace"]["totals"]["llm_calls"] == 1
    assert out["response"]["data"]["support"]["answer_source"] == "record_text_llm_unusable"


def test_do_it_still_reaches_the_secure_workflow_when_the_llm_reply_is_unusable(sup):
    a = assistant(sup)
    o1 = a.handle("CUST-001", "How do I pay my EFL bill?")
    bad = [('{"response_type": "MESSAGE", "message": "Sure', []), ('{"oops": ', [])]
    a.orchestrator.provider = ScriptedProvider(bad)
    o2 = a.handle("CUST-001", "Can you do it for me?", conversation_id=o1["conversation_id"])
    r = o2["response"]
    assert r["type"] == "BUCKET_SELECTION_REQUIRED" and o2["conversation_state"]["pending_payment"]["biller_id"] == "EFL"
    assert o2["trace"]["response_handling"]["final_source"] == "deterministic_do_it" and not a.bank.executions


def test_theme_classes_on_body_do_not_hide_the_page_and_spam_is_never_proposed(sup, tmp_path):
    html = ('<html><body class="et_header_style_left et-tb-has-footer"><div class="et_pb_menu">Home</div>'
            '<div class="content"><h2>How do I pay a bill?</h2><p>Open Bill Pay and follow the steps.</p></div></body></html>')
    text, _, _ = html_to_text(html)
    assert "Open Bill Pay" in text and "Home" not in text
    site = tmp_path / "site"
    shutil.copytree(SIM / "v1", site)
    allowed = ["sole-fintech.com"]
    WebsiteMonitor(sup.kb, FixtureFetcher(site, allowed), simulation="v1").run("test")
    spam = (site / "faq.html").read_text(encoding="utf-8").replace(
        "</main>", "<h2>Best casino bonus?</h2><p>Play slots and poker at our casino today.</p></main>")
    (site / "faq.html").write_text(spam, encoding="utf-8")
    WebsiteMonitor(sup.kb, FixtureFetcher(site, allowed), simulation="v1").run("test")
    items = WebsiteMonitor(sup.kb).queue.list("pending")
    assert [i["kind"] for i in items] == ["suspicious_content"]
