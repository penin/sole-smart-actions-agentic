"""Bilingual (English / iTaukei / mixed) knowledge base: schema, merge import, per-language approval, prepared
answers, routing and safety. Runs on a temporary copy of the PUBLIC demo knowledge base; the iTaukei texts below
are synthetic test fixtures (not Sole content, not reviewed)."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from sole_smart_actions.agent.providers.mock import ScriptedProvider
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.support import KnowledgeBaseError, KnowledgeBaseService, SupportService, SupportSettings, classify
from sole_smart_actions.support.knowledge_base import indexed_text, indexed_views
from sole_smart_actions.support.schema import validate_document

ROOT = Path(__file__).resolve().parents[1]
DEMO_KB = ROOT / "knowledge_base" / "demo" / "sole_faq_public_demo.json"

FJ_DEPOSIT = {"question": "Au na vakacuruma vakacava na ilavo ki na noqu akaude ni Sole?",
              "answer": "[Synthetic iTaukei test answer] Dolava na Deposit ena Sole App ka muria na ivakamacala.",
              "aliases": ["Au na deposit taka vakacava na ilavo ki na noqu Sole account?"],
              "source_type": "official_source_adapted", "provenance": "test fixture"}
FJ_GROUP = {"question": "Au na dolava vakacava e dua na akaude ni ilawalawa?",
            "answer": "[Synthetic iTaukei test answer] Dolava na GroupWealth ka buli e dua na ilawalawa vou.",
            "aliases": ["Au na create taka vakacava e dua na GroupWealth account?"],
            "source_type": "ai_translation", "provenance": "test fixture"}
SECRET_SOURCE = "SOURCE-ANSWER-AUDIT-ONLY-xyz"


def make(tmp_path, **env):
    shutil.copy(DEMO_KB, tmp_path / "kb.json")
    e = {"SUPPORT_KB_PATH": str(tmp_path / "kb.json"), "SUPPORT_RUNTIME_DIR": str(tmp_path / "rt"),
         "SUPPORT_ACADEMIC_DEMO_MODE": "true", "APP_ENV": "development", "SUPPORT_RETRIEVAL_MODE": "tfidf", **env}
    sup = SupportService(KnowledgeBaseService(SupportSettings.load(env=e)))
    sup.kb.update_translation("FAQ-910", "fj", FJ_DEPOSIT, actor="test")
    sup.kb.update_translation("FAQ-901", "fj", FJ_GROUP, actor="test")
    return sup


@pytest.fixture
def sup(tmp_path):
    return make(tmp_path)


def assistant(sup, provider=None):
    return SoleAssistant(Settings(provider="mock"), provider=provider, support=sup)


def support_data(o):
    return o["response"]["data"].get("support") or {}


# ------------------------------------------------------------------ schema
def test_revised_bilingual_schema_validates_and_english_only_records_still_do():
    doc = json.loads(DEMO_KB.read_text(encoding="utf-8"))
    rec = copy.deepcopy(doc["entries"][0])
    rec["translations"] = {"fj": {**FJ_DEPOSIT, "status": "blocked", "related_website_page": None,
                                  "sources": [{"id": "fijian_docx", "question": 4, "page": "3"}],
                                  "source_answer": SECRET_SOURCE,
                                  "source_answer_usage": "audit_only_not_for_retrieval_or_customer_output"}}
    rec["query_variants_fj_draft"] = ["Au na vakacuruma vakacava?"]
    doc["entries"].append({**rec, "id": "FAQ-990"})
    report, _, records = validate_document(doc)
    assert report.ok, report.errors
    r = next(x for x in records if x.id == "FAQ-990")
    assert r.translations["fj"].source_type == "official_source_adapted" and r.translations["fj"].status == "blocked"
    # the audit-only source text is never indexed
    assert SECRET_SOURCE not in indexed_text(r) and all(SECRET_SOURCE not in text for _, text in indexed_views(r))
    assert all(not x.translations for x in records if x.id != "FAQ-990")    # English-only records unchanged


def test_source_answer_never_reaches_the_answer_path(tmp_path):
    sup = make(tmp_path)
    sup.kb.update_translation("FAQ-910", "fj", {**FJ_DEPOSIT}, actor="test")
    doc = sup.kb.export()
    for e in doc["entries"]:
        if e["id"] == "FAQ-910":
            e["translations"]["fj"]["source_answer"] = SECRET_SOURCE
    sup.kb.merge_document(doc, actor="test")
    assert sup.kb.snapshot.by_id["FAQ-910"].translations["fj"].source_answer == SECRET_SOURCE   # kept for audit
    a = assistant(sup)
    o = a.handle("CUST-001", FJ_DEPOSIT["question"])
    assert SECRET_SOURCE not in json.dumps(o)                                # not in the answer, data or trace
    lk = sup.lookup(FJ_DEPOSIT["question"], language="fj")
    assert all(SECRET_SOURCE not in json.dumps(h.translations) for h in lk.candidates)


# ------------------------------------------------------------------ merge import
def test_three_way_merge_keeps_admin_edits_adds_translations_and_never_approves(tmp_path):
    shutil.copy(DEMO_KB, tmp_path / "kb.json")
    env = {"SUPPORT_KB_PATH": str(tmp_path / "kb.json"), "SUPPORT_RUNTIME_DIR": str(tmp_path / "rt"),
           "SUPPORT_ACADEMIC_DEMO_MODE": "true", "APP_ENV": "development"}
    kb = KnowledgeBaseService(SupportSettings.load(env=env))
    base = json.loads(DEMO_KB.read_text(encoding="utf-8"))
    kb.update("FAQ-906", {"aliases": ["forgot password", "locked out of login"]}, actor="admin")   # admin edit
    kb.set_status("FAQ-908", "approved", actor="admin")                                           # admin approval
    kb.set_status("FAQ-905", "approved", actor="admin")
    incoming = copy.deepcopy(base)
    for e in incoming["entries"]:
        e["translations"] = {"fj": {"question": f"{e['id']} iTaukei", "answer": "[test] iTaukei", "status": "approved",
                                    "source_type": "ai_translation"}}
        if e["id"] == "FAQ-905":
            e["answer"] = "[Synthetic demo answer] Changed upstream."                # content change
        if e["id"] == "FAQ-904":
            e["status"] = "blocked"                                                 # upstream block
    incoming["entries"].append({**copy.deepcopy(base["entries"][-1]), "id": "FAQ-995", "status": "approved"})
    res = kb.merge_document(incoming, base=base, actor="import")
    by = kb.snapshot.by_id
    assert by["FAQ-906"].aliases == ["forgot password", "locked out of login"]     # admin edit kept
    assert by["FAQ-908"].status == "approved"                                       # unchanged content: approval kept
    assert by["FAQ-905"].status == "draft" and "Changed upstream" in by["FAQ-905"].answer   # changed: review again
    assert "FAQ-905" in res["needs_review_again"]
    assert by["FAQ-904"].status == "blocked"                                        # blocked always applies
    assert by["FAQ-995"].status == "draft" and "FAQ-995" in res["added"]            # imports never approve
    assert all(r.translations["fj"].status == "draft" for r in kb.snapshot.records if "fj" in r.translations)
    assert (tmp_path / "rt" / "backups").exists() and res["backup"]
    again = kb.merge_document(incoming, base=base, actor="import")                  # idempotent
    assert again["updated"] == [] and again["added"] == []


# ------------------------------------------------------------------ per-language approval and safety
def test_translation_approval_is_independent_and_reviews_are_renewed(sup):
    kb = sup.kb
    kb.set_status("FAQ-910", "approved", actor="t")
    kb.set_translation_status("FAQ-910", "fj", "approved", actor="t")
    assert kb.snapshot.by_id["FAQ-910"].translations["fj"].status == "approved"
    r = kb.update_translation("FAQ-910", "fj", {"answer": FJ_DEPOSIT["answer"] + " Vinaka."}, actor="t")
    assert r["needs_reapproval"] and kb.snapshot.by_id["FAQ-910"].translations["fj"].status == "draft"
    kb.set_translation_status("FAQ-910", "fj", "approved", actor="t")
    kb.update("FAQ-910", {"answer": "[Synthetic demo answer] New English text."}, actor="t")
    assert kb.snapshot.by_id["FAQ-910"].translations["fj"].status == "draft"      # English changed: re-review
    t = kb.snapshot.by_id["FAQ-910"].translations["fj"].model_dump()
    kb.update("FAQ-910", {"translations": {"fj": {**t, "status": "approved"}}}, actor="t")
    assert kb.snapshot.by_id["FAQ-910"].translations["fj"].status == "draft"      # an edit cannot approve


def test_blocked_record_blocks_every_language(sup):
    kb = sup.kb
    kb.set_status("FAQ-910", "blocked", actor="t")
    with pytest.raises(KnowledgeBaseError):
        kb.set_translation_status("FAQ-910", "fj", "approved", actor="t")
    rec = kb.snapshot.by_id["FAQ-910"]
    assert kb.translation_eligibility(rec, "fj")[0] is False
    for q, lang in ((FJ_DEPOSIT["question"], "fj"), ("How do I deposit money into my Sole account?", "en")):
        lk = sup.lookup(q, language=lang)
        assert all(h.faq_id != "FAQ-910" for h in lk.hits)
    o = assistant(sup).handle("CUST-001", FJ_DEPOSIT["question"])
    assert o["response"]["type"] == "SUPPORT_ESCALATION"


def test_blocked_translation_is_not_bypassed_by_runtime_translation(sup):
    sup.kb.set_translation_status("FAQ-910", "fj", "blocked", actor="t")
    p = ScriptedProvider([])                       # any LLM call would fail the test (no scripted responses)
    sup.settings.direct_answers = False
    o = assistant(sup, p).handle("CUST-001", FJ_DEPOSIT["question"])
    d = support_data(o)
    assert o["response"]["type"] == "SUPPORT_ANSWER" and d["faq_ids"] == ["FAQ-910"]
    assert d["answer_source"] == "record_text_translation_not_allowed" and not p.requests
    assert FJ_DEPOSIT["answer"] not in o["response"]["message"]            # blocked iTaukei text never shown
    assert d["translation"] == "original_untranslated"


def test_production_mode_uses_approved_language_versions_only(tmp_path):
    sup = make(tmp_path, SUPPORT_ACADEMIC_DEMO_MODE="false")
    kb = sup.kb
    kb.set_status("FAQ-910", "approved", actor="t")
    rec = kb.snapshot.by_id["FAQ-910"]
    assert kb.translation_eligibility(rec, "fj") == (False, "fj answer is a draft: production mode uses approved "
                                                            "answers only")
    kb.set_translation_status("FAQ-910", "fj", "approved", actor="t")
    o = assistant(sup).handle("CUST-001", FJ_DEPOSIT["question"])
    assert support_data(o)["translation"] == "verified_translation"
    assert o["response"]["message"].startswith("[Synthetic iTaukei test answer]")


# ------------------------------------------------------------------ prepared answers and languages
@pytest.mark.parametrize("question, faq, lang", [
    (FJ_DEPOSIT["question"], "FAQ-910", "fj"),
    ("Au na deposit taka vakacava na ilavo ki na noqu Sole account?", "FAQ-910", "fj"),   # mixed
    ("Au na create taka vakacava e dua na GroupWealth account?", "FAQ-901", "fj"),      # mixed
    ("How do I create a GroupWealth account?", "FAQ-901", "en"),
])
def test_prepared_answer_in_the_questions_language_without_an_llm_call(sup, question, faq, lang):
    o = assistant(sup).handle("CUST-001", question)
    d = support_data(o)
    ans = o["trace"]["support"]["answer"]
    assert o["response"]["type"] == "SUPPORT_ANSWER" and d["faq_ids"] == [faq]
    assert o["response"]["language"] == lang and ans["language"] == lang and d["answer_language"] == lang
    assert ans["kind"] == "prepared_answer" and o["trace"]["totals"]["llm_calls"] == 0
    if lang == "fj":
        assert o["response"]["message"].startswith("[Synthetic iTaukei test answer]")
        assert ans["source_type"] in ("official_source_adapted", "ai_translation") and ans["provenance"]


def test_results_are_deduplicated_by_faq_id(sup):
    ranked = sup.kb.snapshot.retriever.search("Au na deposit taka vakacava na ilavo GroupWealth deposit account")
    ids = [d.doc_id for d in ranked]
    assert len(ids) == len(set(ids))


def test_itaukei_questions_use_tfidf_relevance_when_the_model_is_not_validated(sup):
    sup.set_retrieval_mode("hybrid")
    assert sup.language_mode("hybrid", "en") == ("hybrid", None)
    mode, note = sup.language_mode("hybrid", "fj")
    assert mode in ("tfidf", "hybrid_tfidf_relevance") and "not validated" in note
    assert sup.language_mode("tfidf", "fj") == ("tfidf", None)


# ------------------------------------------------------------------ routing
@pytest.mark.parametrize("text, kind", [
    ("E rawa vakacava niu vakacuru i lavo ena noqu akaude?", "instruction"),
    ("E caka vakacava meu lewena na vatavata ni Sole App?", "instruction"),
    ("E rawa vakacava meu kauta mai na noqu i lavo?", "instruction"),
    ("E rawa ni saumi na vei bili ni livaliva se wai?", "instruction"),
    ("Au na deposit taka vakacava na ilavo ki na noqu Sole account?", "instruction"),
    ("Au na create taka vakacava e dua na GroupWealth account?", "instruction"),
    ("E tiko na Sole App ena Play Store?", "instruction"),
    ("Au via vakauta e 50 na dola vei Jone", "action"),
    ("Vakauta e $20 vei Mere", "action"),
    ("Au via kila na noqu ilavo", "action"),
    ("E rawa vakacava meu vakauta e $50 vei Jone?", "instruction"),
    ("What do I do to move my balance into my bank?", "instruction"),
    ("Steps to open a group savings account?", "instruction"),
])
def test_gate_itaukei_and_mixed_support_vs_action(text, kind):
    assert classify(text).kind == kind


def test_itaukei_action_reaches_the_secure_workflow_after_a_support_answer(sup):
    a = assistant(sup)
    o1 = a.handle("CUST-001", FJ_DEPOSIT["question"])
    o2 = a.handle("CUST-001", "Au via vakauta e 50 na dola vei Jone", conversation_id=o1["conversation_id"])
    assert o1["response"]["type"] == "SUPPORT_ANSWER" and not o2["response"]["type"].startswith("SUPPORT")
    assert o2["trace"]["support"]["gate"]["kind"] == "action" and not a.bank.executions


def test_itaukei_topic_switch_and_follow_up(sup):
    a = assistant(sup)
    o1 = a.handle("CUST-001", "Au na create taka vakacava e dua na GroupWealth account?")
    o2 = a.handle("CUST-001", "Au na deposit taka vakacava na ilavo ki na noqu Sole account?",
                  conversation_id=o1["conversation_id"])
    assert support_data(o1)["faq_ids"] == ["FAQ-901"] and support_data(o2)["faq_ids"] == ["FAQ-910"]
    assert o2["trace"]["support"]["lookups"][0]["resolution"]["kind"] == "independent"
