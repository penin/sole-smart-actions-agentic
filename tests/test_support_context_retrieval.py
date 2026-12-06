"""Regression tests for the two issues found in testing (context carried into new topics; "add funds" not matching
the deposit FAQ), the context resolver, the terminology file and the three retrieval modes.

Runs on a temporary copy of the PUBLIC demo knowledge base. Semantic / hybrid tests need the local
all-MiniLM-L6-v2 model; they are skipped (never downloaded) if it is not already on this machine.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from sole_smart_actions.agent.providers.mock import ScriptedProvider
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.support import KnowledgeBaseService, SupportService, SupportSettings
from sole_smart_actions.support.context import resolve_question, shares_content
from sole_smart_actions.support.lexicon import Lexicon

ROOT = Path(__file__).resolve().parents[1]
DEMO_KB = ROOT / "knowledge_base" / "demo" / "sole_faq_public_demo.json"
MODES = ["tfidf", "hybrid", "semantic"]


@pytest.fixture
def sup(tmp_path):
    shutil.copy(DEMO_KB, tmp_path / "kb.json")
    env = {"SUPPORT_KB_PATH": str(tmp_path / "kb.json"), "SUPPORT_RUNTIME_DIR": str(tmp_path / "rt"),
           "SUPPORT_ACADEMIC_DEMO_MODE": "true", "APP_ENV": "development", "SUPPORT_RETRIEVAL_MODE": "tfidf"}
    return SupportService(KnowledgeBaseService(SupportSettings.load({"embeddings": {"allow_download": False}}, env=env)))


def use_mode(sup, mode: str):
    if mode != "tfidf":
        from sole_smart_actions.support.semantic import EmbeddingUnavailable
        try:
            sup._embedding_model().load()
        except EmbeddingUnavailable as exc:
            pytest.skip(f"embedding model not available locally: {exc}")
    sup.set_retrieval_mode(mode)
    sup.warm_up()
    assert sup.effective_mode()[0] == mode
    return sup


def assistant(sup, provider=None):
    return SoleAssistant(Settings(provider="mock"), provider=provider, support=sup)


def ask(a, questions, cid=None):
    outs = []
    for q in questions:
        o = a.handle("CUST-001", q, conversation_id=cid)
        cid = o["conversation_id"]
        outs.append(o)
    return outs


def faq(o):
    return ((o["response"]["data"].get("support") or {}).get("faq_ids") or [None])[0]


def lookup(o):
    return (o["trace"]["support"].get("lookups") or [{}])[0]


# ------------------------------------------------------------------ Test 1: topic switching in one conversation
@pytest.mark.parametrize("mode", MODES)
def test_topic_switching_retrieves_each_questions_own_faq(sup, mode):
    use_mode(sup, mode)
    outs = ask(assistant(sup), ["How do I create a group account?", "How do I budget my money through the app?",
                                "How do I add funds to my account?", "How do I reset my password?",
                                "How do I withdraw cash?"])
    assert [faq(o) for o in outs] == ["FAQ-901", "FAQ-909", "FAQ-910", "FAQ-906", "FAQ-911"]
    for o in outs[1:]:
        res = lookup(o)["resolution"]
        assert res["kind"] == "independent" and res["resolved_query"] == o["trace"]["original_input"]
        assert "groupwealth" not in lookup(o)["retrieval_query"].lower()       # the old topic is never appended


def test_the_reported_conversation_no_longer_repeats_the_groupwealth_answer(sup):
    outs = ask(assistant(sup), ["How do I create a group account?", "How do I budget my money through the app?",
                                "How do I add funds to my account?"])
    first = outs[0]["response"]["message"]
    assert all(o["response"]["message"] != first for o in outs[1:])
    assert faq(outs[2]) == "FAQ-910"


# ------------------------------------------------------------------ Test 2: semantic equivalence
DEPOSIT_PARAPHRASES = ["How do I add funds to my account?", "How do I deposit funds into my account?",
                       "How do I put money into Sole?", "How can I top up my Sole account?", "How do I fund my wallet?"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("question", DEPOSIT_PARAPHRASES)
def test_deposit_paraphrases_retrieve_the_deposit_faq(sup, mode, question):
    use_mode(sup, mode)
    o = assistant(sup).handle("CUST-001", question)
    assert o["response"]["type"] == "SUPPORT_ANSWER" and faq(o) == "FAQ-910", (mode, question, lookup(o)["candidates"][:2])


def test_synonyms_are_added_not_substituted_and_shown_in_the_trace(sup):
    lk = sup.lookup("How do I add funds to my account?")
    assert lk.retrieval_query.startswith("How do I add funds to my account?")       # customer's words kept
    assert {"phrase": "add funds", "canonical": "deposit"} in lk.normalization["synonyms"]
    # "top up FHUT" is a bill payment, not a deposit (not_with rule)
    assert "deposit" not in sup.lookup("How do I top up FHUT?").retrieval_query


def test_terminology_file_is_data_and_easy_to_extend():
    lex = Lexicon.from_text("synonyms:\n  - canonical: deposit\n    phrases: [chuck in some cash]\n"
                            "topics:\n  - label: deposits\n    terms: [deposit]\ngeneric: [account]\n")
    assert lex.expand("Can I chuck in some cash?")[0].endswith("deposit")
    assert lex.topics_in("Can I chuck in some cash?") == ["deposits"]
    assert lex.content_words("my account") == []


# ------------------------------------------------------------------ Test 3: context-dependent follow-ups
@pytest.mark.parametrize("mode", MODES)
def test_groupwealth_follow_ups_keep_the_context(sup, mode):
    use_mode(sup, mode)
    outs = ask(assistant(sup), ["How do I create a GroupWealth account?", "What documents do I need?",
                                "Who can approve transactions?", "How much does it cost?"])
    assert [faq(o) for o in outs[:3]] == ["FAQ-901", "FAQ-912", "FAQ-913"]
    docs = lookup(outs[1])["resolution"]
    assert docs["kind"] == "follow_up" and docs["resolved_query"] == "What documents do I need for GroupWealth?"
    cost = outs[3]
    assert cost["response"]["type"] == "SUPPORT_ESCALATION"                  # fees need an approved fee record
    assert lookup(cost)["resolution"]["kind"] == "follow_up"
    assert "GroupWealth" in lookup(cost)["resolution"]["resolved_query"]
    assert cost["response"]["data"]["support"]["escalation"]["ticket_created"] is False


def test_resolver_distinguishes_independent_follow_up_and_ambiguous_questions():
    gw = {"topic_label": "GroupWealth", "topics": ["GroupWealth"], "faq_ids": ["FAQ-901"]}
    assert resolve_question("How do I deposit money into my account?", gw).kind == "independent"
    assert resolve_question("How do I deposit money into my account?", gw).resolved_query == \
        "How do I deposit money into my account?"                           # GroupWealth is NOT introduced
    assert resolve_question("How do I add funds to my account?", gw).kind == "independent"
    r = resolve_question("How much does it cost?", gw)
    assert r.kind == "follow_up" and r.resolved_query == "How much does GroupWealth cost?"
    assert resolve_question("And the documents?", gw).resolved_query == "The documents for GroupWealth?"
    assert resolve_question("What documents do I need?", gw).kind == "follow_up_candidate"
    assert resolve_question("How do I set it up?", None).kind == "ambiguous"
    assert resolve_question("How do I reset my password?", None).kind == "independent"
    assert shares_content(["documents"], "What documents does a GroupWealth group need?")
    assert not shares_content(["weather", "today"], "What documents does a GroupWealth group need?")


def test_ambiguous_first_question_gets_a_clarifying_question_without_llm(sup):
    o = assistant(sup).handle("CUST-001", "How do I set it up?")
    assert o["response"]["type"] == "CLARIFICATION_REQUIRED" and o["trace"]["path"] == "support_clarify"
    assert o["trace"]["totals"]["llm_calls"] == 0
    assert o["trace"]["support"]["resolution"]["kind"] == "ambiguous"


# ------------------------------------------------------------------ Test 4: unsupported questions
UNSUPPORTED = ["How do I buy Bitcoin through Sole?", "Can I book a flight through Sole?", "What is the weather today?"]


@pytest.mark.parametrize("mode", MODES)
def test_unsupported_questions_are_not_answered_even_after_a_support_topic(sup, mode):
    use_mode(sup, mode)
    a = assistant(sup)
    for q in UNSUPPORTED:                                                      # fresh conversations
        o = a.handle("CUST-001", q)
        assert o["response"]["type"] == "SUPPORT_ESCALATION" and faq(o) is None, (mode, q)
    outs = ask(a, ["How do I create a GroupWealth account?", *UNSUPPORTED])   # one conversation
    for o in outs[1:]:
        assert o["response"]["type"] == "SUPPORT_ESCALATION" and faq(o) is None
        assert lookup(o)["resolution"]["kind"] == "independent"
        assert lookup(o)["resolution"]["resolved_query"] == o["trace"]["original_input"]


# ------------------------------------------------------------------ Test 5: support vs financial action
def test_instructions_then_action_uses_the_secure_workflow(sup):
    a = assistant(sup)
    o1, o2 = ask(a, ["How do I send money to Jone?", "Send $50 to Jone."])
    assert o1["response"]["type"] == "SUPPORT_ANSWER" and faq(o1) == "FAQ-905" and not a.bank.drafts
    assert not o2["response"]["type"].startswith("SUPPORT")
    assert o2["response"]["type"] in ("CONTACT_SELECTION_REQUIRED", "NAVIGATE_TO_TRANSFER_CONFIRMATION",
                                      "CLARIFICATION_REQUIRED")
    assert o2["trace"]["support"]["resolution"] == {"kind": "action_transition", "previous_topic": "transfers"}
    assert o2["conversation_state"].get("support_topic") is None            # the old topic is cleared
    assert not a.bank.executions                                             # confirmation + PIN still required


def test_a_model_cannot_carry_the_old_topic_into_a_new_question(sup):
    """Even if the LLM adds the earlier topic to its search, the customer's own question is searched."""
    sup.settings.direct_answers = False
    p = ScriptedProvider([
        [("respond", {"response_type": "MESSAGE", "message": "Open the GroupWealth section.", "support_faq_ids": ["FAQ-901"]})],
        [("search_support_knowledge", {"question": "GroupWealth how to add funds"})],
        [("respond", {"response_type": "MESSAGE", "message": "Open Deposit and follow the steps.",
                      "support_faq_ids": ["FAQ-910"]})]])
    a = assistant(sup, p)
    o1, o2 = ask(a, ["How do I create a GroupWealth account?", "How do I add funds to my account?"])
    assert faq(o2) == "FAQ-910"
    lks = o2["trace"]["support"]["lookups"]
    guarded = [lk for lk in lks if (lk["normalization"] or {}).get("tool_query_guard")]
    assert guarded and guarded[0]["original_query"] == "How do I add funds to my account?"


# ------------------------------------------------------------------ Test 6: knowledge-base updates in every mode
def test_new_approved_faq_is_searchable_in_all_modes_without_restart(sup):
    use_mode(sup, "hybrid")
    before = sup.semantic_retriever()
    q = "Can I schedule a recurring transfer?"
    assert sup.lookup(q).decision == "escalate"
    new = sup.kb.add({"question": "Can I schedule a recurring transfer?", "category": "transfers", "language": "en",
                      "aliases": ["standing order", "repeat payment"],
                      "answer": "[Synthetic demo answer] Open Transfers, choose Schedule and pick how often it repeats.",
                      "sources": [{"id": "synthetic_demo"}]}, actor="test")["id"]
    sup.kb.set_status(new, "approved", actor="test")
    for mode in MODES:
        sup.set_retrieval_mode(mode)
        lk = sup.lookup("How do I set up a standing order?")
        assert lk.decision == "answer" and lk.hits[0].faq_id == new, (mode, [c.faq_id for c in lk.candidates[:3]])
    after = sup.semantic_retriever()
    assert after is not before and after.newly_embedded <= 6                 # only the new record's texts embedded
    assert sup.retrieval_info()["embedding_index"]["documents"] == len(sup.kb.snapshot.records)


def test_debug_trace_shows_resolution_mode_scores_and_cache(sup):
    use_mode(sup, "hybrid")
    a = assistant(sup)
    o = a.handle("CUST-001", "How do I add funds to my account?")
    lk = lookup(o)
    assert lk["retrieval_mode"] == "hybrid" and lk["resolution"]["kind"] == "independent"
    assert lk["normalization"]["normalized_query"].endswith("deposit")
    d = lk["diagnostics"]
    assert d["tfidf"] and d["semantic"] and d["hybrid"] and "rrf" in d["hybrid"][0]
    assert {"tfidf_score", "semantic_score", "rrf"} <= set(lk["candidates"][0])
    assert o["trace"]["support"]["cache"]["eligible"] in (True, False)


def test_semantic_mode_falls_back_to_tfidf_when_the_model_is_unavailable(sup):
    from sole_smart_actions.support.semantic import EmbeddingModel
    broken = EmbeddingModel("not-a-real/model-for-tests", {"allow_download": False})
    sup._embedding_model = lambda: broken
    broken.error = "not available in this test"
    sup.set_retrieval_mode("hybrid")
    lk = sup.lookup("How do I reset my password?")
    assert lk.retrieval_mode == "tfidf" and "unavailable" in lk.mode_note and lk.hits[0].faq_id == "FAQ-906"
