"""Amount clarification: "How much?" answered in words (English, iTaukei, mixed), digits, decimals; ambiguity, invalid
amounts, corrections, language switching, typed and voice-originated input.

Root cause covered: the deterministic parser read "Fifty" as 50.00, but the value was only advisory, so an LLM that
asked again left the customer stuck. ``ScriptedProvider`` reproduces exactly that LLM behaviour (it asks again)."""

import pytest

from sole_smart_actions.agent.locales import render
from sole_smart_actions.agent.providers.mock import MockPolicyProvider, ScriptedProvider
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.multilingual.numbers import is_amount_only, resolve_amount

ASK = [("respond", {"response_type": "CLARIFICATION_REQUIRED", "message": "How much would you like to send to Mere Tawake?",
                    "awaiting": "amount", "intent": "TRANSFER_MONEY"})]


def stubborn_llm(extra=()):
    """Searches Mere, asks for the amount, and then asks AGAIN whatever the customer says (the reported failure)."""
    return ScriptedProvider([[("search_contacts", {"search_term": "Mere"})], ASK, ASK, *extra])


def ask_then(answer, provider=None, first="Send money to Mere from my Disposable bucket", **kw):
    """Buckets: the customer names the source bucket up front, so a clear amount completes the transfer."""
    a = SoleAssistant(Settings(provider="mock"), provider=provider or stubborn_llm())
    o1 = a.handle("CUST-001", first)
    assert o1["response"]["type"] == "CLARIFICATION_REQUIRED" and o1["conversation_state"]["awaiting"] == "amount"
    o2 = a.handle("CUST-001", answer, conversation_id=o1["conversation_id"], **kw)
    return a, o1, o2


AMOUNTS = [
    # English words
    ("Fifty", "50.00"), ("Fifty.", "50.00"), ("fifty dollars", "50.00"), ("One hundred and fifty", "150.00"),
    ("Twenty-five dollars and fifty cents", "25.50"), ("Fifty point five", "50.50"), ("Fifty, please.", "50.00"),
    # iTaukei words
    ("Lima", "5.00"), ("Lima na dola", "5.00"), ("Limasagavulu", "50.00"), ("Lima sagavulu", "50.00"),
    ("Ruasagavulu na dola", "20.00"), ("Dua na drau", "100.00"),
    # mixed
    ("Fifty na dola", "50.00"), ("Lima dollars", "5.00"), ("One hundred na dola", "100.00"),
    # digits and decimals
    ("50", "50.00"), ("$50", "50.00"), ("50.25", "50.25"), ("FJD 50", "50.00"),
]


@pytest.mark.parametrize("answer,value", AMOUNTS)
def test_amount_only_answers_reach_the_confirmation_even_if_the_llm_asks_again(answer, value):
    a, o1, o2 = ask_then(answer)
    r = o2["response"]
    assert r["type"] == "NAVIGATE_TO_TRANSFER_CONFIRMATION", r["message"]
    assert r["data"]["draft"]["amount"] == value and r["data"]["draft"]["recipient_name"] == "Mere Tawake"
    assert o2["trace"]["response_handling"]["pending_amount"]["outcome"] == "draft prepared deterministically"
    assert len(a.bank.executions) == 0                                         # confirmation + PIN still required


@pytest.mark.parametrize("answer,value", [("Fifty", "50.00"), ("Lima na dola", "5.00"), ("One hundred and fifty", "150.00")])
def test_the_normal_agent_path_also_uses_the_amount(answer, value):
    a, _, o2 = ask_then(answer, provider=MockPolicyProvider())
    assert o2["response"]["data"]["draft"]["amount"] == value


@pytest.mark.parametrize("answer,reason", [
    ("5-0", "more than one amount"), ("fifteen or fifty", "alternatives"), ("lima se tini", "alternatives"),
    ("-50", "negative"), ("minus fifty", "negative"), ("0", "greater than zero"), ("zero dollars", "greater than zero"),
    ("twenty point one two five", "decimal places"), ("5o", "mixes digits and letters"),
])
def test_ambiguous_invalid_negative_and_zero_amounts_are_asked_again_never_guessed(answer, reason):
    a, o1, o2 = ask_then(answer)
    r = o2["response"]
    assert r["type"] == "CLARIFICATION_REQUIRED" and r["message"] == render("amount_unclear", "en")[0]
    assert reason in o2["trace"]["response_handling"]["pending_amount"]["reason"]
    assert not a.bank.drafts and o2["conversation_state"]["awaiting"] == "amount"
    assert o2["conversation_state"]["selected_contact"]["name"] == "Mere Tawake"     # context kept for the next try


def test_after_an_unclear_answer_a_clear_one_completes_the_transfer():
    p = stubborn_llm(extra=[ASK])
    a, o1, o2 = ask_then("fifteen or fifty", provider=p)
    o3 = a.handle("CUST-001", "Fifteen", conversation_id=o1["conversation_id"])
    assert o3["response"]["data"]["draft"]["amount"] == "15.00"


def test_backend_limits_still_apply_to_spoken_amounts():
    a, _, o2 = ask_then("Two thousand dollars")
    assert o2["response"]["type"] == "MESSAGE" and "limit" in o2["response"]["message"]
    assert not a.bank.drafts


def test_insufficient_funds_for_a_word_amount():
    p = ScriptedProvider([[("search_contacts", {"search_term": "Ana"})],
                          [("respond", {**ASK[0][1], "message": "How much?"})], [("respond", {**ASK[0][1], "message": "How much?"})]])
    a = SoleAssistant(Settings(provider="mock"), provider=p)
    o1 = a.handle("CUST-002", "Send money to Ana from my Disposable bucket")
    o2 = a.handle("CUST-002", "Five hundred", conversation_id=o1["conversation_id"])
    assert o2["response"]["type"] == "INSUFFICIENT_ELIGIBLE_FUNDS" and "enough eligible funds" in o2["response"]["message"]
    assert not a.bank.drafts


def test_language_is_kept_when_the_amount_is_said_in_the_other_language():
    _, _, o2 = ask_then("Lima na dola")                                         # English conversation, iTaukei amount
    assert o2["response"]["language"] == "en" and o2["trace"]["language"]["switch"]["applied"] is False
    p = ScriptedProvider([[("search_contacts", {"search_term": "Mere"})], ASK, ASK])
    a, o1, o3 = ask_then("Fifty", provider=p, first="Au via vakauta na ilavo vei Mere mai na noqu Disposable")
    assert o1["response"]["language"] == "fj" and o3["response"]["language"] == "fj"
    assert o3["response"]["data"]["draft"]["amount"] == "50.00"


def test_a_full_sentence_in_the_other_language_still_switches():
    p = ScriptedProvider([[("search_contacts", {"search_term": "Mere"})], ASK, ASK])
    a, o1, o2 = ask_then("Please send fifty dollars to her now", provider=p)
    assert o2["response"]["language"] == "en"
    a2, _, o3 = ask_then("Au via vakauta e lima na dola vei koya", provider=stubborn_llm())
    assert o3["response"]["language"] == "fj" and o3["response"]["data"]["draft"]["amount"] == "5.00"


@pytest.mark.parametrize("correction,value", [("Actually make it fifty", "50.00"), ("Fifty", "50.00"),
                                              ("Sega, cakava me lima na dola", "5.00")])
def test_corrections_on_the_confirmation_screen_prepare_a_new_draft(correction, value):
    p = ScriptedProvider([[("search_contacts", {"search_term": "Mere"})],
                          [("prepare_transfer", {"contact_id": "CON-103", "amount": "30.00", "source_bucket_id": "BKT-101"})],
                          [("respond", {"response_type": "MESSAGE", "message": "ok"})],
                          [("respond", {"response_type": "MESSAGE", "message": "What amount would you like?"})]])
    a = SoleAssistant(Settings(provider="mock"), provider=p)
    o1 = a.handle("CUST-001", "Send $30 to Mere")
    first = o1["response"]["draft_id"]
    o2 = a.handle("CUST-001", correction, conversation_id=o1["conversation_id"])
    assert o2["response"]["data"]["draft"]["amount"] == value
    assert a.bank.drafts[first].status == "superseded" and len(a.bank.executions) == 0


def test_voice_originated_answers_are_handled_like_typed_ones():
    meta = {"method": "voice", "asr_provider": "faster_whisper", "asr_model": "large-v3-turbo", "raw_transcript": "Fifty."}
    _, _, o2 = ask_then("Fifty.", input_meta=meta)
    assert o2["response"]["data"]["draft"]["amount"] == "50.00"
    assert o2["trace"]["input"]["method"] == "voice"


def test_initial_commands_with_word_amounts_still_work():
    a = SoleAssistant(Settings(provider="mock"))
    for text, value in [("Send fifty dollars to Mere from my Disposable bucket", "50.00"),
                        ("Au via vakauta e lima na dola vei Mere mai na noqu Disposable bucket", "5.00"),
                        ("Send one hundred na dola to Mere from my Disposable bucket", "100.00")]:
        a.reset()
        assert a.handle("CUST-001", text)["response"]["data"]["draft"]["amount"] == value


def test_no_pending_amount_handling_outside_an_amount_question():
    a = SoleAssistant(Settings(provider="mock"))
    out = a.handle("CUST-001", "Fifty")                                         # nothing pending: no draft invented
    assert out["response"]["type"] != "NAVIGATE_TO_TRANSFER_CONFIRMATION" and not a.bank.drafts


@pytest.mark.parametrize("text,only", [("Fifty.", True), ("lima na dola", True), ("$50", True), ("fifty na dola", True),
                                       ("Send money to Mere", False), ("Jone Ratu", False), ("make it fifty", False)])
def test_amount_only_detection(text, only):
    assert is_amount_only(text) is only


@pytest.mark.parametrize("text,value", [("fifty point five", "50.50"), ("twenty point two five", "20.25"), ("-50", None),
                                        ("minus fifty", None)])
def test_spoken_decimals_and_negative_amounts(text, value):
    r = resolve_amount(text)
    assert r.value == value
    if value is None:
        assert r.status == "malformed" and "negative" in r.reason
