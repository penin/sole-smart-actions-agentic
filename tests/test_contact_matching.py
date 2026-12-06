"""Fuzzy / phonetic contact suggestions for misspelled or mis-transcribed iTaukei names (typed and voice).

Suggestions are never selected automatically: the customer chooses one or rejects them all."""

import pytest

from sole_smart_actions.agent.response_handling import resolve_contact_choice
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.mock_sole import CustomerContext, MockSoleBank
from sole_smart_actions.mock_sole.contact_matching import english_key, fijian_key, suggest

NAMES = ["Jone Waqainabete", "Jone Ratu", "Mere Tawake", "Sera Vakalala", "Peni Rabuka", "Litia Naivalu",
         "Viliame Koroi", "Joana Narube", "Tui Waqa", "Ana Lesuma"]
CONTACTS = [{"name": n} for n in NAMES]


@pytest.mark.parametrize("heard,expected", [
    ("Johnny", "Jone"), ("John", "Jone"), ("Chone", "Jone"), ("Mary", "Mere Tawake"), ("Merry", "Mere Tawake"),
    ("Penny", "Peni Rabuka"), ("Lithia", "Litia Naivalu"), ("William", "Viliame Koroi"), ("Corey", "Viliame Koroi"),
    ("Wanga", "Tui Waqa"), ("Tawaki", "Mere Tawake"), ("Tooey", "Tui Waqa"), ("Narumbe", "Joana Narube"),
    ("Joanna", "Joana Narube"), ("Sarah", "Sera Vakalala"), ("Rattu", "Jone Ratu"), ("Jonny Ratu", "Jone Ratu"),
    ("Mary Tawaki", "Mere Tawake"),
])
def test_anglicised_or_misheard_names_suggest_the_intended_contact(heard, expected):
    names = [s["contact"]["name"] for s in suggest(heard, CONTACTS)]
    assert names and names[0].startswith(expected), names
    assert all(s["rule"] for s in suggest(heard, CONTACTS))                 # every suggestion says why


@pytest.mark.parametrize("unrelated", ["Peter", "Steve", "Mark", "Tom", "Lisa", "Rob", "Ken", "Jo"])
def test_unrelated_names_suggest_nothing(unrelated):
    assert suggest(unrelated, CONTACTS) == []


def test_itaukei_spelling_rules():
    assert fijian_key("Waqa") == fijian_key("Waga") == "VaNa"            # q = ngg, g = ng (same symbol)
    assert fijian_key("Cama") == "Tama"                                   # c = "th"
    assert english_key("Thama") == "Tama" and english_key("Johnny")[0] == "J"


def test_bank_suggestions_are_scoped_to_the_signed_in_customer_and_marked():
    bank = MockSoleBank()
    s = bank.suggest_contacts(CustomerContext("CUST-002"), "Johnny")
    assert [x["contact_id"] for x in s] == ["CON-201"]                      # CUST-002 only has Jone Ratu
    assert s[0]["match"] == "suggested" and s[0]["match_rule"]
    assert bank.search_contacts(CustomerContext("CUST-001"), "Johnny") == []  # exact search unchanged


@pytest.fixture()
def assistant():
    return SoleAssistant(Settings(provider="mock"))


def test_a_misheard_name_offers_suggestions_and_never_picks_one(assistant):
    assistant.reset()
    out = assistant.handle("CUST-001", "Send fifty dollars to Johnny")
    r = out["response"]
    assert r["type"] == "CONTACT_SELECTION_REQUIRED" and "Johnny" in r["message"]
    assert [o["name"] for o in r["data"]["options"]] == ["Jone Ratu", "Jone Waqainabete"]
    assert all(o["suggested"] for o in r["data"]["options"])
    assert not assistant.bank.drafts                                        # nothing prepared
    assert out["trace"]["response_handling"]["contact_suggestions"]


def test_a_single_suggestion_still_needs_explicit_confirmation(assistant):
    assistant.reset()
    a = assistant.handle("CUST-001", "Send $20 to Mary")
    assert a["response"]["type"] == "CONTACT_SELECTION_REQUIRED" and len(a["response"]["data"]["options"]) == 1
    assert not assistant.bank.drafts
    b = assistant.handle("CUST-001", "Mere Tawake", conversation_id=a["conversation_id"])
    assert b["response"]["type"] == "BUCKET_SELECTION_REQUIRED" and not assistant.bank.drafts   # source bucket next
    c = assistant.handle("CUST-001", "Disposable", conversation_id=a["conversation_id"])     # typed choice
    assert c["response"]["data"]["draft"]["recipient_name"] == "Mere Tawake"
    assert c["response"]["data"]["draft"]["amount"] == "20.00"
    assert len(assistant.bank.executions) == 0                              # still needs confirmation + PIN


def test_the_customer_can_reject_all_suggestions(assistant):
    assistant.reset()
    a = assistant.handle("CUST-001", "Send $20 to Mary")
    b = assistant.handle("CUST-001", "None of these", conversation_id=a["conversation_id"],
                         selection={"none_of_these": True})
    assert b["response"]["type"] == "CLARIFICATION_REQUIRED" and not b["conversation_state"].get("contact_candidates")
    assert not assistant.bank.drafts


def test_itaukei_suggestion_reply(assistant):
    assistant.reset()
    r = assistant.handle("CUST-001", "Au via vakauta e lima na dola vei Johnny")["response"]
    assert r["type"] == "CONTACT_SELECTION_REQUIRED" and r["language"] == "fj" and "Johnny" in r["message"]


def test_single_suggestion_confirmation_rules():
    cand = [{"contact_id": "CON-103", "name": "Mere Tawake", "suggested": True}]
    assert resolve_contact_choice("yes", cand)[0] is not None
    assert resolve_contact_choice("Io", cand)[0] is not None
    assert resolve_contact_choice("Tawake", cand)[0] is not None
    assert resolve_contact_choice("send it to Peni", cand)[0] is None        # never assumed


def test_voice_input_metadata_reaches_the_trace(assistant):
    assistant.reset()
    meta = {"method": "voice", "asr_provider": "faster_whisper", "asr_model": "large-v3-turbo",
            "raw_transcript": "send fifty dollars to johnny"}
    t = assistant.handle("CUST-001", "Send $50 to Jone Ratu", input_meta=meta)["trace"]
    assert t["input"]["method"] == "voice" and t["input"]["edited"] is True
    assert t["input"]["submitted_text"] == "Send $50 to Jone Ratu"
    typed = assistant.handle("CUST-001", "What's my balance?")["trace"]
    assert typed["input"]["method"] == "typed"
