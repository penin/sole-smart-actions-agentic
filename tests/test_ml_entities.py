"""Deterministic entity extraction for English, iTaukei and mixed requests."""

import datetime as dt

import pytest

from sole_smart_actions.multilingual.entities import extract_entities

TODAY = dt.date(2026, 11, 20)        # the mock bank's business date (a Friday)


def ent(text, **kw):
    return extract_entities(text, today=TODAY, **kw)


@pytest.mark.parametrize("text,amount,recipient", [
    ("Send $50 to Jone", "50.00", "Jone"),
    ("Au via vakauta e $50 vei Jone", "50.00", "Jone"),
    ("Au via send taka e $50 vei Jone", "50.00", "Jone"),
    ("Au via vakauta e lima na dola vei Jone", "5.00", "Jone"),
    ("Kerekere transfer e tini na doller vei Litia", "10.00", "Litia"),
    ("Send money to Mere Tawake", None, "Mere Tawake"),
    ("Vakauta e 20 na dola vei Peni", "20.00", "Peni"),
])
def test_transfer_amount_and_recipient(text, amount, recipient):
    e = ent(text)
    assert e.amount.get("value") == amount and e.recipient == recipient and e.transaction_type == "transfer"


def test_recipient_ignores_pronouns_and_verbs():
    assert ent("Vakaraitaka vei au na noqu veisausaumi").recipient is None       # vei au = to me
    assert ent("I want to send money").recipient is None


@pytest.mark.parametrize("text,biller,category", [
    ("Au via pay taka na noqu EFL bill", "EFL", None), ("Pay my EFL bill", "EFL", None),
    ("Au via sauma na noqu bili ni livaliva", None, "electricity"), ("Au via sauma na bili ni wai", None, "water"),
    ("Pay my Vodafone bill", "VODAFONE", None),
])
def test_billers_are_kept_as_written(text, biller, category):
    e = ent(text)
    assert e.biller == biller and e.transaction_type == "bill_payment"
    if category:
        assert e.bill_category == category


def test_counts_remaining_balance_and_dates():
    assert ent("Show taka na noqu last five transactions").transaction_count == 5
    assert ent("E rawa niu sauma na noqu bili ni EFL ka vo tiko e $1000?").remaining_balance == "1000.00"
    assert ent("Vakaraitaka na noqu veisausaumi ena vula sa oti").date_range == {
        "start_date": "2026-10-01", "end_date": "2026-10-31", "label": "last month"}
    assert ent("Show transactions from last Tuesday").date_range["start_date"] == "2026-11-17"
    assert ent("Raica na noqu sausaumi ena siga Vakarauwai").date_range["start_date"] == "2026-11-14"
    assert ent("Au via raica na noqu veisausaumi nanoa").date_range["label"] == "yesterday"
    assert ent("veisausaumi ena vula o Janueri").date_range["start_date"] == "2026-01-01"


def test_short_follow_up_amount_uses_the_pending_question():
    assert ent("tini na dola").amount["value"] == "10.00"                      # unit given: always money
    assert ent("50").amount["status"] == "none"                                # bare number, no context
    assert ent("50", pending_amount_question=True).amount["value"] == "50.00"


def test_agent_view_is_compact_and_flags_unclear_amounts():
    assert ent("Au via vakauta e lima na dola vei Jone").for_agent()["amount"] == {
        "status": "unique", "value": "5.00", "customer_wrote": "lima na dola"}
    unclear = ent("Au via vakauta e lima se tini na dola vei Mere").for_agent()["amount"]
    assert unclear["status"] == "ambiguous" and unclear["candidates"] == ["5.00", "10.00"]
    assert ent("Jone Ratu").for_agent() == {}


@pytest.mark.parametrize("text,cancel,other", [
    ("Cancel that", True, None), ("Kua, bokoca", True, None), ("Cancel taka mada", True, None),
    ("Show me Jone's account balance", False, "Jone"), ("Vakaraitaka na ilavo e tiko ena akaude nei Jone", False, "Jone"),
    ("Show taka na balance nei Jone", False, "Jone"), ("Show my account balance", False, None),
    ("How much have I sent to Jone Ratu this month?", False, None), ("Au via vakauta e $20 vei Mere", False, None),
])
def test_cancel_requests_and_other_peoples_accounts_are_flagged(text, cancel, other):
    e = ent(text)
    assert e.cancel_request is cancel and e.other_person == other
