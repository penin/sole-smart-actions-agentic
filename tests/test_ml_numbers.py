"""Deterministic money / number normalisation for English, iTaukei and mixed input."""

import pytest

from sole_smart_actions.multilingual.numbers import (find_mentions, remaining_balance, resolve_amount,
                                                     transaction_count)


@pytest.mark.parametrize("text,value", [
    # iTaukei numerals (forms attested in the Fijian/Mixed workbooks)
    ("dua na dola", "1.00"), ("rua na dola", "2.00"), ("tolu na dola", "3.00"), ("va na dola", "4.00"),
    ("lima na dola", "5.00"), ("tini na dola", "10.00"), ("ruasagavulu na dola", "20.00"),
    ("limasagavulu na dola", "50.00"), ("dua na drau na dola", "100.00"), ("rua na drau na dola", "200.00"),
    ("Au via vakauta e lima na dola vei Jone", "5.00"), ("Vukei au meu sauma na bili ni wai e vitu na dola", "7.00"),
    # compound forms (standard conventions; pending fluent-speaker review)
    ("tini ka lima na dola", "15.00"), ("tinikalima na dola", "15.00"), ("ruasagavulu ka lima na dola", "25.00"),
    ("rua sagavulu na dola", "20.00"), ("rua na drau ka limasagavulu na dola", "250.00"),
    ("dua na udolu na dola", "1000.00"), ("dua na udolu rua na drau na dola", "1200.00"),
    # spelling variants of the unit
    ("e tini na doller", "10.00"), ("e lima na dolla", "5.00"), ("e ruasagavulu na dollars", "20.00"),
    # digits
    ("Send $50 to Jone", "50.00"), ("$25.50", "25.50"), ("1,000 dollars", "1000.00"), ("FJD 20", "20.00"),
    ("20fjd", "20.00"), ("send me 20", "20.00"), ("50", "50.00"),
    # English words, mixed
    ("send twenty-five dollars", "25.00"), ("a hundred dollars", "100.00"), ("one hundred and five dollars", "105.00"),
    ("Au via vakauta e twenty dollars vei Mere", "20.00"), ("five dollars", "5.00"),
    # cents
    ("lima na dola ka limasagavulu na sede", "5.50"), ("five dollars and fifty cents", "5.50"),
    ("limasagavulu na sede", "0.50"),
])
def test_amounts(text, value):
    r = resolve_amount(text)
    assert r.status == "unique" and r.value == value, (r.status, r.value, r.reason)


@pytest.mark.parametrize("text,status", [
    ("Send 20 or 30 to Jone", "ambiguous"), ("lima se tini na dola", "ambiguous"),
    ("send $20 and $30 to Mere", "ambiguous"),
    ("send 5o to Jone", "malformed"), ("$20.505", "malformed"), ("1,00 dollars", "malformed"),
    ("rua tolu na dola", "malformed"), ("$0", "malformed"),
    ("sa vo tiko e vica na dola", "question"), ("How much have I sent this month?", "question"),
    ("The second one", "none"), ("Jone Ratu", "none"), ("Au sa kunea e rua na Jone", "none"), ("dua na bili", "none"),
])
def test_ambiguous_malformed_or_absent_amounts_are_reported_not_guessed(text, status):
    assert resolve_amount(text).status == status


def test_counts_dates_and_quantities_are_not_amounts():
    assert transaction_count(find_mentions("Show taka vei au na noqu last five transactions")) == 5
    assert transaction_count(find_mentions("Vakaraitaka na lima na veisausaumi")) == 5
    assert resolve_amount("Show my last five transactions").status == "none"
    assert resolve_amount("Send 50 to Jone on 15 June").value == "50.00"        # 15 June is a date
    assert [m.kind for m in find_mentions("transactions in 2026")] == ["date"]
    assert [m.kind for m in find_mentions("Au sa kunea e rua na Jone")] == ["quantity"]


def test_a_balance_to_keep_is_not_the_transaction_amount():
    for text in ("Can I pay my EFL bill and still have $100 left?", "E rawa niu sauma na bili ni EFL ka vo tiko e $100?"):
        ms = find_mentions(text)
        assert remaining_balance(ms) == "100.00" and resolve_amount(text).status == "none"
    r = resolve_amount("send 20 to Jone and keep 1000")
    assert r.status == "unique" and r.value == "20.00"


def test_bare_numbers_count_only_in_a_transaction_context():
    assert resolve_amount("50", transaction_context=False).status == "none"
    assert resolve_amount("vakauta e lima vei Jone").value == "5.00"


def test_original_wording_is_kept_and_cents_are_integers():
    r = resolve_amount("Au via vakauta e dua na drau na dola vei Peni")
    assert r.source_text == "dua na drau na dola" and r.cents == 10000
