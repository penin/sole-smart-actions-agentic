"""Mock Sole backend: money, isolation, fees, drafts, confirmation, simulated authorisation and execution."""

import threading

import pytest

from sole_smart_actions.mock_sole import CustomerContext, MockSoleBank, SoleError
from sole_smart_actions.mock_sole.money import AmountError, fmt, to_cents

A = CustomerContext("CUST-001", "s1")
B = CustomerContext("CUST-002", "s2")


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def bank(clock):
    return MockSoleBank(clock=clock)


def test_money_is_integer_cents():
    assert to_cents("50") == 5000 and to_cents("$1,250.75") == 125075 and to_cents(50) == 5000
    assert to_cents("0.1") + to_cents("0.2") == to_cents("0.3")
    assert fmt(5025) == "50.25" and fmt(-5) == "-0.05"
    for bad in ["-1", "abc", "1.234", "NaN", True]:
        with pytest.raises(AmountError):
            to_cents(bad)


def test_balance_is_available_after_holds(bank):
    b = bank.available_balance(A)
    assert (b["available_balance"], b["wallet_balance"], b["pending_holds"], b["currency"]) == ("1250.75", "1280.75", "30.00", "FJD")


def test_contact_search_is_customer_scoped_and_never_picks_for_you(bank):
    jones = bank.search_contacts(A, "Jone")
    assert [j["name"] for j in jones] == ["Jone Waqainabete", "Jone Ratu"]
    assert [j["contact_id"] for j in bank.search_contacts(B, "Jone")] == ["CON-201"]
    assert bank.search_contacts(A, "Mere")[0]["contact_id"] == "CON-103"
    assert bank.search_contacts(A, "Ana") == []
    assert "mobile" not in jones[0]                 # minimal disclosure: last 4 digits only


def test_cross_customer_ids_look_missing(bank):
    with pytest.raises(SoleError) as e:
        bank.prepare_transfer(B, "c", "CON-103", "10", "BKT-201")      # Mere belongs to CUST-001
    assert e.value.code == "CONTACT_NOT_FOUND"
    d = bank.prepare_transfer(A, "c", "CON-103", "10", "BKT-101")
    for call in (lambda: bank.get_draft(B, d["draft_id"]), lambda: bank.cancel_draft(B, d["draft_id"]),
                 lambda: bank.confirm_draft(B, d["draft_id"], 1)):
        with pytest.raises(SoleError) as e:
            call()
        assert e.value.code == "DRAFT_NOT_FOUND"
    with pytest.raises(SoleError):
        bank.available_balance(CustomerContext("CUST-999"))


def test_billers_bills_and_registration(bank):
    assert [b["biller_id"] for b in bank.registered_billers(A)] == ["EFL", "WAF", "VODAFONE", "FHUT"]
    assert [b["biller_id"] for b in bank.registered_billers(A, "electricity")] == ["EFL"]
    bill = bank.outstanding_bill(A, "efl")
    assert (bill["amount"], bill["due_date"], bill["bill_id"]) == ("86.40", "2026-11-28", "BILL-EFL-2611")
    assert bank.outstanding_bill(A, "VODAFONE")["has_outstanding_bill"] is False
    with pytest.raises(SoleError) as e:
        bank.outstanding_bill(A, "DIGICEL")
    assert e.value.code == "BILLER_NOT_REGISTERED"


def test_fees_and_payment_impact(bank):
    assert bank.transaction_fee(A, "transfer", "50")["fee"] == "0.25"
    impact = bank.payment_impact(A, "bill_payment", "86.40", "100")
    assert impact["total_debit"] == "86.40" and impact["remaining_balance"] == "1164.35"
    assert impact["meets_minimum_remaining_balance"] is True
    t = bank.payment_impact(A, "transfer", "1200", "100")
    assert t["total_debit"] == "1200.25" and t["meets_minimum_remaining_balance"] is False


def test_history_and_deterministic_summary(bank):
    s = bank.summarize(A, contact_id="CON-102", transaction_type="transfer", start_date="2026-11-01", end_date="2026-11-20")
    assert (s["count"], s["total_sent_or_spent"], s["total_fees"]) == (2, "65.00", "0.50")
    tue = bank.recent_transactions(A, start_date="2026-11-17", end_date="2026-11-17")
    assert tue["matching"] == 3
    elec = bank.summarize(A, category="electricity", start_date="2026-11-17", end_date="2026-11-17")
    assert elec["total_sent_or_spent"] == "20.00"
    with pytest.raises(SoleError):
        bank.recent_transactions(A, max_results=500)
    with pytest.raises(SoleError):
        bank.recent_transactions(A, start_date="17/11/2026")


def test_insufficient_funds_and_limits_give_no_draft(bank):
    for amount, code in [("10000", "LIMIT_EXCEEDED"), ("1250.60", "LIMIT_EXCEEDED"), ("0", "INVALID_AMOUNT")]:
        with pytest.raises(SoleError) as e:
            bank.prepare_transfer(A, "c", "CON-103", amount)
        assert e.value.code == code
    with pytest.raises(SoleError) as e:
        bank.prepare_transfer(B, "c", "CON-202", "400", "BKT-201")              # within limit, above balance
    assert e.value.code == "INSUFFICIENT_ELIGIBLE_FUNDS"         # not even by combining eligible buckets
    assert bank.drafts == {}


def test_full_flow_confirm_pin_execute_once(bank):
    d = bank.prepare_transfer(A, "conv", "CON-103", "50", "BKT-101")
    assert (d["amount"], d["fee"], d["total"], d["recipient_name"]) == ("50.00", "0.25", "50.25", "Mere Tawake")
    with pytest.raises(SoleError) as e:
        bank.authorize_and_execute(A, d["draft_id"], "2468")         # not confirmed yet
    assert e.value.code == "CONFIRMATION_REQUIRED"
    bank.confirm_draft(A, d["draft_id"], d["version"])
    with pytest.raises(SoleError) as e:
        bank.authorize_and_execute(A, d["draft_id"], "0000")
    assert e.value.code == "AUTHORIZATION_FAILED"
    r = bank.authorize_and_execute(A, d["draft_id"], "2468")
    assert r["total"] == "50.25" and r["new_available_balance"] == "1200.50" and r["simulated"]
    again = bank.authorize_and_execute(A, d["draft_id"], "2468")
    assert again["duplicate_request"] and again["transaction_id"] == r["transaction_id"]
    assert bank.available_balance(A)["available_balance"] == "1200.50" and len(bank.executions) == 1


def test_concurrent_authorisation_debits_once(bank):
    d = bank.prepare_transfer(A, "conv", "CON-103", "50", "BKT-101")
    bank.confirm_draft(A, d["draft_id"], 1)
    results = []
    threads = [threading.Thread(target=lambda: results.append(bank.authorize_and_execute(A, d["draft_id"], "2468")))
               for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(bank.executions) == 1 and len({r["transaction_id"] for r in results}) == 1
    assert bank.available_balance(A)["available_balance"] == "1200.50"


def test_new_draft_supersedes_old_one_in_the_same_conversation(bank):
    first = bank.prepare_transfer(A, "conv", "CON-103", "50", "BKT-101")
    bank.confirm_draft(A, first["draft_id"], 1)
    second = bank.prepare_transfer(A, "conv", "CON-103", "75", "BKT-101")
    assert bank.get_draft(A, first["draft_id"])["status"] == "superseded"
    with pytest.raises(SoleError):
        bank.authorize_and_execute(A, first["draft_id"], "2468")
    assert second["total"] == "75.25" and bank.executions == []
    other = bank.prepare_transfer(A, "other-conv", "CON-104", "5", "BKT-101")
    assert bank.get_draft(A, second["draft_id"])["status"] == "prepared" and other["status"] == "prepared"


def test_expired_and_cancelled_drafts_cannot_execute(bank, clock):
    d = bank.prepare_transfer(A, "c", "CON-103", "50", "BKT-101")
    bank.confirm_draft(A, d["draft_id"], 1)
    clock.t += 601
    assert bank.get_draft(A, d["draft_id"])["status"] == "expired"
    with pytest.raises(SoleError):
        bank.authorize_and_execute(A, d["draft_id"], "2468")
    e = bank.prepare_transfer(A, "c2", "CON-103", "20", "BKT-101")
    assert bank.cancel_draft(A, e["draft_id"])["status"] == "cancelled"
    with pytest.raises(SoleError):
        bank.confirm_draft(A, e["draft_id"], 1)
    assert bank.executions == []


def test_confirmation_is_bound_to_the_draft_version(bank):
    d = bank.prepare_transfer(A, "c", "CON-103", "50", "BKT-101")
    with pytest.raises(SoleError) as e:
        bank.confirm_draft(A, d["draft_id"], 2)
    assert e.value.code == "DRAFT_CHANGED"


def test_bill_payment_uses_the_outstanding_amount_and_marks_it_paid(bank):
    d = bank.prepare_bill_payment(A, "c", "EFL", None, "BKT-101")
    assert (d["amount"], d["fee"], d["recipient_name"], d["bill_id"]) == ("86.40", "0.00", "Energy Fiji Limited (EFL)", "BILL-EFL-2611")
    bank.confirm_draft(A, d["draft_id"], 1)
    bank.authorize_and_execute(A, d["draft_id"], "2468")
    assert bank.outstanding_bill(A, "EFL")["has_outstanding_bill"] is False
    with pytest.raises(SoleError) as e:
        bank.prepare_bill_payment(A, "c", "DIGICEL", "10")
    assert e.value.code == "BILLER_NOT_REGISTERED"


def test_reset_restores_known_state(bank):
    d = bank.prepare_transfer(A, "c", "CON-103", "50", "BKT-101")
    bank.confirm_draft(A, d["draft_id"], 1)
    bank.authorize_and_execute(A, d["draft_id"], "2468")
    bank.reset()
    assert bank.available_balance(A)["available_balance"] == "1250.75" and bank.drafts == {} and bank.executions == []
