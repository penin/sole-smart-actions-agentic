"""The Sole banking tools offered to the agent, plus the final ``respond`` tool (structured output).

Inputs are validated by pydantic models (unknown fields rejected); outputs come from the mock Sole services and are
kept compact. Preparation tools validate balance, fees and limits themselves, so the model does not have to call
balance and fee tools first. Nothing here executes a transaction.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from ...mock_sole.money import AmountError, fmt, to_cents
from .registry import Tool, ToolContext, ToolRegistry

DATE = r"^\d{4}-\d{2}-\d{2}$"
TxType = Literal["transfer", "bill_payment", "merchant_payment", "withdrawal", "deposit"]
Category = Literal["electricity", "water", "mobile", "groceries", "transport", "cash", "income"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _amount(v):
    if v is None:
        return v
    if isinstance(v, float):
        v = repr(v)
    try:
        return fmt(to_cents(v))
    except AmountError as exc:
        raise ValueError(str(exc)) from None


Amount = Annotated[str, BeforeValidator(_amount)]


class SearchContacts(Strict):
    search_term: str = Field(..., min_length=1, max_length=60, description="Name or part of a name")


class NoArgs(Strict):
    pass


class TransactionFee(Strict):
    transaction_type: Literal["transfer", "bill_payment"]
    amount: Amount = Field(..., description="Amount in FJD, e.g. '50.00'")


class TxFilters(Strict):
    start_date: str | None = Field(None, pattern=DATE, description="YYYY-MM-DD, inclusive")
    end_date: str | None = Field(None, pattern=DATE, description="YYYY-MM-DD, inclusive")
    transaction_type: TxType | None = None
    contact_id: str | None = Field(None, max_length=20, description="From search_contacts")
    biller_id: str | None = Field(None, max_length=20, description="From get_registered_billers, e.g. EFL")
    category: Category | None = None


class RecentTransactions(TxFilters):
    max_results: int = Field(10, ge=1, le=50)


class SummarizeTransactions(TxFilters):
    direction: Literal["debit", "credit"] | None = None


class RegisteredBillers(Strict):
    search: str | None = Field(None, max_length=40, description="Optional name or category, e.g. 'electricity'")


class OutstandingBill(Strict):
    biller_id: str = Field(..., max_length=20, description="biller_id from get_registered_billers, e.g. EFL")


class PaymentImpact(Strict):
    transaction_type: Literal["transfer", "bill_payment"]
    amount: Amount
    minimum_remaining_balance: Amount | None = Field(None, description="Balance the customer wants left, FJD")


class PrepareTransfer(Strict):
    contact_id: str = Field(..., max_length=20, description="contact_id from search_contacts (never guess)")
    amount: Amount = Field(..., description="Amount in FJD, e.g. '50.00'")


class PrepareBillPayment(Strict):
    biller_id: str = Field(..., max_length=20)
    amount: Amount | None = Field(None, description="Omit to pay the outstanding bill amount")


RESPONSE_TYPES = ["MESSAGE", "CLARIFICATION_REQUIRED", "CONTACT_SELECTION_REQUIRED", "NAVIGATE_TO_TRANSFER_CONFIRMATION",
                  "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION", "SHOW_TRANSACTIONS", "SHOW_BALANCE", "UNSUPPORTED_REQUEST"]
AWAITING = ["amount", "recipient", "contact_selection", "biller", "approval_to_prepare", "date_range", "other"]


class Respond(Strict):
    response_type: Literal[tuple(RESPONSE_TYPES)]  # type: ignore[valid-type]
    message: str = Field(..., max_length=700, description="Short reply to the customer, in the response language")
    draft_id: str | None = Field(None, max_length=40, description="Required for NAVIGATE_TO_* (from prepare_*)")
    contact_ids: list[str] | None = Field(None, max_length=10, description="For CONTACT_SELECTION_REQUIRED")
    awaiting: Literal[tuple(AWAITING)] | None = Field(  # type: ignore[valid-type]
        None, description="What you are waiting for from the customer, if anything")
    intent: str | None = Field(None, max_length=30, description="Your reading of the request, e.g. TRANSFER_MONEY")
    pending_amount: Amount | None = Field(None, description="Amount the customer gave that is not used yet (FJD)")


# ---------------------------------------------------------------- handlers (state updates are deterministic)
def _conv(t: ToolContext):
    return t.conversation


def search_contacts(t: ToolContext, a: SearchContacts) -> dict:
    matches = t.bank.search_contacts(t.customer, a.search_term)
    c = _conv(t)
    if not matches:
        suggestions = t.bank.suggest_contacts(t.customer, a.search_term)
        if suggestions:
            # Possible matches only (misspelled or mis-transcribed name): never selected automatically, even if one.
            c.contact_candidates = [{"contact_id": m["contact_id"], "name": m["name"], "mobile_last4": m["mobile_last4"],
                                     "suggested": True} for m in suggestions]
            c.selected_contact = None
            return {"matches": [], "count": 0, "suggestions": suggestions, "suggestion_count": len(suggestions),
                    "note": "No contact matches exactly. These are POSSIBLE matches: respond with "
                            "CONTACT_SELECTION_REQUIRED so the customer chooses one or rejects them all; never pick one."}
    if len(matches) == 1:
        c.selected_contact = {"contact_id": matches[0]["contact_id"], "name": matches[0]["name"]}
        c.contact_candidates = []
    elif len(matches) > 1:
        c.contact_candidates = [{"contact_id": m["contact_id"], "name": m["name"], "mobile_last4": m["mobile_last4"]}
                                for m in matches]
        c.selected_contact = None
    return {"matches": matches, "count": len(matches),
            "note": "Several matches: ask the customer to choose; never pick one yourself." if len(matches) > 1 else None}


def get_available_balance(t, a) -> dict:
    return t.bank.available_balance(t.customer)


def get_transaction_fee(t, a: TransactionFee) -> dict:
    return t.bank.transaction_fee(t.customer, a.transaction_type, a.amount)


def get_recent_transactions(t, a: RecentTransactions) -> dict:
    return t.bank.recent_transactions(t.customer, **a.model_dump(exclude_none=True))


def get_registered_billers(t, a: RegisteredBillers) -> dict:
    billers = t.bank.registered_billers(t.customer, a.search)
    return {"billers": billers, "count": len(billers)}


def get_outstanding_bill(t, a: OutstandingBill) -> dict:
    out = t.bank.outstanding_bill(t.customer, a.biller_id)
    _conv(t).biller_id = out["biller_id"]
    return out


def calculate_payment_impact(t, a: PaymentImpact) -> dict:
    return t.bank.payment_impact(t.customer, a.transaction_type, a.amount, a.minimum_remaining_balance)


def summarize_transactions(t, a: SummarizeTransactions) -> dict:
    return t.bank.summarize(t.customer, **a.model_dump(exclude_none=True))


def prepare_transfer(t, a: PrepareTransfer) -> dict:
    c = _conv(t)
    d = t.bank.prepare_transfer(t.customer, c.conversation_id, a.contact_id, a.amount)
    c.set_draft(d)
    c.amount = d["amount"]
    c.selected_contact = {"contact_id": d["recipient_id"], "name": d["recipient_name"]}
    c.contact_candidates = []
    return {**d, "note": "Draft only: nothing has been sent. The customer must confirm on the secure screen."}


def prepare_bill_payment(t, a: PrepareBillPayment) -> dict:
    c = _conv(t)
    d = t.bank.prepare_bill_payment(t.customer, c.conversation_id, a.biller_id, a.amount)
    c.set_draft(d)
    c.biller_id = d["recipient_id"]
    return {**d, "note": "Draft only: nothing has been paid. The customer must confirm on the secure screen."}


def cancel_pending_draft(t, a) -> dict:
    c = _conv(t)
    cancelled = t.bank.cancel_conversation_drafts(t.customer, c.conversation_id)
    c.clear_task()
    return {"cancelled_drafts": len(cancelled), "message": "Nothing was sent or paid." if cancelled else
            "There was no pending transaction to cancel."}


def build_registry() -> ToolRegistry:
    r = ToolRegistry()
    for name, desc, model, fn, cat in [
        ("search_contacts", "Find the customer's saved contacts by name. Returns contact_ids. If several match, ask "
         "the customer which one; never choose.", SearchContacts, search_contacts, "read"),
        ("get_available_balance", "The customer's authoritative available balance.", NoArgs, get_available_balance, "read"),
        ("get_transaction_fee", "Backend fee for a transfer or bill payment amount.", TransactionFee, get_transaction_fee, "read"),
        ("get_recent_transactions", "The customer's transactions, newest first, with optional filters (dates are "
         "inclusive YYYY-MM-DD).", RecentTransactions, get_recent_transactions, "read"),
        ("get_registered_billers", "Billers registered on the customer's account (optional search).", RegisteredBillers,
         get_registered_billers, "read"),
        ("get_outstanding_bill", "Outstanding bill (amount, due date) for a registered biller.", OutstandingBill,
         get_outstanding_bill, "read"),
        ("calculate_payment_impact", "Deterministic affordability check: fee, total debit, remaining balance, whether "
         "funds suffice and whether a minimum remaining balance is kept. Does not prepare anything.", PaymentImpact,
         calculate_payment_impact, "read"),
        ("summarize_transactions", "Deterministic totals (count, total sent/spent, fees, received) for filtered "
         "transactions. Use instead of adding numbers yourself.", SummarizeTransactions, summarize_transactions, "read"),
        ("prepare_transfer", "Validate and prepare a transfer DRAFT (recipient, amount, fee, funds, limits). Never sends "
         "money; the customer confirms on a secure screen.", PrepareTransfer, prepare_transfer, "prepare"),
        ("prepare_bill_payment", "Validate and prepare a bill payment DRAFT for a registered biller (omit amount to pay "
         "the outstanding bill). Never pays.", PrepareBillPayment, prepare_bill_payment, "prepare"),
        ("cancel_pending_draft", "Cancel the pending transaction draft in this conversation.", NoArgs,
         cancel_pending_draft, "state"),
    ]:
        r.register(Tool(name, desc, model, fn, cat))
    r.register(Tool("respond", "Final step of every turn: the structured reply to the customer.", Respond,
                    lambda t, a: {}, "final"))
    return r
