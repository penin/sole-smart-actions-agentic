"""Mock Sole backend: deterministic, customer-scoped banking services over synthetic data.

Every method takes a ``CustomerContext`` that the backend creates from the authenticated session. The language model
never supplies a customer identifier. Money is handled in integer cents. Drafts are prepared here and can only be
executed after (1) confirmation of an unchanged draft version and (2) simulated PIN authorisation; execution is
atomic and happens at most once per draft. The interface mirrors what a real Sole API adapter would provide.
"""

from __future__ import annotations

import datetime as dt
import itertools
import threading
import time
import uuid
from dataclasses import dataclass, field

import yaml

from ..config import resolve
from .money import CURRENCY, AmountError, fmt, money, to_cents
from .seed import BILLERS, build_seed

TRANSFER, BILL_PAYMENT = "transfer", "bill_payment"
ACTIVE, CONFIRMED, EXECUTED, CANCELLED, SUPERSEDED, EXPIRED = (
    "prepared", "confirmed", "executed", "cancelled", "superseded", "expired")
MAX_RESULTS = 50


@dataclass(frozen=True)
class CustomerContext:
    """Created by the backend from the authenticated session; never from model output."""
    customer_id: str
    session_id: str = "session"


class SoleError(Exception):
    """A safe, customer-facing error with a stable code (no internal details)."""

    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details

    def to_dict(self) -> dict:
        return {"error": self.code, "message": self.message, **({"details": self.details} if self.details else {})}


@dataclass
class Draft:
    id: str
    customer_id: str
    conversation_id: str
    kind: str
    amount: int
    fee: int
    recipient: dict            # {"type": "contact"|"biller", "id": ..., "name": ..., ...}
    created_at: float
    expires_at: float
    version: int = 1
    status: str = ACTIVE
    confirmed_version: int | None = None
    receipt: dict | None = None
    bill_id: str | None = None
    history: list = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.amount + self.fee

    def public(self) -> dict:
        r = self.recipient
        return {"draft_id": self.id, "type": self.kind, "status": self.status, "version": self.version,
                "recipient_type": r["type"], "recipient_id": r["id"], "recipient_name": r["name"],
                **({"account_ref": r["account_ref"]} if r.get("account_ref") else {}),
                **({"bill_id": self.bill_id} if self.bill_id else {}),
                "amount": fmt(self.amount), "fee": fmt(self.fee), "total": fmt(self.total), "currency": CURRENCY,
                "expires_in_seconds": max(0, int(self.expires_at - time.time()))}


def load_bank_config() -> dict:
    return yaml.safe_load(resolve("config/mock_sole.yaml").read_text(encoding="utf-8"))


class MockSoleBank:
    def __init__(self, config: dict | None = None, clock=time.time):
        self.cfg = config or load_bank_config()
        self.clock = clock
        self.today = dt.date.fromisoformat(self.cfg["business_date"])
        self.fees = {k: to_cents(v) for k, v in self.cfg["fees"].items()}
        self.limits = {k: to_cents(v) for k, v in self.cfg["limits"].items()}
        self.ttl = int(self.cfg.get("draft_ttl_seconds", 600))
        self._lock = threading.RLock()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        with self._lock:
            self.data = build_seed()
            for c in self.data.values():
                c["wallet"] = to_cents(c.pop("wallet_balance"))
                c["holds_cents"] = to_cents(c.pop("holds"))
            self.drafts: dict[str, Draft] = {}
            self.executions: list[dict] = []          # ledger of executed drafts (audit)
            self._tx_counter = itertools.count(5001)

    def _customer(self, ctx: CustomerContext) -> dict:
        if not isinstance(ctx, CustomerContext) or ctx.customer_id not in self.data:
            raise SoleError("UNAUTHENTICATED", "No authenticated customer for this session.")
        c = self.data[ctx.customer_id]
        if c["profile"]["status"] != "active":
            raise SoleError("ACCOUNT_RESTRICTED", "This account cannot make transactions right now.")
        return c

    def customers(self) -> list[dict]:
        """For the demo's simulated login screen only."""
        return [{"customer_id": k, "name": v["profile"]["name"]} for k, v in self.data.items()]

    # ------------------------------------------------------------------ read-only services
    def profile(self, ctx) -> dict:
        c = self._customer(ctx)
        return {"name": c["profile"]["name"], "status": c["profile"]["status"]}

    def available_balance(self, ctx) -> dict:
        c = self._customer(ctx)
        available = c["wallet"] - c["holds_cents"]
        return {"available_balance": fmt(available), "wallet_balance": fmt(c["wallet"]),
                "pending_holds": fmt(c["holds_cents"]), "currency": CURRENCY, "status": c["profile"]["status"],
                "as_of": self.today.isoformat()}

    def _available(self, c) -> int:
        return c["wallet"] - c["holds_cents"]

    def search_contacts(self, ctx, term: str) -> list[dict]:
        c = self._customer(ctx)
        words = [w for w in str(term).lower().replace(",", " ").split() if w]
        if not words:
            raise SoleError("INVALID_INPUT", "Please give a name to search for.")
        hits = [k for k in c["contacts"] if all(w in k["name"].lower() for w in words)]
        return [{"contact_id": k["id"], "name": k["name"], "mobile_last4": k["mobile"][-4:]} for k in hits]

    def suggest_contacts(self, ctx, term: str, limit: int = 4) -> list[dict]:
        """Possible matches when nothing matches exactly ("Johnny" -> Jone ...). Only this customer's contacts; the
        caller must let the customer choose (suggestions are never selected automatically)."""
        from .contact_matching import suggest
        c = self._customer(ctx)
        out = []
        for s in suggest(term, c["contacts"], limit=limit):
            k = s["contact"]
            out.append({"contact_id": k["id"], "name": k["name"], "mobile_last4": k["mobile"][-4:], "match": "suggested",
                        "match_score": s["score"], "match_rule": s["rule"], "matched": s["matched"]})
        return out

    def _contact(self, c, contact_id) -> dict:
        found = next((k for k in c["contacts"] if k["id"] == contact_id), None)
        if found is None:      # unknown OR belongs to another customer: same answer (no disclosure)
            raise SoleError("CONTACT_NOT_FOUND", "That contact is not in your saved contacts.")
        return found

    def registered_billers(self, ctx, search: str | None = None) -> list[dict]:
        c = self._customer(ctx)
        out = []
        for r in c["registered_billers"]:
            info = BILLERS[r["biller"]]
            hay = f"{r['biller']} {info['name']} {info['category']}".lower()
            if search and not all(w in hay for w in str(search).lower().split()):
                continue
            out.append({"biller_id": r["biller"], "name": info["name"], "category": info["category"],
                        "account_ref_last4": r["account_ref"][-4:]})
        return out

    def _registered(self, c, biller_id: str) -> dict:
        bid = str(biller_id).upper()
        reg = next((r for r in c["registered_billers"] if r["biller"] == bid), None)
        if reg is None:
            raise SoleError("BILLER_NOT_REGISTERED", "That biller is not registered on your account.",
                            biller_id=bid if bid in BILLERS else None)
        return reg

    def outstanding_bill(self, ctx, biller_id: str) -> dict:
        c = self._customer(ctx)
        reg = self._registered(c, biller_id)
        bill = next((b for b in c["bills"] if b["biller"] == reg["biller"] and b["status"] == "outstanding"), None)
        base = {"biller_id": reg["biller"], "biller_name": BILLERS[reg["biller"]]["name"]}
        if bill is None:
            return {**base, "has_outstanding_bill": False}
        return {**base, "has_outstanding_bill": True, "bill_id": bill["id"], "amount": bill["amount"],
                "currency": CURRENCY, "due_date": bill["due_date"]}

    def fee(self, kind: str, amount_cents: int) -> int:
        if kind not in self.fees:
            raise SoleError("INVALID_INPUT", f"Unknown transaction type '{kind}'.")
        if amount_cents <= 0:
            raise SoleError("INVALID_AMOUNT", "The amount must be greater than zero.")
        return self.fees[kind]

    def transaction_fee(self, ctx, kind: str, amount) -> dict:
        self._customer(ctx)
        cents = self._amount(amount)
        return {"transaction_type": kind, "amount": fmt(cents), "fee": fmt(self.fee(kind, cents)), "currency": CURRENCY,
                "fee_note": "illustrative mock fee schedule"}

    @staticmethod
    def _amount(amount) -> int:
        try:
            cents = to_cents(amount)
        except AmountError as exc:
            raise SoleError("INVALID_AMOUNT", str(exc)) from None
        if cents <= 0:
            raise SoleError("INVALID_AMOUNT", "The amount must be greater than zero.")
        return cents

    def _date(self, value, name) -> dt.date | None:
        if value in (None, ""):
            return None
        try:
            return dt.date.fromisoformat(str(value))
        except ValueError:
            raise SoleError("INVALID_INPUT", f"{name} must be a date in YYYY-MM-DD format.") from None

    def _filter(self, c, start_date=None, end_date=None, transaction_type=None, contact_id=None, biller_id=None,
                category=None, direction=None):
        start, end = self._date(start_date, "start_date"), self._date(end_date, "end_date")
        if start and end and start > end:
            raise SoleError("INVALID_INPUT", "start_date is after end_date.")
        if end and end > self.today:
            end = self.today
        if contact_id:
            self._contact(c, contact_id)
        rows = []
        for t in c["transactions"]:
            d = dt.date.fromisoformat(t["date"])
            if (start and d < start) or (end and d > end):
                continue
            if transaction_type and t["type"] != transaction_type:
                continue
            if contact_id and t["contact_id"] != contact_id:
                continue
            if biller_id and (t["biller"] or "") != str(biller_id).upper():
                continue
            if category and (t["category"] or "") != category:
                continue
            if direction and t["direction"] != direction:
                continue
            rows.append(t)
        return sorted(rows, key=lambda t: (t["date"], t["id"]), reverse=True)

    def _public_tx(self, c, t) -> dict:
        out = {"transaction_id": t["id"], "date": t["date"], "type": t["type"], "direction": t["direction"],
               "amount": t["amount"], "fee": t["fee"], "currency": CURRENCY, "description": t["description"]}
        if t["contact_id"]:
            out["contact_name"] = self._contact(c, t["contact_id"])["name"]
        if t["biller"]:
            out["biller_id"] = t["biller"]
        if t["category"]:
            out["category"] = t["category"]
        return out

    def recent_transactions(self, ctx, max_results: int = 10, **filters) -> dict:
        c = self._customer(ctx)
        if not 1 <= int(max_results) <= MAX_RESULTS:
            raise SoleError("INVALID_INPUT", f"max_results must be between 1 and {MAX_RESULTS}.")
        rows = self._filter(c, **filters)
        return {"transactions": [self._public_tx(c, t) for t in rows[: int(max_results)]],
                "returned": min(len(rows), int(max_results)), "matching": len(rows), "currency": CURRENCY}

    def summarize(self, ctx, **filters) -> dict:
        """Deterministic totals: count, total amount and total fees of matching transactions."""
        c = self._customer(ctx)
        rows = self._filter(c, **filters)
        debit = [t for t in rows if t["direction"] == "debit"]
        credit = [t for t in rows if t["direction"] == "credit"]
        total_debit = sum(to_cents(t["amount"]) for t in debit)
        fees = sum(to_cents(t["fee"]) for t in debit)
        return {"filters": {k: v for k, v in filters.items() if v not in (None, "")}, "count": len(rows),
                "total_sent_or_spent": fmt(total_debit), "total_fees": fmt(fees),
                "total_including_fees": fmt(total_debit + fees),
                "total_received": fmt(sum(to_cents(t["amount"]) for t in credit)), "currency": CURRENCY,
                "transaction_ids": [t["id"] for t in rows][:MAX_RESULTS]}

    def payment_impact(self, ctx, kind: str, amount, minimum_remaining_balance=None) -> dict:
        c = self._customer(ctx)
        cents = self._amount(amount)
        fee = self.fee(kind, cents)
        available = self._available(c)
        remaining = available - cents - fee
        out = {"transaction_type": kind, "amount": fmt(cents), "fee": fmt(fee), "total_debit": fmt(cents + fee),
               "available_balance": fmt(available), "remaining_balance": fmt(remaining), "currency": CURRENCY,
               "sufficient_funds": remaining >= 0, "within_limit": cents <= self._limit_for(kind)}
        if minimum_remaining_balance not in (None, ""):
            floor = to_cents(minimum_remaining_balance)
            out["minimum_remaining_balance"] = fmt(floor)
            out["meets_minimum_remaining_balance"] = remaining >= floor
        return out

    def _limit_for(self, kind):
        return self.limits["per_transfer"] if kind == TRANSFER else self.limits["per_bill_payment"]

    # ------------------------------------------------------------------ drafts (never executed here)
    def _expire_and_supersede(self, ctx, conversation_id):
        now = self.clock()
        for d in self.drafts.values():
            if d.status in (ACTIVE, CONFIRMED) and d.expires_at <= now:
                d.status = EXPIRED
            if (d.customer_id == ctx.customer_id and d.conversation_id == conversation_id
                    and d.status in (ACTIVE, CONFIRMED)):
                d.status = SUPERSEDED          # one live draft per conversation: a new one replaces the old

    def _check_funds_and_limits(self, c, kind, cents, fee):
        if cents > self._limit_for(kind):
            raise SoleError("LIMIT_EXCEEDED", f"The amount is above your per-transaction limit of "
                            f"{fmt(self._limit_for(kind))} {CURRENCY}.", limit=fmt(self._limit_for(kind)))
        if kind == TRANSFER:
            today = self.today.isoformat()
            sent_today = sum(to_cents(t["amount"]) for t in c["transactions"]
                             if t["type"] == TRANSFER and t["date"] == today)
            if sent_today + cents > self.limits["daily_transfers"]:
                raise SoleError("LIMIT_EXCEEDED", "This transfer would exceed your daily transfer limit of "
                                f"{fmt(self.limits['daily_transfers'])} {CURRENCY}.",
                                remaining_today=fmt(max(0, self.limits["daily_transfers"] - sent_today)))
        available = self._available(c)
        if cents + fee > available:
            raise SoleError("INSUFFICIENT_FUNDS", "Your available balance is not enough for this amount plus the fee.",
                            available_balance=fmt(available), required=fmt(cents + fee))

    def prepare_transfer(self, ctx, conversation_id: str, contact_id: str, amount) -> dict:
        with self._lock:
            c = self._customer(ctx)
            contact = self._contact(c, contact_id)
            cents = self._amount(amount)
            fee = self.fee(TRANSFER, cents)
            self._check_funds_and_limits(c, TRANSFER, cents, fee)
            self._expire_and_supersede(ctx, conversation_id)
            now = self.clock()
            d = Draft(id=f"DRF-{uuid.uuid4().hex[:10].upper()}", customer_id=ctx.customer_id,
                      conversation_id=conversation_id, kind=TRANSFER, amount=cents, fee=fee,
                      recipient={"type": "contact", "id": contact["id"], "name": contact["name"],
                                 "mobile_last4": contact["mobile"][-4:]},
                      created_at=now, expires_at=now + self.ttl)
            self.drafts[d.id] = d
            return d.public()

    def prepare_bill_payment(self, ctx, conversation_id: str, biller_id: str, amount=None) -> dict:
        with self._lock:
            c = self._customer(ctx)
            reg = self._registered(c, biller_id)
            bill = next((b for b in c["bills"] if b["biller"] == reg["biller"] and b["status"] == "outstanding"), None)
            if amount in (None, ""):
                if bill is None:
                    raise SoleError("AMOUNT_REQUIRED", "There is no outstanding bill; please give an amount to pay.")
                cents = to_cents(bill["amount"])
            else:
                cents = self._amount(amount)
            fee = self.fee(BILL_PAYMENT, cents)
            self._check_funds_and_limits(c, BILL_PAYMENT, cents, fee)
            self._expire_and_supersede(ctx, conversation_id)
            now = self.clock()
            d = Draft(id=f"DRF-{uuid.uuid4().hex[:10].upper()}", customer_id=ctx.customer_id,
                      conversation_id=conversation_id, kind=BILL_PAYMENT, amount=cents, fee=fee,
                      recipient={"type": "biller", "id": reg["biller"], "name": BILLERS[reg["biller"]]["name"],
                                 "account_ref": reg["account_ref"]},
                      created_at=now, expires_at=now + self.ttl, bill_id=bill["id"] if bill else None)
            self.drafts[d.id] = d
            return d.public()

    def _owned_draft(self, ctx, draft_id) -> Draft:
        self._customer(ctx)
        d = self.drafts.get(str(draft_id))
        if d is None or d.customer_id != ctx.customer_id:   # other customers' drafts look like missing ones
            raise SoleError("DRAFT_NOT_FOUND", "That transaction draft was not found.")
        if d.status in (ACTIVE, CONFIRMED) and d.expires_at <= self.clock():
            d.status = EXPIRED
        return d

    def get_draft(self, ctx, draft_id) -> dict:
        with self._lock:
            return self._owned_draft(ctx, draft_id).public()

    def cancel_draft(self, ctx, draft_id) -> dict:
        with self._lock:
            d = self._owned_draft(ctx, draft_id)
            if d.status == EXECUTED:
                raise SoleError("DRAFT_STATE", "This transaction has already been completed and cannot be cancelled.")
            if d.status in (ACTIVE, CONFIRMED):
                d.status = CANCELLED
            return d.public()

    def cancel_conversation_drafts(self, ctx, conversation_id) -> list[str]:
        with self._lock:
            out = []
            for d in self.drafts.values():
                if d.customer_id == ctx.customer_id and d.conversation_id == conversation_id and d.status in (ACTIVE, CONFIRMED):
                    d.status = CANCELLED
                    out.append(d.id)
            return out

    def confirm_draft(self, ctx, draft_id, version: int) -> dict:
        """The customer pressed Confirm on the screen showing exactly this draft version."""
        with self._lock:
            d = self._owned_draft(ctx, draft_id)
            if d.status not in (ACTIVE, CONFIRMED):
                raise SoleError("DRAFT_STATE", f"This draft is {d.status} and cannot be confirmed.")
            if int(version) != d.version:
                raise SoleError("DRAFT_CHANGED", "The details changed; please review the updated confirmation.")
            d.status, d.confirmed_version = CONFIRMED, d.version
            return {**d.public(), "next_step": "simulated_pin_authorization"}

    def authorize_and_execute(self, ctx, draft_id, simulated_pin: str) -> dict:
        """Simulated PIN check, then revalidation and atomic, idempotent execution (at most once per draft)."""
        with self._lock:
            d = self._owned_draft(ctx, draft_id)
            if d.status == EXECUTED:
                return {**d.receipt, "duplicate_request": True}       # idempotent: no second debit
            if d.status != CONFIRMED or d.confirmed_version != d.version:
                raise SoleError("CONFIRMATION_REQUIRED", "Please review and confirm the transaction first.")
            c = self._customer(ctx)
            if str(simulated_pin) != c["simulated_pin"]:
                raise SoleError("AUTHORIZATION_FAILED", "The simulated PIN was not accepted.")
            # Revalidate against current state (balance, limits, recipient) before moving money.
            if d.recipient["type"] == "contact":
                self._contact(c, d.recipient["id"])
            else:
                self._registered(c, d.recipient["id"])
            self._check_funds_and_limits(c, d.kind, d.amount, d.fee)
            tx_id = f"TX-{next(self._tx_counter)}"
            c["wallet"] -= d.total
            c["transactions"].append({
                "id": tx_id, "date": self.today.isoformat(), "type": d.kind, "amount": fmt(d.amount), "fee": fmt(d.fee),
                "direction": "debit", "description": ("Transfer to " if d.kind == TRANSFER else "") + d.recipient["name"],
                "contact_id": d.recipient["id"] if d.kind == TRANSFER else None,
                "biller": d.recipient["id"] if d.kind == BILL_PAYMENT else None,
                "category": BILLERS[d.recipient["id"]]["category"] if d.kind == BILL_PAYMENT else None})
            if d.bill_id:
                for b in c["bills"]:
                    if b["id"] == d.bill_id and to_cents(b["amount"]) <= d.amount:
                        b["status"] = "paid"
            d.status = EXECUTED
            d.receipt = {"receipt_id": f"RCPT-{tx_id}", "transaction_id": tx_id, "draft_id": d.id, "type": d.kind,
                         "recipient_name": d.recipient["name"], "amount": fmt(d.amount), "fee": fmt(d.fee),
                         "total": fmt(d.total), "currency": CURRENCY, "date": self.today.isoformat(),
                         "new_available_balance": fmt(self._available(c)), "simulated": True}
            self.executions.append({"draft_id": d.id, "transaction_id": tx_id, "customer_id": ctx.customer_id})
            return dict(d.receipt)
