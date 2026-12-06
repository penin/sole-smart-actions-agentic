"""Mock Sole backend: deterministic, customer-scoped, bucket-aware banking services over synthetic data.

Every method takes a ``CustomerContext`` that the backend creates from the authenticated session. The language model
never supplies a customer identifier. Money is handled in integer cents.

Buckets: a customer's money lives in buckets (``seed.py``); the wallet balance is always DERIVED as the sum of bucket
balances, so wallet and buckets cannot disagree. Holds belong to a bucket (available = balance - held). What a bucket
may fund or receive is decided by ``buckets.BucketPolicy`` from its trusted category, never from its name.

Drafts are prepared here and can only be executed after (1) confirmation of an unchanged draft version and (2)
simulated PIN authorisation. A draft may be a single payment, an internal bucket transfer, or a COMPOSITE payment
(internal consolidation movements + one external payment) that is confirmed once, authorised once and executed
atomically: every step is revalidated against current balances, and if any step fails every balance is restored.
Execution happens at most once per draft (idempotent). The interface mirrors what a real Sole API adapter would need;
the production APIs' transactional guarantees are NOT verified (docs/buckets.md).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import re
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass, field

import yaml

from ..config import resolve
from . import buckets as bk
from .money import CURRENCY, AmountError, fmt, money, to_cents  # noqa: F401  (money re-exported)
from .seed import BILLERS, build_recipients, build_seed

TRANSFER, BILL_PAYMENT, INTERNAL = "transfer", "bill_payment", "internal_transfer"
ACTIVE, CONFIRMED, EXECUTED, CANCELLED, SUPERSEDED, EXPIRED, INVALIDATED = (
    "prepared", "confirmed", "executed", "cancelled", "superseded", "expired", "invalidated")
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
    kind: str                      # transfer | bill_payment | internal_transfer
    amount: int
    fee: int
    recipient: dict                # {"type": "contact"|"biller"|"own_bucket", "id": ..., "name": ..., ...}
    created_at: float
    expires_at: float
    source_bucket_id: str | None = None
    destination_bucket_id: str | None = None       # recipient bucket (P2P) or own bucket (internal)
    destination_default: bool = False              # the recipient's Disposable bucket chosen by the default policy
    movements: list = field(default_factory=list)  # internal consolidation legs (composite payments)
    fee_savings: dict | None = None
    plan_id: str | None = None
    version: int = 1
    status: str = ACTIVE
    confirmed_version: int | None = None
    receipt: dict | None = None
    bill_id: str | None = None
    plan_hash: str = ""
    history: list = field(default_factory=list)

    @property
    def composite(self) -> bool:
        return bool(self.movements)

    @property
    def internal_fees(self) -> int:
        return sum(m["fee"] for m in self.movements)

    @property
    def total(self) -> int:                        # what the customer pays for the external payment
        return self.amount + self.fee

    @property
    def wallet_deduction(self) -> int:
        """Total leaving the wallet: internal transfers move money between own buckets (no deduction except fees)."""
        if self.kind == INTERNAL:
            return self.fee
        return self.amount + self.fee + self.internal_fees

    def compute_hash(self) -> str:
        body = {"c": self.customer_id, "k": self.kind, "a": self.amount, "f": self.fee, "r": self.recipient.get("id"),
                "s": self.source_bucket_id, "d": self.destination_bucket_id, "m": self.movements, "b": self.bill_id}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]


def load_bank_config() -> dict:
    return yaml.safe_load(resolve("config/mock_sole.yaml").read_text(encoding="utf-8"))


CONTROL = re.compile(r"[\x00-\x1f\x7f<>`{}]")


def safe_name(name) -> str:
    """Customer-defined names are untrusted data: no control characters, markup or braces; bounded length."""
    return re.sub(r"\s+", " ", CONTROL.sub("", str(name or ""))).strip()[:60] or "Bucket"


class MockSoleBank:
    def __init__(self, config: dict | None = None, clock=time.time, bucket_config: bk.BucketConfig | None = None):
        self.cfg = config or load_bank_config()
        self.clock = clock
        self.today = dt.date.fromisoformat(self.cfg["business_date"])
        self.fees = {k: to_cents(v) for k, v in self.cfg["fees"].items()}
        self.limits = {k: to_cents(v) for k, v in self.cfg["limits"].items()}
        self.ttl = int(self.cfg.get("draft_ttl_seconds", 600))
        self.bucket_cfg = bucket_config or bk.load_bucket_config()
        self.policy = bk.BucketPolicy(self.bucket_cfg)
        self._lock = threading.RLock()
        self._fault: str | None = None              # test hook: "movement" | "final" makes execution fail mid-way
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        with self._lock:
            self.data = build_seed()
            for c in self.data.values():
                for b in c["buckets"]:
                    self._to_cents(b)
            self.recipients = build_recipients()
            for r in self.recipients.values():
                for b in r["buckets"]:
                    self._to_cents(b)
            self.drafts: dict[str, Draft] = {}
            self.plans: dict[str, dict] = {}
            self.executions: list[dict] = []          # ledger of executed drafts (audit)
            self.idempotency: dict[str, str] = {}     # idempotency key -> receipt id
            self._tx_counter = itertools.count(5001)
            self._fault = None

    @staticmethod
    def _to_cents(b: dict) -> None:
        b["name"] = safe_name(b["name"])
        b["balance"] = to_cents(b["balance"])
        b["held"] = to_cents(b.get("held") or "0")
        b["goal"] = to_cents(b["goal"]) if b.get("goal") else None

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

    # ------------------------------------------------------------------ bucket primitives
    @staticmethod
    def _avail(b: dict) -> int:
        return b["balance"] - b.get("held", 0)

    def wallet_total(self, c: dict) -> int:
        return sum(b["balance"] for b in c["buckets"])

    def _bucket(self, c: dict, bucket_id) -> dict:
        b = next((x for x in c["buckets"] if x["bucket_id"] == str(bucket_id)), None)
        if b is None:      # unknown OR another customer's bucket: same answer (no disclosure)
            raise SoleError("BUCKET_NOT_FOUND", "That bucket was not found in your buckets.")
        return b

    def bucket_view(self, b: dict, *, balances: bool = True) -> dict:
        row = self.bucket_cfg.row(b.get("subcategory_id")) or {}
        v = {"bucket_id": b["bucket_id"], "name": b["name"], "category": row.get("category", "Unknown"),
             "subcategory": row.get("subcategory", "Unknown"), "category_key": b.get("subcategory_id")}
        if balances:
            pc = self.policy.policy_class(b)
            v.update({"balance": fmt(b["balance"]), "held": fmt(b.get("held", 0)), "available_balance": fmt(self._avail(b)),
                      "currency": CURRENCY, "policy_class": pc, "is_locked": self.policy.is_locked(b),
                      "restrictions": self.policy.restrictions(b), "status": b.get("status", "active")})
            if b.get("goal"):
                v["savings_goal"] = fmt(b["goal"])
        v["display"] = self.bucket_cfg.display(b.get("subcategory_id"))
        return v

    def _compact(self, b: dict) -> dict:
        """Bucket reference without balances (for movements / reasons)."""
        return self.bucket_view(b, balances=False)

    # ------------------------------------------------------------------ read-only services
    def profile(self, ctx) -> dict:
        c = self._customer(ctx)
        return {"name": c["profile"]["name"], "status": c["profile"]["status"]}

    def available_balance(self, ctx) -> dict:
        """Distinguishes total, available after holds, unrestricted, locked savings and restricted investments."""
        c = self._customer(ctx)
        total = self.wallet_total(c)
        holds = sum(b.get("held", 0) for b in c["buckets"])
        unrestricted = locked = invest = largest = 0
        for b in c["buckets"]:
            oc = self.policy.outgoing_class(b)
            if b.get("status", "active") != "active":
                continue
            if oc in ("ordinary", "savings_unlocked"):
                unrestricted += max(0, self._avail(b))
                largest = max(largest, self._avail(b))
            elif oc == "savings_locked":
                locked += b["balance"]
            elif oc == "investment":
                invest += b["balance"]
        return {"wallet_balance": fmt(total), "pending_holds": fmt(holds), "available_balance": fmt(total - holds),
                "unrestricted_funds": fmt(unrestricted), "locked_savings": fmt(locked),
                "restricted_investments": fmt(invest), "largest_single_bucket_available": fmt(largest),
                "bucket_count": len(c["buckets"]), "currency": CURRENCY, "status": c["profile"]["status"],
                "as_of": self.today.isoformat(),
                "buckets": [self.bucket_view(b) for b in c["buckets"]],
                "note": "Unrestricted funds are spread across buckets: one payment can use at most the largest single "
                        "bucket unless funds are consolidated. Locked savings and investment funds are not spendable."}

    def customer_buckets(self, ctx, category: str | None = None, include_empty: bool = True) -> dict:
        c = self._customer(ctx)
        rows = c["buckets"]
        if category:
            want = bk.slug(category)
            rows = [b for b in rows if b["category_id"] == want or b["subcategory_id"].endswith("." + want)
                    or self.policy.policy_class(b) == want]
        if not include_empty:
            rows = [b for b in rows if b["balance"] > 0]
        bal = self.available_balance(ctx)
        return {"buckets": [self.bucket_view(b) for b in rows], "count": len(rows), "currency": CURRENCY,
                "totals": {k: bal[k] for k in ("wallet_balance", "available_balance", "unrestricted_funds",
                                               "locked_savings", "restricted_investments")}}

    def search_buckets(self, ctx, term: str) -> dict:
        c = self._customer(ctx)
        if not str(term or "").strip():
            raise SoleError("INVALID_INPUT", "Please say which bucket.")
        matches = bk.search_buckets(c["buckets"], self.bucket_cfg, term)
        status, top = bk.resolve_reference(matches)
        return {"status": status, "searched_for": safe_name(term),
                "matches": [{**self.bucket_view(m["bucket"]), "match": m["matched_on"]} for m in top],
                "other_matches": [{"bucket_id": m["bucket"]["bucket_id"], "name": m["bucket"]["name"]}
                                  for m in matches if m not in top][:5],
                "note": ("Several buckets match: ask the customer which one; never pick one."
                         if status == "ambiguous" else None)}

    def savings_goal_status(self, ctx, bucket_id: str | None = None) -> dict:
        c = self._customer(ctx)
        rows = [self._bucket(c, bucket_id)] if bucket_id else [b for b in c["buckets"]
                                                                 if self.policy.policy_class(b) == "savings"]
        out = []
        for b in rows:
            if self.policy.policy_class(b) != "savings":
                raise SoleError("NOT_A_SAVINGS_BUCKET", "That bucket is not a Savings bucket.")
            goal = b.get("goal")
            v = {**self.bucket_view(b), "goal_amount": fmt(goal) if goal else None}
            if goal:
                v.update({"remaining_to_goal": fmt(max(0, goal - b["balance"])),
                          "progress_percent": min(100, (b["balance"] * 100) // goal), "goal_reached": b["balance"] >= goal})
            out.append(v)
        return {"savings_buckets": out, "count": len(out), "currency": CURRENCY,
                "unlock_policy": "locked until the goal is reached; locks again below the goal"
                if self.policy.p.get("savings", {}).get("relock_when_below_goal", True)
                else "unlocked once the goal is reached"}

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

    # ------------------------------------------------------------------ recipient buckets (privacy)
    def _recipient(self, contact: dict) -> dict:
        r = self.recipients.get(contact.get("recipient") or "")
        if r is None:
            raise SoleError("RECIPIENT_UNAVAILABLE", "This contact cannot receive Sole transfers right now.")
        return r

    def _recipient_view(self, b: dict, default_id: str | None) -> dict:
        """What a sender may see of a recipient's bucket: never balances, goals, history or restrictions."""
        ok, _ = self.policy.can_receive(b, "p2p")
        v = self.bucket_view(b, balances=False)
        v.update({"accepts_incoming_transfers": ok, "default_destination": b["bucket_id"] == default_id})
        if not self.bucket_cfg.policy.get("recipient_visibility", {}).get("show_category", True):
            v.pop("category", None)
            v.pop("subcategory", None)
        return v

    def _recipient_default(self, r: dict) -> dict | None:
        want = self.bucket_cfg.policy.get("recipient_visibility", {}).get("default_destination", "disposable")
        return next((b for b in r["buckets"] if b["category_id"] == want and b.get("visible_to_senders")
                     and self.policy.can_receive(b, "p2p")[0]), None)

    def recipient_buckets(self, ctx, contact_id: str, search: str | None = None) -> dict:
        c = self._customer(ctx)
        contact = self._contact(c, contact_id)
        r = self._recipient(contact)
        visible = [b for b in r["buckets"] if b.get("visible_to_senders")]
        default = self._recipient_default(r)
        rows = visible
        status = None
        if search:
            matches = bk.search_buckets(visible, self.bucket_cfg, search)
            status, top = bk.resolve_reference(matches)
            rows = [m["bucket"] for m in top]
        return {"recipient_name": contact["name"], "contact_id": contact["id"],
                "buckets": [self._recipient_view(b, default["bucket_id"] if default else None) for b in rows],
                "search_status": status, "searched_for": safe_name(search) if search else None,
                "default_destination_bucket_id": default["bucket_id"] if default else None,
                "privacy": "Only buckets the recipient shares are listed; balances are never shown.",
                "note": ("Several of the recipient's buckets match: ask the customer which one; never pick one."
                         if status == "ambiguous" else None)}

    def _resolve_destination(self, c, contact, destination_bucket_id) -> tuple[dict, bool]:
        r = self._recipient(contact)
        if destination_bucket_id:
            b = next((x for x in r["buckets"] if x["bucket_id"] == str(destination_bucket_id)
                      and x.get("visible_to_senders")), None)
            if b is None:     # hidden and unknown buckets look the same (no disclosure)
                raise SoleError("RECIPIENT_BUCKET_NOT_FOUND", f"{contact['name']} has no shared bucket like that.",
                                alternatives=[self._recipient_view(x, None) for x in r["buckets"]
                                              if x.get("visible_to_senders") and self.policy.can_receive(x, "p2p")[0]])
            ok, why = self.policy.can_receive(b, "p2p")
            if not ok:
                raise SoleError("RECIPIENT_BUCKET_INELIGIBLE", f"{contact['name']}'s {b['name']} bucket cannot receive "
                                "transfers.", reason=why,
                                alternatives=[self._recipient_view(x, None) for x in r["buckets"]
                                              if x.get("visible_to_senders") and self.policy.can_receive(x, "p2p")[0]])
            return b, False
        b = self._recipient_default(r)
        if b is None:
            raise SoleError("RECIPIENT_DEFAULT_UNAVAILABLE", f"{contact['name']}'s default Disposable bucket is not "
                            "available; please choose one of their shared buckets.",
                            alternatives=[self._recipient_view(x, None) for x in r["buckets"]
                                          if x.get("visible_to_senders") and self.policy.can_receive(x, "p2p")[0]])
        return b, True

    # ------------------------------------------------------------------ billers, fees, history
    def registered_billers(self, ctx, search: str | None = None) -> list[dict]:
        c = self._customer(ctx)
        out = []
        for r in c["registered_billers"]:
            info = BILLERS[r["biller"]]
            hay = f"{r['biller']} {info['name']} {info['category']}".lower()
            if search and not all(w in hay for w in str(search).lower().split()):
                continue
            out.append({"biller_id": r["biller"], "name": info["name"], "category": info["category"],
                        "account_ref_last4": r["account_ref"][-4:],
                        **({"investment_biller": True} if self.policy.investment_biller(r["biller"]) else {})})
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
        if kind == INTERNAL:
            if amount_cents <= 0:
                raise SoleError("INVALID_AMOUNT", "The amount must be greater than zero.")
            return self.policy.internal_fee()
        if kind not in self.fees:
            raise SoleError("INVALID_INPUT", f"Unknown transaction type '{kind}'.")
        if amount_cents <= 0:
            raise SoleError("INVALID_AMOUNT", "The amount must be greater than zero.")
        return self.fees[kind]

    def transaction_fee(self, ctx, kind: str, amount) -> dict:
        self._customer(ctx)
        cents = self._amount(amount)
        return {"transaction_type": kind, "amount": fmt(cents), "fee": fmt(self.fee(kind, cents)), "currency": CURRENCY,
                "fee_note": "illustrative mock fee schedule (internal bucket transfers: prototype assumption)"}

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
                category=None, direction=None, bucket_id=None):
        start, end = self._date(start_date, "start_date"), self._date(end_date, "end_date")
        if start and end and start > end:
            raise SoleError("INVALID_INPUT", "start_date is after end_date.")
        if end and end > self.today:
            end = self.today
        if contact_id:
            self._contact(c, contact_id)
        if bucket_id:
            self._bucket(c, bucket_id)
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
            if bucket_id and bucket_id not in (t.get("bucket_id"), t.get("to_bucket_id")):
                continue
            rows.append(t)
        return sorted(rows, key=lambda t: (t["date"], t["id"]), reverse=True)

    def _bucket_name(self, c, bucket_id) -> str | None:
        b = next((x for x in c["buckets"] if x["bucket_id"] == bucket_id), None)
        return b["name"] if b else None

    def _public_tx(self, c, t) -> dict:
        out = {"transaction_id": t["id"], "date": t["date"], "type": t["type"], "direction": t["direction"],
               "amount": t["amount"], "fee": t["fee"], "currency": CURRENCY, "description": t["description"]}
        if t["contact_id"]:
            out["contact_name"] = self._contact(c, t["contact_id"])["name"]
        if t["biller"]:
            out["biller_id"] = t["biller"]
        if t["category"]:
            out["category"] = t["category"]
        if t.get("bucket_id"):
            out["bucket_id"], out["bucket_name"] = t["bucket_id"], self._bucket_name(c, t["bucket_id"])
        if t.get("to_bucket_id"):
            out["to_bucket_id"], out["to_bucket_name"] = t["to_bucket_id"], self._bucket_name(c, t["to_bucket_id"])
        if t.get("recipient_bucket_name"):
            out["recipient_bucket_name"] = t["recipient_bucket_name"]
        if t.get("composite_id"):
            out["composite_id"] = t["composite_id"]
        return out

    def recent_transactions(self, ctx, max_results: int = 10, **filters) -> dict:
        c = self._customer(ctx)
        if not 1 <= int(max_results) <= MAX_RESULTS:
            raise SoleError("INVALID_INPUT", f"max_results must be between 1 and {MAX_RESULTS}.")
        rows = self._filter(c, **filters)
        out = {"transactions": [self._public_tx(c, t) for t in rows[: int(max_results)]],
               "returned": min(len(rows), int(max_results)), "matching": len(rows), "currency": CURRENCY}
        if filters.get("bucket_id"):
            out["bucket"] = self.bucket_view(self._bucket(c, filters["bucket_id"]))
        return out

    def summarize(self, ctx, **filters) -> dict:
        """Deterministic totals. Internal bucket movements are money ALLOCATED between own buckets, not spending:
        they are reported separately and never added to the spent total."""
        c = self._customer(ctx)
        rows = self._filter(c, **filters)
        bucket = filters.get("bucket_id")
        debit = [t for t in rows if t["direction"] == "debit" and (not bucket or t.get("bucket_id") == bucket)]
        credit = [t for t in rows if t["direction"] == "credit" and (not bucket or t.get("bucket_id") == bucket)]
        internal = [t for t in rows if t["direction"] == "internal"]
        total_debit = sum(to_cents(t["amount"]) for t in debit)
        fees = sum(to_cents(t["fee"]) for t in debit)
        out = {"filters": {k: v for k, v in filters.items() if v not in (None, "")}, "count": len(debit) + len(credit),
               "total_sent_or_spent": fmt(total_debit), "total_fees": fmt(fees),
               "total_including_fees": fmt(total_debit + fees),
               "total_received": fmt(sum(to_cents(t["amount"]) for t in credit)), "currency": CURRENCY,
               "transaction_ids": [t["id"] for t in debit + credit][:MAX_RESULTS]}
        if internal:
            moved_in = sum(to_cents(t["amount"]) for t in internal if bucket and t.get("to_bucket_id") == bucket)
            moved_out = sum(to_cents(t["amount"]) for t in internal if not bucket or t.get("bucket_id") == bucket)
            out["internal_movements"] = {"count": len(internal), "moved_in": fmt(moved_in), "moved_out": fmt(moved_out),
                                         "note": "Money moved between your own buckets; not counted as spending."}
        if bucket:
            out["bucket"] = self.bucket_view(self._bucket(c, bucket))
        return out

    def _limit_for(self, kind):
        return self.limits["per_transfer"] if kind == TRANSFER else self.limits["per_bill_payment"]

    def _check_limits(self, c, kind, cents):
        if kind == INTERNAL:
            return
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

    # ------------------------------------------------------------------ eligibility and funding
    def _analysis(self, c, kind, cents, fee, biller_id=None, preferred=None) -> dict:
        return bk.plan_funding(c["buckets"], self.policy, kind=kind, amount=cents, fee=fee, biller_id=biller_id,
                               preferred_id=preferred)

    def _eligibility_lists(self, c, analysis) -> tuple[list, list]:
        eligible = [self.bucket_view(self._bucket(c, i)) for i in analysis["single"]]
        ineligible = [{**self._compact(self._bucket(c, i)), "available_balance": fmt(self._avail(self._bucket(c, i))),
                       "reason": why, "reason_text": bk.REASON_TEXT.get(why, why)}
                      for i, why in analysis["reasons"].items()]
        return eligible, ineligible

    def _plan_view(self, c, plan: dict, kind: str) -> dict:
        """Movements with bucket names and the balances every affected sender bucket would have afterwards."""
        after = {b["bucket_id"]: b["balance"] for b in c["buckets"]}
        for m in plan["movements"]:
            after[m["from_bucket_id"]] -= m["amount"] + m["fee"]
            after[m["to_bucket_id"]] += m["amount"]
        after[plan["paying_bucket_id"]] -= plan["amount"] + plan["external_fee"]
        affected = [plan["paying_bucket_id"]] + [m["from_bucket_id"] for m in plan["movements"]]
        return {"paying_bucket": self._compact(self._bucket(c, plan["paying_bucket_id"])),
                "movements": [{"from_bucket": self._compact(self._bucket(c, m["from_bucket_id"])),
                               "to_bucket": self._compact(self._bucket(c, m["to_bucket_id"])),
                               "amount": fmt(m["amount"]), "fee": fmt(m["fee"])} for m in plan["movements"]],
                "internal_movement_count": len(plan["movements"]), "amount": fmt(plan["amount"]),
                "external_fee": fmt(plan["external_fee"]), "internal_fees": fmt(plan["internal_fees"]),
                "total_fees": fmt(plan["total_fees"]), "total_wallet_deduction": fmt(plan["total_wallet_deduction"]),
                "fee_savings": ({"amount": fmt(plan["fee_savings"]["amount"]),
                                 "comparison": plan["fee_savings"]["comparison"]} if plan.get("fee_savings") else None),
                "resulting_balances": [{**self._compact(self._bucket(c, i)),
                                        "before": fmt(self._bucket(c, i)["balance"]), "after": fmt(after[i])}
                                       for i in dict.fromkeys(affected)],
                "transaction_type": kind}

    def _store_plan(self, ctx, c, kind, cents, fee, target: dict, analysis: dict, preferred=None) -> str:
        pid = f"PLN-{uuid.uuid4().hex[:10].upper()}"
        self.plans[pid] = {"customer_id": ctx.customer_id, "kind": kind, "amount": cents, "fee": fee, "target": target,
                           "preferred": preferred, "plan": analysis["consolidation"], "created": self.clock()}
        return pid

    def _funding_error(self, ctx, c, kind, cents, fee, target, *, biller_id=None, preferred=None,
                       explicit: dict | None = None, reason: str | None = None):
        """No usable source bucket given: tell the agent exactly what is possible (single buckets, a consolidation
        plan, or insufficient eligible funds). Never chooses a bucket for the customer."""
        analysis = self._analysis(c, kind, cents, fee, biller_id, preferred)
        eligible, ineligible = self._eligibility_lists(c, analysis)
        common = {"required": fmt(analysis["required"]), "amount": fmt(cents), "fee": fmt(fee), "currency": CURRENCY,
                  "transaction_type": kind, "eligible_buckets": eligible, "ineligible_buckets": ineligible}
        if explicit is not None:
            common["requested_bucket"] = explicit
            common["requested_bucket_reason"] = reason
            common["requested_bucket_reason_text"] = bk.REASON_TEXT.get(reason, reason)
        if eligible:
            if explicit is not None:
                raise SoleError("SOURCE_BUCKET_INELIGIBLE", f"The {explicit['name']} bucket can't fund this: "
                                f"{bk.REASON_TEXT.get(reason, reason)}. Ask the customer to choose another bucket "
                                "(never switch silently).", **common)
            raise SoleError("SOURCE_BUCKET_REQUIRED", "Ask the customer which bucket to pay from (show only the "
                            "eligible buckets; even a single one must be chosen or accepted by the customer).", **common)
        if analysis["consolidation"] is not None:
            pid = self._store_plan(ctx, c, kind, cents, fee, target, analysis, preferred)
            raise SoleError("CONSOLIDATION_AVAILABLE", "No single bucket can cover this payment, but a permitted "
                            "consolidation plan exists. Call prepare_consolidated_payment with plan_id so the customer "
                            "can review the whole plan on one confirmation screen.", plan_id=pid,
                            plan=self._plan_view(c, analysis["consolidation"], kind), **common)
        raise SoleError("INSUFFICIENT_ELIGIBLE_FUNDS", "There are not enough eligible funds for this payment, even "
                        "across buckets. Do not offer a consolidation or a smaller amount unless the customer asks.",
                        eligible_total=fmt(analysis["eligible_total"]), shortfall=fmt(analysis["shortfall"]), **common)

    def eligible_source_buckets(self, ctx, kind: str, amount=None, contact_id=None, biller_id=None,
                                destination_bucket_id=None) -> dict:
        c = self._customer(ctx)
        if contact_id:
            self._contact(c, contact_id)
        if biller_id:
            self._registered(c, biller_id)
        preliminary = []
        if amount in (None, ""):
            preliminary.append(bk.AMOUNT_REQUIRED)
        if kind == TRANSFER and not contact_id:
            preliminary.append(bk.DESTINATION_REQUIRED)
        if kind == BILL_PAYMENT and not biller_id:
            preliminary.append(bk.DESTINATION_REQUIRED)
        fund_kind = "internal_out" if kind == INTERNAL else kind
        if amount in (None, ""):
            elig, inel = [], []
            for b in c["buckets"]:
                ok, why = self.policy.can_fund(b, fund_kind, biller_id)
                (elig.append(self.bucket_view(b)) if ok else
                 inel.append({**self._compact(b), "reason": why, "reason_text": bk.REASON_TEXT.get(why, why)}))
            return {"preliminary": True, "missing": preliminary, "eligible_buckets": elig, "ineligible_buckets": inel,
                    "note": "Preliminary: the amount (and destination) decide final eligibility."}
        cents = self._amount(amount)
        fee = self.fee(kind, cents)
        out = {"preliminary": bool(preliminary), "missing": preliminary or None, "amount": fmt(cents), "fee": fmt(fee),
               "required": fmt(cents + fee), "currency": CURRENCY}
        try:
            self._check_limits(c, kind, cents)
        except SoleError as exc:
            return {**out, "eligible_buckets": [], "limit_problem": exc.to_dict(),
                    "ineligible_buckets": [{**self._compact(b), "reason": bk.TRANSACTION_LIMIT_EXCEEDED}
                                           for b in c["buckets"]]}
        if kind == INTERNAL:
            elig, inel = [], []
            dest = self._bucket(c, destination_bucket_id) if destination_bucket_id else None
            for b in c["buckets"]:
                ok, why = self.policy.can_fund(b, "internal_out")
                if ok and dest is not None and b["bucket_id"] == dest["bucket_id"]:
                    ok, why = False, bk.SAME_BUCKET
                if ok and self._avail(b) < cents + fee:
                    ok, why = False, bk.INSUFFICIENT_FUNDS
                (elig.append(self.bucket_view(b)) if ok else
                 inel.append({**self._compact(b), "available_balance": fmt(self._avail(b)), "reason": why,
                              "reason_text": bk.REASON_TEXT.get(why, why)}))
            return {**out, "eligible_buckets": elig, "ineligible_buckets": inel}
        analysis = self._analysis(c, kind, cents, fee, biller_id)
        elig, inel = self._eligibility_lists(c, analysis)
        return {**out, "eligible_buckets": elig, "ineligible_buckets": inel,
                "single_bucket_can_pay": bool(elig),
                "consolidation_feasible": analysis["consolidation"] is not None if not elig else None,
                "eligible_total": fmt(analysis["eligible_total"])}

    def consolidation_options(self, ctx, kind: str, amount, contact_id=None, biller_id=None,
                              destination_bucket_id=None, preferred_source_bucket_id=None) -> dict:
        c = self._customer(ctx)
        cents = self._amount(amount)
        fee = self.fee(kind, cents)
        target = {}
        if kind == TRANSFER:
            if not contact_id:
                raise SoleError("DESTINATION_REQUIRED", "Find the contact first (search_contacts).")
            contact = self._contact(c, contact_id)
            dest, _ = self._resolve_destination(c, contact, destination_bucket_id)
            target = {"type": "contact", "id": contact["id"], "destination_bucket_id": dest["bucket_id"]}
        elif kind == BILL_PAYMENT:
            if not biller_id:
                raise SoleError("DESTINATION_REQUIRED", "Which biller? (get_registered_billers)")
            target = {"type": "biller", "id": self._registered(c, biller_id)["biller"]}
        else:
            raise SoleError("INVALID_INPUT", "Consolidation applies to transfers and bill payments.")
        self._check_limits(c, kind, cents)
        if preferred_source_bucket_id:
            self._bucket(c, preferred_source_bucket_id)
        analysis = self._analysis(c, kind, cents, fee, biller_id, preferred_source_bucket_id)
        out = {"transaction_type": kind, "amount": fmt(cents), "fee": fmt(fee), "required": fmt(analysis["required"]),
               "currency": CURRENCY, "single_bucket_can_pay": bool(analysis["single"]),
               "consolidation_needed": not analysis["single"], "consolidation_feasible": False,
               "eligible_total": fmt(analysis["eligible_total"])}
        if analysis["single"]:
            out["eligible_buckets"] = [self.bucket_view(self._bucket(c, i)) for i in analysis["single"]]
            out["note"] = "A single bucket can pay: use normal source bucket selection; no consolidation."
            return out
        if analysis["consolidation"] is None:
            out.update(shortfall=fmt(analysis["shortfall"]), reasons=self._eligibility_lists(c, analysis)[1],
                       note="Not enough eligible funds, even across buckets.")
            return out
        pid = self._store_plan(ctx, c, kind, cents, fee, target, analysis, preferred_source_bucket_id)
        out.update(consolidation_feasible=True, plan_id=pid, plan=self._plan_view(c, analysis["consolidation"], kind))
        return out

    def payment_impact(self, ctx, kind: str, amount, minimum_remaining_balance=None, source_bucket_id=None,
                       biller_id=None) -> dict:
        c = self._customer(ctx)
        cents = self._amount(amount)
        fee = self.fee(kind, cents)
        available = self.wallet_total(c) - sum(b.get("held", 0) for b in c["buckets"])
        remaining = available - cents - fee
        analysis = self._analysis(c, kind, cents, fee, biller_id, source_bucket_id)
        funding = ("single_bucket" if analysis["single"] else "consolidation" if analysis["consolidation"]
                   else "insufficient_eligible_funds")
        out = {"transaction_type": kind, "amount": fmt(cents), "fee": fmt(fee), "total_debit": fmt(cents + fee),
               "available_balance": fmt(available), "remaining_balance": fmt(remaining), "currency": CURRENCY,
               "sufficient_funds": funding != "insufficient_eligible_funds", "funding": funding,
               "eligible_bucket_ids": analysis["single"], "within_limit": cents <= self._limit_for(kind),
               "note": "Affordability check only: nothing is prepared."}
        if source_bucket_id:
            b = self._bucket(c, source_bucket_id)
            ok, why = self.policy.can_fund(b, kind, biller_id)
            after = self._avail(b) - cents - fee
            out["source_bucket"] = {**self.bucket_view(b), "balance_after": fmt(b["balance"] - cents - fee),
                                    "affordable_from_this_bucket": ok and after >= 0,
                                    "reason": None if ok and after >= 0 else (why or bk.INSUFFICIENT_FUNDS)}
        if minimum_remaining_balance not in (None, ""):
            floor = to_cents(minimum_remaining_balance)
            out["minimum_remaining_balance"] = fmt(floor)
            out["meets_minimum_remaining_balance"] = remaining >= floor
        return out

    # ------------------------------------------------------------------ drafts (never executed here)
    def _expire_and_supersede(self, ctx, conversation_id):
        now = self.clock()
        for d in self.drafts.values():
            if d.status in (ACTIVE, CONFIRMED) and d.expires_at <= now:
                d.status = EXPIRED
            if (d.customer_id == ctx.customer_id and d.conversation_id == conversation_id
                    and d.status in (ACTIVE, CONFIRMED)):
                d.status = SUPERSEDED          # one live draft per conversation: a new one replaces the old

    def _new_draft(self, ctx, conversation_id, **kw) -> dict:
        self._expire_and_supersede(ctx, conversation_id)
        now = self.clock()
        d = Draft(id=f"DRF-{uuid.uuid4().hex[:10].upper()}", customer_id=ctx.customer_id,
                  conversation_id=conversation_id, created_at=now, expires_at=now + self.ttl, **kw)
        d.plan_hash = d.compute_hash()
        self.drafts[d.id] = d
        return self.draft_public(d)

    def _source_ok(self, c, b, kind, cents, fee, biller_id=None) -> str | None:
        ok, why = self.policy.can_fund(b, kind if kind != INTERNAL else "internal_out", biller_id)
        if not ok:
            return why
        if self._avail(b) < cents + fee:
            return bk.INSUFFICIENT_FUNDS
        return None

    def _pay_source(self, ctx, c, kind, cents, fee, source_bucket_id, target, biller_id=None) -> dict:
        """The validated source bucket, or a SoleError describing the eligible options / consolidation."""
        if not source_bucket_id:
            self._funding_error(ctx, c, kind, cents, fee, target, biller_id=biller_id)
        b = self._bucket(c, source_bucket_id)
        why = self._source_ok(c, b, kind, cents, fee, biller_id)
        if why is None:
            return b
        if why == bk.INSUFFICIENT_FUNDS:      # consolidation may keep the requested bucket as the paying bucket
            self._funding_error(ctx, c, kind, cents, fee, target, biller_id=biller_id, preferred=b["bucket_id"],
                                explicit=self._compact(b), reason=why)
        analysis = self._analysis(c, kind, cents, fee, biller_id)
        eligible, ineligible = self._eligibility_lists(c, analysis)
        raise SoleError("SOURCE_BUCKET_INELIGIBLE", f"The {b['name']} bucket can't fund this: "
                        f"{bk.REASON_TEXT.get(why, why)}.", requested_bucket=self._compact(b), requested_bucket_reason=why,
                        requested_bucket_reason_text=bk.REASON_TEXT.get(why, why), eligible_buckets=eligible,
                        ineligible_buckets=ineligible, required=fmt(cents + fee), currency=CURRENCY,
                        consolidation_available=(not eligible and analysis["consolidation"] is not None),
                        eligible_total=fmt(analysis["eligible_total"]),
                        shortfall=fmt(analysis["shortfall"]) if not eligible and analysis["consolidation"] is None else None)

    def prepare_transfer(self, ctx, conversation_id: str, contact_id: str, amount, source_bucket_id: str | None = None,
                         destination_bucket_id: str | None = None) -> dict:
        with self._lock:
            c = self._customer(ctx)
            contact = self._contact(c, contact_id)
            cents = self._amount(amount)
            fee = self.fee(TRANSFER, cents)
            self._check_limits(c, TRANSFER, cents)
            dest, default = self._resolve_destination(c, contact, destination_bucket_id)
            target = {"type": "contact", "id": contact["id"], "destination_bucket_id": dest["bucket_id"]}
            src = self._pay_source(ctx, c, TRANSFER, cents, fee, source_bucket_id, target)
            return self._new_draft(ctx, conversation_id, kind=TRANSFER, amount=cents, fee=fee,
                                   recipient={"type": "contact", "id": contact["id"], "name": contact["name"],
                                              "mobile_last4": contact["mobile"][-4:]},
                                   source_bucket_id=src["bucket_id"], destination_bucket_id=dest["bucket_id"],
                                   destination_default=default)

    def prepare_bill_payment(self, ctx, conversation_id: str, biller_id: str, amount=None,
                             source_bucket_id: str | None = None) -> dict:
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
            self._check_limits(c, BILL_PAYMENT, cents)
            target = {"type": "biller", "id": reg["biller"]}
            src = self._pay_source(ctx, c, BILL_PAYMENT, cents, fee, source_bucket_id, target, reg["biller"])
            return self._new_draft(ctx, conversation_id, kind=BILL_PAYMENT, amount=cents, fee=fee,
                                   recipient={"type": "biller", "id": reg["biller"], "name": BILLERS[reg["biller"]]["name"],
                                              "account_ref": reg["account_ref"]},
                                   source_bucket_id=src["bucket_id"], bill_id=bill["id"] if bill else None)

    def prepare_bucket_transfer(self, ctx, conversation_id: str, source_bucket_id: str, destination_bucket_id: str,
                                amount) -> dict:
        with self._lock:
            c = self._customer(ctx)
            src, dst = self._bucket(c, source_bucket_id), self._bucket(c, destination_bucket_id)
            cents = self._amount(amount)
            fee = self.fee(INTERNAL, cents)
            if src["bucket_id"] == dst["bucket_id"]:
                raise SoleError(bk.SAME_BUCKET, "The source and destination are the same bucket.")
            why = self._source_ok(c, src, INTERNAL, cents, fee)
            if why is not None:
                raise SoleError("SOURCE_BUCKET_INELIGIBLE", f"Money can't be moved out of {src['name']}: "
                                f"{bk.REASON_TEXT.get(why, why)}.", requested_bucket=self._compact(src),
                                requested_bucket_reason=why, requested_bucket_reason_text=bk.REASON_TEXT.get(why, why),
                                available_balance=fmt(self._avail(src)), required=fmt(cents + fee))
            ok, why = self.policy.can_receive(dst, "internal")
            if not ok:
                raise SoleError("DESTINATION_BUCKET_INELIGIBLE", f"Money can't be moved into {dst['name']}: "
                                f"{bk.REASON_TEXT.get(why, why)}.", destination_bucket=self._compact(dst), reason=why)
            return self._new_draft(ctx, conversation_id, kind=INTERNAL, amount=cents, fee=fee,
                                   recipient={"type": "own_bucket", "id": dst["bucket_id"], "name": dst["name"]},
                                   source_bucket_id=src["bucket_id"], destination_bucket_id=dst["bucket_id"])

    def prepare_consolidated_payment(self, ctx, conversation_id: str, plan_id: str) -> dict:
        """One composite draft from a backend plan. The plan is recomputed from current balances (never taken from
        the model); the customer reviews exactly what will happen on one confirmation screen."""
        with self._lock:
            c = self._customer(ctx)
            p = self.plans.get(str(plan_id))
            if p is None or p["customer_id"] != ctx.customer_id or self.clock() - p["created"] > self.ttl:
                raise SoleError("PLAN_NOT_FOUND", "That consolidation plan was not found or has expired; check the "
                                "options again (get_consolidation_options).")
            kind, cents, fee, target = p["kind"], p["amount"], p["fee"], p["target"]
            biller = target["id"] if kind == BILL_PAYMENT else None
            self._check_limits(c, kind, cents)
            analysis = self._analysis(c, kind, cents, fee, biller, p.get("preferred"))
            if analysis["single"]:
                raise SoleError("CONSOLIDATION_NOT_NEEDED", "A single bucket can now pay this: use normal source "
                                "bucket selection.", eligible_buckets=self._eligibility_lists(c, analysis)[0])
            plan = analysis["consolidation"]
            if plan is None:
                raise SoleError("INSUFFICIENT_ELIGIBLE_FUNDS", "The plan is no longer possible with your current "
                                "balances.", required=fmt(analysis["required"]),
                                eligible_total=fmt(analysis["eligible_total"]), shortfall=fmt(analysis["shortfall"]))
            if kind == TRANSFER:
                contact = self._contact(c, target["id"])
                dest, default = self._resolve_destination(c, contact, target.get("destination_bucket_id"))
                recipient = {"type": "contact", "id": contact["id"], "name": contact["name"],
                             "mobile_last4": contact["mobile"][-4:]}
                extra = {"destination_bucket_id": dest["bucket_id"],
                         "destination_default": default and dest["category_id"] == "disposable"}
            else:
                reg = self._registered(c, target["id"])
                bill = next((b for b in c["bills"] if b["biller"] == reg["biller"] and b["status"] == "outstanding"
                             and to_cents(b["amount"]) == cents), None)
                recipient = {"type": "biller", "id": reg["biller"], "name": BILLERS[reg["biller"]]["name"],
                             "account_ref": reg["account_ref"]}
                extra = {"bill_id": bill["id"] if bill else None}
            out = self._new_draft(ctx, conversation_id, kind=kind, amount=cents, fee=fee, recipient=recipient,
                                  source_bucket_id=plan["paying_bucket_id"], movements=[
                                      {k: m[k] for k in ("from_bucket_id", "to_bucket_id", "amount", "fee")}
                                      for m in plan["movements"]],
                                  fee_savings=plan.get("fee_savings"), plan_id=str(plan_id), **extra)
            out["plan_recomputed"] = plan != p["plan"]
            return out

    # ------------------------------------------------------------------ draft views
    def draft_public(self, d: Draft) -> dict:
        c = self.data.get(d.customer_id, {})
        r = d.recipient
        out = {"draft_id": d.id, "type": d.kind, "status": d.status, "version": d.version,
               "recipient_type": r["type"], "recipient_id": r["id"], "recipient_name": r["name"],
               **({"account_ref": r["account_ref"]} if r.get("account_ref") else {}),
               **({"bill_id": d.bill_id} if d.bill_id else {}),
               "amount": fmt(d.amount), "fee": fmt(d.fee), "total": fmt(d.total), "currency": CURRENCY,
               "expires_in_seconds": max(0, int(d.expires_at - self.clock())), "composite": d.composite,
               "plan_hash": d.plan_hash}
        if not c or not d.source_bucket_id:
            return out
        after = {b["bucket_id"]: b["balance"] for b in c["buckets"]}
        for m in d.movements:
            after[m["from_bucket_id"]] -= m["amount"] + m["fee"]
            after[m["to_bucket_id"]] += m["amount"]
        after[d.source_bucket_id] -= d.amount + d.fee
        if d.kind == INTERNAL:
            after[d.destination_bucket_id] += d.amount
        src = next((b for b in c["buckets"] if b["bucket_id"] == d.source_bucket_id), None)
        if src is not None:
            out["source_bucket"] = {**self._compact(src), "balance_before": fmt(src["balance"]),
                                    "available_before": fmt(self._avail(src)),
                                    "balance_after": fmt(after[src["bucket_id"]])}
        if d.kind == TRANSFER and d.destination_bucket_id:
            contact = next((k for k in c["contacts"] if k["id"] == r["id"]), None)
            rb = next((b for b in self.recipients.get((contact or {}).get("recipient", ""), {}).get("buckets", [])
                       if b["bucket_id"] == d.destination_bucket_id), None)
            if rb is not None:
                out["destination_bucket"] = {**self._recipient_view(rb, rb["bucket_id"] if d.destination_default
                                                                    else None), "owner": "recipient"}
        if d.kind == INTERNAL:
            dst = next((b for b in c["buckets"] if b["bucket_id"] == d.destination_bucket_id), None)
            if dst is not None:
                out["destination_bucket"] = {**self._compact(dst), "owner": "self", "balance_before": fmt(dst["balance"]),
                                             "balance_after": fmt(after[dst["bucket_id"]])}
        if d.composite:
            out["movements"] = [{"from_bucket": self._compact(self._bucket(c, m["from_bucket_id"])),
                                 "to_bucket": self._compact(self._bucket(c, m["to_bucket_id"])),
                                 "amount": fmt(m["amount"]), "fee": fmt(m["fee"])} for m in d.movements]
            out["internal_movement_count"] = len(d.movements)
            out["fee_savings"] = ({"amount": fmt(d.fee_savings["amount"]), "comparison": d.fee_savings["comparison"]}
                                  if d.fee_savings else None)
        affected = [d.source_bucket_id] + [m["from_bucket_id"] for m in d.movements] + (
            [d.destination_bucket_id] if d.kind == INTERNAL else [])
        out["resulting_balances"] = [{**self._compact(self._bucket(c, i)), "before": fmt(self._bucket(c, i)["balance"]),
                                      "after": fmt(after[i])} for i in dict.fromkeys(affected)]
        out["total_fees"] = fmt(d.fee + d.internal_fees)
        out["total_wallet_deduction"] = fmt(d.wallet_deduction)
        out["wallet_balance_before"] = fmt(self.wallet_total(c))
        out["wallet_balance_after"] = fmt(self.wallet_total(c) - d.wallet_deduction)
        return out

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
            return self.draft_public(self._owned_draft(ctx, draft_id))

    def cancel_draft(self, ctx, draft_id) -> dict:
        with self._lock:
            d = self._owned_draft(ctx, draft_id)
            if d.status == EXECUTED:
                raise SoleError("DRAFT_STATE", "This transaction has already been completed and cannot be cancelled.")
            if d.status in (ACTIVE, CONFIRMED):
                d.status = CANCELLED
            return self.draft_public(d)

    def cancel_conversation_drafts(self, ctx, conversation_id) -> list[str]:
        with self._lock:
            out = []
            for d in self.drafts.values():
                if d.customer_id == ctx.customer_id and d.conversation_id == conversation_id and d.status in (ACTIVE, CONFIRMED):
                    d.status = CANCELLED
                    out.append(d.id)
            return out

    def confirm_draft(self, ctx, draft_id, version: int, plan_hash: str | None = None) -> dict:
        """The customer pressed Confirm on the screen showing exactly this draft version (and plan)."""
        with self._lock:
            d = self._owned_draft(ctx, draft_id)
            if d.status not in (ACTIVE, CONFIRMED):
                raise SoleError("DRAFT_STATE", f"This draft is {d.status} and cannot be confirmed.")
            if int(version) != d.version or (plan_hash and plan_hash != d.plan_hash) or d.compute_hash() != d.plan_hash:
                raise SoleError("DRAFT_CHANGED", "The details changed; please review the updated confirmation.")
            d.status, d.confirmed_version = CONFIRMED, d.version
            return {**self.draft_public(d), "next_step": "simulated_pin_authorization"}

    # ------------------------------------------------------------------ authorisation and atomic execution
    def authorize_and_execute(self, ctx, draft_id, simulated_pin: str) -> dict:
        """Simulated PIN check, then full revalidation and atomic, idempotent execution (at most once per draft)."""
        with self._lock:
            d = self._owned_draft(ctx, draft_id)
            if d.status == EXECUTED:
                return {**d.receipt, "duplicate_request": True}       # idempotent: no second debit
            if d.status != CONFIRMED or d.confirmed_version != d.version:
                raise SoleError("CONFIRMATION_REQUIRED", "Please review and confirm the transaction first.")
            c = self._customer(ctx)
            if str(simulated_pin) != c["simulated_pin"]:
                raise SoleError("AUTHORIZATION_FAILED", "The simulated PIN was not accepted.")
            if d.compute_hash() != d.plan_hash:            # the authorised plan was altered: refuse, never adapt
                d.status = INVALIDATED
                raise SoleError("PLAN_INTEGRITY_FAILED", "The transaction changed after you reviewed it. Nothing was "
                                "sent; please review it again.")
            key = f"{d.id}:{d.plan_hash}"
            if key in self.idempotency:
                return {**d.receipt, "duplicate_request": True}
            return self._execute(ctx, c, d, key)

    def _execute(self, ctx, c, d: Draft, key: str) -> dict:
        own = {b["bucket_id"]: b for b in c["buckets"]}
        r_bucket = None
        if d.kind == TRANSFER:
            contact = self._contact(c, d.recipient["id"])
            r = self._recipient(contact)
            r_bucket = next((b for b in r["buckets"] if b["bucket_id"] == d.destination_bucket_id), None)
            if r_bucket is None or not r_bucket.get("visible_to_senders") or not self.policy.can_receive(r_bucket, "p2p")[0]:
                d.status = INVALIDATED
                raise SoleError("RECIPIENT_BUCKET_INELIGIBLE", "The recipient's bucket can no longer receive this "
                                "transfer. Nothing was sent.")
        elif d.kind == BILL_PAYMENT:
            self._registered(c, d.recipient["id"])
        self._check_limits(c, d.kind, d.amount)
        snapshot = ({i: (b["balance"], b.get("goal_reached")) for i, b in own.items()},
                    r_bucket["balance"] if r_bucket else None, len(c["transactions"]))
        wallet_before = self.wallet_total(c)
        composite_id = f"CTX-{next(self._tx_counter)}"
        try:
            rows = []
            for m in d.movements:                                   # 1. internal movements, each revalidated
                src, dst = own.get(m["from_bucket_id"]), own.get(m["to_bucket_id"])
                if src is None or dst is None:
                    raise SoleError("BUCKET_NOT_FOUND", "A bucket in the plan is no longer available.")
                why = self._source_ok(c, src, INTERNAL, m["amount"], m["fee"])
                if why is not None or not self.policy.can_receive(dst, "internal")[0]:
                    raise SoleError("PLAN_NO_LONGER_VALID", "Your balances changed, so the reviewed plan is no longer "
                                    "valid. Nothing was moved; please review a new plan.", reason=why)
                self._mark_goal(src)
                src["balance"] -= m["amount"] + m["fee"]
                dst["balance"] += m["amount"]
                self._mark_goal(dst)
                rows.append(self._row(f"TX-{next(self._tx_counter)}", INTERNAL, m["amount"], m["fee"], "internal",
                                      f"{src['name']} to {dst['name']}", src["bucket_id"], dst["bucket_id"], composite_id))
                if self._fault == "movement":
                    raise SoleError("EXECUTION_FAILED", "Simulated failure during an internal movement.")
            src = own.get(d.source_bucket_id)                       # 2. the payment itself, revalidated
            if src is None:
                raise SoleError("BUCKET_NOT_FOUND", "The paying bucket is no longer available.")
            biller = d.recipient["id"] if d.kind == BILL_PAYMENT else None
            why = self._source_ok(c, src, d.kind, d.amount, d.fee, biller)
            if why is not None:
                raise SoleError("INSUFFICIENT_FUNDS" if why == bk.INSUFFICIENT_FUNDS else "SOURCE_BUCKET_INELIGIBLE",
                                "The paying bucket can no longer fund this payment. Nothing was sent.", reason=why,
                                available_balance=fmt(self._avail(src)), required=fmt(d.amount + d.fee))
            if self._fault == "final":
                raise SoleError("EXECUTION_FAILED", "Simulated failure of the final payment.")
            self._mark_goal(src)                                     # a goal reached before spending stays recorded
            src["balance"] -= d.amount + d.fee
            main_id = f"TX-{next(self._tx_counter)}"
            if d.kind == INTERNAL:
                dst = own[d.destination_bucket_id]
                if not self.policy.can_receive(dst, "internal")[0]:
                    raise SoleError("DESTINATION_BUCKET_INELIGIBLE", "The destination bucket can no longer receive it.")
                dst["balance"] += d.amount
                self._mark_goal(dst)
                rows.append(self._row(main_id, INTERNAL, d.amount, d.fee, "internal", f"{src['name']} to {dst['name']}",
                                      src["bucket_id"], dst["bucket_id"], composite_id if d.composite else None))
            else:
                if r_bucket is not None:
                    r_bucket["balance"] += d.amount
                row = self._row(main_id, d.kind, d.amount, d.fee, "debit",
                                ("Transfer to " if d.kind == TRANSFER else "") + d.recipient["name"], src["bucket_id"],
                                None, composite_id if d.composite else None)
                row["contact_id"] = d.recipient["id"] if d.kind == TRANSFER else None
                row["biller"] = d.recipient["id"] if d.kind == BILL_PAYMENT else None
                row["category"] = BILLERS[d.recipient["id"]]["category"] if d.kind == BILL_PAYMENT else None
                if r_bucket is not None:
                    row["recipient_bucket_name"] = r_bucket["name"]
                rows.append(row)
            if any(b["balance"] < 0 for b in own.values()):         # 3. accounting invariants before commit
                raise SoleError("EXECUTION_FAILED", "A bucket would become negative. Nothing was sent.")
            wallet_after = self.wallet_total(c)
            if wallet_before - wallet_after != d.wallet_deduction:
                raise SoleError("RECONCILIATION_FAILED", "The balances did not reconcile. Nothing was sent.")
        except SoleError:
            balances, rbal, n = snapshot                             # rollback: every balance restored
            for i, (bal, reached) in balances.items():
                own[i]["balance"], own[i]["goal_reached"] = bal, reached
            if r_bucket is not None:
                r_bucket["balance"] = rbal
            del c["transactions"][n:]
            raise
        c["transactions"].extend(rows)
        if d.bill_id:
            for b in c["bills"]:
                if b["id"] == d.bill_id and to_cents(b["amount"]) <= d.amount:
                    b["status"] = "paid"
        view = self.draft_public(d)          # (balances now reflect execution; recompute "after" from the plan)
        d.status = EXECUTED
        receipt = {"receipt_id": f"RCPT-{main_id}", "transaction_id": main_id, "draft_id": d.id, "type": d.kind,
                   "recipient_name": d.recipient["name"], "amount": fmt(d.amount), "fee": fmt(d.fee),
                   "total": fmt(d.total), "currency": CURRENCY, "date": self.today.isoformat(),
                   "new_available_balance": fmt(self.wallet_total(c) - sum(b.get("held", 0) for b in c["buckets"])),
                   "new_wallet_balance": fmt(self.wallet_total(c)), "simulated": True, "composite": d.composite,
                   "total_fees": fmt(d.fee + d.internal_fees), "total_wallet_deduction": fmt(d.wallet_deduction),
                   "source_bucket": {**self._compact(own[d.source_bucket_id]),
                                     "balance_after": fmt(own[d.source_bucket_id]["balance"])},
                   "resulting_balances": [{**self._compact(own[i]), "after": fmt(own[i]["balance"])}
                                          for i in dict.fromkeys([d.source_bucket_id] + [m["from_bucket_id"] for m in d.movements]
                                                                 + ([d.destination_bucket_id] if d.kind == INTERNAL else []))],
                   "audit": {"composite_id": composite_id if d.composite else None,
                             "movement_transaction_ids": [r["id"] for r in rows],
                             "wallet_before": fmt(wallet_before), "wallet_after": fmt(self.wallet_total(c)),
                             "reconciled": True}}
        if "destination_bucket" in view:
            receipt["destination_bucket"] = {k: v for k, v in view["destination_bucket"].items()
                                             if k not in ("balance_before", "balance_after")}
        if d.composite:
            receipt["movements"] = view.get("movements")
            receipt["fee_savings"] = view.get("fee_savings")
        d.receipt = receipt
        self.idempotency[key] = receipt["receipt_id"]
        self.executions.append({"draft_id": d.id, "transaction_id": main_id, "customer_id": ctx.customer_id,
                                "composite_id": composite_id if d.composite else None,
                                "movements": [r["id"] for r in rows]})
        return dict(receipt)

    def _mark_goal(self, b: dict) -> None:
        if b.get("goal") and b["balance"] >= b["goal"]:
            b["goal_reached"] = True

    def _row(self, tx_id, kind, amount, fee, direction, description, bucket_id, to_bucket_id, composite_id) -> dict:
        return {"id": tx_id, "date": self.today.isoformat(), "type": kind, "amount": fmt(amount), "fee": fmt(fee),
                "direction": direction, "description": description, "contact_id": None, "biller": None,
                "category": None, "bucket_id": bucket_id, "to_bucket_id": to_bucket_id, "composite_id": composite_id}

    # ------------------------------------------------------------------ diagnostics
    def reconciliation(self, customer_id: str) -> dict:
        c = self.data[customer_id]
        return {"wallet_balance": fmt(self.wallet_total(c)), "bucket_count": len(c["buckets"]),
                "negative_buckets": [b["bucket_id"] for b in c["buckets"] if b["balance"] < 0],
                "reconciled": all(b["balance"] >= 0 for b in c["buckets"])}
