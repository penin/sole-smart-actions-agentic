"""Conversation state per authenticated customer session.

Structured state (intent, amount, contact candidates, selected recipient, biller, pending question, draft, preferred
language) survives across turns; the text history is bounded. Tool chatter is not replayed in later turns: what it
established lives in the structured state instead (fewer tokens, nothing lost). Conversations are keyed by customer,
so one customer can never load another's state.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from .providers.base import Message

MAX_HISTORY_MESSAGES = 10
CONVERSATION_TTL_SECONDS = 30 * 60


@dataclass
class ConversationState:
    conversation_id: str
    customer_id: str
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    preferred_language: str | None = None          # "en" | "fj" (session response language)
    history: list[Message] = field(default_factory=list)
    intent: str | None = None
    amount: str | None = None
    contact_candidates: list[dict] = field(default_factory=list)
    selected_contact: dict | None = None
    biller_id: str | None = None
    awaiting: str | None = None
    draft: dict | None = None                       # {draft_id, type, version, status, recipient_name, amount, total}
    support_context: dict | None = None             # last support topic (follow-ups, "can you do it for me?")
    # Buckets: what is resolved so far for a payment that is not drafted yet, and the options offered to the customer.
    pending_payment: dict | None = None             # {kind, contact_id | biller_id, amount, destination_bucket_id}
    source_bucket: dict | None = None               # {bucket_id, name} chosen / named by the customer
    destination_bucket: dict | None = None          # {bucket_id, name, owner}
    bucket_candidates: list[dict] = field(default_factory=list)          # offered source / destination buckets
    bucket_candidates_purpose: str | None = None
    bucket_candidates_reason: str | None = None     # "eligible" (payment options) | "ambiguous" (several matches)
    recipient_bucket_candidates: list[dict] = field(default_factory=list)
    plan_id: str | None = None                      # last backend consolidation plan
    # Budget planning and bucket creation (trusted backend state; the model only sees a compact summary)
    budget_plan: dict | None = None                 # {plan_id, version, income, lines[...]} (integer cents)
    creation_pending: dict | None = None            # a bucket creation waiting for the customer (similar / category / goal)
    setup_pending: dict | None = None               # {kind: creation | budget, action} waiting for a funding bucket
    turns: int = 0

    def set_draft(self, d: dict) -> None:
        self.draft = {k: d[k] for k in ("draft_id", "type", "version", "status", "recipient_name", "amount", "fee",
                                        "total", "currency")}
        for k in ("composite", "total_wallet_deduction"):
            if d.get(k) not in (None, False):
                self.draft[k] = d[k]
        for k in ("source_bucket", "destination_bucket"):
            if d.get(k):
                self.draft[k] = d[k]["name"]

    def clear_task(self) -> None:
        self.intent = self.amount = self.biller_id = self.awaiting = None
        self.contact_candidates, self.selected_contact, self.draft = [], None, None
        self.pending_payment = self.source_bucket = self.destination_bucket = self.plan_id = None
        self.bucket_candidates, self.recipient_bucket_candidates, self.bucket_candidates_purpose = [], [], None
        self.creation_pending = self.setup_pending = None

    def clear_planning(self) -> None:
        self.budget_plan = self.creation_pending = self.setup_pending = None

    def add_history(self, role: str, text: str) -> None:
        self.history.append(Message(role=role, content=text))
        self.history = self.history[-MAX_HISTORY_MESSAGES:]

    def active(self) -> bool:
        """True while a task is in progress (pending question, candidates or a draft)."""
        return bool(self.awaiting or self.contact_candidates or (self.draft and self.draft.get("status") == "prepared")
                    or self.amount or self.selected_contact or self.pending_payment or self.bucket_candidates
                    or self.recipient_bucket_candidates or self.budget_plan or self.creation_pending)

    def context(self) -> dict:
        """The structured state shown to the agent each turn (no profile data, balances or other customers)."""
        out = {"intent": self.intent, "amount": self.amount, "awaiting": self.awaiting,
               "contact_candidates": [{"option": i + 1, **c} for i, c in enumerate(self.contact_candidates)] or None,
               "selected_contact": self.selected_contact, "biller_id": self.biller_id, "draft": self.draft,
               "support_topic": ({k: self.support_context.get(k) for k in ("topic", "topic_label", "category", "offer",
                                                                           "entities")}
                                 if self.support_context else None),
               "pending_payment": self.pending_payment, "source_bucket": self.source_bucket,
               "destination_bucket": self.destination_bucket, "plan_id": self.plan_id,
               "bucket_candidates": [{"option": i + 1, **{k: v for k, v in b.items() if k != "display"}}
                                     for i, b in enumerate(self.bucket_candidates)] or None,
               "bucket_candidates_purpose": self.bucket_candidates_purpose if self.bucket_candidates else None,
               "recipient_bucket_candidates": [{"option": i + 1, **{k: v for k, v in b.items() if k != "display"}}
                                               for i, b in enumerate(self.recipient_bucket_candidates)] or None,
               "budget_plan": self._plan_summary(), "creation_pending": ({k: v for k, v in self.creation_pending.items()
                                                                          if k in ("stage", "name", "category_key",
                                                                                   "goal", "amount")}
                                                                         if self.creation_pending else None),
               "setup_pending": self.setup_pending}
        return {k: v for k, v in out.items() if v}


    def _plan_summary(self) -> dict | None:
        """Compact plan for the model (amounts as text, no presentation metadata, no balances)."""
        p = self.budget_plan
        if not p:
            return None
        from ..mock_sole.money import fmt
        inc = p["income"]
        return {"plan_id": p["plan_id"], "version": p["version"],
                "income": fmt(inc["amount"]) if inc.get("amount") is not None else None,
                "income_frequency": inc.get("frequency"),
                "lines": [{"line_id": ln["line_id"], "purpose": ln["purpose"], "amount": fmt(ln["amount"]),
                           "frequency": ln.get("frequency"), "choice": ln.get("choice")} for ln in p["lines"]]}


class ConversationStore:
    def __init__(self, ttl: int = CONVERSATION_TTL_SECONDS, clock=time.time):
        self.ttl, self.clock = ttl, clock
        self._items: dict[tuple[str, str], ConversationState] = {}
        self._lock = threading.Lock()

    def new(self, customer_id: str, preferred_language: str | None = None) -> ConversationState:
        c = ConversationState(f"CONV-{uuid.uuid4().hex[:12]}", customer_id, preferred_language=preferred_language,
                              created_at=self.clock(), updated_at=self.clock())
        with self._lock:
            self._items[(customer_id, c.conversation_id)] = c
        return c

    def get_or_create(self, customer_id: str, conversation_id: str | None,
                      preferred_language: str | None = None) -> tuple[ConversationState, bool]:
        """Returns (state, is_new). An unknown, expired or other customer's id silently starts a new conversation."""
        with self._lock:
            c = self._items.get((customer_id, conversation_id or ""))
            if c and self.clock() - c.updated_at > self.ttl:
                del self._items[(customer_id, c.conversation_id)]
                c = None
        if c is None:
            return self.new(customer_id, preferred_language), True
        return c, False

    def drop(self, customer_id: str, conversation_id: str) -> None:
        with self._lock:
            self._items.pop((customer_id, conversation_id), None)

    def reset(self) -> None:
        with self._lock:
            self._items.clear()
