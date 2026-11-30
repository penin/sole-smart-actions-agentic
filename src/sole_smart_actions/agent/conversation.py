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
    turns: int = 0

    def set_draft(self, d: dict) -> None:
        self.draft = {k: d[k] for k in ("draft_id", "type", "version", "status", "recipient_name", "amount", "fee",
                                        "total", "currency")}

    def clear_task(self) -> None:
        self.intent = self.amount = self.biller_id = self.awaiting = None
        self.contact_candidates, self.selected_contact, self.draft = [], None, None

    def add_history(self, role: str, text: str) -> None:
        self.history.append(Message(role=role, content=text))
        self.history = self.history[-MAX_HISTORY_MESSAGES:]

    def active(self) -> bool:
        """True while a task is in progress (pending question, candidates or a draft)."""
        return bool(self.awaiting or self.contact_candidates or (self.draft and self.draft.get("status") == "prepared")
                    or self.amount or self.selected_contact)

    def context(self) -> dict:
        """The structured state shown to the agent each turn (no profile data, balances or other customers)."""
        out = {"intent": self.intent, "amount": self.amount, "awaiting": self.awaiting,
               "contact_candidates": [{"option": i + 1, **c} for i, c in enumerate(self.contact_candidates)] or None,
               "selected_contact": self.selected_contact, "biller_id": self.biller_id, "draft": self.draft}
        return {k: v for k, v in out.items() if v}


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
