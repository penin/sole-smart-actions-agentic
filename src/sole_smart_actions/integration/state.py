"""Session, interaction and request state for /api/v1.

``SessionStore`` is the abstraction; ``InMemorySessionStore`` is the implementation for local development, tests and
evaluation. It is NOT suitable for an unrestricted multi-instance deployment (state lives in one process): a
distributed implementation (e.g. Azure Cache for Redis) must provide the same operations atomically, including the
per-session lock and per-customer counters. No Redis dependency is required for the demo.

* Every session is bound to the authenticated customer; another customer's session id looks exactly like an unknown
  one (no disclosure). Sessions expire (sliding TTL).
* Every structured interaction is bound to its session and customer, single-use, expires, and is valid only for the
  latest response (a newer turn makes older interactions stale).
* ``request_id`` deduplication: the same id with the same payload returns the stored response; with a different
  payload it is a conflict.
* One request at a time per session (lock); limited concurrent requests and requests per minute per CUSTOMER (so
  opening more sessions does not bypass the limits).
"""

from __future__ import annotations

import collections
import hashlib
import json
import secrets
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class StateError(Exception):
    def __init__(self, code: str, message: str, status: int, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.status, self.retryable = code, message, status, retryable


@dataclass
class Interaction:
    interaction_id: str
    session_id: str
    customer_id: str
    actions: dict                       # action -> {"options": {option_id: payload}, "kind": ...}
    created_at: float
    expires_at: float
    turn: int
    used: bool = False


@dataclass
class Session:
    session_id: str
    customer_id: str
    conversation_id: str
    preferred_language: str
    channel: str
    created_at: float
    expires_at: float
    turn: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    requests: "collections.OrderedDict[str, tuple[str, dict]]" = field(default_factory=collections.OrderedDict,
                                                                         repr=False)
    interactions: dict = field(default_factory=dict, repr=False)


def payload_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class SessionStore(ABC):
    """Operations a production state store must provide (atomically, across instances)."""

    @abstractmethod
    def create(self, customer_id: str, conversation_id: str, preferred_language: str, channel: str) -> Session: ...

    @abstractmethod
    def get(self, customer_id: str, session_id: str) -> Session: ...

    @abstractmethod
    def delete(self, customer_id: str, session_id: str) -> Session: ...

    @abstractmethod
    def add_interaction(self, session: Session, actions: dict) -> Interaction: ...

    @abstractmethod
    def take_interaction(self, session: Session, interaction_id: str, action: str,
                         consume: bool = True) -> Interaction: ...

    @abstractmethod
    def remembered(self, session: Session, request_id: str, h: str) -> dict | None: ...

    @abstractmethod
    def remember(self, session: Session, request_id: str, h: str, response: dict) -> None: ...

    @abstractmethod
    def healthy(self) -> bool: ...


class InMemorySessionStore(SessionStore):
    kind = "in_memory"

    def __init__(self, ttl: int, interaction_ttl: int, max_sessions_per_customer: int, cache_size: int = 50,
                 clock=time.time):
        self.ttl, self.interaction_ttl, self.max_sessions = ttl, interaction_ttl, max_sessions_per_customer
        self.cache_size, self.clock = cache_size, clock
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def _purge(self) -> None:
        now = self.clock()
        for sid in [k for k, s in self._sessions.items() if s.expires_at <= now]:
            del self._sessions[sid]

    def create(self, customer_id, conversation_id, preferred_language, channel) -> Session:
        with self._lock:
            self._purge()
            mine = sorted((s for s in self._sessions.values() if s.customer_id == customer_id), key=lambda s: s.created_at)
            while len(mine) >= self.max_sessions:           # oldest session ends (bounded state per customer)
                del self._sessions[mine.pop(0).session_id]
            now = self.clock()
            s = Session(f"ses_{secrets.token_urlsafe(18)}", customer_id, conversation_id, preferred_language, channel,
                        now, now + self.ttl)
            self._sessions[s.session_id] = s
            return s

    def get(self, customer_id, session_id) -> Session:
        with self._lock:
            s = self._sessions.get(str(session_id or ""))
            if s is None or s.customer_id != customer_id:      # unknown OR another customer's: same answer
                raise StateError("SESSION_NOT_FOUND", "That conversation was not found.", 404)
            if s.expires_at <= self.clock():
                del self._sessions[s.session_id]
                raise StateError("SESSION_EXPIRED", "Your conversation has expired. Please start a new one.", 410)
            s.expires_at = self.clock() + self.ttl              # sliding expiry
            return s

    def delete(self, customer_id, session_id) -> Session:
        s = self.get(customer_id, session_id)
        with self._lock:
            self._sessions.pop(s.session_id, None)
        return s

    def add_interaction(self, session, actions) -> Interaction:
        now = self.clock()
        i = Interaction(f"int_{secrets.token_urlsafe(12)}", session.session_id, session.customer_id, actions, now,
                        now + self.interaction_ttl, session.turn)
        # keep recent ones (bounded, until they expire) so a late or repeated answer gets a precise error
        recent = sorted((v for v in session.interactions.values() if v.expires_at > now), key=lambda v: v.created_at)
        session.interactions = {v.interaction_id: v for v in recent[-20:]}
        session.interactions[i.interaction_id] = i
        return i

    def take_interaction(self, session, interaction_id, action, consume: bool = True) -> Interaction:
        i = session.interactions.get(str(interaction_id or ""))
        if i is None or i.customer_id != session.customer_id or i.session_id != session.session_id:
            raise StateError("INTERACTION_NOT_FOUND", "That option is no longer available.", 404)
        if i.used:
            raise StateError("INTERACTION_USED", "That option was already used.", 409)
        if i.expires_at <= self.clock():
            raise StateError("INTERACTION_EXPIRED", "That option has expired. Please ask again.", 410)
        if i.turn != session.turn:
            raise StateError("INTERACTION_STALE", "The conversation has moved on; that option is no longer valid.", 409)
        if action not in i.actions:
            raise StateError("ACTION_NOT_PERMITTED", "That action is not available here.", 422)
        if consume:
            i.used = True
        return i

    def remembered(self, session, request_id, h) -> dict | None:
        hit = session.requests.get(request_id)
        if hit is None:
            return None
        if hit[0] != h:
            raise StateError("DUPLICATE_REQUEST_ID", "This request_id was already used for a different request.", 409)
        return hit[1]

    def remember(self, session, request_id, h, response) -> None:
        session.requests[request_id] = (h, response)
        while len(session.requests) > self.cache_size:
            session.requests.popitem(last=False)

    def healthy(self) -> bool:
        return True

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)


class CustomerLimiter:
    """Requests per minute and concurrent requests per authenticated customer (across all sessions)."""

    def __init__(self, per_minute: int, concurrent: int, clock=time.monotonic):
        self.per_minute, self.concurrent, self.clock = per_minute, concurrent, clock
        self._hits: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self._active: dict[str, int] = collections.defaultdict(int)
        self._lock = threading.Lock()

    def enter(self, customer_id: str) -> None:
        now = self.clock()
        with self._lock:
            hits = self._hits[customer_id]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                raise StateError("RATE_LIMITED", "Too many requests. Please wait a moment.", 429, retryable=True)
            if self._active[customer_id] >= self.concurrent:
                raise StateError("TOO_MANY_CONCURRENT_REQUESTS", "Another request is still being processed.", 429,
                                 retryable=True)
            hits.append(now)
            self._active[customer_id] += 1

    def leave(self, customer_id: str) -> None:
        with self._lock:
            self._active[customer_id] = max(0, self._active[customer_id] - 1)
