"""Lightweight resource protection in front of the ASR service (in process; no external infrastructure).

* per-session rate limit (sliding window), so repeated uploads cannot monopolise the model;
* bounded concurrency: at most ``max_concurrent`` transcriptions in flight plus ``max_queue`` waiting; beyond that the
  request is refused at once (no unbounded queue that could stall the banking API's worker threads);
* duplicate prevention: identical audio from the same session while the first is in flight (double click / retry) is
  refused instead of transcribed twice;
* never retries.
"""

from __future__ import annotations

import collections
import hashlib
import threading
import time


class GuardError(Exception):
    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


class AsrGuard:
    def __init__(self, *, max_concurrent: int = 1, max_queue: int = 2, rate_per_minute: int = 10, clock=time.monotonic):
        self.max_in_flight = max_concurrent + max_queue
        self.rate_per_minute, self.clock = rate_per_minute, clock
        self._lock = threading.Lock()
        self._in_flight = 0
        self._hashes: set[tuple[str, str]] = set()
        self._hits: dict[str, collections.deque] = collections.defaultdict(collections.deque)

    def acquire(self, session: str, audio: bytes) -> tuple[str, str]:
        key = (session, hashlib.sha256(audio).hexdigest())
        now = self.clock()
        with self._lock:
            hits = self._hits[session]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.rate_per_minute:
                raise GuardError("RATE_LIMITED", "Too many voice requests. Please wait a moment or type your command.", 429)
            if key in self._hashes:
                raise GuardError("DUPLICATE_REQUEST", "This recording is already being transcribed.", 409)
            if self._in_flight >= self.max_in_flight:
                raise GuardError("ASR_BUSY", "Speech recognition is busy. Please try again or type your command.", 503)
            hits.append(now)
            self._hashes.add(key)
            self._in_flight += 1
        return key

    def release(self, key: tuple[str, str]) -> None:
        with self._lock:
            self._hashes.discard(key)
            self._in_flight = max(0, self._in_flight - 1)

    @property
    def in_flight(self) -> int:
        return self._in_flight
