"""Sole support terminology (``config/support_synonyms.yaml``): synonyms, topics and generic words.

Kept out of the code so Sole staff or developers can extend it. The file is re-read when it changes on disk (checked
at most every two seconds), so a new synonym is live without a restart; ``version`` (a content hash) is part of the
answer-cache key, so cached answers never outlive a terminology change.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from dataclasses import dataclass, field

import yaml

from ..config import resolve
from .retriever import normalize_text

PATH = "config/support_synonyms.yaml"


def _phrase_re(phrases: list[str]) -> re.Pattern | None:
    ps = sorted({p.strip().lower() for p in phrases if p and p.strip()}, key=len, reverse=True)
    if not ps:
        return None
    return re.compile(r"(?<![\w-])(" + "|".join(re.escape(p) for p in ps) + r")(?![\w-])", re.I)


@dataclass
class Lexicon:
    version: str = "none"
    synonyms: list = field(default_factory=list)      # [(canonical, phrase_re, not_with_re)]
    topics: list = field(default_factory=list)        # [(label, term_re)]
    generic: frozenset = frozenset()

    @classmethod
    def from_text(cls, text: str) -> "Lexicon":
        doc = yaml.safe_load(text) or {}
        syn = []
        for s in doc.get("synonyms") or []:
            r = _phrase_re(s.get("phrases") or [])
            if r is not None and s.get("canonical"):
                syn.append((str(s["canonical"]).lower(), r, _phrase_re(s.get("not_with") or [])))
        top = []
        for t in doc.get("topics") or []:
            r = _phrase_re(t.get("terms") or [])
            if r is not None and t.get("label"):
                top.append((str(t["label"]), r))
        return cls(version=hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], synonyms=syn, topics=top,
                   generic=frozenset(w.lower() for w in doc.get("generic") or []))

    def expand(self, text: str) -> tuple[str, list[dict]]:
        """(text + canonical terms, [{phrase, canonical}]). The customer's words are kept."""
        low = (text or "").lower()
        applied, extra = [], []
        for canonical, r, not_with in self.synonyms:
            m = r.search(low)
            if not m or (not_with is not None and not_with.search(low)):
                continue
            if re.search(rf"(?<![\w-]){re.escape(canonical)}(?![\w-])", low) or canonical in extra:
                continue                               # already in the customer's words
            applied.append({"phrase": m.group(1), "canonical": canonical})
            extra.append(canonical)
        return ((text + " " + " ".join(extra)).strip() if extra else text), applied

    def topics_in(self, text: str) -> list[str]:
        expanded, _ = self.expand(text)
        low = expanded.lower()
        return [label for label, r in self.topics if r.search(low)]

    def content_words(self, text: str) -> list[str]:
        """Topic-bearing words: function words, generic words and references removed."""
        return [w for w in normalize_text(text).split() if w not in self.generic and w not in REFERENCE_WORDS]


REFERENCE_WORDS = {"it", "its", "that", "this", "these", "those", "they", "them", "there", "one", "same"}

_lock = threading.Lock()
_cache: dict = {"lex": None, "sig": None, "checked": 0.0}


def get_lexicon() -> Lexicon:
    """The current lexicon; re-read if the file changed (checked at most every 2 s). An invalid file keeps the
    previous valid lexicon (or an empty one) so a typo can never stop support answers."""
    now = time.monotonic()
    with _lock:
        if _cache["lex"] is not None and now - _cache["checked"] < 2.0:
            return _cache["lex"]
        _cache["checked"] = now
        path = resolve(PATH)
        try:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            sig = None
        if sig == _cache["sig"] and _cache["lex"] is not None:
            return _cache["lex"]
        try:
            lex = Lexicon.from_text(path.read_text(encoding="utf-8")) if sig else Lexicon()
            _cache.update(lex=lex, sig=sig)
        except (yaml.YAMLError, OSError, TypeError, AttributeError):
            if _cache["lex"] is None:
                _cache["lex"] = Lexicon()
        return _cache["lex"]
