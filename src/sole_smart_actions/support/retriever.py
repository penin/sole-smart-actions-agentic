"""Ranked FAQ retrieval: TF-IDF vectors + cosine similarity (local, in memory, no LLM, no paid service).

Two vector spaces are combined:

* word level (unigrams + bigrams, sublinear TF): exact vocabulary ("GroupWealth", "statement", "biller");
* character level (3-5 character n-grams within words): spelling variations ("grup welth", "pasword"), inflections
  and partially shared iTaukei / English forms.

``score = word_weight * cos(word) + (1 - word_weight) * cos(char)``. A cosine similarity says how much vocabulary a
question shares with a record. It is NOT a calibrated probability that the record answers the question.

The ``Retriever`` protocol is all the rest of the system depends on, so an embedding or hybrid retriever can be
dropped in later without touching the agent (``build`` once per knowledge-base version, ``search`` per question).
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Function words carry no topic. Removing them keeps "How do I ...?" questions from matching each other on phrasing.
STOPWORDS = set("""a an the and or but if of to in on at for from with by as is are was were be been being am do does did
doing done have has had i me my mine we our you your it its this that these those there here what which who whom whose
when where why how can could would should will shall may might must please kindly just also about into than then so
too very any some all no not yes ok okay hi hello thanks thank sole app im i'm i've ive i'd want need like know tell
get""".split()) | {  # ("id" is NOT a stopword: it is the identity document in "Why do you need my ID?")  # iTaukei function words (draft list, pending fluent-speaker review)
    "na", "e", "ena", "ni", "ka", "vei", "au", "o", "kei", "me", "meu", "sa", "mo", "ko", "qo", "oqo", "ga", "mada",
    "beka", "tiko", "rawa", "kerekere", "vinaka", "noqu", "nomu", "dou", "keitou", "keda",
    # question words and pronouns / particles (the iTaukei counterparts of how / what / I / my / one ...)
    "vakacava", "cava", "niu", "nai", "i", "kina", "taka", "dua", "tale", "se", "mai", "ki", "qai", "via", "kemuni",
    "iko", "koya", "ira", "era", "eda", "keimami", "ta", "na'u", "keu", "meu", "nona", "kena", "vua", "sara", "tu"}
TOKEN = re.compile(r"[a-z0-9][a-z0-9'\-]*")


def normalize_text(text: str) -> str:
    """Lower-case, strip accents, keep words and numbers, drop function words."""
    t = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii").lower()
    words = [w.strip("'-") for w in TOKEN.findall(t)]
    return " ".join(w for w in words if w and w not in STOPWORDS)


@dataclass(frozen=True)
class IndexedDoc:
    doc_id: str
    text: str                      # everything indexed for this view of the record (question, aliases, answer, ...)
    view: str = "en"               # language view ("en", "fj"): a question can be searched against some views only


@dataclass(frozen=True)
class ScoredDoc:
    doc_id: str
    score: float                    # the active mode's relevance score (TF-IDF cosine / semantic cosine / calibrated)
    word_score: float
    char_score: float
    tfidf_score: float | None = None
    semantic_score: float | None = None
    rrf: float | None = None        # hybrid: reciprocal rank fusion score (ranking only)
    tfidf_rank: int | None = None
    semantic_rank: int | None = None


class Retriever(Protocol):
    name: str

    def build(self, docs: list[IndexedDoc]) -> None: ...

    def search(self, query: str, k: int | None = None) -> list[ScoredDoc]: ...

    def describe(self) -> dict: ...


class TfidfRetriever:
    name = "tfidf_word_char_cosine"

    def __init__(self, word_weight: float = 0.6):
        self.word_weight = float(word_weight)
        self.ids: list[str] = []
        self.word = self.char = None
        self.word_m = self.char_m = None
        self.build_ms = 0.0
        self.vocabulary_size = 0

    def build(self, docs: list[IndexedDoc]) -> None:
        start = time.perf_counter()
        self.ids = [d.doc_id for d in docs]
        self.view_tags = np.asarray([d.view for d in docs])
        texts = [normalize_text(d.text) or "empty" for d in docs]
        if not docs:
            self.word = self.char = None
            self.build_ms = 0.0
            return
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[^ ]+",
                                    lowercase=False)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=False)
        self.word_m = self.word.fit_transform(texts)
        self.char_m = self.char.fit_transform(texts)
        self.vocabulary_size = len(self.word.vocabulary_)
        self.unigrams = sorted(t for t in self.word.vocabulary_ if " " not in t and len(t) >= 3 and not t.isdigit())
        self.build_ms = (time.perf_counter() - start) * 1000

    SUFFIXES = ("s", "es", "d", "ed", "ing", "er", "ers", "ion", "ions", "ly")

    def spelling_corrections(self, query: str, cutoff: float = 0.85) -> dict[str, str]:
        """Likely misspellings -> the closest knowledge-base word ("contct" -> "contact", "grup" -> "group").

        Conservative: same first letter, high similarity, and inflections ("started" / "start") are left to the
        character n-grams, so ordinary words outside the FAQ vocabulary are not "corrected" into other words."""
        import difflib
        if not getattr(self, "unigrams", None):
            return {}
        out = {}
        for w in normalize_text(query).split():
            if len(w) < 4 or w in self.word.vocabulary_ or w.isdigit():
                continue
            for m in difflib.get_close_matches(w, self.unigrams, n=3, cutoff=cutoff):
                short, long_ = sorted((w, m), key=len)
                inflection = long_.startswith(short) and long_[len(short):] in self.SUFFIXES
                if m != w and m[0] == w[0] and not inflection:
                    out[w] = m
                    break
        return out

    def search(self, query: str, k: int | None = None, views: set | None = None) -> list[ScoredDoc]:
        if not self.ids or self.word is None:
            return []
        q = normalize_text(query)
        if not q:
            return []
        # rows are L2-normalised by TfidfVectorizer, so the dot product is the cosine similarity
        w = (self.word_m @ self.word.transform([q]).T).toarray().ravel()
        c = (self.char_m @ self.char.transform([q]).T).toarray().ravel()
        s = self.word_weight * w + (1 - self.word_weight) * c
        if views:                                   # e.g. an English question is matched against English views only
            s = np.where(np.isin(self.view_tags, list(views)), s, -1.0)
        # A record may be indexed as several views (one per language); results are deduplicated by record id,
        # keeping each record's best view.
        order = np.argsort(-s, kind="stable")
        out, seen = [], set()
        for i in order:
            if self.ids[i] in seen:
                continue
            if s[i] < 0:
                break
            seen.add(self.ids[i])
            out.append(ScoredDoc(self.ids[i], round(float(s[i]), 4), round(float(w[i]), 4), round(float(c[i]), 4),
                                 tfidf_score=round(float(s[i]), 4)))
            if k is not None and len(out) >= k:
                break
        return out

    def describe(self) -> dict:
        return {"engine": self.name, "word_weight": self.word_weight, "documents": len(self.ids),
                "word_vocabulary": self.vocabulary_size, "build_ms": round(self.build_ms, 2),
                "score_meaning": "combined cosine similarity (vocabulary overlap); not a probability of correctness"}


def make_retriever(engine: str = "tfidf", **kw) -> Retriever:
    if engine == "tfidf":
        return TfidfRetriever(**kw)
    raise ValueError(f"unknown retrieval engine '{engine}' (available: tfidf)")
