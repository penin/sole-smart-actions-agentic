"""Knowledge gaps: questions the assistant could not answer reliably, grouped so staff see recurring needs.

Privacy: no customer id, session, contact data or conversation is stored, only a SANITISED question, its language,
the reason it was not answered, the best retrieval score and timestamps. Before anything is written:

* a message that looks like it discloses a credential (PIN, password, OTP, passcode, card number) is not stored at all:
  only the fact that a question was withheld (reason + language + time) is kept;
* e-mail addresses, phone / account / card numbers and long digit runs, internal references and the signed-in
  customer's contact names are replaced by placeholders ([email], [number], [ref], [name]).

Similar questions are grouped (TF-IDF cosine over the sanitised text) and the group frequency is what staff sort by.
Customer conversations never become knowledge automatically: a gap only turns into a DRAFT FAQ when staff do it.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from .retriever import normalize_text
from .schema import now_iso
from .storage import atomic_write_json, file_lock, read_json

CREDENTIAL = re.compile(
    r"\b(pin|password|passcode|pass code|otp|one[- ]time (pass)?code|verification code|cvv)\b\s*(number\s*)?"
    r"(is|was|:|=|-)\s*['\"]?\S{3,}|"                                   # "my PIN is 1234", "password: hunter22"
    r"\b(pin|otp|code|cvv)\b\D{0,15}\b\d{4,8}\b|"                        # "my otp 559812 didn't work"
    r"\b\d{4,8}\b\D{0,12}\b(is|as) my (pin|otp|code|password)\b|"        # "1234 is my pin"
    r"\b(?:\d[ -]?){13,19}\b", re.I)                                     # card numbers
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_OR_ACCOUNT = re.compile(r"(?<![\w$])(?:\+?\d[\d -]{5,}\d)(?![\w.])")
REF = re.compile(r"\b(?:CUST|CON|DRF|BILL|CONV|REQ|TXN|RCPT)-[A-Z0-9-]+\b", re.I)


# Grouping only: words that mean the same support need map to one concept token, so "Why hasn't my RIA money
# arrived?" and "Why is my RIA deposit delayed?" form one recurring gap (delayed remittances).
CONCEPTS = {
    "c_delay": r"arrived?|arriving|delayed?|late|pending|stuck|missing|received?|receiving|long|waiting|yet|slow",
    "c_remittance": r"ria|remit\w*|overseas|abroad|international|western|moneygram|from (?:nz|australia|usa|uk)",
    "c_deposit": r"deposit\w*|top ?up|cash ?in",
    "c_transfer": r"transfer\w*|send|sent|sending",
    "c_money": r"money|funds|ilavo|payment",
    "c_access": r"log ?in|login|sign ?in|password|locked|access",
    "c_fees": r"fees?|charges?|cost",
}


def concept_text(text: str) -> str:
    base = normalize_text(text)
    tags = [c for c, pat in CONCEPTS.items() if re.search(rf"\b(?:{pat})\b", (text or "").lower())]
    return f"{base} {' '.join(tags)}".strip()


def sanitize(text: str, names: list[str] | None = None) -> tuple[str | None, list[str]]:
    """(sanitised text, or None if it cannot be stored safely; list of redaction kinds applied)."""
    t = " ".join((text or "").split())[:400]
    if not t:
        return None, ["empty"]
    if CREDENTIAL.search(t):
        return None, ["possible_credential"]
    kinds = []
    for pattern, label, kind in ((EMAIL, "[email]", "email"), (REF, "[ref]", "reference"),
                                 (PHONE_OR_ACCOUNT, "[number]", "number")):
        t, n = pattern.subn(label, t)
        if n:
            kinds.append(kind)
    for name in sorted({p for n in (names or []) for p in [n, *n.split()] if len(p) >= 3}, key=len, reverse=True):
        t, n = re.subn(rf"\b{re.escape(name)}\b", "[name]", t, flags=re.I)
        if n and "name" not in kinds:
            kinds.append("name")
    return t[:300], kinds


class KnowledgeGapStore:
    def __init__(self, runtime_dir: Path, group_threshold: float = 0.35, max_entries: int = 2000):
        self.path = Path(runtime_dir) / "knowledge_gaps.json"
        self.group_threshold, self.max_entries = group_threshold, max_entries
        self._lock = threading.Lock()

    def _load(self) -> dict:
        data = read_json(self.path, default=None) or {"groups": [], "next_id": 1}
        data.setdefault("groups", [])
        data.setdefault("next_id", len(data["groups"]) + 1)
        return data

    def _save(self, data: dict) -> None:
        atomic_write_json(self.path, data)

    def record(self, question: str, *, language: str | None, reason: str, top_score: float | None,
               names: list[str] | None = None, category: str | None = None, related: list[str] | None = None) -> dict:
        clean, kinds = sanitize(question, names)
        ts = now_iso()
        example = {"text": clean, "withheld": clean is None, "redactions": kinds, "language": language or "unknown",
                   "reason": reason, "top_score": None if top_score is None else round(float(top_score), 4), "at": ts}
        with self._lock, file_lock(self.path):
            data = self._load()
            groups = data["groups"]
            target = None
            if clean is None:
                target = next((g for g in groups if g.get("withheld") and g["reason"] == reason and g["status"] == "open"), None)
            else:
                target = self._similar_open_group(groups, clean, reason)
            if target is None:
                target = {"id": f"GAP-{data['next_id']:04d}", "representative": clean or
                          "[question not stored: it may have contained a PIN, password, OTP or card number]",
                          "withheld": clean is None, "reason": reason, "status": "open", "count": 0, "languages": {},
                          "reasons": {}, "examples": [], "first_seen": ts, "last_seen": ts, "category": category,
                          "related_faq_ids": [], "best_score": None, "resolution": None}
                data["next_id"] += 1
                groups.append(target)
            target["count"] += 1
            target["last_seen"] = ts
            lang = language or "unknown"
            target["languages"][lang] = target["languages"].get(lang, 0) + 1
            target["reasons"][reason] = target["reasons"].get(reason, 0) + 1
            if clean is not None and clean not in [e["text"] for e in target["examples"]]:
                target["examples"] = (target["examples"] + [example])[-10:]
            elif clean is None:
                target["examples"] = (target["examples"] + [example])[-3:]
            for fid in related or []:
                if fid not in target["related_faq_ids"]:
                    target["related_faq_ids"] = (target["related_faq_ids"] + [fid])[-6:]
            if top_score is not None:
                target["best_score"] = max(target["best_score"] or 0.0, round(float(top_score), 4))
            target["category"] = target.get("category") or category
            if len(groups) > self.max_entries:
                groups.sort(key=lambda g: (g["status"] == "open", g["last_seen"]))
                data["groups"] = groups[-self.max_entries:]
            self._save(data)
        return {"gap_id": target["id"], "stored_text": clean is not None, "redactions": kinds}

    def _similar_open_group(self, groups: list[dict], text: str, reason: str | None = None) -> dict | None:
        cand = [g for g in groups if g["status"] == "open" and not g.get("withheld")]
        if not cand:
            return None
        # 1. Same escalation reason and at least two shared support concepts (e.g. delay + remittance)
        mine = set(concept_text(text).split()) & set(CONCEPTS)
        best, shared_best = None, 1
        for g in cand:
            if reason and reason not in g.get("reasons", {}):
                continue
            theirs = set(concept_text(" ".join([g["representative"], *(e["text"] or "" for e in g["examples"])])).split())
            shared = len(mine & theirs)
            if shared > shared_best:
                best, shared_best = g, shared
        if best is not None:
            return best
        # 2. Otherwise lexical similarity (word + character TF-IDF)
        docs = [concept_text(" ".join([g["representative"], *(e["text"] or "" for e in g["examples"])])) or "x"
                for g in cand]
        q = concept_text(text) or "x"
        try:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(docs + [q])
            word = TfidfVectorizer(analyzer="word", token_pattern=r"[^ ]+").fit(docs + [q])
        except ValueError:
            return None
        sims = (0.5 * (vec.transform(docs) @ vec.transform([q]).T).toarray().ravel()
                + 0.5 * (word.transform(docs) @ word.transform([q]).T).toarray().ravel())
        best = int(sims.argmax())
        return cand[best] if sims[best] >= self.group_threshold else None

    def list(self, status: str | None = None, language: str | None = None, category: str | None = None,
             sort: str = "frequency") -> list[dict]:
        groups = self._load()["groups"]
        out = [g for g in groups if (not status or g["status"] == status)
               and (not language or language in g["languages"]) and (not category or g.get("category") == category)]
        key = (lambda g: (-g["count"], g["last_seen"])) if sort == "frequency" else (lambda g: g["last_seen"])
        out.sort(key=key, reverse=sort != "frequency")
        return out

    def get(self, gap_id: str) -> dict | None:
        return next((g for g in self._load()["groups"] if g["id"] == gap_id), None)

    def set_status(self, gap_id: str, status: str, actor: str = "admin", note: str = "", faq_id: str | None = None) -> dict:
        if status not in ("open", "resolved", "dismissed"):
            raise ValueError("status must be open, resolved or dismissed")
        with self._lock, file_lock(self.path):
            data = self._load()
            g = next((x for x in data["groups"] if x["id"] == gap_id), None)
            if g is None:
                raise KeyError(gap_id)
            g["status"] = status
            g["resolution"] = {"at": now_iso(), "by": actor[:80], "note": note[:300], "faq_id": faq_id} \
                if status != "open" else None
            self._save(data)
        return g

    def summary(self) -> dict:
        groups = self._load()["groups"]
        open_ = [g for g in groups if g["status"] == "open"]
        return {"open_groups": len(open_), "open_questions": sum(g["count"] for g in open_),
                "resolved": sum(1 for g in groups if g["status"] == "resolved"),
                "dismissed": sum(1 for g in groups if g["status"] == "dismissed")}
