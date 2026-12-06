"""Sole buckets: taxonomy, presentation metadata, deterministic eligibility rules, search and funding plans.

Everything that decides whether money may move lives here (and in ``bank.py``), in code. The language model never
decides eligibility, never computes a funding plan and never supplies presentation classes.

* ``BucketConfig``  the 43-row taxonomy (``config/bucket_taxonomy.yaml``) with stable composite keys
  (``utilities.electricity``; subcategory names are not unique) and validated presentation classes, plus the business
  rules (``config/bucket_policy.yaml``).
* ``BucketPolicy``  can this bucket fund / receive this kind of movement? Returns stable reason codes. Restrictions come
  from the trusted category, never from the customer-defined name.
* ``search_buckets`` resolves "my EFL money", "Electricity", "savings", "livaliva" ... to the customer's buckets;
  ambiguous references are reported, never silently resolved.
* ``bucket_references`` finds bucket mentions in a message ("from my Electricity bucket", "to Jone's Education
  bucket", "mai na noqu ... bucket").
* ``plan_funding`` deterministic consolidation planner (minimum movements, largest destination on ties, only the
  required amount moved, restricted funds never used).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from ..config import resolve

# Reason codes (stable; shown to the agent and in diagnostics, explained to customers by templates)
INSUFFICIENT_FUNDS = "INSUFFICIENT_FUNDS"
SAVINGS_LOCKED = "SAVINGS_LOCKED"
INVESTMENT_RESTRICTED = "INVESTMENT_RESTRICTED"
INVALID_DESTINATION = "INVALID_DESTINATION"
BUCKET_INACTIVE = "BUCKET_INACTIVE"
AMOUNT_REQUIRED = "AMOUNT_REQUIRED"
DESTINATION_REQUIRED = "DESTINATION_REQUIRED"
TRANSACTION_LIMIT_EXCEEDED = "TRANSACTION_LIMIT_EXCEEDED"
SAME_BUCKET = "SAME_BUCKET"
POLICY_UNCONFIRMED = "POLICY_UNCONFIRMED"      # a permission Sole has not confirmed: denied (conservative default)
UNKNOWN_CATEGORY = "UNKNOWN_CATEGORY"

REASON_TEXT = {
    INSUFFICIENT_FUNDS: "not enough available funds in this bucket (including the fee)",
    SAVINGS_LOCKED: "this Savings bucket is locked until its savings goal is reached",
    INVESTMENT_RESTRICTED: "Investment buckets can only pay Fijian Holdings Unit Trust (FHUT)",
    INVALID_DESTINATION: "this destination cannot receive this payment",
    BUCKET_INACTIVE: "this bucket is not active",
    AMOUNT_REQUIRED: "an amount is needed to check this",
    DESTINATION_REQUIRED: "a recipient or biller is needed to check this",
    TRANSACTION_LIMIT_EXCEEDED: "the amount is above the transaction limit",
    SAME_BUCKET: "the source and destination are the same bucket",
    POLICY_UNCONFIRMED: "this kind of movement is not available in the prototype (rule awaiting confirmation)",
    UNKNOWN_CATEGORY: "this bucket's category is not recognised",
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


# ---------------------------------------------------------------------------------------------------- configuration
@dataclass
class BucketConfig:
    taxonomy: dict
    policy: dict
    rows: dict = field(default_factory=dict)          # key -> row
    categories: dict = field(default_factory=dict)    # category_id -> label
    version: str = ""
    problems: list = field(default_factory=list)      # validation findings (invalid classes are replaced)

    def __post_init__(self):
        bg_ok = set(self.taxonomy.get("supported_background_classes") or [])
        icon_ok = set(self.taxonomy.get("supported_icon_classes") or [])
        self.fallback = dict(self.taxonomy.get("fallback_display") or {"background_class": "bg-gray",
                                                                       "icon_class": "bi-wallet2"})
        for r in self.taxonomy.get("rows") or []:
            cid, key = slug(r["category"]), f"{slug(r['category'])}.{slug(r['subcategory'])}"
            if key in self.rows:
                raise ValueError(f"duplicate taxonomy row {key}")
            display = {"background_class": r.get("background_class"), "icon_class": r.get("icon_class")}
            if display["background_class"] not in bg_ok or display["icon_class"] not in icon_ok:
                self.problems.append({"key": key, "display": display})
                display = {**self.fallback, "fallback": True}
            self.rows[key] = {"key": key, "category_id": cid, "category": r["category"],
                              "subcategory": r["subcategory"], "display": display}
            self.categories.setdefault(cid, r["category"])
        self.supported = (bg_ok, icon_ok)
        raw = yaml.safe_dump({"t": self.taxonomy, "p": self.policy}, sort_keys=True)
        self.version = f"{self.taxonomy.get('version', '0')}+{hashlib.sha256(raw.encode()).hexdigest()[:8]}"

    def row(self, key: str | None) -> dict | None:
        return self.rows.get(key or "")

    def display(self, key: str | None) -> dict:
        """Validated presentation metadata for a subcategory key (generic fallback if missing or invalid)."""
        row = self.rows.get(key or "")
        if row is None:
            return {**self.fallback, "fallback": True}
        d = row["display"]
        bg_ok, icon_ok = self.supported
        if d.get("background_class") not in bg_ok or d.get("icon_class") not in icon_ok:
            return {**self.fallback, "fallback": True}
        return dict(d)

    def public(self) -> dict:
        """Taxonomy for the frontend / a future Sole API consumer (cacheable by version)."""
        return {"version": self.version, "rows": [{"key": r["key"], "category_id": r["category_id"],
                                                    "category": r["category"], "subcategory": r["subcategory"],
                                                    "display": r["display"]} for r in self.rows.values()],
                "fallback_display": self.fallback, "cache_seconds": self.policy.get("taxonomy_cache_seconds", 3600)}


def load_bucket_config(taxonomy: dict | None = None, policy: dict | None = None) -> BucketConfig:
    if taxonomy is None and policy is None:
        return _cached_default()
    return BucketConfig(taxonomy or _read("config/bucket_taxonomy.yaml"), policy or _read("config/bucket_policy.yaml"))


def _read(rel: str) -> dict:
    return yaml.safe_load(Path(resolve(rel)).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _cached_default() -> BucketConfig:
    return BucketConfig(_read("config/bucket_taxonomy.yaml"), _read("config/bucket_policy.yaml"))


# ---------------------------------------------------------------------------------------------------- policy
class BucketPolicy:
    """Deterministic permissions. ``b`` is an internal bucket record (amounts in integer cents)."""

    def __init__(self, cfg: BucketConfig):
        self.cfg = cfg
        self.p = cfg.policy

    def policy_class(self, b: dict) -> str:
        cid = (self.cfg.row(b.get("subcategory_id")) or {}).get("category_id") or b.get("category_id")
        if cid not in self.cfg.categories:
            return "unknown"
        return self.p.get("policy_classes", {}).get(cid, self.p.get("default_policy_class", "ordinary"))

    def is_locked(self, b: dict) -> bool:
        if self.policy_class(b) != "savings":
            return False
        s = self.p.get("savings", {})
        if not s.get("lock_until_goal", True):
            return False
        goal = b.get("goal")
        if not goal:
            return bool(s.get("locked_without_goal", True))
        if b["balance"] >= goal:
            return False
        if s.get("relock_when_below_goal", True):
            return True
        return not b.get("goal_reached", False)

    def outgoing_class(self, b: dict) -> str:
        pc = self.policy_class(b)
        if pc == "savings":
            return "savings_locked" if self.is_locked(b) else "savings_unlocked"
        return pc

    def restrictions(self, b: dict) -> list[str]:
        out = []
        if b.get("status", "active") != "active":
            out.append(BUCKET_INACTIVE)
        pc = self.policy_class(b)
        if pc == "unknown":
            out.append(UNKNOWN_CATEGORY)
        elif pc == "investment":
            out.append(INVESTMENT_RESTRICTED)
        elif pc == "savings" and self.is_locked(b):
            out.append(SAVINGS_LOCKED)
        return out

    def investment_biller(self, biller_id: str | None) -> bool:
        return str(biller_id or "").upper() in {x.upper() for x in self.p.get("investment", {}).get("authorized_billers", [])}

    def can_fund(self, b: dict, kind: str, biller_id: str | None = None) -> tuple[bool, str | None]:
        """kind: transfer | bill_payment | internal_out. Ignores the amount (see ``check_amount``)."""
        if b.get("status", "active") != "active":
            return False, BUCKET_INACTIVE
        oc = self.outgoing_class(b)
        if oc == "unknown":
            return False, UNKNOWN_CATEGORY
        rules = self.p.get("outgoing", {}).get(oc, {})
        key = kind
        if kind == "bill_payment" and self.investment_biller(biller_id):
            key = "investment_bill_payment"
        if rules.get(key):
            return True, None
        if oc == "savings_locked":
            return False, SAVINGS_LOCKED
        if oc == "investment":
            return False, INVESTMENT_RESTRICTED
        return False, POLICY_UNCONFIRMED

    def can_receive(self, b: dict, kind: str) -> tuple[bool, str | None]:
        """kind: p2p | internal."""
        if b.get("status", "active") != "active":
            return False, BUCKET_INACTIVE
        pc = self.policy_class(b)
        if pc == "unknown":
            return False, UNKNOWN_CATEGORY
        if b.get("accepts_incoming") is False:
            return False, INVALID_DESTINATION
        if self.p.get("incoming", {}).get(pc, {}).get(kind):
            return True, None
        return False, POLICY_UNCONFIRMED if pc == "investment" else INVALID_DESTINATION

    def internal_fee(self) -> int:
        from .money import to_cents
        return to_cents(self.p.get("fees", {}).get("internal_transfer", "0.00"))


# ---------------------------------------------------------------------------------------------------- funding plans
def plan_funding(buckets: list[dict], policy: BucketPolicy, *, kind: str, amount: int, fee: int,
                 biller_id: str | None = None, preferred_id: str | None = None) -> dict:
    """Deterministic funding analysis for one outgoing payment (amounts in cents).

    Returns {required, single: [ids that can pay alone], consolidation: plan | None, eligible_total, shortfall,
    reasons: {bucket_id: reason}}. A consolidation plan is produced ONLY when no single eligible bucket can pay.

    Plan rules: the paying bucket (destination of the movements) must be allowed to make this payment and to receive
    internal transfers; every contributor must be allowed to move money out internally. Minimum number of movements
    first, then the requested bucket, then the largest paying bucket, then the bucket id (predictable). Contributors
    are used largest first and only the missing amount is moved.
    """
    required = amount + fee
    avail = {b["bucket_id"]: b["balance"] - b.get("held", 0) for b in buckets}
    can_pay, reasons = [], {}
    for b in buckets:
        ok, why = policy.can_fund(b, kind, biller_id)
        if ok:
            can_pay.append(b)
            if avail[b["bucket_id"]] < required:
                reasons[b["bucket_id"]] = INSUFFICIENT_FUNDS
        else:
            reasons[b["bucket_id"]] = why
    single = sorted((b["bucket_id"] for b in can_pay if avail[b["bucket_id"]] >= required),
                    key=lambda i: (-avail[i], i))
    contributors_all = [b for b in buckets if policy.can_fund(b, "internal_out")[0] and avail[b["bucket_id"]] > 0]
    max_moves = int(policy.p.get("consolidation", {}).get("max_internal_movements", 4))
    best = None
    if not single and policy.p.get("consolidation", {}).get("enabled", True):
        for dest in can_pay:
            if not policy.can_receive(dest, "internal")[0]:
                continue
            did = dest["bucket_id"]
            need = required - max(0, avail[did])
            moves = []
            for c in sorted((c for c in contributors_all if c["bucket_id"] != did),
                            key=lambda c: (-avail[c["bucket_id"]], c["bucket_id"])):
                if need <= 0:
                    break
                take = min(avail[c["bucket_id"]], need)
                moves.append({"from_bucket_id": c["bucket_id"], "to_bucket_id": did, "amount": take})
                need -= take
            if need > 0 or not moves or len(moves) > max_moves:
                continue
            key = (len(moves), 0 if did == preferred_id else 1, -avail[did], did)
            if best is None or key < best[0]:
                best = (key, did, moves)
    plan = None
    if best is not None:
        _, did, moves = best
        internal_fee = policy.internal_fee()
        plan = {"paying_bucket_id": did, "movements": [{**m, "fee": internal_fee} for m in moves],
                "internal_fees": internal_fee * len(moves), "external_fee": fee, "amount": amount,
                "total_fees": fee + internal_fee * len(moves),
                "total_wallet_deduction": amount + fee + internal_fee * len(moves)}
        plan["fee_savings"] = fee_savings(buckets, avail, can_pay, amount, fee, plan["total_fees"])
        plan["preferred_bucket_used"] = preferred_id == did if preferred_id else None
    # Funds that could take part in this payment at all (payable directly, or movable into a valid paying bucket).
    usable = {b["bucket_id"] for b in can_pay} | (
        {c["bucket_id"] for c in contributors_all} if any(policy.can_receive(b, "internal")[0] for b in can_pay) else set())
    eligible_total = sum(max(0, avail[i]) for i in usable)
    return {"required": required, "single": single, "consolidation": plan, "eligible_total": eligible_total,
            "shortfall": max(0, required - eligible_total) if not single and plan is None else 0,
            "reasons": reasons}


def fee_savings(buckets, avail, can_pay, amount: int, fee: int, plan_fees: int) -> dict | None:
    """Saving versus making the same payment as separate payments (one per bucket, each with its own fee).

    Only returned when that comparison is feasible (each bucket can pay its part plus its own fee) and actually
    costs more; otherwise None, so no saving is claimed."""
    if fee <= 0:
        return None
    parts, need = 0, amount
    for b in sorted(can_pay, key=lambda b: (-avail[b["bucket_id"]], b["bucket_id"])):
        room = avail[b["bucket_id"]] - fee
        if room <= 0:
            continue
        parts += 1
        need -= room
        if need <= 0:
            break
    if need > 0 or parts < 2:
        return None
    separate = parts * fee
    if separate <= plan_fees:
        return None
    return {"amount": separate - plan_fees, "comparison": f"{parts} separate payments x fee", "separate_payments": parts,
            "separate_fees": separate}


# ---------------------------------------------------------------------------------------------------- search
SEARCH_STOP = {"my", "the", "bucket", "buckets", "noqu", "na", "ni", "a", "in", "from", "to", "mai", "ki", "i", "kei",
               "o", "e", "account", "wallet", "his", "her", "their", "nona", "nei", "money"}
ALIASES = {  # term -> taxonomy keys or category ids (English; iTaukei terms are drafts pending fluent-speaker review)
    "electricity": ["utilities.electricity"], "power": ["utilities.electricity"], "efl": ["utilities.electricity"],
    "livaliva": ["utilities.electricity"], "water": ["utilities.water"], "wai": ["utilities.water"],
    "waf": ["utilities.water"], "phone": ["utilities.phone"], "mobile": ["utilities.phone"],
    "talevoni": ["utilities.phone"], "gas": ["utilities.gas"], "grocery": ["groceries"], "groceries": ["groceries"],
    "shopping": ["groceries"], "food": ["groceries"], "kakana": ["groceries"], "school": ["education"],
    "education": ["education"], "vuli": ["education"], "fees": ["education", "business.fees"],
    "savings": ["savings"], "saving": ["savings"], "maroroi": ["savings"], "investment": ["investments"],
    "investments": ["investments"], "fhut": ["investments"], "disposable": ["disposable"], "spending": ["disposable"],
    "everyday": ["disposable"], "main": ["disposable"], "daily": ["disposable"], "transport": ["transportation"],
    "bus": ["transportation"], "toso": ["transportation.toso_card"], "rent": ["rent"], "wedding": [
        "obligations.wedding", "special_occasion.wedding"], "vakamau": ["obligations.wedding", "special_occasion.wedding"],
    "funeral": ["obligations.funeral", "special_occasion.funeral"], "reguregu": ["obligations.funeral",
                                                                                 "special_occasion.funeral"],
    "birthday": ["obligations.birthday", "special_occasion.birthday"], "internet": ["subscriptions.internet"],
    "wifi": ["subscriptions.internet"], "netflix": ["subscriptions.streaming_services_eg_netflix"],
    "tithe": ["tithe"], "church": ["tithe"], "lotu": ["tithe"], "health": ["health"], "children": ["children"],
    "kids": ["children", "education"], "holiday": ["holiday"], "car": ["vehicle"], "vehicle": ["vehicle"],
}


def _norm_tokens(text: str) -> list[str]:
    t = str(text or "").lower().replace("’", "'")
    t = re.sub(r"'s\b", "", t)
    return [w for w in re.findall(r"[a-z0-9]+", t) if w not in SEARCH_STOP]


def search_buckets(buckets: list[dict], cfg: BucketConfig, term: str) -> list[dict]:
    """Ranked matches [{bucket, score, matched_on}] for a customer reference. Higher score = stronger evidence."""
    toks = _norm_tokens(term)
    if not toks:
        return []
    joined = " ".join(toks)
    out = []
    for b in buckets:
        row = cfg.row(b.get("subcategory_id")) or {}
        name = _norm_tokens(b.get("name", ""))
        sub = _norm_tokens(row.get("subcategory", ""))
        cat = _norm_tokens(row.get("category", ""))
        score, how = 0, None
        if joined == " ".join(name):
            score, how = 100, "name"
        elif all(t in name for t in toks):
            score, how = 85, "name"
        elif joined == " ".join(sub) or joined == " ".join(cat):
            score, how = 75 if joined == " ".join(sub) else 70, "category"
        elif all(t in sub + cat for t in toks):
            score, how = 65, "category"
        else:
            keys = {k for t in toks for k in ALIASES.get(t, [])}
            if b.get("subcategory_id") in keys or row.get("category_id") in keys:
                score, how = 55, "alias"
            elif any(len(t) >= 4 and t in name for t in toks):
                score, how = 40, "partial_name"
        if score:
            out.append({"bucket": b, "score": score, "matched_on": how})
    return sorted(out, key=lambda m: (-m["score"], m["bucket"]["bucket_id"]))


def resolve_reference(matches: list[dict]) -> tuple[str, list[dict]]:
    """('resolved' | 'ambiguous' | 'not_found', top-tier matches). Never picks between equally strong matches."""
    if not matches:
        return "not_found", []
    top = [m for m in matches if m["score"] == matches[0]["score"]]
    return ("resolved" if len(top) == 1 else "ambiguous"), top


# ---------------------------------------------------------------------------------------------------- references
_STOP = (r"(?:to|into|for|and|instead|please|now|today|ki|vei|nei|kei|mai|bucket|buckets|from|with|so|because|even|"
         r"if|i|then|but|or|me|na|ka)")
_PHRASE = rf"(?P<x>(?:(?!{_STOP}\b)[A-Za-z][\w'’\-]*\s*){{1,4}})"
SRC_RX = [re.compile(rf"\bfrom\s+(?:my\s+|the\s+|noqu\s+)?{_PHRASE}", re.I),
          re.compile(rf"\bmai\s+(?:na\s+)?(?:noqu\s+)?{_PHRASE}", re.I),
          re.compile(rf"\buse\s+(?:my\s+|the\s+)?{_PHRASE}", re.I)]
SUBJECT_RX = [re.compile(rf"\b(?:in|of|ni|from)\s+(?:my|noqu|na noqu)\s+{_PHRASE}\s*buckets?\b", re.I),
              re.compile(rf"\b(?:my|noqu)\s+{_PHRASE}\s*buckets?\b", re.I)]
RCP_RX = [re.compile(rf"\b(?:to|into)\s+(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)['’]s?\s+{_PHRASE}\s*buckets?\b"),
          re.compile(rf"\b(?:to|into)\s+(?P<name>his|her|their)\s+{_PHRASE}\s*buckets?\b", re.I),
          re.compile(rf"\bki\s+na\s+{_PHRASE}\s*bucket\s+nei\s+(?P<name>[A-Z][a-z]+)")]
OWN_RX = [re.compile(rf"\b(?:to|into)\s+(?:my|noqu)\s+{_PHRASE}", re.I),
          re.compile(rf"\bki\s+na\s+noqu\s+{_PHRASE}", re.I)]
INTERNAL_VERB = re.compile(r"\b(move|put|shift|allocate|top up|transfer|vakacuruma|tosoya|toso)\b", re.I)
INTERNAL_TO = re.compile(rf"\bto\s+(?:the\s+)?{_PHRASE}", re.I)
CONSOLIDATE = re.compile(r"\b(combin\w*|consolidat\w*|merge|pool|several buckets|multiple buckets|different buckets|"
                         r"all my buckets|vakacokotaka|vakasoqona)\b", re.I)
SAVINGS_GOAL = re.compile(r"\b(savings? goal|goal|unlock|savings progress|maroroi)\b", re.I)


def _clean(phrase: str | None) -> str | None:
    if not phrase:
        return None
    p = re.sub(r"\s+", " ", phrase).strip(" ,.'’")
    return p or None


def bucket_references(text: str) -> dict:
    """Bucket mentions exactly as written (advisory; resolved against the customer's buckets by the backend)."""
    t = text or ""
    out: dict = {}
    for rx in SRC_RX:
        m = rx.search(t)
        if m and _clean(m.group("x")):
            out["source"] = _clean(m.group("x"))
            break
    for rx in RCP_RX:
        m = rx.search(t)
        if m and _clean(m.group("x")):
            out["destination"], out["destination_owner"] = _clean(m.group("x")), "recipient"
            who = m.group("name")
            out["destination_recipient"] = None if who.lower() in ("his", "her", "their") else who
            break
    if "destination" not in out:
        for rx in OWN_RX:
            m = rx.search(t)
            if m and _clean(m.group("x")):
                out["destination"], out["destination_owner"] = _clean(m.group("x")), "self"
                break
    if "destination" not in out and INTERNAL_VERB.search(t) and "source" in out:
        m = INTERNAL_TO.search(t[t.lower().find("from"):] if "from" in t.lower() else t) or INTERNAL_TO.search(t)
        if m and _clean(m.group("x")):
            out["destination"], out["destination_owner"] = _clean(m.group("x")), "self_or_contact"
    for rx in SUBJECT_RX:
        m = rx.search(t)
        if m and _clean(m.group("x")):
            out["subject"] = _clean(m.group("x"))
            break
    if CONSOLIDATE.search(t):
        out["consolidation_request"] = True
    if re.search(r"\bbuckets?\b", t, re.I):
        out["mentions_bucket"] = True
    if SAVINGS_GOAL.search(t):
        out["savings_goal"] = True
    return out
