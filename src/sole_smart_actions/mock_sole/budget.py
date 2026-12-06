"""Deterministic budget planning and bucket-creation rules (mock Sole backend; synthetic data only).

Everything here is arithmetic or a rule, never a language-model decision:

* ``classify_purpose``  maps a customer's purpose ("electricity bills", "Netflix", "save for a car") to taxonomy
  composite keys (``utilities.electricity``). Several equally good keys = ambiguous (ask); none = not found (ask).
  Categories are never invented: only keys present in ``config/bucket_taxonomy.yaml`` are returned.
* ``creation_restrictions``  the customer-facing explanation of what a new bucket of that class may do.
* Budget plans: integer cents, explicit cadences (weekly 52, fortnightly 26, monthly 12, annual 1 periods a year),
  mixed cadences normalised through the year with half-up rounding to the cent, totals / remainder / shortfall /
  percentage / annual projection. Planning figures only: income is never treated as available money.
* ``apply_edits``  replace / increase / decrease / remove / add lines and set income; unaffected lines (and the
  customer's bucket choices) are preserved; ambiguous line references are reported, never guessed.
* ``resolve_lines``  matches each line to the customer's buckets (exact name, then category) or proposes a new bucket
  from the taxonomy; several matches = the customer chooses; a new Savings bucket needs a goal from the customer.
"""

from __future__ import annotations

import re
import uuid
from copy import deepcopy

from .buckets import (INSUFFICIENT_FUNDS, BucketConfig, BucketPolicy, _norm_tokens, resolve_reference, search_buckets,
                      slug)
from .money import AmountError, fmt, to_cents

# Reason / error codes used by planning and creation (adapting the existing conventions)
AMBIGUOUS_BUCKET = "AMBIGUOUS_BUCKET"
GOAL_REQUIRED = "GOAL_REQUIRED"
INVALID_CATEGORY = "INVALID_CATEGORY"
AMBIGUOUS_CATEGORY = "AMBIGUOUS_CATEGORY"
DUPLICATE_DISPOSABLE = "DUPLICATE_DISPOSABLE"
INSUFFICIENT_AVAILABLE_FUNDS = "INSUFFICIENT_AVAILABLE_FUNDS"
RESTRICTED_SOURCE = "RESTRICTED_SOURCE"
INVALID_DESTINATION = "INVALID_DESTINATION"
OVER_BUDGET = "OVER_BUDGET"
DRAFT_EXPIRED = "DRAFT_EXPIRED"
PLAN_CHANGED = "PLAN_CHANGED"
AMBIGUOUS_LINE = "AMBIGUOUS_LINE"
LINE_NOT_FOUND = "LINE_NOT_FOUND"
AMBIGUOUS_FREQUENCY = "AMBIGUOUS_FREQUENCY"

FREQ_LABEL = {"weekly": "week", "fortnightly": "fortnight", "monthly": "month", "annual": "year"}
PURPOSE_STOP = {"my", "the", "a", "an", "for", "to", "of", "bucket", "buckets", "money", "fund", "funds", "bills", "bill",
                "payments", "payment", "costs", "cost", "expenses", "expense", "new", "some", "our", "noqu", "na", "ni",
                "me", "baleta", "in", "on", "into", "towards", "toward", "investing", "paying", "pay", "saving", "save",
                "set", "aside", "put", "up", "each", "every", "per", "and", "i", "want", "would", "like", "it"}

# purpose word -> taxonomy keys (specific keys preferred; category ids expand to all their subcategories).
# English is the reviewed vocabulary; iTaukei words are drafts pending fluent-speaker review.
CREATE_ALIASES = {
    "electricity": ["utilities.electricity"], "power": ["utilities.electricity"], "efl": ["utilities.electricity"],
    "livaliva": ["utilities.electricity"], "water": ["utilities.water"], "waf": ["utilities.water"],
    "wai": ["utilities.water"], "gas": ["utilities.gas"], "phone": ["utilities.phone"], "mobile": ["utilities.phone"],
    "data": ["utilities.phone"], "talevoni": ["utilities.phone"], "groceries": ["groceries.groceries"],
    "grocery": ["groceries.groceries"], "food": ["groceries.groceries"], "shopping": ["groceries.groceries"],
    "kakana": ["groceries.groceries"], "rent": ["rent.rent"], "school": ["education.education"],
    "education": ["education.education"], "tuition": ["education.education"], "vuli": ["education.education"],
    "university": ["education.education"], "fees": ["education.education", "business.fees"],
    "transport": ["transportation.transportation"], "transportation": ["transportation.transportation"],
    "bus": ["transportation.transportation"], "taxi": ["transportation.transportation"],
    "fare": ["transportation.transportation"], "fares": ["transportation.transportation"],
    "toso": ["transportation.toso_card"], "netflix": ["subscriptions.streaming_services_eg_netflix"],
    "streaming": ["subscriptions.streaming_services_eg_netflix"], "spotify": ["subscriptions.streaming_services_eg_netflix"],
    "internet": ["subscriptions.internet"], "wifi": ["subscriptions.internet"], "broadband": ["subscriptions.internet"],
    "subscription": ["subscriptions.other_services"], "subscriptions": ["subscriptions.other_services"],
    "health": ["health.health"], "medical": ["health.health"], "doctor": ["health.health"],
    "medicine": ["health.health"], "wedding": ["obligations.wedding", "special_occasion.wedding"],
    "vakamau": ["obligations.wedding", "special_occasion.wedding"],
    "funeral": ["obligations.funeral", "special_occasion.funeral"],
    "reguregu": ["obligations.funeral", "special_occasion.funeral"],
    "birthday": ["obligations.birthday", "special_occasion.birthday"], "bride": ["obligations.bride_price"],
    "children": ["children.children"], "kids": ["children.children"], "holiday": ["holiday.holiday"],
    "vacation": ["holiday.holiday"], "trip": ["holiday.holiday"], "entertainment": ["entertainment.entertainment"],
    "movies": ["entertainment.entertainment"], "gift": ["gifts_donations.gifts_donations"],
    "gifts": ["gifts_donations.gifts_donations"], "donation": ["gifts_donations.gifts_donations"],
    "donations": ["gifts_donations.gifts_donations"], "charity": ["gifts_donations.gifts_donations"],
    "pets": ["pets.pets"], "pet": ["pets.pets"], "dog": ["pets.pets"], "personal": ["personal.personal"],
    "legal": ["legal.legal"], "lawyer": ["legal.legal"], "project": ["special_project.special_project"],
    "business": ["business.business"], "payroll": ["business.payroll"], "salaries": ["business.payroll"],
    "wages": ["business.payroll"], "staff": ["business.payroll"], "home": ["home.home"], "house": ["home.home"],
    "car": ["vehicle.vehicle"], "vehicle": ["vehicle.vehicle"], "fuel": ["vehicle.vehicle"],
    "petrol": ["vehicle.vehicle"], "insurance": ["insurance.insurance"], "tithe": ["tithe.tithe"],
    "church": ["tithe.tithe"], "lotu": ["tithe.tithe"], "offering": ["tithe.tithe"], "tithes": ["tithe.tithe"],
    "savings": ["savings.general_savings"], "saving": ["savings.general_savings"],
    "maroroi": ["savings.general_savings"], "emergency": ["savings.general_savings"],
    "breadcrumb": ["savings.bread_crumb_super"], "super": ["savings.bread_crumb_super"],
    "investment": ["investments.investments"], "investments": ["investments.investments"],
    "invest": ["investments.investments"], "investing": ["investments.investments"],
    "fhut": ["investments.investments"], "shares": ["investments.investments"], "trust": ["investments.investments"],
    "disposable": ["disposable.disposable"], "spending": ["disposable.disposable"], "everyday": ["disposable.disposable"],
    "stack": ["stack.stack"],
}
SAVINGS_INTENT = re.compile(r"\b(save|saving|savings|save up|goal|maroroi|vakamareqeta)\b", re.I)


def _purpose_tokens(text: str) -> list[str]:
    t = re.sub(r"[()]", " ", str(text or "").lower()).replace("’", "'")
    t = re.sub(r"'s\b", "", t)
    return [w for w in re.findall(r"[a-z0-9]+", t) if w not in PURPOSE_STOP]


def classify_purpose(text: str, cfg: BucketConfig, *, savings_intent: bool | None = None) -> dict:
    """Taxonomy keys for a purpose. {status: resolved | ambiguous | not_found, keys: [...], matched_on}.

    A savings intent ("save $5,000 for a car") makes it a Savings goal (Savings/General Savings), never an ordinary
    expense bucket for the object (Vehicle). Without it, "car" is Vehicle."""
    raw = str(text or "")
    toks = _purpose_tokens(raw)
    intent = SAVINGS_INTENT.search(raw) is not None if savings_intent is None else savings_intent
    votes: dict[str, int] = {}
    low = raw.lower()
    if "bread crumb" in low:
        return {"status": "resolved", "keys": ["savings.bread_crumb_super"], "matched_on": "name"}
    if "unit trust" in low or "fhut" in low or re.search(r"\binvest", low):
        return {"status": "resolved", "keys": ["investments.investments"], "matched_on": "alias"}
    if "bride price" in low:
        return {"status": "resolved", "keys": ["obligations.bride_price"], "matched_on": "name"}
    if "toso card" in low:
        return {"status": "resolved", "keys": ["transportation.toso_card"], "matched_on": "name"}
    for t in toks:
        for k in CREATE_ALIASES.get(t, []):
            if k in cfg.rows:
                votes[k] = votes.get(k, 0) + 1
        for key, row in cfg.rows.items():            # exact category / subcategory words (no alias needed)
            words = set(_norm_tokens(row["subcategory"])) | set(_norm_tokens(row["category"]))
            if t in words and key not in CREATE_ALIASES.get(t, []):
                votes[key] = votes.get(key, 0) + 1
    if intent:
        # a savings goal: Savings / General Savings, unless the purpose is itself an investment
        if not any(k.startswith("investments.") for k in votes):
            return {"status": "resolved", "keys": ["savings.general_savings"], "matched_on": "savings_intent"}
    if not votes:
        return {"status": "not_found", "keys": [], "matched_on": None}
    best = max(votes.values())
    keys = sorted(k for k, v in votes.items() if v == best)
    return {"status": "resolved" if len(keys) == 1 else "ambiguous", "keys": keys, "matched_on": "taxonomy"}


def suggest_name(purpose: str, key: str, cfg: BucketConfig, *, savings_goal: bool = False) -> str:
    """A personalised default name the customer can change ("Car Savings", "Netflix", "Electricity")."""
    row = cfg.row(key) or {}
    words = [w for w in re.findall(r"[A-Za-z0-9'&]+", str(purpose or "")) if w.lower() not in PURPOSE_STOP]
    words = [w if (w.isupper() and len(w) <= 5) else w.capitalize() for w in words][:4]
    if key == "investments.investments" and any(w.upper() == "FHUT" for w in words):
        return "FHUT Investments"
    if savings_goal and key.startswith("savings."):
        obj = [w for w in words if w.lower() not in ("savings", "saving", "goal")]
        return (" ".join(obj[:3]) + " Savings").strip() if obj else "Savings Goal"
    if not words:
        return row.get("subcategory") or "New Bucket"
    return " ".join(words)[:40]


def restriction_text(policy_class: str, cfg: BucketConfig, goal: int | None = None) -> str:
    """What the customer must know before creating a bucket of this class (from the configured rules)."""
    if policy_class == "savings":
        relock = cfg.policy.get("savings", {}).get("relock_when_below_goal", True)
        g = f"FJD {fmt(goal)}" if goal else "its goal"
        return (f"Savings: locked until {g} is reached; " +
                ("it locks again if spending takes it below the goal." if relock else "it stays unlocked once reached."))
    if policy_class == "investment":
        incoming = cfg.policy.get("incoming", {}).get("investment", {}).get("internal")
        return ("Investments: money in it can only pay Fijian Holdings Unit Trust (FHUT) as a bill payment, never "
                "transfers or other payments." + ("" if incoming else " Adding money to it is not available in this "
                                                                      "prototype (rule awaiting confirmation)."))
    return "No restrictions: it can fund transfers and bill payments."


# ---------------------------------------------------------------------------------------------------- budget plans
def frequencies(cfg: BucketConfig) -> dict:
    return dict(cfg.policy.get("budget", {}).get("frequencies") or {"weekly": 52, "fortnightly": 26, "monthly": 12,
                                                                     "annual": 1})


def normalise(cents: int, from_f: str, to_f: str, freqs: dict) -> int:
    """cents x periods(from) / periods(to), rounded half-up to the cent (integer arithmetic, no floats)."""
    if from_f == to_f:
        return cents
    num, den = cents * freqs[from_f], freqs[to_f]
    return (2 * num + den) // (2 * den)


def money_cents(value, cfg: BucketConfig, what: str = "amount") -> int:
    """A validated positive amount in cents (finite, at most 2 decimals, within the configured maximum)."""
    try:
        cents = to_cents(value)
    except (AmountError, TypeError, ValueError):
        raise PlanError("INVALID_AMOUNT", f"The {what} is not a valid amount.") from None
    if cents <= 0:
        raise PlanError("INVALID_AMOUNT", f"The {what} must be greater than zero.")
    if cents > to_cents(cfg.policy.get("budget", {}).get("max_amount", "1000000.00")):
        raise PlanError("INVALID_AMOUNT", f"The {what} is larger than this prototype allows.")
    return cents


class PlanError(Exception):
    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details


def _clean_purpose(p: str) -> str:
    p = re.sub(r"[\x00-\x1f\x7f<>`{}]", "", str(p or ""))
    p = re.sub(r"\s+", " ", p).strip(" ,.;:'\"")
    return p[:40] or "Other"


def new_plan(cfg: BucketConfig, *, income=None, income_frequency: str | None = None, lines=(), currency="FJD") -> dict:
    freqs = frequencies(cfg)
    if income_frequency and income_frequency not in freqs:
        raise PlanError(AMBIGUOUS_FREQUENCY, "Please say weekly, fortnightly, monthly or yearly.")
    plan = {"plan_id": f"BGT-{uuid.uuid4().hex[:8].upper()}", "version": 1, "currency": currency,
            "income": {"amount": money_cents(income, cfg, "income") if income not in (None, "") else None,
                       "frequency": income_frequency}, "lines": [], "next_line": 1}
    for ln in lines:
        _add_line(plan, cfg, ln.get("purpose"), ln.get("amount"), ln.get("frequency"))
    if not plan["lines"] and plan["income"]["amount"] is None:
        raise PlanError("PLAN_EMPTY", "Tell me your income or at least one amount to set aside.")
    return plan


def plan_frequency(plan: dict) -> str | None:
    f = plan["income"].get("frequency")
    if f:
        return f
    fs = {ln["frequency"] for ln in plan["lines"] if ln.get("frequency")}
    return fs.pop() if len(fs) == 1 else (plan["lines"][0].get("frequency") if plan["lines"] else None)


def _add_line(plan, cfg, purpose, amount, frequency=None) -> dict:
    freqs = frequencies(cfg)
    if len(plan["lines"]) >= int(cfg.policy.get("budget", {}).get("max_lines", 15)):
        raise PlanError("TOO_MANY_LINES", "A plan can have at most "
                        f"{cfg.policy.get('budget', {}).get('max_lines', 15)} lines in this prototype.")
    if frequency and frequency not in freqs:
        raise PlanError(AMBIGUOUS_FREQUENCY, "Please say weekly, fortnightly, monthly or yearly.")
    ln = {"line_id": f"L{plan['next_line']}", "purpose": _clean_purpose(purpose),
          "amount": money_cents(amount, cfg, f"amount for {_clean_purpose(purpose)}"),
          "frequency": frequency or plan["income"].get("frequency") or plan_frequency(plan), "choice": None}
    plan["next_line"] += 1
    plan["lines"].append(ln)
    return ln


def find_line(plan: dict, ref: str) -> dict:
    """A line by id, purpose or chosen bucket name ("groceries", "Weekly Shopping"). Ambiguous refs are reported."""
    ref = str(ref or "").strip()
    for ln in plan["lines"]:
        if ln["line_id"].lower() == ref.lower():
            return ln
    want = set(_purpose_tokens(ref)) or set(_norm_tokens(ref))
    if not want:
        raise PlanError(LINE_NOT_FOUND, "Which line of the plan do you mean?", lines=[ln["purpose"] for ln in plan["lines"]])
    hits = []
    for ln in plan["lines"]:
        words = set(_purpose_tokens(ln["purpose"])) | set(_norm_tokens((ln.get("resolved") or {}).get("name", "")))
        keys = {k for w in want for k in CREATE_ALIASES.get(w, [])}
        if want & words or (keys and (ln.get("resolved") or {}).get("category_key") in keys):
            hits.append(ln)
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise PlanError(LINE_NOT_FOUND, f"There is no \"{_clean_purpose(ref)}\" line in the plan.",
                        lines=[ln["purpose"] for ln in plan["lines"]])
    raise PlanError(AMBIGUOUS_LINE, f"Several lines match \"{_clean_purpose(ref)}\": which one?",
                    candidates=[{"line_id": ln["line_id"], "purpose": ln["purpose"]} for ln in hits])


def apply_edits(plan: dict, edits: list[dict], cfg: BucketConfig) -> dict:
    """A NEW plan version with the edits applied (the input plan is not modified). ops: set | increase | decrease |
    remove | add | set_income | choose (bucket choice for a line). Unaffected lines and choices are preserved."""
    p = deepcopy(plan)
    freqs = frequencies(cfg)
    for e in edits:
        op = e.get("op")
        if op == "set_income":
            f = e.get("frequency") or p["income"].get("frequency")
            if f and f not in freqs:
                raise PlanError(AMBIGUOUS_FREQUENCY, "Please say weekly, fortnightly, monthly or yearly.")
            p["income"] = {"amount": money_cents(e.get("amount"), cfg, "income"), "frequency": f}
        elif op == "add":
            purpose = _clean_purpose(e.get("purpose"))
            try:
                existing = find_line(p, purpose)
            except PlanError:
                existing = None
            if existing is not None and not e.get("allow_duplicate"):
                raise PlanError("LINE_EXISTS", f"There is already a {existing['purpose']} line "
                                f"(FJD {fmt(existing['amount'])}). Should I increase it by FJD "
                                f"{fmt(money_cents(e.get('amount'), cfg))} or set it to that amount?",
                                line_id=existing["line_id"])
            _add_line(p, cfg, purpose, e.get("amount"), e.get("frequency"))
        else:
            ln = find_line(p, e.get("line") or e.get("line_id") or "")
            if op == "set":
                ln["amount"] = money_cents(e.get("amount"), cfg)
                if e.get("frequency"):
                    if e["frequency"] not in freqs:
                        raise PlanError(AMBIGUOUS_FREQUENCY, "Please say weekly, fortnightly, monthly or yearly.")
                    ln["frequency"] = e["frequency"]
            elif op == "increase":
                ln["amount"] = ln["amount"] + money_cents(e.get("amount"), cfg)
            elif op == "decrease":
                new = ln["amount"] - money_cents(e.get("amount"), cfg)
                if new <= 0:
                    raise PlanError("INVALID_AMOUNT", f"That would take {ln['purpose']} to zero or below; say "
                                    "'remove' to take the line out.")
                ln["amount"] = new
            elif op == "remove":
                p["lines"] = [x for x in p["lines"] if x["line_id"] != ln["line_id"]]
            elif op == "choose":
                ln["choice"] = e.get("choice")          # validated by resolve_lines against the customer's buckets
            else:
                raise PlanError("INVALID_EDIT", f"Unknown change '{op}'.")
    if not p["lines"] and p["income"]["amount"] is None:
        raise PlanError("PLAN_EMPTY", "The plan would be empty.")
    p["version"] += 1
    return p


def calculate(plan: dict, cfg: BucketConfig) -> dict:
    """Deterministic planning totals (cents in, formatted strings out). Never touches balances."""
    freqs = frequencies(cfg)
    pf = plan_frequency(plan)
    inc = plan["income"].get("amount")
    rows, total, notes = [], 0, []
    for ln in plan["lines"]:
        lf = ln.get("frequency") or pf
        per = normalise(ln["amount"], lf, pf, freqs) if (lf and pf) else ln["amount"]
        total += per
        row = {"line_id": ln["line_id"], "purpose": ln["purpose"], "amount": fmt(ln["amount"]), "frequency": lf,
               "plan_period_amount": fmt(per), "_per": per}
        if lf and pf and lf != pf:
            row["normalised_from"] = lf
            notes.append(f"{ln['purpose']}: FJD {fmt(ln['amount'])} per {FREQ_LABEL[lf]} = FJD {fmt(per)} per "
                         f"{FREQ_LABEL[pf]} (x{freqs[lf]} / {freqs[pf]} a year, rounded to the cent).")
        rows.append(row)
    out = {"plan_id": plan["plan_id"], "version": plan["version"], "currency": plan.get("currency", "FJD"),
           "frequency": pf, "period_label": FREQ_LABEL.get(pf) if pf else None,
           "income": fmt(inc) if inc is not None else None, "income_frequency": plan["income"].get("frequency"),
           "lines": rows, "total_allocated": fmt(total), "line_count": len(rows),
           "normalisation_notes": notes or None, "planning_only": True,
           "note": "Planning figures based on the stated income, not money in your wallet."}
    if inc is not None:
        diff = inc - total
        out.update(unallocated=fmt(max(0, diff)), shortfall=fmt(max(0, -diff)) if diff < 0 else None,
                   over_budget=diff < 0, exact=diff == 0,
                   percent_allocated=f"{(total * 10000 + inc // 2) // inc / 100:.2f}" if inc else None)
    else:
        out.update(unallocated=None, shortfall=None, over_budget=False, exact=False, percent_allocated=None)
    if pf:
        n = freqs[pf]
        out["annual"] = {"periods_per_year": n, "allocated": fmt(total * n),
                         **({"income": fmt(inc * n), "remaining": fmt(inc * n - total * n)} if inc is not None else {}),
                         "note": f"Estimate: {n} {FREQ_LABEL[pf]}s a year at the stated cadence; not guaranteed income."}
    for r in rows:
        r.pop("_per")
    return out


def per_period(plan: dict, cfg: BucketConfig) -> dict:
    """line_id -> plan-period amount in cents (what funding 'now' would move)."""
    freqs = frequencies(cfg)
    pf = plan_frequency(plan)
    return {ln["line_id"]: (normalise(ln["amount"], ln.get("frequency") or pf, pf, freqs)
                            if (ln.get("frequency") or pf) and pf else ln["amount"]) for ln in plan["lines"]}


# ---------------------------------------------------------------------------------------------------- matching
def resolve_lines(plan: dict, buckets: list[dict], cfg: BucketConfig, policy: BucketPolicy) -> dict:
    """Each line -> {status, ...}. Statuses: existing (one clear match, proposed for reuse) | choose (several matches:
    the customer decides) | new (a valid new bucket proposal) | needs_goal (new Savings bucket without a goal) |
    needs_category (purpose not classifiable or ambiguous: the customer chooses a category) | restricted (the
    destination cannot receive allocations under the configured policy). Choices made earlier are kept."""
    out = {}
    for ln in plan["lines"]:
        out[ln["line_id"]] = _resolve_line(ln, buckets, cfg, policy)
    return out


def _bucket_brief(b: dict, cfg: BucketConfig, policy: BucketPolicy) -> dict:
    row = cfg.row(b.get("subcategory_id")) or {}
    v = {"bucket_id": b["bucket_id"], "name": b["name"], "category": row.get("category"),
         "subcategory": row.get("subcategory"), "category_key": b.get("subcategory_id"),
         "policy_class": policy.policy_class(b), "balance": fmt(b["balance"]),
         "available_balance": fmt(b["balance"] - b.get("held", 0)), "display": cfg.display(b.get("subcategory_id"))}
    if b.get("goal"):
        v["savings_goal"] = fmt(b["goal"])
        v["is_locked"] = policy.is_locked(b)
    return v


def proposal(name: str, key: str, cfg: BucketConfig, policy: BucketPolicy, goal: int | None = None) -> dict:
    row = cfg.row(key) or {}
    pc = policy.policy_class({"subcategory_id": key, "category_id": row.get("category_id")})
    fee = to_cents(cfg.policy.get("creation", {}).get("creation_fee", "0.00"))
    p = {"name": name, "category_key": key, "category": row.get("category"), "subcategory": row.get("subcategory"),
         "policy_class": pc, "display": cfg.display(key), "initial_balance": "0.00", "creation_fee": fmt(fee),
         "restrictions": restriction_text(pc, cfg, goal), "required_fields": ["name", "category"] +
         (["savings_goal"] if pc == "savings" else [])}
    if goal:
        p["savings_goal"] = fmt(goal)
    return p


def _resolve_line(ln: dict, buckets: list[dict], cfg: BucketConfig, policy: BucketPolicy) -> dict:
    choice = ln.get("choice") or {}
    if choice.get("bucket_id"):
        b = next((x for x in buckets if x["bucket_id"] == choice["bucket_id"]), None)
        if b is None:                       # not the customer's bucket (or gone): ask again, never guess
            return {"status": "choose", "candidates": [], "reason": "BUCKET_NOT_FOUND"}
        return _existing(b, cfg, policy, chosen=True)
    if choice.get("create"):
        c = choice["create"]
        key = c.get("category_key")
        if key not in cfg.rows:
            return {"status": "needs_category", "category_options": [], "reason": INVALID_CATEGORY}
        if key.split(".")[0] in cfg.policy.get("creation", {}).get("system_categories", ["disposable"]):
            return {"status": "needs_category", "category_options": [], "reason": DUPLICATE_DISPOSABLE}
        goal = c.get("savings_goal")
        prop = proposal(c.get("name") or suggest_name(ln["purpose"], key, cfg), key, cfg, policy,
                        to_cents(goal) if goal else None)
        if prop["policy_class"] == "savings" and not goal:
            return {"status": "needs_goal", "proposal": prop}
        if prop["policy_class"] == "investment" and not policy.p.get("incoming", {}).get("investment", {}).get("internal"):
            return {"status": "restricted", "proposal": prop, "reason": "POLICY_UNCONFIRMED", "fundable": False}
        return {"status": "new", "proposal": prop, "chosen": True}
    matches = search_buckets(buckets, cfg, ln["purpose"])
    strong = [m for m in matches if m["score"] >= 55]
    status, top = resolve_reference(strong)
    cls = classify_purpose(ln["purpose"], cfg)
    if status == "resolved":
        return _existing(top[0]["bucket"], cfg, policy)
    if status == "ambiguous":
        return {"status": "choose", "candidates": [_bucket_brief(m["bucket"], cfg, policy) for m in top],
                "new_option": (proposal(suggest_name(ln["purpose"], cls["keys"][0], cfg), cls["keys"][0], cfg, policy)
                               if cls["status"] == "resolved" else None)}
    if cls["status"] == "resolved":
        key = cls["keys"][0]
        if key.split(".")[0] in cfg.policy.get("creation", {}).get("system_categories", ["disposable"]):
            d = next((b for b in buckets if b.get("category_id") == "disposable"), None)
            if d is not None:
                return _existing(d, cfg, policy)
        prop = proposal(suggest_name(ln["purpose"], key, cfg), key, cfg, policy)
        if prop["policy_class"] == "savings":
            return {"status": "needs_goal", "proposal": prop}
        if prop["policy_class"] == "investment" and not policy.p.get("incoming", {}).get("investment", {}).get("internal"):
            return {"status": "restricted", "proposal": prop, "reason": "POLICY_UNCONFIRMED", "fundable": False}
        return {"status": "new", "proposal": prop}
    opts = [cfg.rows[k] for k in cls["keys"]] if cls["status"] == "ambiguous" else []
    return {"status": "needs_category", "category_options": [
        {"category_key": r["key"], "category": r["category"], "subcategory": r["subcategory"], "display": r["display"]}
        for r in opts]}


def _existing(b: dict, cfg: BucketConfig, policy: BucketPolicy, chosen: bool = False) -> dict:
    v = {"status": "existing", "bucket": _bucket_brief(b, cfg, policy), "chosen": chosen}
    ok, why = policy.can_receive(b, "internal")
    if not ok:
        v.update(status="restricted", reason=why, fundable=False)
    return v


UNRESOLVED = ("choose", "needs_goal", "needs_category")


def summary_counts(resolution: dict) -> dict:
    st = [r["status"] for r in resolution.values()]
    return {"existing": st.count("existing"), "new": st.count("new"), "unresolved": sum(st.count(s) for s in UNRESOLVED),
            "restricted": st.count("restricted")}


__all__ = ["classify_purpose", "suggest_name", "restriction_text", "new_plan", "apply_edits", "calculate",
           "resolve_lines", "per_period", "PlanError", "proposal", "UNRESOLVED", "summary_counts", "INSUFFICIENT_FUNDS"]
