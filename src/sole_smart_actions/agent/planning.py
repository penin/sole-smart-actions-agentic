"""Advisory parsing of budget, plan-edit and bucket-creation requests (deterministic; no LLM, no money).

What this module returns are the customer's words turned into structured candidates: income and cadence, allocation
lines, edits ("Make groceries $150", "Put another $20 towards savings"), plan questions ("How much will I have
left?"), setup actions ("Set up the buckets") and creation requests ("Create a Netflix bucket", "I want to save $5,000
for a car"). The backend validates every value again; anything this module cannot read with confidence is left to
the language model (which uses the same validated tools). "Every fortnight" is a budget cadence, never permission
to schedule a payment: nothing here can schedule, repeat or execute anything.

iTaukei cadence words are drafts pending fluent-speaker review (docs/budget.md).
"""

from __future__ import annotations

import re

NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?"
MONEY = rf"(?:\$|fjd\s?|f\$)\s?(?P<{{g}}>{NUM})(?:\s?(?:dollars?|dola|fjd))?|(?P<{{g}}2>{NUM})\s?(?:dollars?|dola|fjd)\b"


def _money(group: str) -> str:
    return MONEY.replace("{g}", group)


FREQ_PATTERNS = [
    ("fortnightly", r"\b(?:every|per|a|each|one|/)\s*fortnight\b|\bfortnightly\b|\bevery (?:two|2) weeks\b|"
                    r"\bveiyarua na macawa\b|\bveirua na macawa\b|\bena veirua na macawa\b"),
    ("weekly", r"\b(?:every|per|a|each|/)\s*week\b|\bweekly\b|\bveimacawa\b|\bena macawa yadua\b"),
    ("monthly", r"\b(?:every|per|a|each|/)\s*month\b|\bmonthly\b|\bveivula\b|\bena vula yadua\b"),
    ("annual", r"\b(?:every|per|a|each|/)\s*year\b|\byearly\b|\bannually\b|\bper annum\b|\bveiyabaki\b"),
]
AMBIGUOUS_FREQ = re.compile(r"\b(twice a month|semi-?monthly|bi-?monthly|bi-?weekly)\b", re.I)
INCOME = re.compile(r"\b(?:i\s+)?(?:get paid|am paid|earn|make|receive|take home|bring home|my (?:income|salary|pay|wage)s?"
                    r"(?: is| are)?|income(?: is)?|salary(?: is)?|pay is|wages?(?: are| is)?|i'm paid|paid|au saumi|"
                    r"na noqu i ?sau(?: e)?)\s+(?:of\s+|about\s+|around\s+|roughly\s+|na\s+)?(?:" + _money("inc") + ")",
                    re.I)
LINE = re.compile(r"(?:" + _money("amt") + r")\s*(?P<cad>(?:per|a|each|every)\s+(?:week|fortnight|month|year)|weekly|"
                  r"fortnightly|monthly|yearly)?\s*(?:(?:for|to|towards|toward|on|into|in|ki na|me baleta)\s+)?"
                  r"(?:my\s+|the\s+|a\s+|an\s+|noqu\s+|na\s+)?(?P<p>[a-z][a-z'&\- ]{1,40}?)"
                  r"(?=\s*(?:,|\.|;|!|\?|\band\b|\bplus\b|\bkei\b|$|\$|\bevery\b|\bper\b|\beach\b|\bfrom\b|\bthen\b))", re.I)
SAVE = re.compile(r"\b(?:save|saving|save taka|maroroi)(?:\s+taka)?(?:\s+(?:na|about|around))?\s+(?:" + _money("sv") + ")",
                  re.I)
PLANNING_CUE = re.compile(r"\b(budget|set aside|put aside|allocate|allocation|plan|planning|split|save|saving|savings|"
                          r"every|per (?:week|fortnight|month|year)|fortnightly|weekly|monthly|get paid|paid|salary|"
                          r"income|wage|veiyarua|veimacawa|veivula|i sau|saumi)\b", re.I)
PAYMENT_VERB = re.compile(r"^\s*(?:please\s+|can you\s+|could you\s+)?(send|transfer|pay|give|vakauta|sauma|solia)\b", re.I)

# --- edits while a plan is open
P = r"(?P<p>[a-z][a-z'&\- ]{1,40}?)"
EDIT_SET = [re.compile(rf"\b(?:make|change|set|update|put)\s+(?:the\s+|my\s+)?{P}\s+(?:line\s+)?(?:to\s+|at\s+)?(?:"
                       + _money("e") + r")\s*$", re.I),
            re.compile(rf"\b{P}\s+(?:should be|to be|at|=)\s+(?:" + _money("e") + r")\s*$", re.I),
            re.compile(r"\b(?:make|change|set)\s+it\s+(?:" + _money("e") + rf")\s+for\s+{P}\s*$", re.I)]
EDIT_INC = [re.compile(r"\b(?:put|add|allocate|set aside)\s+(?:another|an extra|a further|extra)\s+(?:" + _money("e") +
                       rf")\s+(?:to|towards|toward|for|into|on)\s+(?:the\s+|my\s+)?{P}\s*$", re.I),
            re.compile(rf"\bincrease\s+(?:the\s+|my\s+)?{P}\s+by\s+(?:" + _money("e") + r")\s*$", re.I)]
EDIT_DEC = [re.compile(rf"\b(?:reduce|decrease|cut|lower)\s+(?:the\s+|my\s+)?{P}\s+by\s+(?:" + _money("e") + r")\s*$", re.I)]
EDIT_REMOVE = [re.compile(rf"\b(?:remove|delete|drop|take out|get rid of|no more)\s+(?:the\s+|my\s+)?{P}(?:\s+line)?\s*$",
                          re.I)]
EDIT_ADD = [re.compile(r"\b(?:add|include|also)\s+(?:" + _money("e") + rf")\s+(?:for|to|towards|on)\s+(?:the\s+|my\s+)?"
                       rf"{P}\s*$", re.I)]
ASK_LEFT = re.compile(r"\bhow much (?:will|would|do|does|is)\s+(?:i|it|that)?\s*(?:have\s+)?(?:be\s+)?(?:left|remaining|"
                      r"unallocated|spare|over)\b|\bwhat(?:'s| is| will be) left\b|\bremaining\??\s*$|\bleft over\b", re.I)
ASK_ANNUAL = re.compile(r"\b(annual(?:ly)?|per year|a year|yearly|each year|in a year|over a year)\b", re.I)
CANCEL_PLAN = re.compile(r"\b(cancel|forget|discard|reset|clear|scrap)\s+(?:the\s+|my\s+|this\s+)?(?:budget|plan)\b|"
                         r"\bstart (?:again|over)\b", re.I)
ACTION_SETUP = re.compile(r"\b(?:just\s+)?(?:set (?:them|it|the buckets|everything) up|set up (?:the |my )?(?:new )?buckets?|"
                          r"create (?:the |them|those|my )?(?:new )?(?:buckets?)?|setup only|set up only|"
                          r"only (?:set up|create))\b(?!.*\bfund)", re.I)
ACTION_FUND = re.compile(r"\b(fund (?:it|them|the buckets|everything|my buckets|the plan)(?: now)?|set up and fund|"
                         r"move the money(?: now)?|allocate (?:it |the money )?now|put the money in(?: now)?|fund now)\b",
                         re.I)
ACTION_FUND_EXISTING = re.compile(r"\bfund (?:only )?(?:the )?existing(?: buckets)?\b|\bonly (?:fund )?(?:the )?existing\b",
                                  re.I)
GOAL = re.compile(r"\b(?:goal|target)\s+(?:of|is|at|=)?\s*(?:" + _money("g") + r")|(?:" + _money("g3") +
                  r")\s+(?:savings\s+)?(?:goal|target)\b", re.I)
NEW_BUCKET_CHOICE = re.compile(r"\b(new (?:one|bucket|savings bucket)|create (?:a )?new|another (?:one|bucket)|make a new|"
                               r"separate (?:one|bucket))\b", re.I)

# --- creation
CREATE = re.compile(r"\b(?:create|make|open|set up|start|add|bulia|buli)\s+(?:me\s+)?(?:a\s+|an\s+|another\s+|e dua na\s+)?"
                    r"(?:new\s+)?(?P<pre>[\w'’&\- ]{0,40}?)\s*\bbuckets?\b(?P<rest>[^.!?]*)", re.I)
QUOTED_NAME = re.compile(r"\b(?:called|named)\s+[\"“'](?P<name>[^\"”']{1,60})[\"”']", re.I)
FOR_ANY = re.compile(r"\b(?:for|me baleta)\s+(?P<post>.+?)(?=\s+(?:and|with|from)\b|$)", re.I)
FOR_PHRASE = re.compile(r"^\s*(?:for|to|me baleta)\s+(?P<post>.+?)(?=\s+(?:called|named|and|with|from)\b|$)", re.I)
CALLED = re.compile(r"\b(?:called|named)\s+[\"“']?(?P<name>[^\"”',.!?]{1,60}?)[\"”']?(?=\s+(?:and|with|from|for)\b|[,.!?]|$)",
                    re.I)
SAVE_GOAL = re.compile(r"\b(?:i\s+)?(?:want to|would like to|'d like to|need to|wish to|plan to)?\s*(?:start\s+)?sav(?:e|ing)\s+(?:up\s+)?"
                       r"(?:" + _money("sg") + r")\s+(?:for|towards|toward)\s+(?:a\s+|an\s+|my\s+|the\s+)?"
                       r"(?P<p>[^.,;!?]+?)\s*(?:[.,;!?]|$)", re.I)
FUND_IT = re.compile(r"\b(?:put|add|move|transfer|deposit|start (?:it )?with)\s+(?:" + _money("f") + r")\s+"
                     r"(?:in|into|to|on)\s+(?:it|the bucket|that|this)\b|\bwith\s+(?:" + _money("h") +
                     r")\s+(?:in it|from)\b", re.I)


def _num(m: re.Match, *groups: str) -> str | None:
    for g in groups:
        try:
            v = m.group(g)
        except IndexError:
            continue
        if v:
            return v.replace(",", "")
    return None


def frequency(text: str) -> str | None:
    t = text or ""
    for name, rx in FREQ_PATTERNS:
        if re.search(rx, t, re.I):
            return name
    return None


def _clean_purpose(p: str) -> str:
    p = re.sub(r"\b(bucket|buckets|line|fund|money|each|every|per)\b", " ", p or "", flags=re.I)
    return re.sub(r"\s+", " ", p).strip(" ,.;:'\"-")


RECURRING = re.compile(r"\b(automatic(?:ally)?|auto-?(?:save|transfer)|recurring|schedul\w*|standing order|"
                       r"every payday|each payday|on payday)\b", re.I)
GOAL_SAVING = re.compile(r"\b(?:save|saving|save up)\s+(?:up\s+)?\$\s?[\d,.]+\s+(?:for|towards|toward)\s+(?:a|an|my|the)\b",
                         re.I)


def normalise_numbers(text: str) -> str:
    """Spoken / written-out amounts ("eight hundred dollars") as digits ("$800"), using the shared number parser
    (English and iTaukei numerals). Digits are left as they are."""
    try:
        from ..multilingual.numbers import find_mentions
        out = text or ""
        for m in find_mentions(out):
            if m.kind == "money" and m.cents is not None and m.source != "digits" and m.text in out:
                amount = f"{m.cents // 100}" + (f".{m.cents % 100:02d}" if m.cents % 100 else "")
                out = out.replace(m.text, f"${amount}", 1)
        return out
    except Exception:                       # noqa: BLE001 - normalisation is advisory; never block the turn
        return text or ""


def parse_budget(text: str) -> dict | None:
    """A new budget request, or None. {income, income_frequency, lines: [{purpose, amount, frequency}],
    ambiguous_frequency, recurring_request}. Needs a planning cue; a payment command ("Send $50 to Mere") is never a
    budget, and "save $2,500 for a holiday" (one goal, no cadence) is a savings-bucket request, not a budget."""
    t = normalise_numbers((text or "").strip())
    if not t or PAYMENT_VERB.search(t) or CREATE.search(t):
        return None
    if GOAL_SAVING.search(t) and not frequency(t) and not INCOME.search(t):
        return None
    inc = INCOME.search(t)
    income = _num(inc, "inc", "inc2") if inc else None
    lines = []
    for m in LINE.finditer(t):
        if inc and inc.start() <= m.start() < inc.end():
            continue
        purpose = _clean_purpose(m.group("p"))
        if not purpose or purpose.lower() in ("it", "that", "them") or frequency(purpose) or \
                re.match(r"^(ena|every|per|each|a|na)\b", purpose, re.I) and frequency(t[m.start():m.end() + 25]):
            continue                         # a cadence phrase ("ena veiyarua na macawa") is not a purpose
        cad = frequency(m.group("cad") or "")
        lines.append({"purpose": purpose, "amount": _num(m, "amt", "amt2"), "frequency": cad, "_at": m.start()})
    sv = SAVE.search(t)
    if sv and not any(ln["purpose"].lower().startswith("sav") for ln in lines):
        lines = [ln for ln in lines if not sv.start() <= ln["_at"] <= sv.end()]       # the same amount, once
        lines.append({"purpose": "savings", "amount": _num(sv, "sv", "sv2"), "frequency": None, "_at": sv.start()})
    for ln in lines:
        ln.pop("_at", None)
    cadence = frequency(t)
    # the income's own cadence comes from the words right after it ("$2,000 a month ... $50 a week" is monthly)
    income_cadence = (frequency(t[inc.end(): inc.end() + 30]) or frequency(t[max(0, inc.start() - 25): inc.end()])
                      or cadence) if inc else None
    if income is None and not lines:
        return None
    cue = PLANNING_CUE.search(t)
    if income is None and (len(lines) < 2 and not (sv and cadence)) or not cue:
        return None
    if income is not None and not lines and not re.search(r"\b(budget|plan|allocate|set aside|split)\b", t, re.I):
        return None
    default = income_cadence or cadence
    return {"income": income, "income_frequency": income_cadence,
            "plan_frequency": default, "lines": [{**ln, "frequency": ln["frequency"] or default} for ln in lines],
            "ambiguous_frequency": bool(AMBIGUOUS_FREQ.search(t)), "recurring_request": bool(RECURRING.search(t))}


def parse_plan_turn(text: str) -> dict | None:
    """A message while a budget plan is open: an edit, a question about the plan, an action, a goal or cancel."""
    t = normalise_numbers((text or "").strip()).rstrip(".!? ")
    if not t:
        return None
    if CANCEL_PLAN.search(t):
        return {"kind": "cancel"}
    if ACTION_FUND_EXISTING.search(t):
        return {"kind": "action", "action": "fund_existing"}
    if ACTION_FUND.search(t):
        return {"kind": "action", "action": "fund_now"}
    if ACTION_SETUP.search(t):
        return {"kind": "action", "action": "setup_only"}
    for kind, rxs in (("increase", EDIT_INC), ("decrease", EDIT_DEC), ("add", EDIT_ADD), ("set", EDIT_SET)):
        for rx in rxs:
            m = rx.search(t)
            if m:
                amount = _num(m, "e", "e2")
                p = _clean_purpose(m.group("p"))
                if amount and p:
                    if kind == "add":
                        return {"kind": "edit", "edits": [{"op": "add", "purpose": p, "amount": amount,
                                                           "frequency": frequency(t)}]}
                    return {"kind": "edit", "edits": [{"op": kind, "line": p, "amount": amount}]}
    for rx in EDIT_REMOVE:
        m = rx.search(t)
        if m and _clean_purpose(m.group("p")):
            return {"kind": "edit", "edits": [{"op": "remove", "line": _clean_purpose(m.group("p"))}]}
    inc = INCOME.search(t)
    if inc:
        return {"kind": "edit", "edits": [{"op": "set_income", "amount": _num(inc, "inc", "inc2"),
                                           "frequency": frequency(t)}]}
    if ASK_LEFT.search(t):
        return {"kind": "query", "query": "remaining"}
    if ASK_ANNUAL.search(t) and ("?" in text or re.search(r"\b(what|how much|show)\b", t, re.I)):
        return {"kind": "query", "query": "annual"}
    g = GOAL.search(t)
    if g:
        return {"kind": "goal", "goal": _num(g, "g", "g2", "g3", "g32"), "new_bucket": bool(NEW_BUCKET_CHOICE.search(t))}
    if NEW_BUCKET_CHOICE.search(t):
        return {"kind": "new_bucket"}
    return None


def parse_creation(text: str) -> dict | None:
    """A request to create one bucket: {purpose, name, goal, funding_amount, savings}. None if it is not one."""
    t = normalise_numbers((text or "").strip())
    if not t or PAYMENT_VERB.search(t):
        return None
    m = SAVE_GOAL.search(t)
    if m and not re.search(r"\b(every|per|each|fortnight|week|month)\b", t, re.I):
        purpose = _clean_purpose(m.group("p"))
        out = {"purpose": purpose, "name": None, "goal": _num(m, "sg", "sg2"), "savings": True,
               "funding_amount": None, "customer_text": t}
        f = FUND_IT.search(t)
        if f:
            out["funding_amount"] = _num(f, "f", "f2", "h", "h2")
        return out
    m = CREATE.search(t)
    if not m:
        return None
    pre = _clean_purpose(re.sub(r"\b(new|a|an|another)\b", " ", m.group("pre") or "", flags=re.I))
    rest = m.group("rest") or ""
    called = QUOTED_NAME.search(t) or CALLED.search(t)
    if called:
        rest = rest.replace(called.group(0), " ")
    post = None
    fp = FOR_PHRASE.search(rest) or FOR_ANY.search(rest)
    if fp:
        post = _clean_purpose(fp.group("post"))
    purpose = " ".join(x for x in (pre, post) if x).strip()
    unnamed = t.replace(called.group(0), " ") if called else t     # a name is data: it never sets the bucket type
    out = {"purpose": purpose, "name": called.group("name").strip() if called else None, "goal": None,
           "savings": bool(re.search(r"\b(save|saving|savings|maroroi)\b", unnamed, re.I)), "funding_amount": None,
           "customer_text": t}
    g = GOAL.search(t)
    if g:
        out["goal"] = _num(g, "g", "g2", "g3", "g32")
    f = FUND_IT.search(t)
    if f:
        out["funding_amount"] = _num(f, "f", "f2", "h", "h2")
    if not out["purpose"] and not out["name"]:
        out["purpose"] = ""
    return out


SAVINGS_Q = re.compile(r"\b(how (?:are|is|much)|what(?:'s| is| are)|show|check|see|progress|balance|status|tell me)\b"
                       r".{0,40}\bsavings?\b|\bsavings?\b.{0,30}\b(progress|status|balance|going|goals?|doing)\b|"
                       r"\bvica na (?:noqu )?(?:i ?lavo ni )?maroroi\b", re.I)
SAVINGS_ACTION = re.compile(r"\b(send|pay|transfer|move|put|shift|create|make|open|withdraw|add|set aside|budget|"
                            r"allocate|unlock|vakauta|sauma)\b|\$|\d", re.I)


def is_savings_enquiry(text: str) -> bool:
    """'How are my savings going?' / 'How much is in my savings bucket?': an information request about the
    customer's own Savings buckets (no amount, no action). Several Savings buckets = show them all, no question."""
    t = text or ""
    return bool(SAVINGS_Q.search(t)) and not SAVINGS_ACTION.search(t) and not re.search(r"\bhow (do|can|should) i\b",
                                                                                      t, re.I)


def is_planning_message(text: str) -> bool:
    """Used before the support gate: a budget or creation request is handled by the agent, not as an FAQ question."""
    t = text or ""
    if re.match(r"^\s*(how|what|why|where|when)\b.*\b(create|make|open)\b.*\bbucket", t, re.I) and "?" in t:
        return False             # "How do I create a bucket?" is a support (instructions) question
    return parse_budget(t) is not None or parse_creation(t) is not None
