"""Bucket-creation and budget-planning tools (prepare only; nothing here creates a bucket or moves money).

* ``get_bucket_categories``                 the authoritative taxonomy, filtered by the customer's purpose
* ``prepare_bucket_creation``               one new (empty) bucket -> confirmation draft
* ``prepare_bucket_creation_with_funding``  one new bucket + initial funding -> ONE composite draft (one PIN)
* ``calculate_budget_plan``                 deterministic planning figures; creates or edits the plan in session state
* ``resolve_budget_buckets``                existing matches, new proposals and the choices still needed
* ``prepare_budget_setup``                  set up (create) and / or fund the approved plan -> ONE composite draft

Guards in code (not in the prompt): a Savings or Investment bucket is only prepared when the customer's own words ask
for one; a similar existing bucket is shown to the customer before a new one is prepared (the model cannot skip that
question); the funding source is never assumed; every plan change invalidates a prepared setup draft.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field

from ...mock_sole import SoleError
from ...mock_sole import budget as bg
from ...mock_sole.money import fmt, to_cents
from .registry import Tool, ToolContext

Freq = Literal["weekly", "fortnightly", "monthly", "annual"]
KEY = Field(..., max_length=60, description="category_key from get_bucket_categories, e.g. utilities.electricity")


def _strict():
    from .banking import Amount, Strict  # (avoid a circular import at module load)
    return Amount, Strict


Amount, Strict = _strict()


class BucketCategories(Strict):
    search: str | None = Field(None, max_length=60, description="The customer's purpose, e.g. 'electricity bills', "
                               "'save for a car' (omit to list all 43 rows)")


class PrepareBucketCreation(Strict):
    name: str = Field(..., min_length=1, max_length=40, description="Bucket name (suggest one; the customer may change it)")
    category_key: str = KEY
    savings_goal: Amount | None = Field(None, description="Required for Savings: the goal the CUSTOMER stated (never "
                                        "assume one; a contribution is not a goal)")
    confirm_new_despite_similar: bool = Field(False, description="Only after the customer saw the similar buckets and "
                                              "asked for a new one anyway")


class PrepareBucketCreationWithFunding(PrepareBucketCreation):
    amount: Amount = Field(..., description="Initial amount to move into the new bucket, FJD")
    source_bucket_id: str | None = Field(None, max_length=20, description="The customer's chosen funding bucket; omit "
                                         "if not chosen (the result lists options; never assume Disposable)")


class AllocationIn(Strict):
    purpose: str = Field(..., min_length=1, max_length=40)
    amount: Amount
    frequency: Freq | None = None


class EditIn(Strict):
    op: Literal["set", "increase", "decrease", "remove", "add", "set_income"]
    line: str | None = Field(None, max_length=40, description="line_id or the purpose, e.g. 'groceries'")
    purpose: str | None = Field(None, max_length=40, description="For add")
    amount: Amount | None = None
    frequency: Freq | None = None


class CalculateBudgetPlan(Strict):
    income_amount: Amount | None = Field(None, description="Stated income per period, FJD (omit if not stated; never "
                                         "invent one)")
    income_frequency: Freq | None = None
    allocations: list[AllocationIn] | None = Field(None, max_length=15, description="New plan: every amount the "
                                                    "customer wants to set aside")
    edits: list[EditIn] | None = Field(None, max_length=10, description="Change the open plan (set = replace, increase = "
                                       "add to the line, remove, add a new line, set_income)")


class ChoiceIn(Strict):
    line_id: str = Field(..., max_length=6)
    bucket_id: str | None = Field(None, max_length=20, description="An existing bucket the customer chose")
    create_new: bool = False
    name: str | None = Field(None, max_length=40)
    category_key: str | None = Field(None, max_length=60)
    savings_goal: Amount | None = Field(None, description="For a new Savings bucket: the goal the customer stated")


class ResolveBudgetBuckets(Strict):
    choices: list[ChoiceIn] | None = Field(None, max_length=15, description="Choices the customer made")


class PrepareBudgetSetup(Strict):
    action: Literal["setup_only", "fund_now", "fund_existing"]
    source_bucket_id: str | None = Field(None, max_length=20, description="Funding bucket the customer chose (fund "
                                         "actions); never assume Disposable")


# ---------------------------------------------------------------------------------------------------- helpers
def _conv(t: ToolContext):
    return t.conversation


def _plan_error(exc: bg.PlanError) -> SoleError:
    return SoleError(exc.code, exc.message, **exc.details)


def _key(t: ToolContext, raw: str | None) -> str | None:
    """A category key, also when the model wrote the labels ("Subscriptions.Streaming Services (Eg: Netflix)"): the
    labels map to the existing composite key by the same slug rule the taxonomy uses (nothing is invented)."""
    if not raw or t.bank.bucket_cfg.row(raw):
        return raw
    from ...mock_sole.buckets import slug
    parts = [p for p in re.split(r"\s*[./:>]\s*(?=[A-Za-z])", str(raw), maxsplit=1)]
    cand = ".".join(slug(p) for p in parts) if len(parts) == 2 else None
    return cand if cand and t.bank.bucket_cfg.row(cand) else raw


def _goal_check(t: ToolContext, key: str, goal) -> None:
    """A goal only for Savings, and only a goal the customer actually stated (never invented)."""
    if goal in (None, ""):
        return
    row = t.bank.bucket_cfg.row(key) or {}
    if t.bank.policy.policy_class({"subcategory_id": key, "category_id": row.get("category_id")}) != "savings":
        raise SoleError("GOAL_NOT_APPLICABLE", "Only Savings buckets have a goal: omit savings_goal for this bucket.")
    words = " ".join(filter(None, [t.extras.get("user_text"), (_conv(t).creation_pending or {}).get("customer_text"),
                                   (_conv(t).budget_plan or {}).get("customer_text")]))
    from ..planning import normalise_numbers
    stated = {str(to_cents(n.replace(",", ""))) for n in re.findall(r"\d[\d,]*(?:\.\d{1,2})?", normalise_numbers(words))}
    if t.extras.get("customer_goal") not in (None, ""):          # typed into the card's goal field by the customer
        stated.add(str(to_cents(t.extras["customer_goal"])))
    if str(to_cents(goal)) not in stated:
        raise SoleError("GOAL_NOT_STATED", "The customer has not stated this goal: ask them how much they are saving "
                        "towards (a contribution is not a goal; never assume one).")


def _cue_ok(t: ToolContext, key: str) -> bool:
    """Savings / Investment buckets only when the customer's own words asked for one (never inferred)."""
    row = t.bank.bucket_cfg.row(key) or {}
    pc = t.bank.policy.policy_class({"subcategory_id": key, "category_id": row.get("category_id")})
    if pc not in ("savings", "investment"):
        return True
    words = " ".join(filter(None, [t.extras.get("user_text"), (_conv(t).creation_pending or {}).get("customer_text"),
                                   (_conv(t).budget_plan or {}).get("customer_text")])).lower()
    cues = t.bank.bucket_cfg.policy.get("creation", {}).get("restricted_class_cues", {}).get(pc, [])
    return any(re.search(rf"\b{re.escape(c)}", words) for c in cues)


def _option(b: dict) -> dict:
    return {k: b.get(k) for k in ("bucket_id", "name", "category", "subcategory", "available_balance", "balance", "held",
                                  "display", "suggested") if b.get(k) is not None}


def _invalidate_setup(t: ToolContext, reason: str) -> None:
    """A prepared setup / creation draft is void once the plan (or creation request) changes."""
    c = _conv(t)
    d = c.draft
    if d and d.get("type") == "bucket_setup" and d.get("status") == "prepared":
        if t.bank.invalidate_draft(t.customer, d["draft_id"], reason):
            t.extras.setdefault("planning_events", []).append({"event": "draft_invalidated", "draft_id": d["draft_id"],
                                                               "reason": reason})
        c.draft = None


def get_bucket_categories(t, a: BucketCategories) -> dict:
    return t.bank.bucket_categories(t.customer, a.search)


def _creation(t, a, *, funding: bool) -> dict:
    c = _conv(t)
    key = _key(t, a.category_key)
    if t.bank.bucket_cfg.row(key) is None:
        raise SoleError(bg.INVALID_CATEGORY, "Unknown category_key: use one returned by get_bucket_categories.")
    _goal_check(t, key, a.savings_goal)
    if not _cue_ok(t, key):
        raise SoleError("RESTRICTED_CATEGORY_NEEDS_CONFIRMATION", "Savings and Investment buckets have restrictions: "
                        "only prepare one when the customer asked for savings or investing in their own words. Ask "
                        "what the bucket is for.")
    pending = dict(c.creation_pending or {})
    pending.update({"name": a.name, "category_key": key, "goal": a.savings_goal,
                    "amount": getattr(a, "amount", None) if funding else None})
    pending.setdefault("customer_text", t.extras.get("user_text"))
    shown = pending.get("similar_shown") == key
    if not (a.confirm_new_despite_similar and shown):
        similar = t.bank.similar_buckets(t.customer, a.name, key)
        if similar:
            pending.update(similar_shown=key, stage="similar", similar=[_option(b) for b in similar])
            c.creation_pending = pending
            raise SoleError("SIMILAR_BUCKETS_EXIST", "The customer already has similar buckets: show them and ask "
                            "whether to use one or create a new bucket anyway (never decide yourself).",
                            similar_buckets=similar, proposed_name=a.name, category_key=key)
    src = None
    if funding:
        named = (t.extras.get("bucket_entities") or {}).get("source_bucket") or {}
        src = a.source_bucket_id or (named.get("bucket_id") if named.get("status") == "resolved" else None)
        if not src and c.setup_pending and c.setup_pending.get("kind") == "creation" and c.source_bucket:
            src = c.source_bucket["bucket_id"]
    _invalidate_setup(t, "new creation request")
    try:
        d = t.bank.prepare_bucket_setup(
            t.customer, c.conversation_id,
            creations=[{"ref": "NEW-1", "name": a.name, "category_key": key, "goal": a.savings_goal}],
            allocations=[{"to_ref": "NEW-1", "amount": a.amount, "purposes": [a.name]}] if funding else None,
            source_bucket_id=src, setup_kind="creation")
    except SoleError as exc:
        if exc.code == "SOURCE_BUCKET_REQUIRED":
            opts = exc.details.get("eligible_buckets") or []
            if not opts:
                need = to_cents(a.amount)
                o = t.bank.setup_source_options(t.customer, need)
                raise SoleError(bg.INSUFFICIENT_AVAILABLE_FUNDS, "No single bucket has enough available money for this "
                                "initial amount.", required=fmt(need), insufficient=o["insufficient"]) from None
            c.bucket_candidates = [_option(b) for b in opts]
            c.bucket_candidates_purpose, c.bucket_candidates_reason = "setup_source", "eligible"
            c.setup_pending = {"kind": "creation"}
            pending["stage"] = "source"
        c.creation_pending = pending
        raise
    c.set_draft(d)
    c.creation_pending, c.setup_pending = None, None
    c.bucket_candidates, c.bucket_candidates_purpose = [], None
    return {**d, "note": "Draft only: nothing has been created" + (" or moved" if funding else "") + ". The customer "
            "confirms on the secure screen" + (" and enters the PIN." if d.get("requires_pin") else ".")}


def prepare_bucket_creation(t, a: PrepareBucketCreation) -> dict:
    return _creation(t, a, funding=False)


def prepare_bucket_creation_with_funding(t, a: PrepareBucketCreationWithFunding) -> dict:
    return _creation(t, a, funding=True)


# ---------------------------------------------------------------------------------------------------- budget plans
def plan_view(t: ToolContext, plan: dict) -> dict:
    """Planning figures + bucket resolution + what the customer can do next (presentation kept for the UI)."""
    cfg, pol = t.bank.bucket_cfg, t.bank.policy
    view = bg.calculate(plan, cfg)
    buckets = t.bank.data[t.customer.customer_id]["buckets"]
    res = bg.resolve_lines(plan, buckets, cfg, pol)
    per = bg.per_period(plan, cfg)
    for row in view["lines"]:
        row["resolution"] = res[row["line_id"]]
    counts = bg.summary_counts(res)
    new_names = [r["proposal"]["name"] for r in res.values() if r["status"] == "new"]
    fundable = sum(per[k] for k, r in res.items() if r["status"] in ("existing", "new"))
    existing_total = sum(per[k] for k, r in res.items() if r["status"] == "existing")
    restricted = [ln["purpose"] for ln in plan["lines"] if res[ln["line_id"]]["status"] == "restricted"]
    ready = counts["unresolved"] == 0
    view.update(counts=counts, new_bucket_names=new_names, restricted_lines=restricted or None,
                ready=ready, unresolved_lines=[{"line_id": k, "purpose": next(x["purpose"] for x in plan["lines"]
                                                                            if x["line_id"] == k), "status": r["status"]}
                                               for k, r in res.items() if r["status"] in bg.UNRESOLVED] or None)
    view["actions"] = {"setup_only": ready and counts["new"] > 0,
                       "fund_now": ready and not view["over_budget"] and not restricted and fundable > 0,
                       "fund_existing": ready and not view["over_budget"] and counts["existing"] > 0 and counts["new"] > 0}
    disp = next((b for b in buckets if b.get("category_id") == "disposable"), None)
    funding = {"total_to_fund": fmt(fundable), "existing_only_total": fmt(existing_total),
               "income_is_not_available_money": True}
    if disp is not None:
        funding["suggested_source"] = {**t.bank.bucket_view(disp), "suggested": True,
                                       "sufficient": t.bank._avail(disp) >= fundable}
    funding["source_options"] = ([_option(b) for b in t.bank.setup_source_options(t.customer, fundable)["eligible"]]
                                 if fundable else [])
    view["funding"] = funding
    return view


def _store(t: ToolContext, plan: dict, reason: str) -> dict:
    c = _conv(t)
    old = c.budget_plan
    if old and (old["plan_id"] != plan["plan_id"] or old["version"] != plan["version"]):
        _invalidate_setup(t, reason)
    c.budget_plan = plan
    t.extras.setdefault("planning_events", []).append({"event": "plan_" + reason.replace(" ", "_"),
                                                       "plan_id": plan["plan_id"], "version": plan["version"]})
    return plan


def calculate_budget_plan(t, a: CalculateBudgetPlan) -> dict:
    c = _conv(t)
    cfg = t.bank.bucket_cfg
    t.bank._customer(t.customer)
    try:
        if a.edits and c.budget_plan and not a.allocations:
            plan = bg.apply_edits(c.budget_plan, [e.model_dump(exclude_none=True) for e in a.edits], cfg)
            _store(t, plan, "edited")
        else:
            if not a.allocations and a.income_amount is None:
                raise bg.PlanError("PLAN_EMPTY", "Give the income and / or the amounts to set aside.")
            plan = bg.new_plan(cfg, income=a.income_amount, income_frequency=a.income_frequency,
                               lines=[x.model_dump() for x in a.allocations or []])
            plan["customer_text"] = (t.extras.get("user_text") or "")[:300]
            _store(t, plan, "created")
    except bg.PlanError as exc:
        raise _plan_error(exc) from None
    view = plan_view(t, plan)
    return {**view, "note": "Planning figures only: nothing is created, moved or scheduled. Expected income is not "
            "available money."}


def resolve_budget_buckets(t, a: ResolveBudgetBuckets) -> dict:
    c = _conv(t)
    if not c.budget_plan:
        raise SoleError("NO_PLAN", "There is no budget plan in this conversation (calculate_budget_plan first).")
    plan = c.budget_plan
    if a.choices:
        own = {b["bucket_id"] for b in t.bank.data[t.customer.customer_id]["buckets"]}
        edits = []
        for ch in a.choices:
            if ch.bucket_id:
                if ch.bucket_id not in own:          # another customer's / unknown id: same answer, no disclosure
                    raise SoleError("BUCKET_NOT_FOUND", "That bucket was not found in your buckets.")
                edits.append({"op": "choose", "line": ch.line_id, "choice": {"bucket_id": ch.bucket_id}})
            elif ch.create_new:
                ln = next((x for x in plan["lines"] if x["line_id"] == ch.line_id), None)
                if ln is None:
                    raise SoleError(bg.LINE_NOT_FOUND, "That line is not in the plan.")
                key = _key(t, ch.category_key) or (bg.classify_purpose(ln["purpose"], t.bank.bucket_cfg)["keys"] or [None])[0]
                if key and ch.savings_goal:
                    _goal_check(t, key, ch.savings_goal)
                if key and not _cue_ok(t, key) and not ln["purpose"].lower().startswith(("sav", "invest")):
                    raise SoleError("RESTRICTED_CATEGORY_NEEDS_CONFIRMATION", "Ask the customer before creating a "
                                    "Savings or Investment bucket.")
                edits.append({"op": "choose", "line": ch.line_id, "choice": {"create": {
                    "name": ch.name, "category_key": key, "savings_goal": ch.savings_goal}}})
        try:
            plan = bg.apply_edits(plan, edits, t.bank.bucket_cfg)
        except bg.PlanError as exc:
            raise _plan_error(exc) from None
        _store(t, plan, "choice made")
    return plan_view(t, plan)


def prepare_budget_setup(t, a: PrepareBudgetSetup) -> dict:
    c = _conv(t)
    plan = c.budget_plan
    if not plan:
        raise SoleError("NO_PLAN", "There is no budget plan in this conversation.")
    cfg, pol = t.bank.bucket_cfg, t.bank.policy
    res = bg.resolve_lines(plan, t.bank.data[t.customer.customer_id]["buckets"], cfg, pol)
    open_lines = [{"line_id": k, "status": r["status"]} for k, r in res.items() if r["status"] in bg.UNRESOLVED]
    if open_lines:
        raise SoleError("BUDGET_UNRESOLVED", "Some lines still need the customer's choice before anything can be set "
                        "up.", lines=open_lines)
    totals = bg.calculate(plan, cfg)
    per = bg.per_period(plan, cfg)
    creations, refs, allocations = [], {}, []
    for ln in plan["lines"]:
        r = res[ln["line_id"]]
        if r["status"] == "new" and a.action in ("setup_only", "fund_now"):
            p = r["proposal"]
            k = (p["name"].lower(), p["category_key"])
            if k not in refs:
                refs[k] = f"NEW-{len(refs) + 1}"
                creations.append({"ref": refs[k], "name": p["name"], "category_key": p["category_key"],
                                  "goal": p.get("savings_goal")})
    if a.action == "setup_only":
        if not creations:
            raise SoleError("NO_CHANGES_NEEDED", "All the buckets in this plan already exist: there is nothing to set "
                            "up. No money moves in a setup.",
                            existing=[r["bucket"]["name"] for r in res.values() if r.get("bucket")])
    else:
        if totals["over_budget"]:
            raise SoleError(bg.OVER_BUDGET, f"The plan allocates FJD {totals['total_allocated']}, more than the income "
                            f"of FJD {totals['income']} (FJD {totals['shortfall']} over). Ask the customer to change an "
                            "amount; never cut amounts yourself.", shortfall=totals["shortfall"])
        restricted = [ln["purpose"] for ln in plan["lines"] if res[ln["line_id"]]["status"] == "restricted"]
        if restricted:
            raise SoleError(bg.INVALID_DESTINATION, "These lines cannot receive money under the current rules: "
                            f"{', '.join(restricted)}. Remove them or set up the buckets without funding.",
                            lines=restricted)
        for ln in plan["lines"]:
            r = res[ln["line_id"]]
            if r["status"] == "existing":
                allocations.append({"to_bucket_id": r["bucket"]["bucket_id"], "amount": fmt(per[ln["line_id"]]),
                                    "line_ids": [ln["line_id"]], "purposes": [ln["purpose"]]})
            elif r["status"] == "new" and a.action == "fund_now":
                p = r["proposal"]
                allocations.append({"to_ref": refs[(p["name"].lower(), p["category_key"])],
                                    "amount": fmt(per[ln["line_id"]]), "line_ids": [ln["line_id"]],
                                    "purposes": [ln["purpose"]]})
        if not allocations:
            raise SoleError("NO_CHANGES_NEEDED", "No existing bucket in the plan to fund.")
    src = a.source_bucket_id
    if not src and a.action != "setup_only":
        named = (t.extras.get("bucket_entities") or {}).get("source_bucket") or {}
        if named.get("status") == "resolved":
            src = named["bucket_id"]
        elif c.setup_pending and c.setup_pending.get("kind") == "budget" and c.source_bucket:
            src = c.source_bucket["bucket_id"]
    _invalidate_setup(t, "new setup prepared")
    try:
        d = t.bank.prepare_bucket_setup(t.customer, c.conversation_id, creations=creations,
                                        allocations=allocations or None, source_bucket_id=src,
                                        plan_ref={"plan_id": plan["plan_id"], "version": plan["version"]},
                                        setup_kind="budget")
    except SoleError as exc:
        if exc.code == "SOURCE_BUCKET_REQUIRED":
            need = sum(to_cents(x["amount"]) for x in allocations)
            opts = t.bank.setup_source_options(t.customer, need,
                                               {x["to_bucket_id"] for x in allocations if x.get("to_bucket_id")})
            if not opts["eligible"]:
                disp = next((b for b in opts["insufficient"] if b.get("suggested")), None)
                c.setup_pending = {"kind": "budget", "action": a.action}
                raise SoleError(bg.INSUFFICIENT_AVAILABLE_FUNDS, "No bucket has enough available money (after holds) "
                                "to fund this plan now. Expected income is not available money.", required=fmt(need),
                                available=(disp or {}).get("available_balance"), balance=(disp or {}).get("balance"),
                                held=(disp or {}).get("held"),
                                shortfall=fmt(need - to_cents((disp or {}).get("available_balance") or "0")),
                                source_bucket={"name": (disp or {}).get("name")} if disp else None) from None
            c.bucket_candidates = [_option(b) for b in opts["eligible"]]
            c.bucket_candidates_purpose, c.bucket_candidates_reason = "setup_source", "eligible"
            c.setup_pending = {"kind": "budget", "action": a.action}
            raise SoleError("SOURCE_BUCKET_REQUIRED", exc.message, eligible_buckets=opts["eligible"],
                            required=fmt(need)) from None
        if exc.code in (bg.INSUFFICIENT_AVAILABLE_FUNDS, bg.RESTRICTED_SOURCE):
            c.setup_pending = {"kind": "budget", "action": a.action}
        raise
    c.set_draft(d)
    c.setup_pending = None
    c.bucket_candidates, c.bucket_candidates_purpose = [], None
    return {**d, "note": "Draft only: nothing has been created or moved. One confirmation" +
            (" and one PIN cover" if d.get("requires_pin") else " covers") + " the whole setup."}


def register_planning_tools(r) -> None:
    for name, desc, model, fn, cat in [
        ("get_bucket_categories", "Sole's bucket categories (authoritative taxonomy: category_key, restrictions, "
         "required fields). Search by the customer's purpose; several matches = ask which one.", BucketCategories,
         get_bucket_categories, "read"),
        ("prepare_bucket_creation", "Prepare a DRAFT creating one EMPTY bucket (validated name, category, goal for "
         "Savings). Similar existing buckets are returned first for the customer to decide. Never creates it.",
         PrepareBucketCreation, prepare_bucket_creation, "prepare"),
        ("prepare_bucket_creation_with_funding", "Prepare ONE composite DRAFT: create a bucket and move an initial "
         "amount into it from the customer's chosen bucket (one confirmation, one PIN). Never creates or moves.",
         PrepareBucketCreationWithFunding, prepare_bucket_creation_with_funding, "prepare"),
        ("calculate_budget_plan", "Deterministic budget figures (totals, unallocated / shortfall, %, annual estimate, "
         "cadence normalisation). Creates a new plan from income + allocations, or applies edits to the open plan. "
         "Planning only.", CalculateBudgetPlan, calculate_budget_plan, "state"),
        ("resolve_budget_buckets", "Match the plan's lines to the customer's buckets or new bucket proposals; apply "
         "the customer's choices (existing bucket, or a new bucket with its goal).", ResolveBudgetBuckets,
         resolve_budget_buckets, "state"),
        ("prepare_budget_setup", "Prepare ONE composite DRAFT for the approved plan: setup_only (create missing "
         "buckets, no money moves), fund_now (create + fund from the customer's chosen bucket), fund_existing. Never "
         "creates or moves anything itself.", PrepareBudgetSetup, prepare_budget_setup, "prepare"),
    ]:
        r.register(Tool(name, desc, model, fn, cat))
