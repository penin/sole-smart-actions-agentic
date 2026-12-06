"""Conversational budget planning and bucket creation: the deterministic workflow around the planning tools.

The orchestrator calls ``PlanningFlow.handle`` before the language model. When the customer's message is a budget
request, a plan edit, a question about the open plan, a choice on a planning card, or a bucket-creation request that
the advisory parser (``planning.py``) reads with confidence, the step is completed through the SAME validated tools
the model would use (recorded as deterministic tool calls), with no LLM call. Anything else falls through to the
model, which has the same tools. Either way every figure comes from the backend and the reply is a template filled
with backend values, so totals, goals, fees and execution status can't be invented.

Nothing here creates a bucket or moves money: the result is a preview or a draft that the customer confirms on the
secure screen (with the PIN whenever money moves).
"""

from __future__ import annotations

import json
import re

from ..mock_sole import SoleError
from ..mock_sole import budget as bg
from ..mock_sole.money import AmountError, fmt, to_cents
from . import planning as pp
from .locales import render
from .tools.banking import Respond
from .tools.planning_tools import plan_view

NEW_TASK = re.compile(r"^\s*(?:please\s+)?(send|transfer|pay|show|check|what(?:'s| is) my balance|cancel)\b", re.I)
REUSE = re.compile(r"\b(use|keep|reuse|existing|that one|the existing|no thanks|no,|don't create|do not create)\b", re.I)
CREATE_NEW = re.compile(r"\b(create|new|another|anyway|separate|yes)\b", re.I)
BARE_MONEY = re.compile(r"^\s*(?:the\s+goal\s+is\s+|goal\s+)?(?:\$|fjd\s?)?\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?\s*"
                        r"(?:dollars?|fjd)?\s*\.?\s*$", re.I)


class PlanningFlow:
    def __init__(self, orch, enabled: bool = True):
        self.o, self.enabled = orch, enabled

    # ------------------------------------------------------------------ entry point
    def handle(self, conv, ctx, text: str, selection: dict | None, tctx, seen, trace, bucket_chosen: bool):
        if not self.enabled:
            return None
        tctx.extras["user_text"] = text
        sel = selection or {}
        if sel.get("budget_op"):
            return self._card_op(conv, sel["budget_op"], tctx, seen, trace)
        if bucket_chosen and conv.setup_pending and conv.source_bucket:
            return self._continue_setup(conv, tctx, seen, trace)
        if bucket_chosen:
            return None
        if conv.creation_pending and not NEW_TASK.search(text or ""):
            r = self._creation_answer(conv, text, tctx, seen, trace)
            if r is not None:
                return r
        if conv.budget_plan:
            r = self._plan_turn(conv, text, tctx, seen, trace)
            if r is not None:
                return r
        b = pp.parse_budget(text)
        if b is not None:
            return self._new_budget(conv, b, text, tctx, seen, trace)
        c = pp.parse_creation(text)
        if c is not None:
            conv.creation_pending = None
            return self._start_creation(conv, c, tctx, seen, trace)
        if pp.is_savings_enquiry(text) and not conv.pending_payment and not conv.draft:
            return self._savings_enquiry(conv, tctx, seen, trace)
        return None

    def _savings_enquiry(self, conv, tctx, seen, trace):
        """Information only: every relevant Savings bucket's status (a specific one if the customer named it). No
        clarification is forced for an enquiry; a financial action still requires choosing one bucket."""
        named = (tctx.extras.get("bucket_entities") or {}).get("bucket") or {}
        args = {"bucket_id": named["bucket_id"]} if named.get("status") == "resolved" else {}
        low = (tctx.extras.get("user_text") or "").lower()
        by_name = [b for b in self.o.bank.data[conv.customer_id]["buckets"]
                   if self.o.bank.policy.policy_class(b) == "savings" and b["name"].lower() in low]
        if len(by_name) == 1:                          # the customer named one Savings bucket
            args = {"bucket_id": by_name[0]["bucket_id"]}
        r = self._tool("get_savings_goal_status", args, tctx, seen, trace)
        if not r.ok:
            r = self._tool("get_savings_goal_status", {}, tctx, seen, trace)
        conv.bucket_candidates, conv.bucket_candidates_purpose = [], None    # no picker for an enquiry
        self._event(trace, "savings_enquiry", buckets=[b["name"] for b in r.data.get("savings_buckets", [])])
        return Respond(response_type="SHOW_SAVINGS_PROGRESS", message="", intent="CHECK_BALANCE")

    # ------------------------------------------------------------------ helpers
    def _tool(self, name, args, tctx, seen, trace):
        r = self.o._run_tool(name, args, tctx, seen, trace)
        rh = trace.response_handling
        rh["final_source"], rh["recovery_outcome"] = "deterministic_planning", "not_needed"
        return r

    def _event(self, trace, name, **data):
        self.o._bucket_event(trace, name, **data)

    def _preview(self, tctx, trace, problem: dict | None = None, note: str | None = None) -> Respond:
        tctx.extras["budget_problem"] = problem
        tctx.extras["budget_note"] = note
        return Respond(response_type="BUDGET_PLAN_PREVIEW", message="", intent="BUDGET_PLANNING",
                       awaiting=self._awaiting(tctx.conversation))

    def _awaiting(self, conv):
        p = conv.budget_plan
        if not p:
            return None
        lines = [ln for ln in p["lines"] if not ln.get("choice")]
        return "budget_choice" if lines else "budget_action"

    # ------------------------------------------------------------------ budgets
    def _new_budget(self, conv, b, text, tctx, seen, trace):
        if b.get("ambiguous_frequency"):
            tctx.extras["planning_message"] = ("ambiguous_frequency", {})
            return Respond(response_type="CLARIFICATION_REQUIRED", message="", intent="BUDGET_PLANNING",
                           awaiting="other")
        args = {"allocations": [{k: v for k, v in ln.items() if v} for ln in b["lines"]]}
        if b.get("income"):
            args["income_amount"] = b["income"]
            if b.get("income_frequency"):
                args["income_frequency"] = b["income_frequency"]
        if conv.budget_plan:
            self._event(trace, "plan_replaced", old_plan_id=conv.budget_plan["plan_id"])
        r = self._tool("calculate_budget_plan", args, tctx, seen, trace)
        if not r.ok:
            return self._error_message(r, tctx)
        self._event(trace, "budget_parsed", income=b.get("income"), cadence=b.get("income_frequency"),
                    lines=len(b["lines"]), plan_id=r.data["plan_id"])
        self._tool("resolve_budget_buckets", {}, tctx, seen, trace)
        if b.get("recurring_request"):           # a plan is never a standing instruction: say so
            self._event(trace, "recurring_request_declined")
            return self._preview(tctx, trace, note="recurring")
        return self._preview(tctx, trace)

    def _plan_turn(self, conv, text, tctx, seen, trace):
        b = pp.parse_budget(text)
        if b is not None and b.get("lines") and (b.get("income") or len(b["lines"]) >= 2):
            return None                     # a complete new budget: a NEW plan (handled by the caller), not an edit
        t = pp.parse_plan_turn(text)
        plan = conv.budget_plan
        choice = self._typed_line_choice(conv, text, t)
        if choice is not None:
            return self._apply_choice(conv, choice, tctx, seen, trace)
        if t is None:
            return None
        if t["kind"] == "cancel":
            self.o._bucket_event(trace, "plan_cancelled", plan_id=plan["plan_id"])
            from .tools.planning_tools import _invalidate_setup
            _invalidate_setup(tctx, "plan cancelled")
            conv.clear_planning()
            tctx.extras["planning_message"] = ("budget_cancelled", {})
            trace.response_handling["final_source"] = "deterministic_planning"
            return Respond(response_type="MESSAGE", message="", intent="BUDGET_PLANNING")
        if t["kind"] == "query":                          # read-only: the plan is NOT changed
            view = bg.calculate(plan, self.o.bank.bucket_cfg)
            self._event(trace, "plan_query", query=t["query"], plan_id=plan["plan_id"], version=plan["version"])
            trace.response_handling["final_source"] = "deterministic_planning"
            tctx.extras["planning_message"] = ("budget_query_" + t["query"], view)
            tctx.extras["budget_query"] = view
            return Respond(response_type="MESSAGE", message="", intent="BUDGET_PLANNING")
        if t["kind"] == "edit":
            r = self._tool("calculate_budget_plan", {"edits": t["edits"]}, tctx, seen, trace)
            if not r.ok:
                return self._error_message(r, tctx)
            self._event(trace, "plan_edited", edits=t["edits"], version=r.data["version"])
            return self._preview(tctx, trace)
        if t["kind"] == "action":
            return self._action(conv, t["action"], None, tctx, seen, trace)
        if t["kind"] in ("goal", "new_bucket"):
            line = self._pending_line(conv)
            if line is None:
                return None
            goal = t.get("goal")
            return self._apply_choice(conv, {"line_id": line["line_id"], "create_new": True,
                                             **({"savings_goal": goal} if goal else {})}, tctx, seen, trace)
        return None

    def _pending_line(self, conv):
        plan = conv.budget_plan
        res = bg.resolve_lines(plan, self.o.bank.data[conv.customer_id]["buckets"], self.o.bank.bucket_cfg,
                               self.o.bank.policy)
        return next((ln for ln in plan["lines"] if res[ln["line_id"]]["status"] in bg.UNRESOLVED), None)

    def _typed_line_choice(self, conv, text, parsed):
        """'New Car Fund' / 'the second one' / '2000' answering the question about an open line."""
        if parsed is not None and parsed["kind"] not in ("goal",):
            return None
        plan = conv.budget_plan
        res = bg.resolve_lines(plan, self.o.bank.data[conv.customer_id]["buckets"], self.o.bank.bucket_cfg,
                               self.o.bank.policy)
        line = next((ln for ln in plan["lines"] if res[ln["line_id"]]["status"] in bg.UNRESOLVED), None)
        if line is None:
            return None
        r = res[line["line_id"]]
        if r["status"] == "needs_goal":
            m = BARE_MONEY.match(text or "")
            if m and parsed is None:
                return {"line_id": line["line_id"], "create_new": True, "savings_goal": m.group(0).strip(" .")
                        .lower().replace("the goal is", "").replace("goal", "").strip()}
            return None
        if r["status"] == "choose" and parsed is None:
            from .response_handling import resolve_contact_choice
            cands = r.get("candidates") or []
            pick, _ = resolve_contact_choice(text, [{"name": c["name"], "contact_id": c["bucket_id"]} for c in cands])
            if pick is not None:
                return {"line_id": line["line_id"], "bucket_id": pick["contact_id"]}
        if r["status"] == "needs_category" and parsed is None:
            opt = self._match_category(text, r.get("category_options") or [])
            if opt is not None:
                return {"line_id": line["line_id"], "create_new": True, "category_key": opt["category_key"]}
        return None

    def _apply_choice(self, conv, choice: dict, tctx, seen, trace):
        r = self._tool("resolve_budget_buckets", {"choices": [choice]}, tctx, seen, trace)
        if not r.ok:
            return self._error_message(r, tctx)
        self._event(trace, "line_resolved", line_id=choice.get("line_id"),
                    choice="existing" if choice.get("bucket_id") else "new")
        return self._preview(tctx, trace)

    def _action(self, conv, action: str, source_id: str | None, tctx, seen, trace):
        args = {"action": action, **({"source_bucket_id": source_id} if source_id else {})}
        r = self._tool("prepare_budget_setup", args, tctx, seen, trace)
        return self._after_setup(conv, r, tctx, trace)

    def _after_setup(self, conv, r, tctx, trace):
        if r.ok:
            self._event(trace, "setup_draft_created", draft_id=r.data["draft_id"], new=len(r.data.get("new_buckets", [])),
                        allocations=len(r.data.get("allocations", [])), pin=r.data.get("requires_pin"))
            return Respond(response_type=self.o._nav_type(r.data), message="", draft_id=r.data["draft_id"],
                           intent="BUDGET_PLANNING")
        code, det = r.error, (r.data or {}).get("details") or {}
        self._event(trace, "setup_refused", code=code, shortfall=det.get("shortfall"))
        if code == "SOURCE_BUCKET_REQUIRED" and conv.bucket_candidates:
            tctx.extras["setup_required"] = det.get("required")
            return Respond(response_type="BUCKET_SELECTION_REQUIRED", message="", awaiting="setup_source",
                           intent="BUDGET_PLANNING")
        if code == "NO_CHANGES_NEEDED":
            tctx.extras["planning_message"] = ("budget_no_changes", {})
            return Respond(response_type="MESSAGE", message="", intent="BUDGET_PLANNING")
        if conv.budget_plan:
            return self._preview(tctx, trace, problem={"code": code, **det, "message": (r.data or {}).get("message")})
        return self._error_message(r, tctx)

    def _continue_setup(self, conv, tctx, seen, trace):
        sp = conv.setup_pending or {}
        src = conv.source_bucket["bucket_id"]
        if sp.get("kind") == "budget" and conv.budget_plan:
            return self._action(conv, sp.get("action") or "fund_now", src, tctx, seen, trace)
        cp = conv.creation_pending or {}
        if sp.get("kind") == "creation" and cp.get("category_key"):
            return self._prepare_creation(conv, cp, tctx, seen, trace, source=src, confirm_new=True)
        return None

    def _card_op(self, conv, op: dict, tctx, seen, trace):
        """A control on the budget card (edit, remove, add, choose, goal, action). Stale cards are refused."""
        plan = conv.budget_plan
        if not plan or op.get("plan_id") != plan["plan_id"]:
            tctx.extras["planning_message"] = ("budget_stale", {})
            trace.response_handling["final_source"] = "deterministic_planning"
            return Respond(response_type="MESSAGE", message="", intent="BUDGET_PLANNING")
        if int(op.get("version") or 0) != plan["version"]:
            self._event(trace, "stale_card", card_version=op.get("version"), plan_version=plan["version"])
            return self._preview(tctx, trace, note="stale")
        kind = op.get("op")
        if kind in ("set", "remove", "add", "set_income", "increase"):
            edit = {"op": kind, **{k: op[k] for k in ("amount", "purpose", "frequency") if op.get(k)}}
            if kind not in ("add", "set_income"):
                edit["line"] = op.get("line_id")
            r = self._tool("calculate_budget_plan", {"edits": [edit]}, tctx, seen, trace)
            if not r.ok:
                return self._error_message(r, tctx)
            self._event(trace, "plan_edited", edits=[edit], version=r.data["version"], via="card")
            return self._preview(tctx, trace)
        if kind == "choose":
            ch = {"line_id": op.get("line_id")}
            if op.get("bucket_id"):
                ch["bucket_id"] = op["bucket_id"]
            else:
                ch["create_new"] = True
                if op.get("goal"):
                    ch["savings_goal"] = op["goal"]
                    tctx.extras["customer_goal"] = op["goal"]      # the customer's own entry on the card
                if op.get("category_key"):
                    ch["category_key"] = op["category_key"]
            return self._apply_choice(conv, ch, tctx, seen, trace)
        if kind == "action":
            return self._action(conv, op.get("action") or "setup_only", op.get("source_bucket_id"), tctx, seen, trace)
        return None

    def _error_message(self, r, tctx):
        tctx.extras["planning_message"] = ("planning_error", {"message": (r.data or {}).get("message", "")})
        return Respond(response_type="MESSAGE", message="", intent="BUDGET_PLANNING")

    # ------------------------------------------------------------------ bucket creation
    def _start_creation(self, conv, c: dict, tctx, seen, trace):
        purpose = (c.get("purpose") or "").strip()
        name = (c.get("name") or "").strip() or None
        search = purpose or name or ""
        if not search:
            conv.creation_pending = {"stage": "purpose", "customer_text": c.get("customer_text")}
            tctx.extras["planning_message"] = ("creation_ask_purpose", {})
            trace.response_handling["final_source"] = "deterministic_planning"
            return Respond(response_type="CLARIFICATION_REQUIRED", message="", awaiting="category",
                           intent="CREATE_BUCKET")
        query = f"save for {search}" if c.get("savings") and not re.search(r"\bsav", search, re.I) else search
        r = self._tool("get_bucket_categories", {"search": query[:60]}, tctx, seen, trace)
        status = r.data.get("match_status") if r.ok else None
        cats = r.data.get("categories", []) if r.ok else []
        named = (tctx.extras.get("bucket_entities") or {}).get("source_bucket") or {}
        base = {"customer_text": c.get("customer_text"), "purpose": search, "name": name, "goal": c.get("goal"),
                "amount": c.get("funding_amount"), "savings": c.get("savings"),
                # a funding bucket the customer named in their own words (never a default)
                "source_bucket_id": named.get("bucket_id") if named.get("status") == "resolved" else None}
        self._event(trace, "creation_classified", purpose=search, status=status,
                    keys=[x["category_key"] for x in cats][:4])
        if status == "ambiguous":
            conv.creation_pending = {**base, "stage": "category", "category_options": cats}
            return Respond(response_type="BUCKET_CATEGORY_SELECTION_REQUIRED", message="", awaiting="category",
                           intent="CREATE_BUCKET")
        if status != "resolved" or not cats:
            conv.creation_pending = {**base, "stage": "purpose"}
            tctx.extras["planning_message"] = ("creation_unknown_category", {"purpose": search})
            return Respond(response_type="CLARIFICATION_REQUIRED", message="", awaiting="category",
                           intent="CREATE_BUCKET")
        return self._with_category(conv, {**base, "category_key": cats[0]["category_key"]}, tctx, seen, trace)

    def _with_category(self, conv, cp: dict, tctx, seen, trace):
        cfg, pol = self.o.bank.bucket_cfg, self.o.bank.policy
        key = cp["category_key"]
        row = cfg.row(key)
        if row["category_id"] in cfg.policy.get("creation", {}).get("system_categories", ["disposable"]):
            conv.creation_pending = None
            tctx.extras["planning_message"] = ("creation_duplicate_disposable", {})
            trace.response_handling["final_source"] = "deterministic_planning"
            return Respond(response_type="MESSAGE", message="", intent="CREATE_BUCKET")
        pc = pol.policy_class({"subcategory_id": key, "category_id": row["category_id"]})
        if not cp.get("name"):
            cp["name"] = bg.suggest_name(cp.get("purpose") or "", key, cfg, savings_goal=bool(cp.get("goal")))
        if pc != "savings":
            cp["goal"] = None
        if pc == "savings" and not cp.get("goal"):
            conv.creation_pending = {**cp, "stage": "goal"}
            tctx.extras["planning_message"] = ("creation_ask_goal", {"name": cp["name"]})
            trace.response_handling["final_source"] = "deterministic_planning"
            return Respond(response_type="CLARIFICATION_REQUIRED", message="", awaiting="savings_goal",
                           intent="CREATE_BUCKET")
        return self._prepare_creation(conv, cp, tctx, seen, trace)

    def _prepare_creation(self, conv, cp: dict, tctx, seen, trace, *, source=None, confirm_new=False):
        args = {"name": cp["name"][:40], "category_key": cp["category_key"]}
        if cp.get("goal"):
            args["savings_goal"] = cp["goal"]
        if confirm_new:
            args["confirm_new_despite_similar"] = True
        name = "prepare_bucket_creation"
        if cp.get("amount"):
            name = "prepare_bucket_creation_with_funding"
            args["amount"] = cp["amount"]
            if source or cp.get("source_bucket_id"):
                args["source_bucket_id"] = source or cp["source_bucket_id"]
        conv.creation_pending = {**(conv.creation_pending or {}), **cp}
        r = self._tool(name, args, tctx, seen, trace)
        if r.ok:
            self._event(trace, "creation_draft_created", draft_id=r.data["draft_id"], funded=bool(cp.get("amount")),
                        pin=r.data.get("requires_pin"))
            return Respond(response_type="NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION", message="",
                           draft_id=r.data["draft_id"], intent="CREATE_BUCKET")
        code = r.error
        self._event(trace, "creation_refused", code=code)
        if code == "SIMILAR_BUCKETS_EXIST":
            return Respond(response_type="SIMILAR_BUCKETS_FOUND", message="", awaiting="similar_choice",
                           intent="CREATE_BUCKET")
        if code == "SOURCE_BUCKET_REQUIRED" and conv.bucket_candidates:
            tctx.extras["setup_required"] = cp.get("amount")
            return Respond(response_type="BUCKET_SELECTION_REQUIRED", message="", awaiting="setup_source",
                           intent="CREATE_BUCKET")
        if code == bg.INVALID_DESTINATION:
            conv.creation_pending = {**cp, "stage": "offer_empty"}
            tctx.extras["planning_message"] = ("creation_cannot_fund", {"name": cp["name"],
                                                                        "reason": (r.data or {}).get("message", "")})
            return Respond(response_type="CLARIFICATION_REQUIRED", message="", awaiting="other", intent="CREATE_BUCKET")
        return self._error_message(r, tctx)

    def _match_category(self, text: str, options: list[dict]) -> dict | None:
        low = (text or "").lower()
        hits = [o for o in options if o["category"].lower() in low]
        if len(hits) == 1:
            return hits[0]
        hits = [o for o in options if f"{o['category']}: {o['subcategory']}".lower() in low]
        if len(hits) == 1:
            return hits[0]
        m = re.search(r"\b(first|1|second|2|third|3)\b", low)
        if m:
            i = {"first": 0, "1": 0, "second": 1, "2": 1, "third": 2, "3": 2}[m.group(1)]
            return options[i] if i < len(options) else None
        return None

    def _creation_answer(self, conv, text, tctx, seen, trace):
        cp = dict(conv.creation_pending or {})
        stage = cp.get("stage")
        if pp.parse_budget(text) is not None or (pp.parse_creation(text) is not None and stage != "purpose"):
            conv.creation_pending = None                   # a new request: start again (no stale reuse)
            return None
        if stage == "similar":
            if REUSE.search(text) and not re.search(r"\b(new|another|anyway)\b", text, re.I):
                names = [b["name"] for b in cp.get("similar") or []]
                conv.creation_pending = None
                tctx.extras["planning_message"] = ("creation_reuse", {"name": names[0] if names else ""})
                trace.response_handling["final_source"] = "deterministic_planning"
                self._event(trace, "creation_reuse_existing", bucket=names[0] if names else None)
                return Respond(response_type="MESSAGE", message="", intent="CREATE_BUCKET")
            if CREATE_NEW.search(text):
                called = pp.CALLED.search(text)
                if called:
                    cp["name"] = called.group("name").strip()
                self._event(trace, "creation_new_despite_similar", category_key=cp.get("category_key"))
                return self._prepare_creation(conv, cp, tctx, seen, trace, confirm_new=True)
            return None
        if stage == "category":
            opt = self._match_category(text, cp.get("category_options") or [])
            if opt is None:
                return None
            return self._with_category(conv, {**cp, "category_key": opt["category_key"]}, tctx, seen, trace)
        if stage == "goal":
            g = pp.GOAL.search(text)
            m = BARE_MONEY.match(text or "")
            val = None
            if g:
                val = next((g.group(x) for x in ("g", "g2", "g3", "g32") if g.group(x)), None)
            elif m:
                val = m.group(1)
            if not val:
                return None
            try:
                to_cents(val.replace(",", ""))
            except AmountError:
                return None
            cp["goal"] = val.replace(",", "")
            return self._prepare_creation(conv, cp, tctx, seen, trace)
        if stage == "purpose":
            c = pp.parse_creation(text) or {"purpose": text.strip()[:40], "name": cp.get("name"), "goal": cp.get("goal"),
                                            "funding_amount": cp.get("amount"), "savings": cp.get("savings"),
                                            "customer_text": cp.get("customer_text")}
            if len((text or "").split()) > 8 and pp.parse_creation(text) is None:
                return None
            return self._start_creation(conv, c, tctx, seen, trace)
        if stage == "offer_empty":
            if re.search(r"\b(yes|ok|okay|empty|without|go ahead|sure|create it)\b", text, re.I):
                return self._prepare_creation(conv, {**cp, "amount": None}, tctx, seen, trace)
            if re.search(r"\b(no|cancel|don't|do not|never mind)\b", text, re.I):
                conv.creation_pending = None
                tctx.extras["planning_message"] = ("creation_cancelled", {})
                trace.response_handling["final_source"] = "deterministic_planning"
                return Respond(response_type="MESSAGE", message="", intent="CREATE_BUCKET")
        return None


# ---------------------------------------------------------------------------------------------------- messages
def _join(names: list[str], lang: str) -> str:
    j = " kei " if lang == "fj" else " and "
    return ", ".join(names[:-1]) + j + names[-1] if len(names) > 1 else (names[0] if names else "")


PERIOD_FJ = {"week": "macawa", "fortnight": "rua na macawa", "month": "vula", "year": "yabaki"}   # draft, review


def _period(view: dict, lang: str) -> str:
    p = view.get("period_label") or ""
    return PERIOD_FJ.get(p, p) if lang == "fj" else p


def plan_message(view: dict, lang: str, problem: dict | None = None, note: str | None = None) -> str:
    cur = view.get("currency", "FJD")
    period = _period(view, lang)
    parts = []
    if note == "stale":
        parts.append(render("budget_stale_card", lang)[0])
    if note == "recurring":
        parts.append(render("budget_no_recurring", lang)[0])
    if view.get("income") is not None:
        key = "budget_over" if view.get("over_budget") else "budget_summary"
        parts.append(render(key, lang, currency=cur, income=view["income"], period=period,
                            allocated=view["total_allocated"], unallocated=view.get("unallocated"),
                            percent=view.get("percent_allocated"), shortfall=view.get("shortfall"))[0])
    else:
        parts.append(render("budget_summary_no_income", lang, currency=cur, allocated=view["total_allocated"],
                            period=f" per {period}" if period and lang == "en" else (f" ena {period}" if period else ""))[0])
    if view.get("normalisation_notes"):
        parts.append(render("budget_normalised", lang)[0])
    lines = {r["line_id"]: r for r in view["lines"]}
    open_lines = view.get("unresolved_lines") or []
    if problem:
        code = problem.get("code")
        if code == bg.INSUFFICIENT_AVAILABLE_FUNDS:
            sb = (problem.get("source_bucket") or {}).get("name") or "Disposable"
            parts.append(render("budget_insufficient", lang, currency=cur, source=sb,
                                available=problem.get("available") or "0.00", balance=problem.get("balance") or "",
                                held=problem.get("held") or "0.00", required=problem.get("required") or "",
                                shortfall=problem.get("shortfall") or "")[0])
        elif code == bg.OVER_BUDGET:
            parts.append(render("budget_over_block", lang)[0])
        elif code == bg.INVALID_DESTINATION:
            parts.append(render("budget_restricted_block", lang, lines=_join(problem.get("lines") or [], lang))[0])
        elif problem.get("message"):
            parts.append(problem["message"])
    elif open_lines:
        first = lines[open_lines[0]["line_id"]]
        res = first["resolution"]
        amount = first["plan_period_amount"]
        if res["status"] == "choose":
            names = [c["name"] for c in res.get("candidates") or []]
            key = "budget_choose_savings" if (res.get("new_option") or {}).get("policy_class") == "savings" or \
                all((c.get("policy_class") == "savings") for c in res.get("candidates") or []) else "budget_choose"
            parts.append(render(key, lang, currency=cur, amount=amount, purpose=first["purpose"],
                                options=", ".join(names))[0])
        elif res["status"] == "needs_goal":
            parts.append(render("budget_needs_goal", lang, currency=cur, amount=amount, purpose=first["purpose"])[0])
        else:
            parts.append(render("budget_needs_category", lang, purpose=first["purpose"])[0])
    elif view.get("over_budget"):
        parts.append(render("budget_over_block", lang)[0])
    else:
        new = view.get("new_bucket_names") or []
        existing = (view.get("counts") or {}).get("existing", 0)
        if new:
            parts.append(render("budget_ready_new", lang, count=len(new), names=_join(new, lang), existing=existing)[0])
        else:
            parts.append(render("budget_ready_existing", lang, existing=existing)[0])
        if view.get("restricted_lines"):
            parts.append(render("budget_restricted_block", lang, lines=_join(view["restricted_lines"], lang))[0])
    return " ".join(p for p in parts if p)


def query_message(kind: str, view: dict, lang: str) -> str:
    cur = view.get("currency", "FJD")
    period = _period(view, lang)
    if kind == "budget_query_annual":
        a = view.get("annual")
        if not a or "income" not in a:
            if a:
                return render("budget_annual_no_income", lang, currency=cur, allocated=a["allocated"],
                              periods=a["periods_per_year"], period=period)[0]
            return render("budget_annual_unknown", lang)[0]
        return render("budget_annual", lang, currency=cur, periods=a["periods_per_year"], period=period,
                      income=a["income"], allocated=a["allocated"], remaining=a["remaining"])[0]
    if view.get("income") is None:
        return render("budget_left_no_income", lang, currency=cur, allocated=view["total_allocated"])[0]
    if view.get("over_budget"):
        return render("budget_over", lang, currency=cur, income=view["income"], period=period,
                      allocated=view["total_allocated"], shortfall=view.get("shortfall"))[0]
    return render("budget_left", lang, currency=cur, unallocated=view["unallocated"], income=view["income"],
                  period=period, percent=view["percent_allocated"])[0]


def setup_message(d: dict, lang: str) -> str:
    cur = d.get("currency", "FJD")
    new = [b["name"] for b in d.get("new_buckets") or []]
    if d.get("setup_kind") == "creation" and len(new) == 1:
        nb = d["new_buckets"][0]
        if d.get("money_moves"):
            return render("creation_funded_confirmation", lang, name=nb["name"], currency=cur, amount=d["total_allocated"],
                          source=(d.get("source_bucket") or {}).get("name", ""), fee=d.get("total_fees", "0.00"),
                          restrictions=nb.get("restrictions", ""))[0]
        return render("creation_confirmation", lang, name=nb["name"], category=nb.get("category", ""),
                      subcategory=nb.get("subcategory", ""), restrictions=nb.get("restrictions", ""),
                      goal=(f" (goal {cur} {nb['savings_goal']})" if nb.get("savings_goal") and lang == "en" else
                            f" (i naki {cur} {nb['savings_goal']})" if nb.get("savings_goal") else ""))[0]
    if d.get("money_moves"):
        return render("budget_setup_funded_confirmation", lang, count=len(new), names=_join(new, lang) or "-",
                      currency=cur, total=d["total_allocated"], source=(d.get("source_bucket") or {}).get("name", ""),
                      buckets=len(d.get("allocations") or []), fees=d.get("total_fees", "0.00"))[0]
    return render("budget_setup_confirmation", lang, count=len(new), names=_join(new, lang))[0]


def similar_message(cp: dict, lang: str) -> tuple[str, list[dict]]:
    sim = cp.get("similar") or []
    names = [b["name"] for b in sim]
    msg = render("creation_similar", lang, existing=_join(names, lang), name=cp.get("name", ""))[0]
    choices = [{"label": render("choice_use_existing", lang, name=n)[0]} for n in names[:3]] + \
        [{"label": render("choice_create_new", lang, name=cp.get("name", ""))[0]}]
    return msg, choices


def category_message(cp: dict, lang: str) -> tuple[str, list[dict]]:
    opts = cp.get("category_options") or []
    msg = render("creation_choose_category", lang, purpose=cp.get("purpose", ""))[0]
    return msg, [{"label": f"{o['category']}: {o['subcategory']}"} for o in opts]


def planning_trace(trace, conv, extras) -> None:
    """Planning diagnostics for the technical panel (no PINs, no presentation metadata)."""
    bt = trace.buckets if getattr(trace, "buckets", None) is not None else {"events": []}
    bt.setdefault("events", [])
    bt["events"] += extras.get("planning_events") or []
    p = conv.budget_plan
    if p:
        bt["budget_plan"] = {"plan_id": p["plan_id"], "version": p["version"],
                             "income": fmt(p["income"]["amount"]) if p["income"].get("amount") is not None else None,
                             "cadence": p["income"].get("frequency"), "lines": len(p["lines"])}
    if conv.creation_pending:
        bt["creation_pending"] = {k: v for k, v in conv.creation_pending.items() if k in ("stage", "name", "category_key")}
    trace.buckets = bt


__all__ = ["PlanningFlow", "plan_message", "query_message", "setup_message", "similar_message", "category_message",
           "planning_trace", "plan_view", "json", "SoleError"]
