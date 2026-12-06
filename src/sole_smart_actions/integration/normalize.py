"""Agent response (internal ``AgentResponse`` + trace) -> external /api/v1 envelope.

Every figure comes from the backend data already attached to the agent response; nothing is parsed from the message
text. Presentation metadata (``display``) is re-validated against the configured class allowlists and returned as
``presentation``; it never entered the LLM context (stripped by the tool registry). Options offered to the customer
are registered as a single-use ``interaction`` so the UI can answer with ``POST /api/v1/interactions``.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from .contract import API_VERSION

STATUS = {"NAVIGATE": "draft_ready", "BUDGET_PLAN_PREVIEW": "planning", "ERROR": "error"}
TYPE_MAP = {
    "MESSAGE": "message", "CLARIFICATION_REQUIRED": "clarification", "UNSUPPORTED_REQUEST": "unsupported",
    "ERROR": "error", "SHOW_BALANCE": "available_balance", "SHOW_BUCKETS": "bucket_balances",
    "SHOW_SAVINGS_PROGRESS": "savings_buckets", "SHOW_TRANSACTIONS": "transaction_history",
    "INSUFFICIENT_ELIGIBLE_FUNDS": "insufficient_funds", "CONTACT_SELECTION_REQUIRED": "recipient_selection",
    "RECIPIENT_BUCKET_SELECTION_REQUIRED": "recipient_bucket_selection",
    "BUCKET_CATEGORY_SELECTION_REQUIRED": "bucket_category_selection", "SIMILAR_BUCKETS_FOUND": "similar_buckets",
    "NAVIGATE_TO_TRANSFER_CONFIRMATION": "transfer_draft", "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION": "bill_payment_draft",
    "NAVIGATE_TO_BUCKET_TRANSFER_CONFIRMATION": "bucket_transfer_draft",
    "NAVIGATE_TO_CONSOLIDATED_PAYMENT_CONFIRMATION": "consolidated_payment_draft",
    "NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION": "bucket_creation_draft",
    "NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION": "budget_allocation_draft", "BUDGET_PLAN_PREVIEW": "budget_plan",
    "SUPPORT_ANSWER": "support_answer", "SUPPORT_ESCALATION": "support_escalation"}
CLARIFY = {"recipient_selection", "source_bucket_selection", "destination_bucket_selection", "recipient_bucket_selection",
           "funding_bucket_selection", "biller_selection", "bucket_category_selection", "similar_buckets", "clarification"}
OPERATION = {"transfer": "transfer", "bill_payment": "bill_payment", "internal_transfer": "bucket_transfer"}
ICON = re.compile(r"^bi-[a-z0-9-]{1,40}$")


def iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class Normalizer:
    def __init__(self, bucket_cfg, *, authoritative: str = "mock_sole_backend"):
        self.cfg = bucket_cfg
        self.backgrounds, self.icons = bucket_cfg.supported
        self.authoritative = authoritative

    # ------------------------------------------------------------------ presentation
    def presentation(self, d: dict | None) -> dict:
        fb = self.cfg.fallback
        if not isinstance(d, dict) or d.get("background_class") not in self.backgrounds or \
                d.get("icon_class") not in self.icons or not ICON.match(str(d.get("icon_class"))):
            return {"background_class": fb["background_class"], "icon_class": fb["icon_class"], "fallback": True}
        return {"background_class": d["background_class"], "icon_class": d["icon_class"],
                "fallback": bool(d.get("fallback"))}

    def present(self, value: Any) -> Any:
        """Recursively: display -> validated presentation; category_key -> category_id / subcategory_id."""
        if isinstance(value, list):
            return [self.present(v) for v in value]
        if not isinstance(value, dict):
            return value
        out = {}
        for k, v in value.items():
            if k == "display":
                out["presentation"] = self.presentation(v)
            elif k == "category_key" and isinstance(v, str) and "." in v:
                out["category_id"], out["subcategory_id"] = v.split(".", 1)[0], v
            elif k in ("account_ref",) and isinstance(v, str):
                out["account_ref_last4"] = v[-4:]
            else:
                out[k] = self.present(v)
        if "is_locked" in out:
            out["locked"] = out["is_locked"]
        return out

    # ------------------------------------------------------------------ drafts
    def draft(self, d: dict) -> dict:
        kind = d.get("type")
        if kind == "bucket_setup":
            op = "bucket_creation" if d.get("setup_kind") == "creation" else "budget_allocation"
        elif d.get("composite"):
            op = "consolidated_payment"
        else:
            op = OPERATION.get(kind, kind)
        expires = iso(dt.datetime.now(dt.timezone.utc).timestamp() + int(d.get("expires_in_seconds") or 0))
        changes = d.get("resulting_balances")
        if kind == "bucket_setup":
            changes = ([{**d["source_bucket"], "before": d["source_bucket"].get("balance_before"),
                         "after": d["source_bucket"].get("balance_after")}] if d.get("source_bucket") else []) + \
                [{**a["to"], "before": a["to"].get("balance_before"), "after": a["to"].get("balance_after")}
                 for a in d.get("allocations") or []]
        recipient = {"type": d.get("recipient_type"), "name": d.get("recipient_name")}
        if d.get("recipient_type") in ("contact", "biller"):
            recipient["id"] = d.get("recipient_id")
        if d.get("account_ref"):
            recipient["account_ref_last4"] = d["account_ref"][-4:]
        out = {"draft_id": d["draft_id"], "operation": op, "status": d.get("status"), "version": d.get("version"),
               "amount": d.get("amount"), "currency": d.get("currency", "FJD"), "fee": d.get("fee"),
               "total_fees": d.get("total_fees", d.get("fee")),
               "total_deduction": d.get("total_wallet_deduction", d.get("total")),
               "recipient": recipient, "source_bucket": d.get("source_bucket"),
               "destination_bucket": d.get("destination_bucket"), "movements": d.get("movements"),
               "new_buckets": d.get("new_buckets"), "allocations": d.get("allocations"), "retained": d.get("retained"),
               "expected_balance_changes": changes, "wallet_balance_before": d.get("wallet_balance_before"),
               "wallet_balance_after": d.get("wallet_balance_after"), "fee_savings": d.get("fee_savings"),
               "bill_id": d.get("bill_id"), "expires_at": expires, "integrity_hash": d.get("plan_hash"),
               "authoritative_source": self.authoritative}
        return self.present({k: v for k, v in out.items() if v not in (None, [], {})})

    # ------------------------------------------------------------------ envelope
    def envelope(self, *, out: dict, request_id: str, session, store, settings, include_diagnostics: bool,
                 own_buckets: dict | None = None) -> dict:
        self._own = own_buckets or {}
        r = out["response"]
        itype, data = r["type"], r.get("data") or {}
        vtype = TYPE_MAP.get(itype, "message")
        ext: dict[str, Any] = {}
        actions: list[dict] = []
        reg: dict[str, dict] = {}                     # action -> {"options": {id: payload}, ...}

        def offer(action, options=None, **meta):
            reg[action] = {"options": options or {}, **meta}

        if itype == "BUCKET_SELECTION_REQUIRED":
            purpose = (data.get("bucket_selection") or {}).get("purpose") or "source"
            vtype = {"destination": "destination_bucket_selection", "setup_source": "funding_bucket_selection"}.get(
                purpose, "source_bucket_selection")
            opts = data.get("bucket_options") or []
            ext["options"] = [self._bucket_option(b) for b in opts]
            ext["selection"] = self.present({k: v for k, v in (data.get("bucket_selection") or {}).items()})
            offer("select_destination_bucket" if purpose == "destination" else "select_source_bucket",
                  {b["bucket_id"]: {"selection": {"bucket_id": b["bucket_id"]}, "label": b["name"]} for b in opts})
        elif itype == "RECIPIENT_BUCKET_SELECTION_REQUIRED":
            opts = data.get("recipient_bucket_options") or []
            ext["options"] = [self._bucket_option(b) for b in opts]
            ext["recipient_name"] = data.get("recipient_name")
            offer("select_destination_bucket", {b["bucket_id"]: {"selection": {"recipient_bucket_id": b["bucket_id"]},
                                                                 "label": b["name"]} for b in opts})
        elif itype == "CONTACT_SELECTION_REQUIRED":
            opts = data.get("options") or []
            ext["options"] = [{"id": o["contact_id"], "label": o["name"], "description": o.get("secondary"),
                               "suggested": bool(o.get("suggested"))} for o in opts]
            offer("select_recipient", {o["contact_id"]: {"selection": {"contact_id": o["contact_id"]},
                                                         "label": o["name"]} for o in opts})
            if any(o.get("suggested") for o in opts):
                offer("reject_recipients", {"none": {"selection": {"none_of_these": True}, "label": "None of these"}})
        if data.get("choices") and itype in ("CLARIFICATION_REQUIRED", "SIMILAR_BUCKETS_FOUND",
                                             "BUCKET_CATEGORY_SELECTION_REQUIRED", "MESSAGE"):
            labels = [c["label"] for c in data["choices"]]
            if itype == "BUCKET_CATEGORY_SELECTION_REQUIRED":
                cats = data.get("category_options") or []
                ext["options"] = [{"id": c["category_key"], "label": f"{c['category']}: {c['subcategory']}",
                                   "presentation": self.presentation(c.get("display"))} for c in cats]
                offer("select_bucket_category", {c["category_key"]: {"text": f"{c['category']}: {c['subcategory']}",
                                                                     "label": f"{c['category']}: {c['subcategory']}"}
                                                 for c in cats})
            elif itype == "SIMILAR_BUCKETS_FOUND":
                sim = data.get("similar_buckets") or []
                ext["options"] = [self._bucket_option(b) for b in sim]
                ext["proposal"] = self.present(data.get("proposal"))
                use = {b["bucket_id"]: {"text": lbl, "label": b["name"]} for b, lbl in zip(sim, labels)}
                offer("select_existing_bucket", use)
                offer("create_new_bucket", {"new": {"text": labels[-1], "label": labels[-1]}})
            else:
                vtype = "biller_selection" if r.get("type") == "CLARIFICATION_REQUIRED" and out.get(
                    "conversation_state", {}).get("awaiting") == "biller" else vtype
                ext["options"] = [{"id": f"opt-{i + 1}", "label": lbl} for i, lbl in enumerate(labels)]
                offer("select_biller" if vtype == "biller_selection" else "select_option",
                      {f"opt-{i + 1}": {"text": lbl, "label": lbl} for i, lbl in enumerate(labels)})
        if itype.startswith("NAVIGATE") and data.get("draft"):
            ext["draft"] = self.draft(data["draft"])
            offer("cancel_pending_operation", {"draft": {"draft_id": data["draft"]["draft_id"]}})
        if itype == "BUDGET_PLAN_PREVIEW" and data.get("budget"):
            b = data["budget"]
            ext["budget"] = self.present(b)
            ext["budget_problem"] = self.present(data.get("budget_problem"))
            plan = {"plan_id": b["plan_id"], "version": b["version"]}
            lines = {ln["line_id"]: {"plan": plan} for ln in b["lines"]}
            offer("update_budget_allocation", lines, plan=plan, fields={"line_id": "string", "amount": "decimal string"})
            offer("remove_budget_line", lines, plan=plan, fields={"line_id": "string"})
            offer("add_budget_line", {}, plan=plan, fields={"purpose": "string", "amount": "decimal string"})
            choose = {}
            for ln in b["lines"]:
                res = ln["resolution"]
                if res["status"] in ("choose", "needs_goal", "needs_category"):
                    choose[ln["line_id"]] = {"plan": plan, "buckets": [c["bucket_id"] for c in res.get("candidates") or []],
                                             "categories": [c["category_key"] for c in res.get("category_options") or []]}
            if choose:
                offer("select_budget_bucket", choose, plan=plan,
                      fields={"line_id": "string", "option_id": "bucket_id | 'new'", "category_key": "optional"})
                offer("set_savings_goal", choose, plan=plan, fields={"line_id": "string", "goal": "decimal string"})
            acts = b.get("actions") or {}
            if acts.get("setup_only"):
                offer("setup_budget_buckets", {}, plan=plan)
            if acts.get("fund_now") or acts.get("fund_existing"):
                src = {s["bucket_id"]: {"label": s["name"]} for s in (b.get("funding") or {}).get("source_options") or []}
                offer("fund_budget", src, plan=plan, fields={"source_option_id": "bucket_id (required)",
                                                             "scope": "all | existing_only"},
                      scopes=[k for k, v in (("all", acts.get("fund_now")), ("existing_only", acts.get("fund_existing")))
                              if v])
        for key in ("balance", "buckets", "bucket_totals", "savings", "funding", "transactions", "summary",
                    "payment_impact", "bill", "support", "budget_query"):
            if data.get(key) is not None:
                ext[key] = self.present(data[key])
        if itype == "MESSAGE" and data.get("summary"):
            vtype = "transaction_summary"
        elif itype == "MESSAGE" and data.get("payment_impact"):
            vtype = "payment_impact"
        if r.get("screen"):
            vtype, ext["screen"] = "navigation", r["screen"]
        status = ("draft_ready" if itype.startswith("NAVIGATE") else "planning" if vtype == "budget_plan" else
                  "error" if itype == "ERROR" else "clarification_required" if vtype in CLARIFY else "completed")
        if status in ("clarification_required", "planning") and "cancel_pending_operation" not in reg:
            offer("cancel_pending_operation", {"conversation": {}})
        if reg:
            i = store.add_interaction(session, reg)
            for action, meta in reg.items():
                actions.append({"type": action, "interaction_id": i.interaction_id, "expires_at": iso(i.expires_at),
                                "option_ids": list(meta["options"]) or None, "fields": meta.get("fields")})
        auth = None
        if status == "draft_ready" and ext.get("draft"):
            pin = (data["draft"].get("requires_pin") if data["draft"].get("type") == "bucket_setup" else True)
            auth = {"type": "sole_native_confirmation", "confirmation_required": True, "pin_required": bool(pin),
                    "note": ("Smart Actions never executes, confirms or accepts a PIN. Sole's own application confirms, "
                             "authorises and executes; in production the draft must be created / validated by the "
                             "Sole backend.")}
        env = {"api_version": API_VERSION, "request_id": request_id, "session_id": session.session_id, "status": status,
               "response_type": vtype, "language": r.get("language", "en"), "message": r.get("message", ""),
               "data": ext, "actions": actions, "requires_confirmation": status == "draft_ready",
               "authorization": auth, "created_at": now_iso()}
        if include_diagnostics:
            env["diagnostics"] = diagnostics(out.get("trace"))
        return env

    def _bucket_option(self, b: dict) -> dict:
        # the customer's OWN bucket: the full backend view (balance, held, available, lock, goal); recipient buckets
        # are never enriched (their balances are private)
        p = self.present({**(getattr(self, "_own", {}) or {}).get(b["bucket_id"], {}), **b})
        return {"id": b["bucket_id"], "label": b["name"], "presentation": p.get("presentation"),
                "bucket": {k: v for k, v in p.items() if k not in ("presentation", "position")}}


def diagnostics(trace: dict | None) -> dict | None:
    """Technical diagnostics (development / evaluation only). Measured values and estimates are labelled."""
    if not trace:
        return None
    t = trace.get("totals") or {}
    usage = t.get("usage") or {}
    return {"path": trace.get("path"), "mode": trace.get("mode"), "language": trace.get("language"),
            "classifier": trace.get("classifier"), "llm_calls": t.get("llm_calls"),
            "tool_calls": [c.get("tool") for c in trace.get("tool_calls") or []],
            "tokens": {"input": usage.get("input_tokens"), "output": usage.get("output_tokens"),
                       "source": usage.get("source")},
            "estimated_cost": t.get("estimated_cost"), "latency_ms": t.get("latency_ms"),
            "final_source": (trace.get("response_handling") or {}).get("final_source"),
            "bucket_events": [e.get("event") for e in ((trace.get("buckets") or {}).get("events") or [])],
            "errors": [e.get("kind") for e in trace.get("errors") or []]}
