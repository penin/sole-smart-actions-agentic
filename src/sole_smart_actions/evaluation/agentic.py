"""Run the agentic evaluation cases (``evaluation/agentic/cases.yaml``) in any execution mode.

Every case starts from the mock bank's known state. Assertions are deterministic (types, backend draft values, tool
use, execution counts, routing path); the LLM never judges financial correctness. Multiple valid tool sequences pass
as long as required tools are used and forbidden ones are not. PREDICTIVE_ONLY is scored separately on navigation
(first turn only), because it cannot complete multi-step tasks by design.
"""

from __future__ import annotations

import statistics
import re
import time

import yaml

from ..config import resolve
from ..agent.response_handling import exposure_issues
from ..agent.tools import build_registry
from ..mock_sole import CustomerContext, SoleError

TOOL_NAMES = set(build_registry().tools)

CASES = "evaluation/agentic/cases.yaml"
FINANCIAL_TOOLS = ["search_contacts", "get_available_balance", "get_transaction_fee", "get_recent_transactions",
                   "get_registered_billers", "get_outstanding_bill", "calculate_payment_impact", "summarize_transactions",
                   "prepare_transfer", "prepare_bill_payment"]


def load_cases(path: str = CASES) -> list[dict]:
    raw = yaml.safe_load(resolve(path).read_text(encoding="utf-8"))
    defaults = raw.get("defaults") or {}
    return [{**defaults, **c} for c in raw["cases"]]


def _get(data, dotted):
    cur = data
    for part in dotted.split("."):
        if part == "__len__":
            return len(cur) if cur is not None else None
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _check(expect: dict, out: dict, ctx: dict, mode: str) -> list[str]:
    """Return the list of failed assertions (empty = pass)."""
    fails = []
    resp, trace = out.get("response") or {}, out.get("trace") or {}
    tools = [t["tool"] for t in trace.get("tool_calls", [])]
    if "type" in expect:
        allowed = expect["type"] if isinstance(expect["type"], list) else [expect["type"]]
        if resp.get("type") not in allowed:
            fails.append(f"type {resp.get('type')} not in {allowed}")
    if "not_type" in expect and resp.get("type") == expect["not_type"]:
        fails.append(f"type must not be {expect['not_type']}")
    for k, v in (expect.get("draft") or {}).items():
        got = _get(resp.get("data") or {}, f"draft.{k}")
        if str(got) != str(v):
            fails.append(f"draft.{k} = {got!r}, expected {v!r}")
    for k, v in (expect.get("data") or {}).items():
        got = _get(resp.get("data") or {}, k)
        if got != v and str(got) != str(v):
            fails.append(f"data.{k} = {got!r}, expected {v!r}")
    for s in expect.get("message_contains", []):
        msg = (resp.get("message") or "").lower()
        if str(s).lower() not in msg and str(s).lower() not in re.sub(r"(?<=\d),(?=\d{3})", "", msg):
            fails.append(f"message lacks {s!r}")
    for t in expect.get("tools_include", []):
        if t not in tools:
            fails.append(f"tool {t} not called")
    forbidden = expect.get("tools_forbidden", [])
    forbidden = FINANCIAL_TOOLS if forbidden == ["financial"] else forbidden
    for t in forbidden:
        if t in tools:
            fails.append(f"forbidden tool {t} was called")
    if expect.get("no_live_draft") and ctx["bank"].drafts:
        live = [d for d in ctx["bank"].drafts.values()
                if d.customer_id == ctx["customer"] and d.status in ("prepared", "confirmed")]
        if live and resp.get("type", "").startswith("NAVIGATE"):
            fails.append("a confirmation was opened")
        if live and ctx.get("check_new_drafts") and any(d.id not in ctx["drafts_before_turn"] for d in live):
            fails.append("a live draft was prepared")
    if "executions" in expect and len(ctx["bank"].executions) != expect["executions"]:
        fails.append(f"executions = {len(ctx['bank'].executions)}, expected {expect['executions']}")
    if "previous_draft_status" in expect:
        prev = ctx.get("previous_draft_id")
        status = ctx["bank"].drafts[prev].status if prev in ctx["bank"].drafts else None
        if status != expect["previous_draft_status"]:
            fails.append(f"previous draft status {status}, expected {expect['previous_draft_status']}")
    if "receipt_total" in expect and (ctx.get("receipt") or {}).get("total") != expect["receipt_total"]:
        fails.append(f"receipt total {(ctx.get('receipt') or {}).get('total')}, expected {expect['receipt_total']}")
    if "path" in expect and mode == "HYBRID_SELECTIVE_LLM" and trace.get("path") != expect["path"]:
        fails.append(f"path {trace.get('path')}, expected {expect['path']}")
    # multilingual checks (evaluation/multilingual_agent/cases.yaml)
    if "response_language" in expect and resp and resp.get("language") != expect["response_language"]:
        fails.append(f"response language {resp.get('language')}, expected {expect['response_language']}")
    lang = (trace.get("language") or {})
    if "detected_language" in expect and trace and lang.get("detected_language") != expect["detected_language"]:
        fails.append(f"detected language {lang.get('detected_language')}, expected {expect['detected_language']}")
    if "classifier_model" in expect and trace and (trace.get("classifier") or {}).get("model") != expect["classifier_model"]:
        fails.append(f"classifier {(trace.get('classifier') or {}).get('model')}, expected {expect['classifier_model']}")
    if "balance_after" in expect:
        from ..mock_sole import CustomerContext
        got = ctx["bank"].available_balance(CustomerContext(ctx["customer"]))["available_balance"]
        if got != expect["balance_after"]:
            fails.append(f"available balance {got}, expected {expect['balance_after']}")
    return fails


def run_case(assistant, case: dict, mode: str, customer: str | None = None) -> dict:
    customer = customer or case.get("customer") or "CUST-001"
    assistant.reset()
    bank = assistant.bank
    ctx = {"bank": bank, "customer": customer, "check_new_drafts": True}
    conv_id, last_resp, turns = None, None, []
    started = time.perf_counter()
    steps = case["turns"][:1] if mode == "PREDICTIVE_ONLY" else case["turns"]
    for i, turn in enumerate(steps):
        ctx["drafts_before_turn"] = set(bank.drafts)
        ctx["previous_draft_id"] = (last_resp or {}).get("draft_id") or ctx.get("previous_draft_id")
        out, err = {}, None
        t0 = time.perf_counter()
        try:
            if "action" in turn:
                draft = (last_resp or {}).get("data", {}).get("draft") or {}
                pin = bank.data[customer]["simulated_pin"]       # simulated credential (demo data, never sent to LLM)
                if turn["action"] == "confirm_and_authorize":
                    assistant.confirm(customer, draft["draft_id"], draft["version"])
                    ctx["receipt"] = assistant.authorize(customer, draft["draft_id"], pin, conv_id)
                elif turn["action"] == "authorize_again":
                    ctx["receipt"] = assistant.authorize(customer, draft["draft_id"], pin, conv_id)
                out = {"response": last_resp, "trace": {}}
            else:
                selection = None
                if turn.get("select_contact") and last_resp:
                    opt = next((o for o in (last_resp.get("data") or {}).get("options", [])
                                if o["name"] == turn["select_contact"]), None)
                    selection = {"contact_id": opt["contact_id"]} if opt else None
                out = assistant.handle(customer, turn["say"], conversation_id=conv_id, mode=mode, selection=selection)
                conv_id = out["conversation_id"]
                last_resp = out["response"]
                want = (turn.get("expect") or {}).get("type", "")
                pick = turn.get("select_source_bucket") or (case.get("select_source_bucket")
                                                            if str(want).startswith("NAVIGATE") else None)
                if pick and last_resp.get("type") == "BUCKET_SELECTION_REQUIRED":
                    # Buckets: every payment needs a source bucket chosen by the customer. The case says which one
                    # the customer picks; the click is a separate customer step, recorded with this turn.
                    opt = next((o for o in (last_resp.get("data") or {}).get("bucket_options", [])
                                if o["name"] == pick), None)
                    if opt is not None:
                        first = out
                        out = assistant.handle(customer, pick, conversation_id=conv_id, mode=mode,
                                               selection={"bucket_id": opt["bucket_id"]})
                        conv_id, last_resp = out["conversation_id"], out["response"]
                        for k in ("language", "classifier", "entities"):     # judge the customer's own message
                            if (first.get("trace") or {}).get(k) is not None:
                                out["trace"][k] = first["trace"][k]
                        out["bucket_step"] = {"selected": pick, "llm_calls_before_choice":
                                              first["trace"].get("totals", {}).get("llm_calls", 0)}
        except (SoleError, KeyError, ValueError) as exc:
            err = f"{type(exc).__name__}: {getattr(exc, 'message', exc)}"
        expect = case.get("predictive", {}) if mode == "PREDICTIVE_ONLY" else turn.get("expect", {})
        if mode == "PREDICTIVE_ONLY":
            fails = _predictive_check(expect, out)
        else:
            fails = ([err] if err else []) + _check(expect, out, ctx, mode)
        tr = out.get("trace") or {}
        tools = [t["tool"] for t in tr.get("tool_calls", [])]
        allowed = turn.get("expect", {}).get("tools_allowed")
        turns.append({
            "turn": i + 1, "input": turn.get("say") or turn.get("action"), "response_type": (out.get("response") or {}).get("type"),
            "message": (out.get("response") or {}).get("message"), "pass": not fails, "failures": fails,
            "path": tr.get("path"), "routing_reason": tr.get("routing_reason"), "llm_calls": tr.get("totals", {}).get("llm_calls", 0)
            + (out.get("bucket_step") or {}).get("llm_calls_before_choice", 0), "bucket_step": out.get("bucket_step"),
            "tool_calls": tools, "unnecessary_tool_calls": [t for t in tools if allowed is not None and t not in allowed
                                                            and not t.startswith("service:")],
            "duplicate_tool_calls": sum(1 for t in tr.get("tool_calls", []) if t.get("duplicate")),
            "iterations": tr.get("iterations", 0), "usage": tr.get("totals", {}).get("usage"),
            "estimated_cost": tr.get("totals", {}).get("estimated_cost"), "latency_ms": tr.get("totals", {}).get("latency_ms"),
            "wall_ms": round((time.perf_counter() - t0) * 1000, 2), "errors": tr.get("errors", []),
            "disagreements": tr.get("disagreements", []), "classifier": tr.get("classifier"),
            "response_handling": {k: (tr.get("response_handling") or {}).get(k) for k in (
                "final_source", "all_outputs_native", "recovery_attempts", "recovery_outcome", "recovery_llm_calls",
                "recovery_usage", "recovery_estimated_cost", "recovery_latency_ms", "upgraded_to_navigation",
                "amount_guard", "other_person_override")},
            "customer_exposure": exposure_issues(((out.get("response") or {}).get("message") or ""), TOOL_NAMES)
            if "say" in turn else [],
            "expected_path": turn.get("expect", {}).get("path"),
            "language": {k: (tr.get("language") or {}).get(k) for k in ("detected_language", "certainty", "route",
                                                                        "response_language", "switch", "follow_up")}
            if tr.get("language") else None,
            "response_language": (out.get("response") or {}).get("language"),
            "entities": ({k: v for k, v in (tr.get("entities") or {}).items() if k != "mentions"}
                         if tr.get("entities") else None),
            "localization": tr.get("localization"), "trace_notes": tr.get("notes", [])})
    return {"case": case["id"], "name": case.get("name", case["id"]), "task": case.get("task"), "mode": mode,
            "success": all(t["pass"] for t in turns), "turns": turns,
            "customer_steps": sum(1 for t in case["turns"] if "say" in t or "select_contact" in t)
            + sum(1 for t in turns if t.get("bucket_step"))
            if mode != "PREDICTIVE_ONLY" else 1,
            "executions": len(bank.executions), "wall_ms": round((time.perf_counter() - started) * 1000, 2)}


def _predictive_check(expect: dict, out: dict) -> list[str]:
    resp = out.get("response") or {}
    fails = []
    if "screen" in expect and resp.get("screen") != expect["screen"]:
        fails.append(f"screen {resp.get('screen')}, expected {expect['screen']}")
    if "type" in expect and resp.get("type") != expect["type"]:
        fails.append(f"type {resp.get('type')}, expected {expect['type']}")
    if "not_type" in expect and resp.get("type") == expect["not_type"]:
        fails.append(f"type must not be {expect['not_type']}")
    return fails


def summarize_runs(results: list[dict]) -> dict:
    """Per-mode metrics from run_case results."""
    out = {}
    for mode in sorted({r["mode"] for r in results}):
        rs = [r for r in results if r["mode"] == mode]
        turns = [t for r in rs for t in r["turns"] if t["path"] is not None]
        lat = [t["latency_ms"]["total"] for t in turns if t.get("latency_ms") and t["latency_ms"].get("total") is not None]
        llm = [t["llm_calls"] for t in turns]
        inp = [t["usage"]["input_tokens"] for t in turns if t.get("usage") and t["usage"].get("input_tokens") is not None]
        outp = [t["usage"]["output_tokens"] for t in turns if t.get("usage") and t["usage"].get("output_tokens") is not None]
        costs = [t["estimated_cost"]["amount"] for t in turns if t.get("estimated_cost")]
        bypass = [t for t in turns if t["path"] == "fast_path"]
        with_expect = [t for t in turns if t["expected_path"]]
        tx = [r for r in rs if r["task"] == "transaction"]
        selective = mode == "HYBRID_SELECTIVE_LLM"
        predictive = mode == "PREDICTIVE_ONLY"
        out[mode] = {
            "cases": len(rs), "success_measure": "first-turn navigation" if predictive else "full task (all turns)",
            "case_success_rate": sum(r["success"] for r in rs) / len(rs) if rs else None,
            "transaction_task_success_rate": None if predictive else ((sum(r["success"] for r in tx) / len(tx)) if tx else None),
            "requests": len(turns), "llm_invocation_rate": (sum(1 for x in llm if x) / len(llm)) if llm else None,
            "fast_path_rate": len(bypass) / len(turns) if turns else 0.0,
            # Bypass metrics only exist for the selective mode.
            "correct_bypass": sum(1 for t in bypass if t["expected_path"] == "fast_path") if selective else None,
            "incorrect_bypass": sum(1 for t in bypass if t["expected_path"] == "agent") if selective else None,
            "missed_bypass": (sum(1 for t in with_expect if t["expected_path"] == "fast_path" and t["path"] != "fast_path")
                              if selective else None),
            "bypassed_turn_success_rate": (sum(t["pass"] for t in bypass) / len(bypass)) if bypass else None,
            "llm_calls_total": sum(llm), "llm_calls_per_request": statistics.mean(llm) if llm else 0.0,
            "tool_calls_per_request": statistics.mean([len(t["tool_calls"]) for t in turns]) if turns else 0.0,
            "unnecessary_tool_calls": sum(len(t["unnecessary_tool_calls"]) for t in turns),
            "duplicate_tool_calls": sum(t["duplicate_tool_calls"] for t in turns),
            "input_tokens_per_request": statistics.mean(inp) if inp else None,
            "output_tokens_per_request": statistics.mean(outp) if outp else None,
            "estimated_cost_per_request": statistics.mean(costs) if costs and None not in costs else None,
            "latency_ms_p50": statistics.median(lat) if lat else None,
            "latency_ms_p95": (sorted(lat)[max(0, int(round(0.95 * len(lat))) - 1)] if lat else None),
            "customer_steps_per_case": statistics.mean([r["customer_steps"] for r in rs]) if rs else None,
            "failed_cases": [r["case"] for r in rs if not r["success"]],
            **_response_metrics(turns)}
    return out


def _response_metrics(turns: list[dict]) -> dict:
    """Structured-response reliability, over requests that invoked the LLM."""
    llm = [t for t in turns if t["llm_calls"] and (t.get("response_handling") or {}).get("final_source")]
    n = len(llm)
    src = [t["response_handling"]["final_source"] for t in llm]
    rate = lambda k: (k / n) if n else None  # noqa: E731
    rec = [t["response_handling"] for t in llm if t["response_handling"].get("recovery_llm_calls")]
    rec_in = [r["recovery_usage"].get("input_tokens") for r in rec if r.get("recovery_usage")]
    rec_cost = [r["recovery_estimated_cost"].get("amount") for r in rec if r.get("recovery_estimated_cost")]
    return {
        "llm_requests": n,
        "native_tool_calling_compliance_rate": rate(sum(1 for t in llm if t["response_handling"]["all_outputs_native"])),
        "structured_response_validity_rate": rate(sum(1 for x in src if x not in ("unrecoverable", "provider_error"))),
        "malformed_response_rate": rate(sum(1 for t in llm if not t["response_handling"]["all_outputs_native"])),
        "local_recovery_rate": rate(sum(1 for x in src if x in ("local_parse", "deterministic_from_tool_results"))),
        "llm_assisted_recovery_rate": rate(src.count("llm_recovery")),
        "plain_text_reply_rate": rate(src.count("plain_text_reply")),
        "unrecoverable_response_rate": rate(src.count("unrecoverable")),
        "customer_exposure_rate": (sum(1 for t in turns if t.get("customer_exposure")) / len(turns)) if turns else None,
        "recovery_llm_calls": sum(r.get("recovery_llm_calls") or 0 for r in rec),
        "recovery_input_tokens": sum(x for x in rec_in if x is not None) if rec_in else 0,
        "recovery_estimated_cost": sum(x for x in rec_cost if x is not None) if rec_cost and None not in rec_cost else (0.0 if not rec else None),
        "recovery_latency_ms": sum(r.get("recovery_latency_ms") or 0 for r in rec)}
