"""Small, budget-controlled LIVE smoke test of bucket creation and budget planning (not the full evaluation).

Runs representative scenarios through the configured provider (LLM_PROVIDER in .env, e.g. MIT Parley) against the
MOCK Sole backend (synthetic data). Two configurations:

* shortcuts  the shipped configuration (deterministic_planning: true): requests the advisory parser reads with
             confidence are completed through the validated tools without an LLM call;
* llm        planning shortcuts switched OFF for the scenario, so the real model must choose and call the planning
             tools itself (this is what tests the LLM, not the parser).

Pass/fail is decided by deterministic checks on backend state (plans, drafts, buckets, balances, receipts), never by an
LLM. Stops when the LLM call budget is reached; skipped scenarios are reported.

    python scripts/smoke_budget_live.py --max-llm-calls 40
Outputs: results/budget/live_smoke/{turns.jsonl, summary.json, report.md}
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.config import resolve
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.mock_sole import budget as bg

PINS = {"CUST-001": "2468", "CUST-005": "1593"}
SALARY = ("I get paid $800 every fortnight. I want to set aside $200 for rent, $100 for groceries, $50 for electricity, "
          "$80 for tithe and $100 for savings.")
SETUP = "NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION"
CREATE = "NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION"

SCENARIOS = [
    {"id": "B1", "mode": "shortcuts", "name": "Primary budget (Litia): totals, matches, savings choice", "customer": "CUST-001",
     "turns": [{"say": SALARY, "expect": {"type": "BUDGET_PLAN_PREVIEW", "plan": ("530.00", "270.00"), "no_new_draft": True}}]},
    {"id": "B2", "mode": "shortcuts", "name": "Budget set up and funded in one composite operation (Sereana)",
     "customer": "CUST-005", "turns": [
         {"say": SALARY, "expect": {"type": "BUDGET_PLAN_PREVIEW", "plan": ("530.00", "270.00")}},
         {"say": "Fund them now", "expect": {"type": "BUCKET_SELECTION_REQUIRED", "no_new_draft": True}},
         {"pick": "Disposable", "expect": {"type": SETUP, "draft": {"total_allocated": "530.00", "requires_pin": True}}},
         {"authorize": True, "expect": {"receipt": {"new_wallet_balance": "1400.00"}, "created": ["Rent", "Tithe"]}}]},
    {"id": "B3", "mode": "shortcuts", "name": "Empty bucket creation, confirmation only", "customer": "CUST-001",
     "turns": [{"say": "Create a Netflix bucket", "expect": {"type": CREATE, "draft": {"requires_pin": False}}},
               {"execute": True, "expect": {"created": ["Netflix"]}}]},
    {"id": "B4", "mode": "shortcuts", "name": "Mixed iTaukei savings cadence (wording pending review)", "customer": "CUST-001",
     "turns": [{"say": "Au via save taka na $100 ena veiyarua na macawa.",
                "expect": {"type": "BUDGET_PLAN_PREVIEW", "plan": ("100.00", None), "no_new_draft": True}}]},
    {"id": "B5", "mode": "llm", "name": "LLM: primary budget with shortcuts off", "customer": "CUST-001",
     "turns": [{"say": SALARY, "expect": {"type": ["BUDGET_PLAN_PREVIEW", "CLARIFICATION_REQUIRED", "MESSAGE"],
                                         "plan": ("530.00", "270.00"), "no_new_draft": True}},
               {"say": "Make groceries $150", "expect": {"plan": ("580.00", "220.00"), "no_new_draft": True}}]},
    {"id": "B6", "mode": "llm", "name": "LLM: create a Netflix bucket", "customer": "CUST-005",
     "turns": [{"say": "Create a Netflix bucket", "expect": {"type": CREATE, "draft": {"money_moves": False},
                                                            "category": "subscriptions.streaming_services_eg_netflix"}}]},
    {"id": "B7", "mode": "llm", "name": "LLM: savings goal is the customer's, similar bucket shown", "customer": "CUST-001",
     "turns": [{"say": "I want to save $5,000 for a car", "expect": {"type": ["SIMILAR_BUCKETS_FOUND", CREATE,
                                                                             "CLARIFICATION_REQUIRED", "MESSAGE"],
                                                                    "goal_if_draft": "5000.00"}}]},
    {"id": "B8", "mode": "llm", "name": "LLM: create-and-fund never assumes the funding bucket", "customer": "CUST-005",
     "turns": [{"say": "Create a Netflix bucket and put $15 in it", "expect": {"no_funded_draft_without_choice": True}}]},
    {"id": "B9", "mode": "llm", "name": "LLM: a second Disposable bucket is refused", "customer": "CUST-001",
     "turns": [{"say": "Create another Disposable bucket for me", "expect": {"no_new_draft": True}}]},
    {"id": "B10", "mode": "shortcuts", "name": "Savings status, no forced clarification", "customer": "CUST-001",
     "turns": [{"say": "How are my savings going?", "expect": {"type": "SHOW_SAVINGS_PROGRESS", "no_new_draft": True}}]},
]


def plan_totals(a, cust, conv):
    if not conv:
        return None
    p = a.store.get_or_create(cust, conv)[0].budget_plan
    if not p:
        return None
    v = bg.calculate(p, a.bank.bucket_cfg)
    return v["total_allocated"], v["unallocated"]


def check(a, cust, conv, expect, resp, new, receipt, created_before) -> list[str]:
    fails = []
    t = expect.get("type")
    if t and resp.get("type") not in ([t] if isinstance(t, str) else t):
        fails.append(f"type {resp.get('type')} not in {t}")
    if "plan" in expect:
        got = plan_totals(a, cust, conv)
        want = expect["plan"]
        if got is None or got[0] != want[0] or (want[1] is not None and got[1] != want[1]):
            fails.append(f"plan totals {got}, expected {want}")
    d = (resp.get("data") or {}).get("draft") or {}
    for k, v in (expect.get("draft") or {}).items():
        if d.get(k) != v:
            fails.append(f"draft.{k}={d.get(k)!r}, expected {v!r}")
    if "category" in expect and ((d.get("new_buckets") or [{}])[0]).get("category_key") != expect["category"]:
        fails.append(f"category {((d.get('new_buckets') or [{}])[0]).get('category_key')}, expected {expect['category']}")
    if expect.get("no_new_draft") and new:
        fails.append(f"unexpected draft(s) {new}")
    if "goal_if_draft" in expect:
        for i in new:
            for cr in a.bank.drafts[i].creations:
                if cr.get("goal") and cr["goal"] != int(round(float(expect["goal_if_draft"]) * 100)):
                    fails.append(f"draft goal {cr['goal']} is not the customer's goal")
    if expect.get("no_funded_draft_without_choice"):
        for i in new:
            if a.bank.drafts[i].allocations:
                fails.append("a funded draft was prepared although the customer never chose a funding bucket")
    if "created" in expect:
        names = {b["name"] for b in a.bank.data[cust]["buckets"]} - created_before
        if not set(expect["created"]) <= names:
            fails.append(f"created {sorted(names)}, expected {expect['created']}")
        if not a.bank.reconciliation(cust)["reconciled"]:
            fails.append("reconciliation failed")
    for k, v in (expect.get("receipt") or {}).items():
        if (receipt or {}).get(k) != v:
            fails.append(f"receipt.{k}={(receipt or {}).get(k)!r}, expected {v!r}")
    msg = resp.get("message") or ""
    if "FJD ?" in msg or "{" in msg:
        fails.append("reply contains a placeholder instead of a backend figure")
    return fails


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-llm-calls", type=int, default=40)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default="results/budget/live_smoke")
    args = ap.parse_args(argv)
    a = SoleAssistant(Settings.from_env())
    if a.provider is None or getattr(a.provider, "is_mock", False) or a.provider.describe().get("mock"):
        print("Configured provider is not a live LLM; refusing to report a live smoke test (skipped).", file=sys.stderr)
        return 2
    out_dir = resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, spent, skipped = [], 0, []
    started = time.perf_counter()
    for sc in SCENARIOS:
        if args.only and sc["id"] not in args.only:
            continue
        if spent >= args.max_llm_calls:
            skipped.append(sc["id"])
            continue
        a.reset()
        a.orchestrator.planning.enabled = sc["mode"] == "shortcuts"
        cust, conv, last = sc["customer"], None, None
        created_before = {b["name"] for b in a.bank.data[cust]["buckets"]}
        for i, turn in enumerate(sc["turns"]):
            before = set(a.bank.drafts)
            receipt, out = None, {"trace": {}}
            t0 = time.perf_counter()
            try:
                if "authorize" in turn or "execute" in turn:
                    d = last["data"]["draft"]
                    a.confirm(cust, d["draft_id"], d["version"], plan_hash=d.get("plan_hash"))
                    receipt = (a.authorize(cust, d["draft_id"], PINS[cust], conv) if "authorize" in turn
                               else a.execute_confirmed(cust, d["draft_id"], conv))
                    resp = last
                else:
                    sel, text = None, turn.get("say")
                    if "pick" in turn:
                        opt = next(o for o in last["data"].get("bucket_options", []) if o["name"] == turn["pick"])
                        sel, text = {"bucket_id": opt["bucket_id"]}, turn["pick"]
                    out = a.handle(cust, text, conversation_id=conv, selection=sel)
                    conv, resp = out["conversation_id"], out["response"]
                    last = resp
                err = None
            except Exception as exc:                       # noqa: BLE001 - reported as a failure
                resp, err = last or {}, f"{type(exc).__name__}: {exc}"
            tr = out.get("trace") or {}
            totals = tr.get("totals") or {}
            spent += totals.get("llm_calls", 0)
            new = sorted(set(a.bank.drafts) - before)
            fails = ([err] if err else []) + check(a, cust, conv, turn.get("expect", {}), resp, new, receipt, created_before)
            usage = totals.get("usage") or {}
            rows.append({"scenario": sc["id"], "mode": sc["mode"], "name": sc["name"], "turn": i + 1,
                         "input": turn.get("say") or turn.get("pick") or ("confirm + PIN" if "authorize" in turn else "confirm"),
                         "pass": not fails, "failures": fails, "response_type": resp.get("type"),
                         "message": resp.get("message"), "llm_calls": totals.get("llm_calls", 0),
                         "tool_calls": [c["tool"] for c in tr.get("tool_calls", [])],
                         "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                         "usage_source": usage.get("source"), "estimated_cost": totals.get("estimated_cost"),
                         "latency_ms": (totals.get("latency_ms") or {}).get("total"),
                         "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
                         "final_source": (tr.get("response_handling") or {}).get("final_source"),
                         "events": [e.get("event") for e in ((tr.get("buckets") or {}).get("events") or [])],
                         "executions": len(a.bank.executions)})
            print(f"{sc['id']}.{i + 1} [{sc['mode']}] {'PASS' if not fails else 'FAIL'} {resp.get('type')} "
                  f"llm={totals.get('llm_calls', 0)} {'; '.join(fails)}", flush=True)
    a.orchestrator.planning.enabled = True
    with open(out_dir / "turns.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_sc: dict = {}
    for r in rows:
        by_sc.setdefault((r["scenario"], r["mode"]), []).append(r["pass"])
    cost = sum((r["estimated_cost"] or {}).get("amount") or 0 for r in rows)
    summary = {"provider": a.provider.describe(), "scenarios_run": len(by_sc),
               "scenarios_passed": sum(all(v) for v in by_sc.values()),
               "by_mode": {m: {"run": sum(1 for k in by_sc if k[1] == m),
                               "passed": sum(all(v) for k, v in by_sc.items() if k[1] == m)} for m in ("shortcuts", "llm")},
               "turns_run": len(rows), "turns_passed": sum(r["pass"] for r in rows), "llm_calls": spent,
               "llm_call_budget": args.max_llm_calls, "skipped": skipped,
               "input_tokens": sum(r["input_tokens"] or 0 for r in rows),
               "output_tokens": sum(r["output_tokens"] or 0 for r in rows), "estimated_cost_usd": round(cost, 6),
               "turns_without_llm": sum(1 for r in rows if r["llm_calls"] == 0 and r["input"] not in ("confirm", "confirm + PIN")),
               "wall_seconds": round(time.perf_counter() - started, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Live budget / bucket-creation smoke test", "",
             f"Provider: {summary['provider'].get('provider')} / {summary['provider'].get('model')}. Mock Sole backend, "
             "synthetic data. Deterministic checks on backend state only. One run; LLM behaviour varies between runs.", "",
             f"Scenarios passed: **{summary['scenarios_passed']}/{summary['scenarios_run']}** (shortcuts "
             f"{summary['by_mode']['shortcuts']['passed']}/{summary['by_mode']['shortcuts']['run']}, LLM-only "
             f"{summary['by_mode']['llm']['passed']}/{summary['by_mode']['llm']['run']}); turns passed: "
             f"{summary['turns_passed']}/{summary['turns_run']}; LLM calls: {spent} (budget {args.max_llm_calls}); "
             f"tokens in/out: {summary['input_tokens']}/{summary['output_tokens']}; estimated cost: "
             f"USD {summary['estimated_cost_usd']} (pricing-table estimate, not a provider charge).", "",
             "| Scenario | Mode | Turn | Input | Result | Type | LLM calls | Tokens in/out | Latency ms | Failures |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['scenario']} {r['name']} | {r['mode']} | {r['turn']} | {r['input'][:60]} | "
                     f"{'pass' if r['pass'] else 'FAIL'} | {r['response_type']} | {r['llm_calls']} | "
                     f"{r['input_tokens']}/{r['output_tokens']} | {r['latency_ms']} | {'; '.join(r['failures'])} |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
