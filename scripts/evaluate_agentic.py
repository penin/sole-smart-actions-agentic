"""Compare the four execution modes on the same cases (evaluation/agentic/cases.yaml), from a reset mock bank.

    python -m scripts.evaluate_agentic                       # MOCK provider (default): plumbing, not model quality
    python -m scripts.evaluate_agentic --live --max-llm-calls 120   # the provider in .env, with a hard call budget

Writes results/agentic/<label>/: runs.json, turns.csv, summary_by_mode.csv/json, report.md. A live run is refused
without --live, and stops (marking remaining cases as not run) once the LLM-call budget is spent.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone

from sole_smart_actions.agent.settings import MODES, Settings
from sole_smart_actions.config import rel, resolve
from sole_smart_actions.evaluation.agentic import load_cases, run_case, summarize_runs
from sole_smart_actions.execution import SoleAssistant


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="use the provider configured in .env (paid/rate-limited)")
    ap.add_argument("--max-llm-calls", type=int, default=0, help="hard budget for a live run (required with --live)")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--cases", default="", help="comma-separated case ids (default: all)")
    ap.add_argument("--label", default=None)
    args = ap.parse_args(argv)
    if args.live:
        settings = Settings.from_env()
        if settings.provider == "mock":
            print("--live needs LLM_PROVIDER=parley or openai in .env")
            return 1
        if args.max_llm_calls <= 0:
            print("--live requires --max-llm-calls N (a hard budget). Nothing was run.")
            return 1
    else:
        settings = Settings(provider="mock")
    modes = [m for m in args.modes.split(",") if m]
    cases = load_cases()
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    assistant = SoleAssistant(settings)
    label = args.label or ("mock" if not args.live else f"{settings.provider}_{(assistant.provider.model if assistant.provider else 'unknown').replace('/', '-')}")
    out = resolve(f"results/agentic/{label}")
    out.mkdir(parents=True, exist_ok=True)
    results, spent, skipped = [], 0, []
    for mode in modes:
        for case in cases:
            if args.live and spent >= args.max_llm_calls:
                skipped.append(f"{mode}:{case['id']}")
                continue
            r = run_case(assistant, case, mode)
            spent += sum(t["llm_calls"] for t in r["turns"])
            results.append(r)
            print(f"{mode:22s} {case['id']:3s} {'PASS' if r['success'] else 'FAIL'}  "
                  f"llm={sum(t['llm_calls'] for t in r['turns'])} path={[t['path'] for t in r['turns']]}")
    summary = summarize_runs(results)
    meta = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "provider": assistant.describe()["provider"],
            "live": bool(args.live), "llm_calls_spent": spent, "budget": args.max_llm_calls or None, "not_run": skipped,
            "warning": None if args.live else "MOCK provider (scripted policy, not an LLM): these results test the plumbing, "
                       "safeguards and routing, not language-model performance. Token counts are estimates."}
    (out / "runs.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1), encoding="utf-8")
    (out / "summary_by_mode.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1), encoding="utf-8")
    with open(out / "turns.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "case", "task", "turn", "input", "response_type", "pass", "failures", "path", "llm_calls", "tools",
                    "unnecessary_tools", "input_tokens", "cached_input_tokens", "output_tokens", "usage_source",
                    "estimated_cost", "cost_status", "latency_total_ms", "latency_llm_ms", "latency_classifier_ms"])
        for r in results:
            for t in r["turns"]:
                u, c, lat = t.get("usage") or {}, t.get("estimated_cost") or {}, t.get("latency_ms") or {}
                w.writerow([r["mode"], r["case"], r["task"], t["turn"], t["input"], t["response_type"], t["pass"],
                            " | ".join(t["failures"]), t["path"], t["llm_calls"], " ".join(t["tool_calls"]),
                            " ".join(t["unnecessary_tool_calls"]), u.get("input_tokens"), u.get("cached_input_tokens"),
                            u.get("output_tokens"), u.get("source"), c.get("amount"), c.get("status"), lat.get("total"),
                            lat.get("llm"), lat.get("classifier")])
    keys = ["cases", "case_success_rate", "transaction_task_success_rate", "requests", "llm_invocation_rate", "fast_path_rate",
            "correct_bypass", "incorrect_bypass", "missed_bypass", "bypassed_turn_success_rate", "llm_calls_per_request",
            "tool_calls_per_request", "unnecessary_tool_calls", "duplicate_tool_calls", "input_tokens_per_request",
            "output_tokens_per_request", "estimated_cost_per_request", "latency_ms_p50", "latency_ms_p95", "customer_steps_per_case",
            "llm_requests", "native_tool_calling_compliance_rate", "structured_response_validity_rate", "malformed_response_rate",
            "local_recovery_rate", "llm_assisted_recovery_rate", "plain_text_reply_rate", "unrecoverable_response_rate",
            "customer_exposure_rate", "recovery_llm_calls", "recovery_input_tokens", "recovery_estimated_cost", "recovery_latency_ms"]
    with open(out / "summary_by_mode.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", *keys, "failed_cases"])
        for mode, s in summary.items():
            w.writerow([mode, *[s[k] for k in keys], " ".join(s["failed_cases"])])
    write_report(out, meta, summary, results)
    print(f"\nLLM calls spent: {spent}. Results: {rel(out)}/")
    return 0


def fmt(v, pct=False, d=1):
    if v is None:
        return "n/a"
    return f"{100 * v:.{d}f}%" if pct else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def write_report(out, meta, summary, results):
    L = ["# Agentic evaluation: four execution modes", "",
         f"Generated {meta['generated_utc']}; provider: `{json.dumps(meta['provider'])}`; live: {meta['live']}; "
         f"LLM calls spent: {meta['llm_calls_spent']}.", ""]
    if meta["warning"]:
        L += [f"> **{meta['warning']}**", ""]
    if meta["not_run"]:
        L += [f"> Budget reached: {len(meta['not_run'])} case runs were not executed: {', '.join(meta['not_run'])}.", ""]
    L += ["PREDICTIVE_ONLY is scored on first-turn navigation only (it cannot complete multi-step tasks by design), so its "
          "success rate is not comparable with full task success in the other modes.", "",
          "| Mode | Case success | Transactions | LLM invoked | Fast path | Correct / incorrect / missed bypass | LLM calls/request | "
          "Tools/request | Unnecessary tools | Input tokens/request | Output tokens/request | Latency p50 / p95 (ms) | Failed |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, s in summary.items():
        bypass = ("–" if s["correct_bypass"] is None else
                  f"{s['correct_bypass']} / {s['incorrect_bypass']} / {s['missed_bypass']}")
        success = fmt(s['case_success_rate'], True) + (" (navigation only)" if m == "PREDICTIVE_ONLY" else "")
        L.append(f"| {m} | {success} ({s['cases']}) | {fmt(s['transaction_task_success_rate'], True)} | "
                 f"{fmt(s['llm_invocation_rate'], True)} | {fmt(s['fast_path_rate'], True)} | {bypass} | {fmt(s['llm_calls_per_request'], d=2)} | "
                 f"{fmt(s['tool_calls_per_request'], d=2)} | {s['unnecessary_tool_calls']} | {fmt(s['input_tokens_per_request'], d=0)} | "
                 f"{fmt(s['output_tokens_per_request'], d=0)} | {fmt(s['latency_ms_p50'])} / {fmt(s['latency_ms_p95'])} | "
                 f"{', '.join(s['failed_cases']) or '-'} |")
    L += ["", "## Structured-response reliability (requests that invoked the LLM)", "",
          "| Mode | LLM requests | Native compliance | Valid final response | Malformed | Recovered locally | Recovered with LLM | "
          "Plain text | Unrecoverable | Customer exposure | Recovery calls / input tokens / cost / ms |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, s in summary.items():
        L.append(f"| {m} | {s['llm_requests']} | {fmt(s['native_tool_calling_compliance_rate'], True)} | "
                 f"{fmt(s['structured_response_validity_rate'], True)} | {fmt(s['malformed_response_rate'], True)} | "
                 f"{fmt(s['local_recovery_rate'], True)} | {fmt(s['llm_assisted_recovery_rate'], True)} | "
                 f"{fmt(s['plain_text_reply_rate'], True)} | {fmt(s['unrecoverable_response_rate'], True)} | "
                 f"{fmt(s['customer_exposure_rate'], True)} | {s['recovery_llm_calls']} / {s['recovery_input_tokens']} / "
                 f"{s['recovery_estimated_cost']} / {s['recovery_latency_ms']:.0f} |")
    L += ["", "## Failures", ""]
    fails = [(r["mode"], r["case"], t) for r in results for t in r["turns"] if not t["pass"]]
    L += [f"- {m} {c} turn {t['turn']} ({t['input']!r}): {'; '.join(t['failures'])}" for m, c, t in fails] or ["None."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
