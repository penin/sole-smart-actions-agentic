"""Preliminary multilingual evaluation of the agent: English vs iTaukei vs mixed (evaluation/multilingual_agent/cases.yaml).

    python -m scripts.evaluate_multilingual_agent                         # MOCK provider: plumbing, not model quality
    python -m scripts.evaluate_multilingual_agent --live --max-llm-calls 400 --repeat 2 \\
        --repeat-cases fj-03,fj-07,mixed-07,fj-12,fj-16,X-en-fj        # the provider in .env, hard call budget

Writes results/multilingual_agent/<label>/: runs.json, turns.csv, summary.json, report.md. A live run needs --live and
a budget; it stops (listing the cases not run) once the budget is spent. iTaukei response QUALITY is not scored here:
the replies are saved for fluent-speaker review.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone

from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.config import rel, resolve
from sole_smart_actions.evaluation.multilingual_agent import (attribute_failure, consistency, load_cases, run_matrix,
                                                              summarize_by_language)
from sole_smart_actions.execution import SoleAssistant

METRICS = [("task_completion_rate", "End-to-end task completion"), ("language_detection_accuracy", "Language detection"),
           ("intent_classification_accuracy", "Classifier intent (advisory)"),
           ("entity_extraction_accuracy", "Deterministic entities"), ("amount_interpretation_accuracy", "Amount interpretation"),
           ("financial_correctness_rate", "Financial correctness"),
           ("structured_response_validity_rate", "Structured response validity"),
           ("native_tool_calling_rate", "Native tool calling (all calls)"),
           ("response_language_correctness", "Response language"), ("template_reply_rate", "Replies from templates"),
           ("llm_calls_per_turn", "LLM calls / turn"), ("latency_ms_mean", "Mean latency (ms)"),
           ("input_tokens_per_turn", "Input tokens / turn"), ("output_tokens_per_turn", "Output tokens / turn"),
           ("estimated_cost_per_turn", "Est. cost / turn (USD)")]


def _fmt(key, v):
    if v is None:
        return "n/a"
    if key.endswith(("rate", "accuracy", "correctness")):
        return f"{v:.0%}"
    if key == "estimated_cost_per_turn":
        return f"{v:.6f}"
    return f"{v:,.1f}" if isinstance(v, float) else str(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--max-llm-calls", type=int, default=0)
    ap.add_argument("--cases", default="", help="comma-separated ids (default: all)")
    ap.add_argument("--repeat", type=int, default=1, help="runs for --repeat-cases (consistency check)")
    ap.add_argument("--repeat-cases", default="")
    ap.add_argument("--mode", default="HYBRID_ALWAYS_LLM")
    ap.add_argument("--label", default=None)
    args = ap.parse_args(argv)
    if args.live:
        settings = Settings.from_env()
        if settings.provider == "mock" or args.max_llm_calls <= 0:
            print("--live needs a real provider in .env and --max-llm-calls N. Nothing was run.")
            return 1
    else:
        settings = Settings(provider="mock")
    cases = load_cases()
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    repeats = {cid: args.repeat for cid in args.repeat_cases.split(",") if cid} if args.repeat > 1 else {}
    assistant = SoleAssistant(settings)
    model = assistant.provider.model if assistant.provider else "unknown"
    label = args.label or ("mock" if not args.live else f"{settings.provider}_{model.replace('/', '-')}")
    out = resolve(f"results/multilingual_agent/{label}")
    out.mkdir(parents=True, exist_ok=True)

    def progress(case, r, spent):
        print(f"{case['id']:24s} #{r['repeat']} {'PASS' if r['success'] else 'FAIL'}  llm={sum(t['llm_calls'] for t in r['turns']):2d}"
              f"  spent={spent}" + ("" if r["success"] else f"  {attribute_failure(case, r)}"), flush=True)
        for t in r["turns"]:
            if not t["pass"]:
                print(f"    turn {t['turn']} {t['input']!r}: {t['failures']}  -> {t['response_type']}: {str(t['message'])[:140]}")

    results, skipped, spent = run_matrix(assistant, cases, args.mode, budget=args.max_llm_calls if args.live else None,
                                         repeats=repeats, progress=progress)
    first_runs = [r for r in results if r["repeat"] == 1]
    summary = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "provider": assistant.provider.describe() if assistant.provider else None, "mode": args.mode,
               "live": args.live, "llm_calls_spent": spent, "skipped": skipped,
               "by_language": summarize_by_language(cases, first_runs), "consistency": consistency(results)}
    (out / "runs.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    by_id = {c["id"]: c for c in cases}
    with (out / "turns.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "repeat", "language", "scenario", "turn", "input", "pass", "response_type", "response_language",
                    "detected_language", "classifier_intent", "entity_amount", "template", "llm_calls", "latency_ms",
                    "message", "failures"])
        for r in results:
            c = by_id[r["case"]]
            for t in r["turns"]:
                w.writerow([r["case"], r["repeat"], c["language"], c["scenario"], t["turn"], t["input"], t["pass"],
                            t["response_type"], t.get("response_language"),
                            (t.get("language") or {}).get("detected_language"), (t.get("classifier") or {}).get("intent"),
                            ((t.get("entities") or {}).get("amount") or {}).get("value"),
                            (t.get("localization") or {}).get("template_key"), t["llm_calls"],
                            (t.get("latency_ms") or {}).get("total"), t["message"], " | ".join(t["failures"])])
    bl = summary["by_language"]
    lines = [f"# Multilingual agent evaluation ({'LIVE' if args.live else 'MOCK provider: plumbing only, not LLM quality'})",
             "", f"Provider: `{json.dumps(summary['provider'])}` · mode {args.mode} · LLM calls {spent} · "
             f"generated {summary['generated']}", "",
             "| Metric | " + " | ".join(l for l in ("en", "fj", "mixed") if l in bl) + " |",
             "|---|" + "---|" * len(bl)]
    for key, name in [("cases", "Cases"), *METRICS]:
        lines.append(f"| {name} | " + " | ".join(_fmt(key, bl[l].get(key)) for l in ("en", "fj", "mixed") if l in bl) + " |")
    lines += ["", "## Failed cases and attributed causes", ""]
    for l in ("en", "fj", "mixed"):
        if l in bl:
            lines.append(f"- **{l}**: {', '.join(bl[l]['failed_cases']) or 'none'} · causes {bl[l]['failure_attribution'] or '{}'}")
    other = [r for r in first_runs if by_id[r["case"]]["scenario"] in ("X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8")]
    lines += ["", "## Switching, follow-up, name and spelling cases", ""]
    lines += [f"- {r['case']}: {'PASS' if r['success'] else 'FAIL ' + str(attribute_failure(by_id[r['case']], r))}" for r in other]
    if summary["consistency"]:
        lines += ["", "## Repeated cases (consistency)", "", "| Case | Runs | Passed | Same outcome each run |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['runs']} | {v['passed']} | {'yes' if v['consistent'] else 'no'} |" for k, v in summary["consistency"].items()]
    if skipped:
        lines += ["", f"Not run (budget): {', '.join(skipped)}"]
    lines += ["", "iTaukei wording of inputs and templates is pending fluent-speaker review; replies are in turns.csv."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {rel(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
