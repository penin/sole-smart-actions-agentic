"""Project monthly and annual LLM API cost per execution mode from measured usage and configurable pricing.

    python -m scripts.project_costs                                   # inputs: evaluation/cost_analysis/assumptions.yaml
    python -m scripts.project_costs --usage results/agentic/<run>/summary_by_mode.json

Writes results/cost_analysis/<usage run>/: projections.csv, projections.json, report.md. Usage per request comes from
the evaluation run (estimated tokens for the mock provider; provider-reported tokens for a live run). Traffic mix,
volumes, adoption, fees and FX are assumptions from the YAML file. Unknown pricing is "unavailable", never zero.
API cost is not total cost and says nothing about profitability on its own.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

from sole_smart_actions.config import rel, resolve
from sole_smart_actions.mock_sole.money import to_cents
from sole_smart_actions.monitoring import load_pricing


def per_request_cost(tokens: dict, rates: dict) -> float | None:
    r = [rates.get("input_per_million"), rates.get("cached_input_per_million"), rates.get("output_per_million")]
    if rates.get("not_applicable") or any(x is None for x in r) or tokens["input"] is None or tokens["output"] is None:
        return None
    uncached = tokens["input"] - tokens["cached"]
    return (uncached * r[0] + tokens["cached"] * r[1] + tokens["output"] * r[2]) / 1e6 + (rates.get("other_per_call") or 0.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assumptions", default="evaluation/cost_analysis/assumptions.yaml")
    ap.add_argument("--usage", default=None)
    args = ap.parse_args(argv)
    A = yaml.safe_load(resolve(args.assumptions).read_text(encoding="utf-8"))
    usage_path = resolve(args.usage or A["usage_source"])
    run = json.loads(usage_path.read_text(encoding="utf-8"))
    summary, meta = run["summary"], run["meta"]
    pricing = load_pricing()
    mix, biz = A["traffic_mix"], A["business"]
    rows, mode_inputs = [], {}
    for mode in A["modes"]:
        s = summary.get(mode)
        if s is None:
            continue
        inv_measured = s["llm_invocation_rate"] or 0.0
        # Tokens per LLM-INVOKED request (evaluation means include zero-token requests).
        def per_invoked(v):
            return None if v is None else (v / inv_measured if inv_measured else 0.0)
        tokens = {"input": per_invoked(s["input_tokens_per_request"]), "output": per_invoked(s["output_tokens_per_request"]),
                  "cached": 0.0}
        if mode == "PREDICTIVE_ONLY":
            invocation = 0.0
        elif mode == "HYBRID_SELECTIVE_LLM":
            elig = s["correct_bypass"] / (s["correct_bypass"] + s["missed_bypass"]) if (s["correct_bypass"] or s["missed_bypass"]) else 0.0
            invocation = 1.0 - mix["simple_read_only_share"] * elig
        else:
            invocation = 1.0
        mode_inputs[mode] = {"llm_invocation_rate_assumed_traffic": invocation, "tokens_per_llm_request": tokens,
                             "llm_calls_per_llm_request": (s["llm_calls_per_request"] / inv_measured) if inv_measured else 0.0}
        for key in A["pricing_scenarios"]:
            rates = pricing.get(key, {})
            c = per_request_cost(tokens, rates) if invocation else 0.0
            for vol in A["volumes_per_day"]:
                month_req = vol * A["days_per_month"]
                cost_req = None if c is None else invocation * c
                rows.append({
                    "mode": mode, "pricing": key, "requests_per_day": vol, "requests_per_month": month_req,
                    "llm_invocation_rate": round(invocation, 4), "bypass_rate": round(1 - invocation, 4) if mode != "PREDICTIVE_ONLY" else 1.0,
                    "avg_input_tokens_per_llm_request": None if tokens["input"] is None else round(tokens["input"], 1),
                    "avg_output_tokens_per_llm_request": None if tokens["output"] is None else round(tokens["output"], 1),
                    "avg_cached_input_tokens_per_llm_request": tokens["cached"],
                    "monthly_tokens": None if tokens["input"] is None else round(month_req * invocation * (tokens["input"] + tokens["output"])),
                    "api_cost_per_request_usd": None if cost_req is None else round(cost_req, 7),
                    "api_cost_per_month_usd": None if cost_req is None else round(cost_req * month_req, 2),
                    "api_cost_per_year_usd": None if cost_req is None else round(cost_req * month_req * 12, 2),
                    "pricing_status": ("not_applicable" if rates.get("not_applicable") else
                                       "unavailable" if c is None else "estimated")})
    # savings vs always calling the LLM
    base = {(r["pricing"], r["requests_per_day"]): r["api_cost_per_month_usd"] for r in rows if r["mode"] == "HYBRID_ALWAYS_LLM"}
    for r in rows:
        b = base.get((r["pricing"], r["requests_per_day"]))
        r["monthly_saving_vs_hybrid_always_usd"] = (None if b is None or r["api_cost_per_month_usd"] is None
                                                    else round(b - r["api_cost_per_month_usd"], 2))
    adopters = biz["active_customers"] * biz["assistant_adoption_share"]
    customer_volume = adopters * biz["requests_per_adopter_per_day"]
    fee_fjd = to_cents(biz["transfer_fee_fjd"]) / 100
    revenue = {vol: round(vol * A["days_per_month"] * mix["fee_bearing_transfer_share"] * fee_fjd, 2) for vol in A["volumes_per_day"]}
    out = resolve("results/cost_analysis") / Path(usage_path).parent.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "projections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    payload = {"usage_source": rel(usage_path), "usage_is_live": meta.get("live"), "usage_warning": meta.get("warning"),
               "provider_measured": meta.get("provider"), "assumptions": A, "mode_inputs": mode_inputs,
               "customer_based_volume_per_day": customer_volume, "fee_revenue_fjd_per_month_by_volume": revenue,
               "rows": rows}
    (out / "projections.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    write_report(out, payload, A)
    print(f"Wrote {len(rows)} rows to {rel(out)}/ (usage: {'LIVE' if meta.get('live') else 'MOCK ESTIMATES'})")
    return 0


def m(v):
    return "unavailable" if v is None else f"${v:,.2f}"


def write_report(out, P, A):
    L = ["# LLM API cost projections", "",
         f"Usage per request: `{P['usage_source']}` ({'provider-reported, live run' if P['usage_is_live'] else 'ESTIMATED from request size with the mock provider'}). "
         "Traffic mix, volumes, adoption, fee and FX are assumptions (`evaluation/cost_analysis/assumptions.yaml`).", ""]
    if not P["usage_is_live"]:
        L += ["> **These projections use mock token estimates (about 4 characters per token for the real prompt, tool schemas and "
              "messages). Re-run with a live evaluation's summary for measured tokens. Not a quote and not a budget.**", ""]
    L += ["## Inputs per mode", "", "| Mode | LLM invoked (assumed traffic) | Input tokens per LLM request | Output tokens per LLM request | LLM calls per LLM request |",
          "|---|---|---|---|---|"]
    for mode, x in P["mode_inputs"].items():
        t = x["tokens_per_llm_request"]
        L.append(f"| {mode} | {100 * x['llm_invocation_rate_assumed_traffic']:.1f}% | {t['input'] or 0:,.0f} | {t['output'] or 0:,.0f} | "
                 f"{x['llm_calls_per_llm_request']:.2f} |")
    for key in A["pricing_scenarios"]:
        L += ["", f"## Monthly API cost (USD), pricing `{key}`", "",
              "| Requests/day | " + " | ".join(A["modes"]) + " | Fee revenue / month (FJD, assumed mix) |",
              "|---|" + "---|" * (len(A["modes"]) + 1)]
        for vol in A["volumes_per_day"]:
            cells = [m(next((r["api_cost_per_month_usd"] for r in P["rows"] if r["mode"] == md and r["pricing"] == key
                             and r["requests_per_day"] == vol), None)) for md in A["modes"]]
            L.append(f"| {vol:,} | " + " | ".join(cells) + f" | FJD {P['fee_revenue_fjd_per_month_by_volume'][vol]:,.2f} |")
    b = A["business"]
    L += ["", "## Customer-based scenario (illustrative)", "",
          f"{b['active_customers']:,} active of {b['registered_customers']:,} registered customers; {100 * b['assistant_adoption_share']:.0f}% use "
          f"the assistant {b['requests_per_adopter_per_day']} times a day → about **{P['customer_based_volume_per_day']:,.0f} requests/day** "
          "(read the nearest row above).", "",
          "## Reading these numbers", "",
          "- API cost is only the LLM bill. Hosting, classifier inference (Goldfish needs a GPU or a slow CPU tier), database, "
          "monitoring, security and support are separate: " + "; ".join(A["other_costs_not_quantified"]) + ".",
          "- Balance and history enquiries earn no fee but still cost money in the always-LLM modes; the selective mode answers "
          "the simple ones without an LLM.",
          "- Fee revenue assumes a share of requests becomes a completed FJD "
          f"{b['transfer_fee_fjd']} transfer; it is not profit, and FJD vs USD needs a verified exchange rate (`usd_to_fjd`: {b['usd_to_fjd']}).",
          "- Parley's Llama 4 Maverick is free to students; its row is a hypothetical list-price cost. OpenAI rows stay unavailable until "
          "verified rates are added to `config/model_pricing.json`, and would apply OpenAI rates to tokens measured on another model (an estimate)."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
