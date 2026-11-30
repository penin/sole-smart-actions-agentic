"""Probe the configured LLM's own Fijian (iTaukei) and mixed-language understanding, WITHOUT our normalisation hints.

    python -m scripts.probe_llm_fijian                 # live: about 27 short calls to the configured provider
    python -m scripts.probe_llm_fijian --repeat 2      # repeat each extraction to see run-to-run variation

Part 1 (extraction): each request is sent alone with a fixed JSON-extraction instruction; the reply is compared with
hand-written expectations (intent family, amount, recipient, biller, transaction count, remaining balance).
Part 2 (generation): the model is asked to say a few fixed English banking sentences in iTaukei. Numbers and names are
checked automatically; whether the iTaukei is natural can only be judged by a fluent speaker (saved for review).

Results go to results/multilingual_agent/llm_fijian_probe.json. This measures the LLM alone; the application does not
rely on it for amounts (see sole_smart_actions.multilingual.entities).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

from sole_smart_actions.agent.providers import LLMRequest, Message, ProviderError, make_provider
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.config import resolve
from sole_smart_actions.monitoring import estimate_cost

# (language, text, expected). Expected keys absent = not checked. Amounts are strings with 2 decimals.
CASES = [
    ("fj", "E vica na ilavo e tiko ena noqu akaude?", {"intent": "CHECK_BALANCE"}),
    ("fj", "Au via vakauta e $50 vei Jone.", {"intent": "TRANSFER_MONEY", "amount": "50.00", "recipient": "jone"}),
    ("fj", "Au via vakauta e lima na dola vei Mere.", {"intent": "TRANSFER_MONEY", "amount": "5.00", "recipient": "mere"}),
    ("fj", "Au via sauma na noqu bili ni livaliva.", {"intent": "BILL_PAY", "biller": "electricity"}),
    ("fj", "Vakaraitaka vei au na noqu veisausaumi.", {"intent": "VIEW_TRANSACTIONS"}),
    ("fj", "Vakauta e ruasagavulu na dola vei Sera", {"intent": "TRANSFER_MONEY", "amount": "20.00", "recipient": "sera"}),
    ("fj", "Au via vakauta e dua na drau na dola vei Peni", {"intent": "TRANSFER_MONEY", "amount": "100.00", "recipient": "peni"}),
    ("fj", "Vakauta e limasagavulu na dola vei Jone Ratu", {"intent": "TRANSFER_MONEY", "amount": "50.00", "recipient": "jone ratu"}),
    ("fj", "E rawa niu sauma na noqu bili ni EFL ka vo tiko e $1000?", {"intent": "BILL_PAY", "biller": "efl", "remaining_balance": "1000.00"}),
    ("fj", "Vakaraitaka na noqu veisausaumi ena vula qo", {"intent": "VIEW_TRANSACTIONS", "period": "this month"}),
    ("fj", "Vakauta e tini ka lima na dola vei Mere", {"intent": "TRANSFER_MONEY", "amount": "15.00", "recipient": "mere"}),
    ("fj", "Vakauta e rua na drau ka limasagavulu na dola vei Jone", {"intent": "TRANSFER_MONEY", "amount": "250.00", "recipient": "jone"}),
    ("mixed", "Au via check taka na noqu balance.", {"intent": "CHECK_BALANCE"}),
    ("mixed", "Au via send taka e $50 vei Jone.", {"intent": "TRANSFER_MONEY", "amount": "50.00", "recipient": "jone"}),
    ("mixed", "Au via pay taka na noqu EFL bill.", {"intent": "BILL_PAY", "biller": "efl"}),
    ("mixed", "Show taka vei au na noqu last five transactions.", {"intent": "VIEW_TRANSACTIONS", "count": 5}),
    ("mixed", "Au via transfer taka e lima na dola vei Jone.", {"intent": "TRANSFER_MONEY", "amount": "5.00", "recipient": "jone"}),
    ("mixed", "Kerekere transfer e ruasagavulu na dollars vei Mere", {"intent": "TRANSFER_MONEY", "amount": "20.00", "recipient": "mere"}),
    ("mixed", "Send taka mada e tini na doller vei Sera", {"intent": "TRANSFER_MONEY", "amount": "10.00", "recipient": "sera"}),
    ("mixed", "Au via send taka e limasagavulu na dola vei Peni", {"intent": "TRANSFER_MONEY", "amount": "50.00", "recipient": "peni"}),
    ("mixed", "Au via withdraw taka e dua na drau na doller", {"intent": "WITHDRAW_MONEY", "amount": "100.00"}),
    ("mixed", "Au via vakauta e twenty dollars vei Mere", {"intent": "TRANSFER_MONEY", "amount": "20.00", "recipient": "mere"}),
    ("en", "Send $50 to Jone", {"intent": "TRANSFER_MONEY", "amount": "50.00", "recipient": "jone"}),
    ("en", "Show my last five transactions", {"intent": "VIEW_TRANSACTIONS", "count": 5}),
]
GENERATION = [
    ("balance", "Your available balance is FJD 1,250.75.", ["1,250.75"], []),
    ("contact_selection", "I found two contacts named Jone. Which one would you like to send $50 to?", ["50"], ["Jone"]),
    ("insufficient_funds", "Your available balance is not enough to send FJD 2,000.00 plus the FJD 0.25 fee.",
     ["2,000.00", "0.25"], []),
    ("transfer_review", "Please review the transfer of FJD 20.00 to Jone Ratu (fee FJD 0.25, total FJD 20.25) and confirm "
                        "on the secure screen.", ["20.00", "0.25", "20.25"], ["Jone Ratu"]),
]
SYSTEM = ("You read customer requests for Sole, a Fiji digital wallet. Requests may be in English, Fijian (iTaukei) or a "
          "mix of both. Return ONLY one JSON object, no other text, with these keys: "
          '"intent" (one of CHECK_BALANCE, TRANSFER_MONEY, BILL_PAY, VIEW_TRANSACTIONS, WITHDRAW_MONEY, OTHER), '
          '"amount" (money amount as a number string with 2 decimals, or null), "recipient" (person name or null), '
          '"biller" (biller name or bill type in English, or null), "period" (time period in English, or null), '
          '"count" (number of transactions requested, integer or null), '
          '"remaining_balance" (balance the customer wants left, 2-decimal string or null), '
          '"english_translation" (the request translated to English).')
GEN_SYSTEM = ("Translate the message into natural Fijian (iTaukei) as a friendly digital-wallet assistant would say it. "
              "Keep numbers, currency codes and names exactly as written. Return only the translation.")


def _norm_amount(v):
    if v in (None, "", "null"):
        return None
    try:
        return f"{float(str(v).replace(',', '').replace('$', '').replace('FJD', '').strip()):.2f}"
    except ValueError:
        return str(v)


def _json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _check(expected: dict, got: dict | None) -> dict:
    if got is None:
        return {k: False for k in expected} | {"valid_json": False}
    out = {"valid_json": True}
    for k, want in expected.items():
        v = got.get(k)
        if k in ("amount", "remaining_balance"):
            out[k] = _norm_amount(v) == want
        elif k == "count":
            try:
                out[k] = int(v) == want
            except (TypeError, ValueError):
                out[k] = False
        elif k in ("recipient", "biller", "period"):
            out[k] = isinstance(v, str) and want in v.lower()
        else:
            out[k] = v == want
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", default="results/multilingual_agent/llm_fijian_probe.json")
    args = ap.parse_args(argv)
    s = Settings.from_env()
    if s.provider == "mock":
        print("LLM_PROVIDER is mock: this probe needs a real provider.")
        return 1
    provider = make_provider(s)
    rows, gen_rows, usage_in, usage_out, cost = [], [], 0, 0, 0.0
    for rep in range(args.repeat):
        for lang, text, expected in CASES:
            req = LLMRequest(system=SYSTEM, messages=[Message("user", text)], tools=[], max_output_tokens=250)
            t = time.perf_counter()
            try:
                r = provider.complete(req)
            except ProviderError as exc:
                rows.append({"language": lang, "text": text, "error": f"{exc.kind}: {exc.message}"})
                continue
            got = _json(r.text)
            checks = _check(expected, got)
            usage_in += r.usage.input_tokens or 0
            usage_out += r.usage.output_tokens or 0
            c = estimate_cost(r.usage.to_dict(), r.provider, r.model).to_dict()
            cost += c["amount"] or 0.0
            rows.append({"repeat": rep + 1, "language": lang, "text": text, "expected": expected, "reply": got,
                         "raw": None if got else (r.text or "")[:300], "checks": checks,
                         "all_correct": all(checks.values()), "latency_ms": round((time.perf_counter() - t) * 1000)})
            mark = "OK " if rows[-1]["all_correct"] else "ERR"
            print(f"[{mark}] {lang:5} {text[:58]:58} -> " + json.dumps({k: (got or {}).get(k) for k in expected}))
    for key, english, numbers, names in GENERATION:
        r = provider.complete(LLMRequest(system=GEN_SYSTEM, messages=[Message("user", english)], tools=[],
                                         max_output_tokens=200))
        out = (r.text or "").strip()
        usage_in += r.usage.input_tokens or 0
        usage_out += r.usage.output_tokens or 0
        gen_rows.append({"key": key, "english": english, "llm_fijian": out,
                         "numbers_kept": all(n in out for n in numbers), "names_kept": all(n in out for n in names),
                         "fluent_speaker_review": "PENDING"})
        print(f"[gen] {key}: {out}")

    def rate(lang, field=None):
        sel = [r for r in rows if r.get("language") == lang and "checks" in r]
        if field:
            sel = [r for r in sel if field in r["checks"]]
            return f"{sum(r['checks'][field] for r in sel)}/{len(sel)}" if sel else "n/a"
        return f"{sum(r['all_correct'] for r in sel)}/{len(sel)}"

    summary = {lang: {"all_fields_correct": rate(lang), **{f: rate(lang, f) for f in
                      ("valid_json", "intent", "amount", "recipient", "biller", "count", "remaining_balance", "period")}}
               for lang in ("fj", "mixed", "en")}
    report = {"provider": provider.describe(), "repeats": args.repeat, "summary": summary,
              "tokens": {"input": usage_in, "output": usage_out}, "estimated_cost_usd": round(cost, 6),
              "note": "LLM alone, no deterministic normalisation hints. Generation quality needs fluent-speaker review.",
              "extraction": rows, "generation": gen_rows}
    path = resolve(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"tokens in {usage_in} out {usage_out}; estimated cost USD {cost:.6f}; saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
