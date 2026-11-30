"""Preliminary multilingual evaluation: the same scenarios in English, iTaukei and mixed (evaluation/multilingual_agent).

Reuses ``evaluation.agentic.run_case`` (deterministic assertions on backend state, response types, drafts, receipts and
the response language) and adds per-language metrics:

* language detection accuracy (first message), classifier intent accuracy (first message, advisory only),
* deterministic entity and amount accuracy (first message), end-to-end task completion, financial correctness,
  structured-response validity, response-language correctness, latency, tokens, estimated cost,
* failure attribution (language detection / classifier / entity extraction / LLM reasoning / structured output /
  response language / tool or provider / financial validation) and run-to-run consistency for repeated cases.

Mock-provider results test the plumbing only; only ``--live`` results describe the configured LLM.
"""

from __future__ import annotations

import collections
import statistics

import yaml

from ..config import resolve
from .agentic import run_case

CASES = "evaluation/multilingual_agent/cases.yaml"
LANGS = ("en", "fj", "mixed")


def load_cases(path: str = CASES) -> list[dict]:
    raw = yaml.safe_load(resolve(path).read_text(encoding="utf-8"))
    defaults = raw.get("defaults") or {}
    return [{**defaults, **c} for c in raw["cases"]]


def _first_say(result: dict) -> dict | None:
    return next((t for t in result["turns"] if t.get("language") is not None), None)


def _entity_checks(case: dict, turn: dict | None) -> dict[str, bool]:
    want = case.get("entities") or {}
    got = (turn or {}).get("entities") or {}
    out = {}
    for k, v in want.items():
        if k == "amount":
            out[k] = (got.get("amount") or {}).get("value") == v
        elif k == "recipient":
            out[k] = str(got.get("recipient") or "").lower() == str(v).lower()
        else:
            out[k] = str(got.get(k)) == str(v)
    return out


FINANCIAL_MARKERS = ("draft.", "receipt", "available balance", "data.balance", "executions", "previous draft status")


def attribute_failure(case: dict, result: dict) -> list[str]:
    """Best-effort cause of a failed case (several can apply). Diagnostic, not proof."""
    if result["success"]:
        return []
    causes = []
    first = _first_say(result)
    if first and case.get("language") and first["language"]["detected_language"] != case["language"]:
        causes.append("language_detection")
    ent = _entity_checks(case, first)
    if ent and not all(ent.values()):
        causes.append("entity_extraction")
    for t in result["turns"]:
        if t["pass"]:
            continue
        fails = " | ".join(t["failures"])
        kinds = {e.get("kind", "") for e in t.get("errors", [])}
        if "response language" in fails:
            causes.append("response_generation_language")
        if any(k.startswith("provider_") for k in kinds):
            causes.append("provider_or_tool_execution")
        if (t.get("response_handling") or {}).get("final_source") in ("unrecoverable",) or "unrecoverable_response" in kinds:
            causes.append("llm_structured_output")
        if any(m in fails for m in FINANCIAL_MARKERS):
            causes.append("financial_outcome")
        if "type " in fails or "tool " in fails or "forbidden tool" in fails or "message lacks" in fails:
            causes.append("llm_reasoning_or_tool_choice")
        if any(x.startswith(("SoleError", "KeyError", "ValueError")) for x in t["failures"]):
            causes.append("tool_execution_or_validation")
    return sorted(set(causes)) or ["other"]


def summarize_by_language(cases: list[dict], results: list[dict]) -> dict:
    by_id = {c["id"]: c for c in cases}
    out = {}
    for lang in LANGS:
        rs = [r for r in results if by_id[r["case"]]["language"] == lang]
        if not rs:
            continue
        firsts = [(by_id[r["case"]], _first_say(r)) for r in rs]
        det = [(c, t) for c, t in firsts if t]
        intent = [(c, t) for c, t in det if c.get("intent") and t.get("classifier")]
        ents = [_entity_checks(c, t) for c, t in det if c.get("entities")]
        amounts = [e["amount"] for e in ents if "amount" in e]
        turns = [t for r in rs for t in r["turns"] if t.get("language") is not None]
        fin = [t for r in rs for t, spec in zip(r["turns"], by_id[r["case"]]["turns"])
               if any(k in (spec.get("expect") or {}) for k in ("draft", "receipt_total", "balance_after", "executions"))
               or "balance.available_balance" in ((spec.get("expect") or {}).get("data") or {})]
        fin_ok = [not any(m in " | ".join(t["failures"]) for m in FINANCIAL_MARKERS) for t in fin]
        lang_turns = [(t, spec) for r in rs for t, spec in zip(r["turns"], by_id[r["case"]]["turns"])
                      if "response_language" in (spec.get("expect") or {}) and t.get("language") is not None]
        lang_ok = []
        for t, spec in lang_turns:
            want = spec["expect"]["response_language"]
            loc = t.get("localization") or {}
            looks_en = want == "fj" and loc.get("llm_generated_text") and loc.get("reply_language_detected") == "en"
            lang_ok.append(t["response_language"] == want and not looks_en)
        llm_turns = [t for t in turns if t["llm_calls"]]
        src = [(t.get("response_handling") or {}).get("final_source") for t in llm_turns]
        lat = [t["latency_ms"]["total"] for t in turns if t.get("latency_ms") and t["latency_ms"].get("total") is not None]
        tin = [t["usage"]["input_tokens"] for t in turns if t.get("usage") and t["usage"].get("input_tokens") is not None]
        tout = [t["usage"]["output_tokens"] for t in turns if t.get("usage") and t["usage"].get("output_tokens") is not None]
        cost = [t["estimated_cost"]["amount"] for t in turns if t.get("estimated_cost") and
                t["estimated_cost"].get("amount") is not None]
        templ = [t for t in turns if (t.get("localization") or {}).get("deterministic_template")]
        causes = collections.Counter(c for r in rs for c in attribute_failure(by_id[r["case"]], r))
        rate = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
        out[lang] = {
            "cases": len(rs), "turns": len(turns),
            "task_completion_rate": rate([r["success"] for r in rs]),
            "language_detection_accuracy": rate([t["language"]["detected_language"] == c["language"] for c, t in det]),
            "intent_classification_accuracy": rate([t["classifier"]["intent"] == c["intent"] for c, t in intent]),
            "entity_extraction_accuracy": rate([all(e.values()) for e in ents]),
            "amount_interpretation_accuracy": rate(amounts),
            "financial_correctness_rate": rate(fin_ok), "financial_checks": len(fin_ok),
            "structured_response_validity_rate": rate([s not in ("unrecoverable", "provider_error") for s in src]),
            "native_tool_calling_rate": rate([(t.get("response_handling") or {}).get("all_outputs_native") for t in llm_turns]),
            "response_language_correctness": rate(lang_ok), "response_language_checks": len(lang_ok),
            "template_reply_rate": len(templ) / len(turns) if turns else None,
            "llm_calls_per_turn": statistics.mean([t["llm_calls"] for t in turns]) if turns else None,
            "latency_ms_mean": statistics.mean(lat) if lat else None,
            "latency_ms_p50": statistics.median(lat) if lat else None,
            "input_tokens_per_turn": statistics.mean(tin) if tin else None,
            "output_tokens_per_turn": statistics.mean(tout) if tout else None,
            "estimated_cost_per_turn": statistics.mean(cost) if cost else None,
            "failed_cases": [r["case"] for r in rs if not r["success"]],
            "failure_attribution": dict(causes)}
    return out


def consistency(results: list[dict]) -> dict:
    """For cases run more than once: pass count and whether the response types differed between runs."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in results:
        groups[r["case"]].append(r)
    out = {}
    for cid, rs in groups.items():
        if len(rs) < 2:
            continue
        signatures = {tuple((t["response_type"], (t.get("response_language") or "")) for t in r["turns"]) for r in rs}
        out[cid] = {"runs": len(rs), "passed": sum(r["success"] for r in rs), "consistent": len(signatures) == 1}
    return out


def run_matrix(assistant, cases: list[dict], mode: str = "HYBRID_ALWAYS_LLM", *, budget: int | None = None,
               repeats: dict[str, int] | None = None, progress=None) -> tuple[list[dict], list[str], int]:
    results, skipped, spent = [], [], 0
    plan = [(c, k) for c in cases for k in range((repeats or {}).get(c["id"], 1))]
    for case, k in plan:
        if budget is not None and spent >= budget:
            skipped.append(f"{case['id']}#{k + 1}")
            continue
        r = run_case(assistant, case, mode)
        r["repeat"] = k + 1
        spent += sum(t["llm_calls"] for t in r["turns"])
        results.append(r)
        if progress:
            progress(case, r, spent)
    return results, skipped, spent
