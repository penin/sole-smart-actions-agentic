"""Comparative evaluation of the support retrieval modes (TF-IDF, semantic embeddings, hybrid) on the SAME data.

No LLM is used (mock provider for the multi-turn conversations), so this costs nothing and is reproducible.

Data (evaluation/support/):
  retrieval/retrieval_test.jsonl        held-out paraphrases (30) + unsupported questions (10), written before the
                                        synonym dictionary
  support_eval_test.jsonl               the existing held-out set: direct, paraphrase, spelling, iTaukei, mixed and
                                        unsupported single-turn items are reused here
  retrieval/conversations_test.jsonl    14 multi-turn conversations (topic switches, follow-ups, support -> action)
  retrieval/retrieval_validation.jsonl  development / threshold-tuning set (includes the examples reported in testing)
  support_eval_tune.jsonl               the earlier tuning split (also validation)

Usage:
  python scripts/compare_retrieval.py                       # all available modes on the test data
  python scripts/compare_retrieval.py --modes tfidf --label before
  python scripts/compare_retrieval.py --tune                # threshold sweep per mode on the VALIDATION data only

Metrics are measured, never estimated. Ranking metrics (top-1, Recall@3, MRR) use the full ranking of all records
(any status); answer / rejection metrics use the real decision (eligibility, thresholds, escalation rules).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EVAL = ROOT / "evaluation" / "support"
OUT = ROOT / "results" / "support" / "retrieval_comparison"
SINGLE_TURN_CATEGORIES = {"direct", "paraphrase", "spelling", "fijian", "mixed", "unsupported"}


def jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return None


def setup(tmp: Path):
    from sole_smart_actions.agent.settings import Settings
    from sole_smart_actions.execution import SoleAssistant
    from sole_smart_actions.support import KnowledgeBaseService, SupportService, SupportSettings
    base = SupportSettings.load()
    src = Path(base.kb_path) if Path(base.kb_path).is_absolute() else ROOT / base.kb_path
    kind = "private"
    if not src.exists():
        src, kind = ROOT / base.fallback_path, "public_demo"
    shutil.copy(src, tmp / "kb.json")
    env = {**os.environ, "SUPPORT_KB_PATH": str(tmp / "kb.json"), "SUPPORT_RUNTIME_DIR": str(tmp / "rt"),
           "SUPPORT_ACADEMIC_DEMO_MODE": "true", "APP_ENV": "development"}
    env.pop("SUPPORT_RETRIEVAL_MODE", None)
    env.pop("SUPPORT_RETRIEVAL_THRESHOLD", None)
    sup = SupportService(KnowledgeBaseService(SupportSettings.load(env=env)))
    a = SoleAssistant(Settings(provider="mock"), support=sup)
    return sup, a, {"knowledge_base": kind, "version": sup.kb.snapshot.version, "records": len(sup.kb.snapshot.records)}


def modes_available(sup) -> list[str]:
    return list(getattr(sup, "available_modes", lambda: ["tfidf"])())


def set_mode(sup, mode: str) -> None:
    if hasattr(sup, "set_retrieval_mode"):
        sup.set_retrieval_mode(mode)
    elif mode != "tfidf":
        raise SystemExit(f"mode {mode} is not available in this version of the code")


def full_ranking(sup, query: str) -> list[str]:
    if hasattr(sup, "rank_ids"):
        return sup.rank_ids(query)
    return [s.doc_id for s in sup.kb.snapshot.retriever.search(query)]


def rank_of(ranking: list[str], expected: list[str]) -> int | None:
    for i, fid in enumerate(ranking, 1):
        if fid in expected:
            return i
    return None


def single_turn_items() -> list[dict]:
    items = []
    for r in jl(EVAL / "retrieval" / "retrieval_test.jsonl"):
        items.append({**r, "source": "retrieval_test"})
    for r in jl(EVAL / "support_eval_test.jsonl"):
        if r["category"] in SINGLE_TURN_CATEGORIES and not r.get("previous_turns"):
            items.append({"id": r["id"], "kind": r["category"], "language": r["language"], "question": r["question"],
                          "expected_faq_ids": r["expected_faq_ids"], "expected_behavior": r["expected_behavior"],
                          "source": "support_eval_test"})
    return items


def validation_items() -> list[dict]:
    items = [{**r, "source": "retrieval_validation"} for r in jl(EVAL / "retrieval" / "retrieval_validation.jsonl")]
    bil = EVAL / "bilingual" / "bilingual_validation.jsonl"
    if bil.exists():                                   # iTaukei / mixed validation (drafts, pending review)
        items += [{**r, "source": "bilingual_validation"} for r in jl(bil)]
    for r in jl(EVAL / "support_eval_tune.jsonl"):
        if r["category"] in ("paraphrase", "unsupported"):
            items.append({"id": r["id"], "kind": r["category"], "language": r["language"], "question": r["question"],
                          "expected_faq_ids": r["expected_faq_ids"], "expected_behavior": r["expected_behavior"],
                          "source": "support_eval_tune"})
    return items


def eval_single(sup, item: dict) -> dict:
    lang = item.get("language") if item.get("language") in ("en", "fj", "mixed") else None
    res = sup.lookup(item["question"], language=lang, allow_llm_translation=False)
    ranking = full_ranking(sup, res.retrieval_query)
    exp = item["expected_faq_ids"]
    rk = rank_of(ranking, exp) if exp else None
    top = res.hits[0].faq_id if res.hits else None
    if item["expected_behavior"] == "answer":
        correct = res.decision == "answer" and top in exp
    else:
        correct = res.decision == "escalate"
    return {"id": item["id"], "source": item["source"], "kind": item["kind"], "language": item.get("language", "en"),
            "question": item["question"], "expected": "|".join(exp), "expected_behavior": item["expected_behavior"],
            "decision": res.decision, "reason": res.reason, "answered_faq": top, "rank": rk,
            "top_candidate": res.candidates[0].faq_id if res.candidates else None,
            "top_score": res.candidates[0].score if res.candidates else None, "correct": correct,
            "retrieval_query": res.retrieval_query, "latency_ms": res.latency_ms}


def eval_conversation(a, conv: dict) -> list[dict]:
    rows, cid = [], None
    drafts0 = len(a.bank.drafts)
    for i, t in enumerate(conv["turns"]):
        out = a.handle("CUST-001", t["question"], conversation_id=cid)
        cid = out["conversation_id"]
        r, tr = out["response"], out["trace"]
        sup = (r.get("data") or {}).get("support") or {}
        ts = tr.get("support") or {}
        lk = (ts.get("lookups") or [{}])[0]
        res = lk.get("resolution") or {}
        faq = (sup.get("faq_ids") or [None])[0]
        if t["expected_behavior"] == "action":
            correct = not r["type"].startswith("SUPPORT") and (ts.get("gate") or {}).get("kind") in ("action", None, "none")
        elif t["expected_behavior"] == "answer":
            correct = r["type"] == "SUPPORT_ANSWER" and faq in t["expected_faq_ids"]
        else:
            correct = r["type"] == "SUPPORT_ESCALATION"
        rows.append({"conversation": conv["id"], "turn": i + 1, "turn_type": t["turn_type"], "question": t["question"],
                     "expected": "|".join(t["expected_faq_ids"]), "response_type": r["type"], "answered_faq": faq,
                     "resolution": res.get("kind"), "resolved_query": res.get("resolved_query"),
                     "retrieval_query": lk.get("retrieval_query"), "correct": correct})
    rows[-1]["drafts_created"] = len(a.bank.drafts) - drafts0
    return rows


def pct(n, d):
    return round(100.0 * n / d, 1) if d else None


def summarize(rows: list[dict], conv_rows: list[dict], meta: dict) -> dict:
    ans = [r for r in rows if r["expected_behavior"] == "answer"]
    uns = [r for r in rows if r["kind"] == "unsupported"]
    para = [r for r in ans if r["kind"] == "paraphrase"]
    ranks = [r["rank"] for r in rows if r["expected"]]          # every item with an expected record (any status)
    lat = [r["latency_ms"] for r in rows]
    by_lang = {}
    for lang in sorted({r["language"] for r in rows}):
        sub = [r for r in rows if r["language"] == lang]
        sub_ans = [r for r in sub if r["expected_behavior"] == "answer"]
        by_lang[lang] = {"items": len(sub), "decision_accuracy": pct(sum(r["correct"] for r in sub), len(sub)),
                         "top1": pct(sum(r["rank"] == 1 for r in sub_ans), len(sub_ans))}
    ind = [r for r in conv_rows if r["turn_type"] == "independent"]
    fol = [r for r in conv_rows if r["turn_type"] == "follow_up"]
    act = [r for r in conv_rows if r["turn_type"] == "action"]
    return {
        **meta,
        "single_turn_items": len(rows), "answerable": len(ans), "unsupported": len(uns),
        "top1_accuracy": pct(sum(x == 1 for x in ranks), len(ranks)),
        "recall_at_3": pct(sum(x is not None and x <= 3 for x in ranks), len(ranks)),
        "mrr": round(sum(1 / x for x in ranks if x) / len(ranks), 3) if ranks else None,
        "answer_accuracy": pct(sum(r["correct"] for r in ans), len(ans)),
        "paraphrase_answer_accuracy": pct(sum(r["correct"] for r in para), len(para)),
        "paraphrase_top1": pct(sum(r["rank"] == 1 for r in para), len(para)),
        "unsupported_rejection_rate": pct(sum(r["correct"] for r in uns), len(uns)),
        "context_switching_accuracy": pct(sum(r["correct"] for r in ind), len(ind)),
        "follow_up_resolution_accuracy": pct(sum(r["correct"] for r in fol), len(fol)),
        "support_vs_action_accuracy": pct(sum(r["correct"] for r in act), len(act)),
        "conversation_turns": {"independent": len(ind), "follow_up": len(fol), "action": len(act)},
        "retrieval_latency_ms": {"mean": round(statistics.mean(lat), 2) if lat else None,
                                 "p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2) if lat else None},
        "by_language": by_lang,
        "by_source": {src: {"items": len([r for r in rows if r["source"] == src]),
                            "answerable_correct": f"{sum(r['correct'] for r in rows if r['source'] == src and r['expected_behavior'] == 'answer')}"
                                                  f"/{sum(1 for r in rows if r['source'] == src and r['expected_behavior'] == 'answer')}",
                            "unsupported_rejected": f"{sum(r['correct'] for r in rows if r['source'] == src and r['kind'] == 'unsupported')}"
                                                    f"/{sum(1 for r in rows if r['source'] == src and r['kind'] == 'unsupported')}",
                            "top1": pct(sum(r["rank"] == 1 for r in rows if r["source"] == src and r["expected"]),
                                        sum(1 for r in rows if r["source"] == src and r["expected"]))}
                      for src in sorted({r["source"] for r in rows})},
    }


def run_mode(sup, a, mode: str) -> tuple[dict, list, list]:
    gc.collect()
    before = rss_mb()
    t0 = time.perf_counter()
    set_mode(sup, mode)
    if hasattr(sup, "warm_up"):
        sup.warm_up()
    warm_ms = (time.perf_counter() - t0) * 1000
    after = rss_mb()
    info = sup.retrieval_info() if hasattr(sup, "retrieval_info") else {"mode": "tfidf"}
    sup.cache.clear()
    if hasattr(sup, "_embedding_model"):                 # no query-embedding reuse between modes (fair latency)
        getattr(sup._embedding_model(), "_qcache", {}).clear()
    rows = [eval_single(sup, it) for it in single_turn_items()]
    conv_rows = []
    for c in jl(EVAL / "retrieval" / "conversations_test.jsonl"):
        conv_rows += eval_conversation(a, c)
    meta = {"mode": mode, "threshold": sup.threshold, "warm_up_ms": round(warm_ms, 1),
            "model_load_ms": (info.get("embedding_model") or {}).get("load_ms"),
            "index_build_ms": info.get("index_build_ms"),
            "memory_rss_increase_mb": round(after - before, 1) if before is not None and after is not None else None,
            "embedding_index": info.get("embedding_index"), "retrieval_info": info}
    return summarize(rows, conv_rows, meta), rows, conv_rows


def tune(sup, modes: list[str]) -> dict:
    """Sweep each mode's relevance threshold on the VALIDATION data; choose the midpoint of the best plateau of
    balanced accuracy (mean of answer accuracy on answerable items and rejection rate on unsupported items)."""
    import numpy as np
    items = validation_items()
    out = {}
    for mode in modes:
        set_mode(sup, mode)
        if hasattr(sup, "warm_up"):
            sup.warm_up()
        lo, hi, step = sup.threshold_range() if hasattr(sup, "threshold_range") else (0.10, 0.40, 0.01)
        sweep = []
        for thr in np.arange(lo, hi + 1e-9, step):
            sup.runtime_threshold = round(float(thr), 4)
            rows = [eval_single(sup, it) for it in items]
            ans = [r for r in rows if r["expected_behavior"] == "answer"]
            uns = [r for r in rows if r["kind"] == "unsupported"]
            acc_a = sum(r["correct"] for r in ans) / len(ans)
            acc_u = sum(r["correct"] for r in uns) / len(uns)
            sweep.append({"threshold": round(float(thr), 4), "answer_accuracy": round(acc_a, 3),
                          "unsupported_rejection": round(acc_u, 3), "balanced": round((acc_a + acc_u) / 2, 3)})
        sup.runtime_threshold = None
        best = max(s["balanced"] for s in sweep)
        plateau = [s["threshold"] for s in sweep if s["balanced"] == best]
        # longest contiguous run of best thresholds
        runs, cur = [], [plateau[0]]
        for x in plateau[1:]:
            if abs(x - cur[-1] - step) < 1e-6:
                cur.append(x)
            else:
                runs.append(cur)
                cur = [x]
        runs.append(cur)
        run = max(runs, key=len)
        chosen = round(run[len(run) // 2], 3)
        out[mode] = {"chosen_threshold": chosen, "best_balanced_accuracy": best, "plateau": [run[0], run[-1]],
                     "validation_items": len(items), "sweep": sweep}
        print(f"{mode}: threshold {chosen} (balanced {best}, plateau {run[0]}-{run[-1]})")
    return out


def markdown(reps: list[dict], label: str) -> str:
    keys = [("top1_accuracy", "Top-1 retrieval accuracy (%)"), ("recall_at_3", "Recall@3 (%)"), ("mrr", "MRR"),
            ("answer_accuracy", "Answer decision accuracy, answerable items (%)"),
            ("paraphrase_top1", "Paraphrase top-1 (%)"), ("paraphrase_answer_accuracy", "Paraphrase answer accuracy (%)"),
            ("unsupported_rejection_rate", "Unsupported-question rejection (%)"),
            ("context_switching_accuracy", "Context-switching accuracy (%)"),
            ("follow_up_resolution_accuracy", "Follow-up resolution accuracy (%)"),
            ("support_vs_action_accuracy", "Support -> action turns correct (%)"), ("threshold", "Relevance threshold")]
    lines = [f"# Support retrieval comparison ({label})", "",
             f"Knowledge base: {reps[0]['knowledge_base']} ({reps[0]['records']} records, version {reps[0]['version']}), "
             "academic demonstration mode, no LLM (mock provider for conversations).", "",
             f"Single-turn items: {reps[0]['single_turn_items']} ({reps[0]['answerable']} answerable, "
             f"{reps[0]['unsupported']} unsupported). Conversation turns: {reps[0]['conversation_turns']}.", "",
             "| Metric | " + " | ".join(r["mode"] for r in reps) + " |", "|---|" + "---|" * len(reps)]
    for k, name in keys:
        lines.append(f"| {name} | " + " | ".join(str(r.get(k)) for r in reps) + " |")
    lines.append("| Mean retrieval latency (ms) | " + " | ".join(str(r["retrieval_latency_ms"]["mean"]) for r in reps) + " |")
    lines.append("| p95 retrieval latency (ms) | " + " | ".join(str(r["retrieval_latency_ms"]["p95"]) for r in reps) + " |")
    lines.append("| Model loading time (ms) | " + " | ".join(str(r.get("model_load_ms")) for r in reps) + " |")
    lines.append("| Mode warm-up incl. index build (ms) | " + " | ".join(str(r.get("warm_up_ms")) for r in reps) + " |")
    lines.append("| Process memory increase (MB) | " + " | ".join(str(r.get("memory_rss_increase_mb")) for r in reps) + " |")
    lines += ["", "## By data source", "", "| Source | " + " | ".join(r["mode"] for r in reps) + " |",
              "|---|" + "---|" * len(reps)]
    for src in reps[0]["by_source"]:
        lines.append(f"| {src} answerable correct | " + " | ".join(r["by_source"][src]["answerable_correct"] for r in reps) + " |")
        lines.append(f"| {src} unsupported rejected | " + " | ".join(r["by_source"][src]["unsupported_rejected"] for r in reps) + " |")
        lines.append(f"| {src} top-1 (%) | " + " | ".join(str(r["by_source"][src]["top1"]) for r in reps) + " |")
    lines += ["", "retrieval_test = new held-out set written before the terminology file; support_eval_test = the earlier "
              "held-out set (seen during earlier development, so no longer strictly held out).",
              "", "## By language (single-turn decision accuracy / top-1)", "",
              "| Language | " + " | ".join(r["mode"] for r in reps) + " |", "|---|" + "---|" * len(reps)]
    for lang in reps[0]["by_language"]:
        lines.append(f"| {lang} (n={reps[0]['by_language'][lang]['items']}) | " + " | ".join(
            f"{r['by_language'][lang]['decision_accuracy']} / {r['by_language'][lang]['top1']}" for r in reps) + " |")
    lines += ["", "iTaukei and mixed items were written by the development team and are pending fluent-speaker review; "
              "these numbers do not show that Fijian retrieval is accurate.",
              "Memory is the increase in the process's resident memory when the mode was first switched on (the "
              "embedding model is loaded once and shared by the semantic and hybrid modes)."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modes", default="all", help="comma-separated: tfidf,semantic,hybrid (default: all available)")
    ap.add_argument("--label", default="after")
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        sup, a, meta = setup(Path(tmp))
        modes = modes_available(sup) if args.modes == "all" else args.modes.split(",")
        out = OUT / args.label
        out.mkdir(parents=True, exist_ok=True)
        if args.tune:
            res = tune(sup, modes)
            (out / "threshold_tuning.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            print("written", out / "threshold_tuning.json")
            return 0
        reps, all_rows, all_conv = [], [], []
        for m in modes:
            rep, rows, conv_rows = run_mode(sup, a, m)
            rep.update(meta)
            reps.append(rep)
            all_rows += [{"mode": m, **r} for r in rows]
            all_conv += [{"mode": m, **r} for r in conv_rows]
            print(json.dumps({k: rep[k] for k in ("mode", "top1_accuracy", "recall_at_3", "mrr", "answer_accuracy",
                                                   "paraphrase_answer_accuracy", "unsupported_rejection_rate",
                                                   "context_switching_accuracy", "follow_up_resolution_accuracy",
                                                   "retrieval_latency_ms", "model_load_ms", "memory_rss_increase_mb")}))
        (out / "report.json").write_text(json.dumps(reps, indent=2, default=str), encoding="utf-8")
        (out / "report.md").write_text(markdown(reps, args.label), encoding="utf-8")
        for name, data in (("per_item.csv", all_rows), ("conversations.csv", all_conv)):
            with (out / name).open("w", newline="", encoding="utf-8") as f:
                keys = list(dict.fromkeys(k for r in data for k in r))
                wr = csv.DictWriter(f, fieldnames=keys)
                wr.writeheader()
                wr.writerows(data)
        print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
