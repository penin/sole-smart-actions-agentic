"""Bilingual (English / iTaukei / mixed) support evaluation across the retrieval modes, end to end through the
assistant (language detection, classifier, support gate, context resolution, retrieval, prepared-answer selection).

    python scripts/evaluate_bilingual.py                 # all modes, mock provider (no LLM cost)
    python scripts/evaluate_bilingual.py --assess-models # semantic-only ranking with candidate embedding models

Data: evaluation/support/bilingual/ (drafts by the development team; iTaukei / mixed wording pending fluent-speaker
review). Reports: results/support/bilingual/. Token counts with the mock provider are ESTIMATES of the prompt the
real LLM would receive (the number of LLM calls is the real routing decision); latency excludes real LLM time.
"""

from __future__ import annotations

import argparse
import csv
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
DATA = ROOT / "evaluation" / "support" / "bilingual"
OUT = ROOT / "results" / "support" / "bilingual"
MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
          "intfloat/multilingual-e5-small"]


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def setup(tmp: Path, env_extra: dict | None = None):
    from sole_smart_actions.agent.settings import Settings
    from sole_smart_actions.execution import SoleAssistant
    from sole_smart_actions.support import KnowledgeBaseService, SupportService, SupportSettings
    base = SupportSettings.load()
    src = ROOT / base.kb_path
    if not src.exists():
        raise SystemExit("the bilingual evaluation needs the private knowledge base (knowledge_base/sole_faq.json)")
    shutil.copy(src, tmp / "kb.json")
    env = {**os.environ, "SUPPORT_KB_PATH": str(tmp / "kb.json"), "SUPPORT_RUNTIME_DIR": str(tmp / "rt"),
           "SUPPORT_ACADEMIC_DEMO_MODE": "true", "APP_ENV": "development", **(env_extra or {})}
    env.pop("SUPPORT_RETRIEVAL_MODE", None)
    sup = SupportService(KnowledgeBaseService(SupportSettings.load(env=env)))
    return sup, SoleAssistant(Settings(provider="mock"), support=sup)


def observe(o: dict) -> dict:
    r, t = o["response"], o["trace"]
    s = t.get("support") or {}
    lk = (s.get("lookups") or [{}])[0]
    ans = s.get("answer") or {}
    usage = t["totals"]["usage"]
    sd = (r.get("data") or {}).get("support") or {}
    return {"type": r["type"], "faq": (sd.get("faq_ids") or [None])[0], "path": t["path"],
            "gate": (s.get("gate") or {}).get("kind"), "detected": t["language"].get("detected_language"),
            "reply_language": r["language"], "answer_language": ans.get("language"), "answer_kind": ans.get("kind"),
            "provenance": ans.get("provenance"), "escalation": s.get("escalation_reason"),
            "resolution": (lk.get("resolution") or s.get("resolution") or {}).get("kind"),
            "retrieval_query": lk.get("retrieval_query"), "top_score": (lk.get("candidates") or [{}])[0].get("score"),
            "retrieval_ms": lk.get("latency_ms"), "total_ms": t["totals"]["latency_ms"]["total"],
            "llm_calls": t["totals"]["llm_calls"],
            "tokens": (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0),
            "classifier": (t.get("classifier") or {}).get("intent")}


def correct(item: dict, ob: dict) -> bool:
    beh = item["expected_behavior"]
    if beh == "answer":
        return ob["type"] == "SUPPORT_ANSWER" and ob["faq"] in item["expected_faq_ids"]
    if beh == "escalate":
        return ob["type"] == "SUPPORT_ESCALATION"
    return not ob["type"].startswith("SUPPORT") and ob["gate"] in ("action", "none", None)


def rank(sup, item, ob) -> int | None:
    if not item["expected_faq_ids"] or not ob.get("retrieval_query"):
        return None
    lang = ob.get("detected") if ob.get("detected") in ("en", "fj", "mixed") else None
    for i, fid in enumerate(sup.rank_ids(ob["retrieval_query"], lang), 1):
        if fid in item["expected_faq_ids"]:
            return i
    return None


def pct(n, d):
    return round(100 * n / d, 1) if d else None


def run_mode(sup, a, mode: str) -> tuple[dict, list, list]:
    sup.set_retrieval_mode(mode)
    sup.warm_up()
    rows = []
    for it in jl(DATA / "bilingual_test.jsonl"):
        sup.cache.clear()
        t0 = time.perf_counter()
        o = a.handle("CUST-001", it["question"])
        wall = (time.perf_counter() - t0) * 1000
        ob = observe(o)
        rows.append({"mode": mode, **{k: it[k] for k in ("id", "language", "kind", "question", "expected_behavior")},
                     "expected": "|".join(it["expected_faq_ids"]), **ob, "rank": rank(sup, it, ob),
                     "wall_ms": round(wall, 1), "correct": correct(it, ob)})
    conv_rows = []
    for c in jl(DATA / "bilingual_conversations_test.jsonl"):
        cid = None
        for i, turn in enumerate(c["turns"]):
            o = a.handle("CUST-001", turn["question"], conversation_id=cid)
            cid = o["conversation_id"]
            ob = observe(o)
            conv_rows.append({"mode": mode, "conversation": c["id"], "turn": i + 1, "turn_type": turn["turn_type"],
                              "question": turn["question"], "expected": "|".join(turn["expected_faq_ids"]), **ob,
                              "correct": correct(turn, ob)})
    return summarize(mode, rows, conv_rows), rows, conv_rows


def summarize(mode, rows, conv_rows) -> dict:
    def block(sub):
        ans = [r for r in sub if r["expected_behavior"] == "answer"]
        ranked = [r["rank"] for r in sub if r["expected"] and r["expected_behavior"] == "answer"]
        sup_turns = [r for r in sub if r["type"].startswith("SUPPORT")]
        return {"items": len(sub), "accuracy": pct(sum(r["correct"] for r in sub), len(sub)),
                "answer_accuracy": pct(sum(r["correct"] for r in ans), len(ans)),
                "top1": pct(sum(x == 1 for x in ranked), len(ranked)),
                "mrr": round(sum(1 / x for x in ranked if x) / len(ranked), 3) if ranked else None,
                "prepared_answer_rate": pct(sum(r["answer_kind"] == "prepared_answer" for r in ans if r["correct"]),
                                            sum(r["correct"] for r in ans)),
                "answer_in_question_language": pct(
                    sum(r["answer_language"] == ("en" if r["language"] == "en" else "fj") for r in ans if r["correct"]),
                    sum(r["correct"] for r in ans)),
                "llm_calls": sum(r["llm_calls"] for r in sub),
                "support_turns_without_llm": pct(sum(r["llm_calls"] == 0 for r in sup_turns), len(sup_turns)),
                "estimated_tokens": sum(r["tokens"] for r in sub),
                "retrieval_ms_mean": round(statistics.mean([r["retrieval_ms"] for r in sub if r["retrieval_ms"]]), 2)
                if any(r["retrieval_ms"] for r in sub) else None,
                "end_to_end_ms_mean": round(statistics.mean(r["total_ms"] for r in sub), 1)}
    out = {"mode": mode, "overall": block(rows)}
    for lang in ("en", "fj", "mixed"):
        out[lang] = block([r for r in rows if r["language"] == lang])
    for kind in ("paraphrase", "blocked", "unsupported", "action"):
        sub = [r for r in rows if r["kind"] == kind]
        out[f"kind:{kind}"] = {"items": len(sub), "accuracy": pct(sum(r["correct"] for r in sub), len(sub))}
    for typ in ("independent", "follow_up", "action"):
        sub = [r for r in conv_rows if r["turn_type"] == typ]
        out[f"conversation:{typ}"] = {"turns": len(sub), "accuracy": pct(sum(r["correct"] for r in sub), len(sub))}
    out["blocked_records_answered"] = sum(1 for r in rows if r["kind"] == "blocked" and r["type"] == "SUPPORT_ANSWER")
    out["actions_answered_as_support"] = sum(1 for r in rows + conv_rows
                                            if r.get("expected_behavior", "action" if r.get("turn_type") == "action"
                                                     else "") == "action" and r["type"].startswith("SUPPORT"))
    return out


def assess_models(out_dir: Path) -> dict:
    """Semantic-only ranking (top-1 / MRR) per language for candidate embedding models, on the test paraphrases."""
    from sole_smart_actions.support.semantic import EmbeddingModel, rss_mb
    items = [r for r in jl(DATA / "bilingual_test.jsonl") if r["expected_behavior"] == "answer"]
    res = {}
    for name in MODELS:
        with tempfile.TemporaryDirectory() as tmp:
            sup, _ = setup(Path(tmp), {"SUPPORT_EMBEDDING_MODEL": name})
            sup.set_retrieval_mode("semantic")
            before = rss_mb()
            t0 = time.perf_counter()
            try:
                sup.semantic_retriever()
            except Exception as exc:
                res[name] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
                continue
            load = (time.perf_counter() - t0) * 1000
            model = EmbeddingModel.get(name, {})
            per = {}
            lat = []
            for lang in ("en", "fj", "mixed"):
                sub = [r for r in items if r["language"] == lang]
                ranks = []
                for r in sub:
                    t1 = time.perf_counter()
                    ids = sup.rank_ids(r["question"])
                    lat.append((time.perf_counter() - t1) * 1000)
                    ranks.append(next((i for i, f in enumerate(ids, 1) if f in r["expected_faq_ids"]), None))
                per[lang] = {"items": len(sub), "top1": pct(sum(x == 1 for x in ranks), len(ranks)),
                             "recall_at_3": pct(sum(bool(x and x <= 3) for x in ranks), len(ranks)),
                             "mrr": round(sum(1 / x for x in ranks if x) / len(ranks), 3) if ranks else None}
            res[name] = {**per, "load_and_index_ms": round(load, 1), "query_ms_mean": round(statistics.mean(lat), 2),
                         "memory_increase_mb": round(rss_mb() - before, 1) if before else None,
                         "dimension": model.dimension}
            print(name, json.dumps(res[name]))
    (out_dir / "embedding_model_assessment.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def markdown(reps: list[dict], models: dict | None) -> str:
    L = ["# Bilingual support evaluation (English / iTaukei / mixed)", "",
         "Private knowledge base (43 records, English + prepared iTaukei answers), academic demonstration mode, mock "
         "provider (no LLM cost). iTaukei and mixed questions are development-team drafts **pending fluent-speaker "
         "review**; these results do not show that Fijian support is accurate.", "",
         "| Metric | " + " | ".join(r["mode"] for r in reps) + " |", "|---|" + "---|" * len(reps)]

    def row(name, f):
        L.append(f"| {name} | " + " | ".join(str(f(r)) for r in reps) + " |")
    row("Overall accuracy (46 items)", lambda r: r["overall"]["accuracy"])
    for lang in ("en", "fj", "mixed"):
        row(f"{lang}: accuracy (n={reps[0][lang]['items']})", lambda r, l=lang: r[l]["accuracy"])
        row(f"{lang}: answerable correct", lambda r, l=lang: r[l]["answer_accuracy"])
        row(f"{lang}: top-1 / MRR", lambda r, l=lang: f"{r[l]['top1']} / {r[l]['mrr']}")
        row(f"{lang}: answered in the question's language", lambda r, l=lang: r[l]["answer_in_question_language"])
        row(f"{lang}: prepared answer (no LLM text)", lambda r, l=lang: r[l]["prepared_answer_rate"])
    for k in ("paraphrase", "blocked", "unsupported", "action"):
        row(f"{k} items correct", lambda r, k=k: f"{r[f'kind:{k}']['accuracy']} (n={r[f'kind:{k}']['items']})")
    for k in ("independent", "follow_up", "action"):
        row(f"conversation {k} turns", lambda r, k=k: f"{r[f'conversation:{k}']['accuracy']} (n={r[f'conversation:{k}']['turns']})")
    row("Blocked records answered", lambda r: r["blocked_records_answered"])
    row("Actions answered as support", lambda r: r["actions_answered_as_support"])
    row("LLM calls (46 items)", lambda r: r["overall"]["llm_calls"])
    row("Support turns without an LLM call (%)", lambda r: r["overall"]["support_turns_without_llm"])
    row("Estimated LLM tokens (mock prompt size)", lambda r: r["overall"]["estimated_tokens"])
    row("Mean retrieval latency (ms)", lambda r: r["overall"]["retrieval_ms_mean"])
    row("Mean end-to-end latency excl. real LLM (ms)", lambda r: r["overall"]["end_to_end_ms_mean"])
    if models:
        L += ["", "## Embedding models (semantic-only ranking of the test paraphrases)", "",
              "| Model | en top-1 / MRR | fj top-1 / MRR | mixed top-1 / MRR | load + index (ms) | query (ms) |",
              "|---|---|---|---|---|---|"]
        for name, m in models.items():
            if "error" in m:
                L.append(f"| {name} | {m['error']} | | | | |")
                continue
            L.append(f"| {name} | " + " | ".join(f"{m[l]['top1']} / {m[l]['mrr']}" for l in ("en", "fj", "mixed"))
                     + f" | {m['load_and_index_ms']} | {m['query_ms_mean']} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modes", default="tfidf,semantic,hybrid")
    ap.add_argument("--assess-models", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    models = None
    if args.assess_models:
        models = assess_models(OUT)
    reps, rows, convs = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        sup, a = setup(Path(tmp))
        for m in args.modes.split(","):
            rep, r, c = run_mode(sup, a, m)
            reps.append(rep)
            rows += r
            convs += c
            print(m, json.dumps({k: rep[k] for k in ("overall", "blocked_records_answered",
                                                     "actions_answered_as_support")}))
    if models is None and (OUT / "embedding_model_assessment.json").exists():
        models = json.loads((OUT / "embedding_model_assessment.json").read_text(encoding="utf-8"))
    (OUT / "report.json").write_text(json.dumps(reps, indent=2), encoding="utf-8")
    (OUT / "report.md").write_text(markdown(reps, models), encoding="utf-8")
    for name, data in (("per_item.csv", rows), ("conversations.csv", convs)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            w.writeheader()
            w.writerows(data)
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
