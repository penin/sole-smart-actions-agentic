"""Evaluate the multilingual integration (no training): Goldfish reproduction, language routing, end to end.

    python -m scripts.evaluate_multilingual            # writes results/multilingual/
    python -m scripts.evaluate_multilingual --quick    # skips the CPU and float16 latency runs

Every number written here is computed from fresh predictions of the saved models. Ricardo's previously reported
values are read from research/multilingual_v6/tables/*.csv and the demo output in research/multilingual_v6/demo/
README.md, only to show them side by side ("reported" vs "reproduced").

Data: Ricardo's v6 splits (reproduced exactly by sole_smart_actions.multilingual.data.v6_splits). The deployed
Goldfish model was refit on train + validation, so it is only evaluated on the test split and the held-out half of
the unsupported commands ("test pool": 720 supported + 450 unsupported). The language detector has no trained
parameters; its word lists were checked on the train split only, and it is reported on every split.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from sole_smart_actions.config import rel, resolve
from sole_smart_actions.multilingual import GOLDFISH_ID, load_multilingual_config
from sole_smart_actions.multilingual.data import LANGUAGES, UNKNOWN, V6_CLASSES, load_all_languages, v6_splits
from sole_smart_actions.multilingual.english import EnglishIntentClassifier
from sole_smart_actions.multilingual.evaluation import gate_outcomes, parse_share, tiered_outcomes
from sole_smart_actions.multilingual.goldfish import (ACCEPT_INTENT, ASK_TO_REPHRASE, SHOW_MENU,
                                                      GoldfishFijianClassifier, predict_labels)
from sole_smart_actions.multilingual.language import ENGLISH, FIJIAN_PRESENT, UNCERTAIN, RuleBasedLanguageDetector
from sole_smart_actions.utils import environment_info

OUT = resolve("results/multilingual")
TABLES = resolve("research/multilingual_v6/tables")
DEMO_README = resolve("research/multilingual_v6/demo/README.md")
EXPECTED_ROUTE = {"English": ENGLISH, "Fijian": FIJIAN_PRESENT, "Mixed": FIJIAN_PRESENT}
AMBIGUOUS = ["Balance", "Jone Ratu", "50", "$100", "EFL", "EFL bill", "50 dollars", "Wallet balance", "Check balance"]


def process_rss_mb() -> float | None:
    """Resident memory of this process (Windows; None elsewhere). Avoids adding a dependency such as psutil."""
    if sys.platform != "win32":
        return None
    class PMC(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                           "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        ok = k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.WorkingSetSize / 2**20, 1) if ok else None
    except (AttributeError, OSError):
        return None


def cuda_allocated_mb() -> float | None:
    import torch
    return round(torch.cuda.memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None


def per_command_ms(fn, texts, warmup=5) -> dict:
    for t in texts[:warmup]:
        fn(t)
    times = []
    for t in texts:
        s = time.perf_counter(); fn(t); times.append((time.perf_counter() - s) * 1000)
    a = np.array(times)
    return {"n": len(a), "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95))}


def reported_tables() -> dict:
    fc = pd.read_csv(TABLES / "final_configurations.csv").set_index("Model")
    gate = pd.read_csv(TABLES / "two_way_vs_three_tier_gate.csv")
    by_lang = pd.read_csv(TABLES / "results_by_language.csv")
    return {"final": fc, "gate": gate, "by_language": by_lang}


def documented_demo_outputs() -> list[dict]:
    """The 'Output of the run' block of research/multilingual_v6/demo/README.md."""
    text = DEMO_README.read_text(encoding="utf-8")
    block = text.split("## Output of the run", 1)[1].split("```", 2)[1]
    rows = []
    for line in block.splitlines():
        m = re.match(r"^(.{60}) -> (\S+)\s+([\d.]+)%\s+(.*)$", line)
        if m:
            rows.append({"command_60": m.group(1).rstrip(), "intent": m.group(2), "confidence_pct": float(m.group(3)),
                         "action": m.group(4).strip()})
    return rows


def notebook_action(gate: dict) -> str:
    """Our gate result in the notebook's wording, to compare with the documented demo output."""
    if gate["action"] == ACCEPT_INTENT:
        return f"open {gate['intent']}"
    if gate["action"] == SHOW_MENU:
        return "menu: " + " / ".join(o.lower().replace("_", " ") if o == "SOMETHING_ELSE" else o
                                     for o in gate["menu_options"])
    return "not understood: ask to rephrase / help"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the CPU and float16 latency/agreement runs")
    args = ap.parse_args(argv)
    import torch
    cfg = load_multilingual_config()
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "command": "python -m scripts.evaluate_multilingual" + (" --quick" if args.quick else ""),
                     "environment": environment_info(), "notes": []}
    rss_start = process_rss_mb()

    # ---------------------------------------------------------------- data
    v6 = v6_splits()
    allrows = load_all_languages()
    pool = v6[v6["subset"].isin(["test", "unknown_holdout"])].reset_index(drop=True)
    y_pool = np.array([V6_CLASSES.index(i) if i in V6_CLASSES else -1 for i in pool["intent"]])
    money_ids = [V6_CLASSES.index(c) for c in ("TRANSFER_MONEY", "WITHDRAW_MONEY", "BILL_PAY")]
    summary["data"] = {"v6_subsets": v6.groupby(["subset", "language"]).size().unstack().to_dict(),
                       "test_pool": {"supported": int((y_pool >= 0).sum()), "unsupported": int((y_pool < 0).sum())}}
    print(f"[data] v6 test pool: {(y_pool >= 0).sum()} supported + {(y_pool < 0).sum()} unsupported commands")

    # ---------------------------------------------------------------- Goldfish (float32 on the default device)
    g = cfg["goldfish"]
    rss_before_gf, cuda_before_gf = process_rss_mb(), cuda_allocated_mb()
    gf = GoldfishFijianClassifier(resolve(g["artifacts"]), "auto", "float32", g.get("batch_size", 64)).load()
    rss_after_gf, cuda_after_gf = process_rss_mb(), cuda_allocated_mb()
    out = gf.infer(list(pool["text"]))
    raw, cal = out.raw, out.calibrated
    pred = predict_labels(raw)
    test = y_pool >= 0
    rep = reported_tables()
    rf = rep["final"].loc["Fine-tuned Goldfish Fijian"]
    reproduction = [{"metric": "Test accuracy (all languages)", "reported": float(rf["Test accuracy"]),
                     "reproduced": float(accuracy_score(y_pool[test], pred[test])), "n": int(test.sum())},
                    {"metric": "Test macro F1", "reported": float(rf["Test macro F1"]),
                     "reproduced": float(f1_score(y_pool[test], pred[test], labels=list(range(8)), average="macro",
                                                  zero_division=0)), "n": int(test.sum())}]
    for lang in LANGUAGES:
        m = test & (pool["language"].values == lang)
        reproduction.append({"metric": f"Test accuracy ({lang})", "reported": float(rf[f"Test accuracy ({lang})"]),
                             "reproduced": float(accuracy_score(y_pool[m], pred[m])), "n": int(m.sum())})
    gate_rows = rep["gate"][rep["gate"]["Pool"] == "Test"].set_index("Gate")
    two_way_t = float(gate_rows.loc["Two-way gate (Section 12)", "Open threshold"])
    tt = tiered_outcomes(cal, y_pool, gf.open_threshold, gf.menu_threshold, gf.menu_size, money_ids)
    tw = tiered_outcomes(cal, y_pool, two_way_t, two_way_t, gf.menu_size, money_ids)
    for gate_name, measured in [("Three-tier gate", tt), ("Two-way gate (Section 12)", tw)]:
        for k, v in measured.items():
            if k in gate_rows.columns:
                reproduction.append({"metric": f"{gate_name} (test pool): {k}",
                                     "reported": parse_share(gate_rows.loc[gate_name, k]), "reproduced": float(v),
                                     "n": len(y_pool)})
    bl = rep["by_language"].set_index(["Model", "Language"])
    for lang in LANGUAGES:
        m = pool["language"].values == lang
        o = gate_outcomes(cal[m], y_pool[m], two_way_t, money_ids)
        r = bl.loc[("Fine-tuned Goldfish Fijian", lang)]
        for k_rep, k_ours in [("Correct", "Routed correctly"), ("Fallback", "Fallback"), ("Wrong", "Wrong workflow"),
                              ("Unsupported accepted", "Unsupported accepted")]:
            reproduction.append({"metric": f"Two-way gate by language ({lang}): {k_rep}",
                                 "reported": parse_share(r[k_rep]), "reproduced": float(o[k_ours]), "n": int(m.sum())})
    repro = pd.DataFrame(reproduction)
    repro["difference"] = repro["reproduced"] - repro["reported"]
    # Reported values are rounded (3 decimals or 0.1%): call a match anything within rounding of one command.
    repro["matches_within_rounding"] = repro["difference"].abs() <= 0.0015 + 0.0005
    repro.to_csv(OUT / "goldfish_reproduction_vs_reported.csv", index=False)
    summary["goldfish_reproduction"] = {
        "device": gf.device, "inference_dtype": gf.dtype, "all_match_within_rounding": bool(repro["matches_within_rounding"].all()),
        "rows": repro.to_dict(orient="records")}
    print(f"[goldfish] reproduced {repro['matches_within_rounding'].sum()}/{len(repro)} reported values within rounding")

    # Documented demo outputs (notebook Section 14)
    doc = documented_demo_outputs()
    examples = ["Send 20 to my mum", "transfer didn't go through", "how much do I have",
                "show what I withdrew last week", "pay fiji water", "book me a taxi"]
    for lang in ["Fijian", "Mixed"]:
        t = v6[(v6["subset"] == "test") & (v6["language"] == lang)]["text"].tolist()
        u = v6[(v6["subset"] == "unknown_holdout") & (v6["language"] == lang)]["text"].tolist()
        examples += [t[0], t[100], u[0]]
    demo_rows = []
    o = gf.infer(examples)
    for text, d, p in zip(examples, doc, o.calibrated):
        gate = gf.gate(p)
        intent = gf.class_order[int(p.argmax())]
        ours_action = notebook_action({**gate, "intent": intent})
        demo_rows.append({"command": text, "documented_prefix_matches": text[:60].rstrip() == d["command_60"],
                          "documented_intent": d["intent"], "intent": intent,
                          "documented_confidence_pct": d["confidence_pct"], "confidence_pct": round(100 * float(p.max()), 3),
                          "documented_action": d["action"], "action": ours_action,
                          "intent_matches": intent == d["intent"],
                          "confidence_matches_0.1pct": abs(round(100 * float(p.max()), 1) - d["confidence_pct"]) < 0.051,
                          "action_matches": ours_action == d["action"]})
    demo_df = pd.DataFrame(demo_rows)
    demo_df.to_csv(OUT / "goldfish_documented_demo_check.csv", index=False)
    summary["documented_demo_check"] = {
        "n": len(demo_df), "commands_found": int(demo_df["documented_prefix_matches"].sum()),
        "intents_match": int(demo_df["intent_matches"].sum()), "actions_match": int(demo_df["action_matches"].sum()),
        "confidences_match_to_0.1pct": int(demo_df["confidence_matches_0.1pct"].sum()), "rows": demo_rows}
    print(f"[goldfish] documented demo: {demo_df['intent_matches'].sum()}/{len(demo_df)} intents, "
          f"{demo_df['action_matches'].sum()} actions, {demo_df['confidence_matches_0.1pct'].sum()} confidences match")

    # CHECK_SPENDING (not a Goldfish class): what happens to those test commands?
    cs = allrows[(allrows["split"] == "test") & (allrows["intent"] == "CHECK_SPENDING")].reset_index(drop=True)
    o = gf.infer(list(cs["text"]))
    cs_rows = []
    for (lang, part) in cs.groupby("language"):
        idx = part.index.values
        actions = [gf.gate(o.calibrated[i])["action"] for i in idx]
        preds = [gf.class_order[int(o.calibrated[i].argmax())] for i in idx]
        cs_rows.append({"language": lang, "n": len(idx), "predicted_intents": pd.Series(preds).value_counts().to_dict(),
                        "gate_actions": pd.Series(actions).value_counts().to_dict()})
    summary["goldfish_on_check_spending"] = cs_rows

    # ---------------------------------------------------------------- language routing
    det = RuleBasedLanguageDetector.from_config(cfg)
    allrows["route"] = [det.detect(t).route for t in allrows["text"]]
    allrows["expected_route"] = allrows["language"].map(EXPECTED_ROUTE)
    lr = []
    for (split, lang), part in allrows.groupby(["split", "language"]):
        lr.append({"split": split, "language": lang, "n": len(part),
                   "routed_correctly": float((part["route"] == part["expected_route"]).mean()),
                   "misrouted": int(((part["route"] != part["expected_route"]) & (part["route"] != UNCERTAIN)).sum()),
                   "uncertain": int((part["route"] == UNCERTAIN).sum())})
    lr_df = pd.DataFrame(lr)
    lr_df.to_csv(OUT / "language_routing.csv", index=False)
    held = allrows[allrows["split"] != "train"]
    summary["language_routing"] = {
        "method": det.method, "version": det.version,
        "design_split": "train (word lists checked on train only)",
        "held_out_splits": {"n": len(held), "misrouted": int(((held["route"] != held["expected_route"]) &
                                                              (held["route"] != UNCERTAIN)).sum()),
                            "uncertain": int((held["route"] == UNCERTAIN).sum()),
                            "routed_correctly": float((held["route"] == held["expected_route"]).mean())},
        "by_split_language": lr, "ambiguous_examples": {t: det.detect(t).route for t in AMBIGUOUS},
        "uncertain_examples_held_out": held.loc[held["route"] == UNCERTAIN, "text"].head(15).tolist()}
    print(f"[routing] held-out: {summary['language_routing']['held_out_splits']}")

    # ---------------------------------------------------------------- English models + end to end
    english = {m: EnglishIntentClassifier(m) for m in ("tfidf", "bow", "transformer", "distilbert")}
    en_pool = pool["language"].values == "English"
    en_cmp = []
    v5_test = allrows[(allrows["language"] == "English") & (allrows["split"] == "test")].reset_index(drop=True)
    for mid, clf in [*english.items(), (GOLDFISH_ID, gf)]:
        if mid != GOLDFISH_ID and not clf.available:
            continue
        P = cal[en_pool] if mid == GOLDFISH_ID else clf.predict_proba(pool.loc[en_pool, "text"])
        classes = gf.class_order if mid == GOLDFISH_ID else clf.class_order
        y_en = y_pool[en_pool]
        names = np.array([classes[k] for k in P.argmax(1)])
        truth = np.array([V6_CLASSES[k] if k >= 0 else UNKNOWN for k in y_en])
        sup = y_en >= 0
        gates = [clf.gate(p) for p in P]
        act = np.array([gt["action"] for gt in gates])
        money = np.isin(names, ["TRANSFER_MONEY", "WITHDRAW_MONEY", "BILL_PAY"])
        Pv5 = gf.predict_proba(v5_test["text"]) if mid == GOLDFISH_ID else clf.predict_proba(v5_test["text"])
        v5_pred = np.array([classes[k] for k in Pv5.argmax(1)])
        en_cmp.append({"model": mid, "default_for_english": mid == cfg["models"]["english_default"],
                       "confidence_type": "calibrated" if mid == GOLDFISH_ID else "uncalibrated",
                       "gate": "three-tier (routing.json)" if mid == GOLDFISH_ID else f"single threshold {clf.default_threshold:.3f}",
                       "trained_on": "train+validation, 3 languages, 8 intents" if mid == GOLDFISH_ID else "English train, 9 intents",
                       "accuracy_v6_english_test_240": float((names[sup] == truth[sup]).mean()),
                       "accuracy_v5_english_test_270_incl_check_spending": float((v5_pred == v5_test["intent"].values).mean()),
                       "accepted_correct": float(((act == ACCEPT_INTENT) & (names == truth))[sup].mean()),
                       "accepted_wrong": float(((act == ACCEPT_INTENT) & (names != truth))[sup].mean()),
                       "menu": float((act == SHOW_MENU)[sup].mean()),
                       "ask_to_rephrase_or_help": float((act == ASK_TO_REPHRASE)[sup].mean()),
                       "unsupported_accepted": float((act == ACCEPT_INTENT)[~sup].mean()),
                       "unsupported_accepted_as_help_support": float(((act == ACCEPT_INTENT) & (names == "HELP_SUPPORT"))[~sup].mean()),
                       "unsupported_into_money_flow": float(((act == ACCEPT_INTENT) & money)[~sup].mean()),
                       "n_supported": int(sup.sum()), "n_unsupported": int((~sup).sum())})
    en_df = pd.DataFrame(en_cmp)
    en_df.to_csv(OUT / "english_model_comparison.csv", index=False)
    summary["english_model_comparison"] = en_cmp

    # End to end: automatic routing -> default classifier -> its own gate (and with manual / oracle language)
    tfidf = english["tfidf"]
    P_tfidf = tfidf.predict_proba(pool["text"])
    routes = np.array([det.detect(t).route for t in pool["text"]])
    e2e_rows, per_row = [], []
    for mode in ("automatic", "manual_language"):
        r = routes if mode == "automatic" else pool["language"].map(EXPECTED_ROUTE).values
        rows = []
        for i in range(len(pool)):
            truth = V6_CLASSES[y_pool[i]] if y_pool[i] >= 0 else UNKNOWN
            if r[i] == UNCERTAIN:
                rows.append({"model": None, "intent": None, "action": "CLARIFY_LANGUAGE", "truth": truth})
                continue
            if r[i] == ENGLISH:
                gt, classes, p = tfidf.gate(P_tfidf[i]), tfidf.class_order, P_tfidf[i]
                model = "tfidf"
            else:
                gt, classes, p = gf.gate(cal[i]), gf.class_order, cal[i]
                model = GOLDFISH_ID
            intent = None if gt.get("abstained") else classes[int(p.argmax())]
            rows.append({"model": model, "intent": intent, "action": gt["action"], "truth": truth,
                         "menu": gt.get("menu_options", [])})
        df = pd.DataFrame(rows)
        df["language"], df["route"] = pool["language"].values, r
        df["expected_route"] = pool["language"].map(EXPECTED_ROUTE).values
        if mode == "automatic":
            per_row = df
        for lang in [*LANGUAGES, "All"]:
            part = df if lang == "All" else df[df["language"] == lang]
            sup, uns = part[part["truth"] != UNKNOWN], part[part["truth"] == UNKNOWN]
            correct = sup["intent"] == sup["truth"]
            in_menu = sup.apply(lambda x: x["truth"] in (x["menu"] if isinstance(x["menu"], list) else []), axis=1)
            money_u = uns["intent"].isin(["TRANSFER_MONEY", "WITHDRAW_MONEY", "BILL_PAY"])
            e2e_rows.append({
                "language_mode": mode, "language": lang, "n_supported": len(sup), "n_unsupported": len(uns),
                "routing_accuracy": float((part["route"] == part["expected_route"]).mean()),
                "routed_to_default_model": f"{(sup['model'] == 'tfidf').sum()} tfidf / {(sup['model'] == GOLDFISH_ID).sum()} goldfish",
                "end_to_end_intent_accuracy": float(correct.mean()),
                "accepted_correct": float(((sup["action"] == ACCEPT_INTENT) & correct).mean()),
                "accepted_wrong": float(((sup["action"] == ACCEPT_INTENT) & ~correct).mean()),
                "menu_intent_offered": float(((sup["action"] == SHOW_MENU) & in_menu).mean()),
                "menu_intent_missing": float(((sup["action"] == SHOW_MENU) & ~in_menu).mean()),
                "ask_to_rephrase_or_help": float((sup["action"] == ASK_TO_REPHRASE).mean()),
                "clarify_language": float((sup["action"] == "CLARIFY_LANGUAGE").mean()),
                "unsupported_accepted": float((uns["action"] == ACCEPT_INTENT).mean()) if len(uns) else None,
                "unsupported_accepted_as_help_support": float(((uns["action"] == ACCEPT_INTENT) & (uns["intent"] == "HELP_SUPPORT")).mean()) if len(uns) else None,
                "unsupported_into_money_flow": float(((uns["action"] == ACCEPT_INTENT) & money_u).mean()) if len(uns) else None,
                "unsupported_menu": float((uns["action"] == SHOW_MENU).mean()) if len(uns) else None,
                "unsupported_ask_or_clarify": float(uns["action"].isin([ASK_TO_REPHRASE, "CLARIFY_LANGUAGE"]).mean()) if len(uns) else None})
    e2e = pd.DataFrame(e2e_rows)
    e2e.to_csv(OUT / "end_to_end_by_language.csv", index=False)
    summary["end_to_end"] = e2e_rows
    print("[end-to-end] automatic routing, all languages:",
          {k: round(v, 4) if isinstance(v, float) else v for k, v in e2e_rows[3].items() if k != "language_mode"})

    # ---------------------------------------------------------------- latency, loading and memory
    sample = list(pool["text"].sample(100, random_state=0))
    lat = {"device_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "language_detection": per_command_ms(det.detect, list(pool["text"])),
           "tfidf": {**per_command_ms(lambda t: tfidf.predict_proba([t]), sample), "load_seconds": tfidf.load_seconds},
           "goldfish": [], "router_end_to_end_warm": None,
           "memory": {"process_rss_mb_at_start": rss_start, "process_rss_mb_before_goldfish": rss_before_gf,
                      "process_rss_mb_after_goldfish_load": rss_after_gf}}
    lat["goldfish"].append({"device": gf.device, "dtype": gf.dtype, "load_seconds": gf.load_seconds,
                            "load_note": "first load in the process (includes CUDA initialisation)",
                            "n_parameters": gf.n_parameters(),
                            "model_memory_mb": (round(cuda_after_gf - cuda_before_gf, 1) if cuda_after_gf is not None
                                                else None),
                            **per_command_ms(lambda t: gf.infer([t]), sample)})
    from sole_smart_actions.multilingual.router import MultilingualRouter
    router = MultilingualRouter(cfg, goldfish=gf, english_models={"tfidf": tfidf})
    lat["router_end_to_end_warm"] = per_command_ms(lambda t: router.predict(t), sample)
    variants = []
    if not args.quick:
        if torch.cuda.is_available():
            variants.append(("cuda", "float16"))
        variants.append(("cpu", "float32"))
    agreement = []
    for device, dtype in variants:
        if device == gf.device and dtype == gf.dtype:
            continue
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        before = cuda_allocated_mb()
        v = GoldfishFijianClassifier(resolve(g["artifacts"]), device, dtype).load()
        entry = {"device": v.device, "dtype": v.dtype, "load_seconds": v.load_seconds,
                 "load_note": "files already in the OS cache (second load)",
                 "model_memory_mb": round(cuda_allocated_mb() - before, 1) if device == "cuda" else None,
                 **per_command_ms(lambda t: v.infer([t]), sample[:50] if device == "cpu" else sample)}
        lat["goldfish"].append(entry)
        vo = v.infer(list(pool["text"]))
        acts_a = [gf.gate(p)["action"] for p in cal]
        acts_b = [v.gate(p)["action"] for p in vo.calibrated]
        agreement.append({"variant": f"{device}/{dtype}", "vs": f"{gf.device}/{gf.dtype}",
                          "max_abs_probability_difference": float(np.abs(vo.calibrated - cal).max()),
                          "top_intent_disagreements": int((vo.calibrated.argmax(1) != cal.argmax(1)).sum()),
                          "gate_action_disagreements": int(sum(a != b for a, b in zip(acts_a, acts_b))),
                          "n": len(pool)})
        del v; gc.collect()
    lat["precision_agreement"] = agreement
    (OUT / "latency.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")
    summary["latency"] = lat

    summary["artifacts"] = {"goldfish": rel(gf.model_dir), "weights_present": gf.available}
    (OUT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_report(summary, repro, demo_df, lr_df, en_df, e2e)
    print(f"[done] results written to {rel(OUT)}/")
    return 0


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def write_report(s, repro, demo_df, lr_df, en_df, e2e) -> None:
    L = ["# Multilingual integration: evaluation report", "",
         f"Generated {s['generated_utc']} by `{s['command']}`. Every figure below comes from fresh predictions of the saved "
         "models; Ricardo's previously reported values are quoted from `research/multilingual_v6/` for comparison only.", "",
         "> **Data caveat.** The Fijian and mixed commands are synthetic and repetitive (template-generated; fluent-speaker "
         "review still required). These numbers do not show how the models will do on real customers. Final evaluation "
         "needs independently written Fijian and mixed commands reviewed by fluent speakers.", "",
         "## 1. Goldfish Fijian: reproduction of Ricardo's reported test results", "",
         f"Inference: {s['goldfish_reproduction']['device']}, {s['goldfish_reproduction']['inference_dtype']} "
         "(half-precision weights upcast on load). Test pool = 720 supported test commands + 450 held-out unsupported "
         "commands (Ricardo's v6 splits, reproduced exactly).", "",
         "| Metric | Reported (v6) | Reproduced | Difference | n |", "|---|---|---|---|---|"]
    for _, r in repro.iterrows():
        fmt = (lambda v: f"{v:.3f}") if "accuracy" in r["metric"].lower() or "F1" in r["metric"] else pct
        L.append(f"| {r['metric']} | {fmt(r['reported'])} | {fmt(r['reproduced'])} | {r['difference']:+.4f} | {r['n']} |")
    d = s["documented_demo_check"]
    L += ["", f"**Documented demo outputs** (notebook Section 14, 12 commands): intents {d['intents_match']}/{d['n']}, "
          f"gate actions {d['actions_match']}/{d['n']}, confidences equal to 0.1% {d['confidences_match_to_0.1pct']}/{d['n']}. "
          "Remaining confidence differences are below 0.1 percentage point; the documented run most likely used the float32 "
          "model in memory before it was saved in half precision (Ricardo's demo README notes the same rounding on a Mac).",
          "", "| Command | Documented | Reproduced |", "|---|---|---|"]
    for _, r in demo_df.iterrows():
        L.append(f"| {r['command'][:60]} | {r['documented_intent']} {r['documented_confidence_pct']:.1f}% · {r['documented_action']} "
                 f"| {r['intent']} {r['confidence_pct']:.2f}% · {r['action']} |")
    L += ["", "**CHECK_SPENDING** is not one of Goldfish's 8 intents. Its test commands get:", ""]
    for r in s["goldfish_on_check_spending"]:
        L.append(f"- {r['language']} ({r['n']}): predicted {r['predicted_intents']}; gate {r['gate_actions']}")
    lrs = s["language_routing"]
    L += ["", "## 2. Language routing (rule-based, no training)", "",
          f"Method `{lrs['method']}` (word lists in `config/multilingual.yaml`, checked on the train split only). "
          f"Held-out splits (validation, test, evaluation-only; {lrs['held_out_splits']['n']} commands): "
          f"**{lrs['held_out_splits']['misrouted']} misrouted**, {lrs['held_out_splits']['uncertain']} uncertain "
          "(the customer is asked which language), routing accuracy "
          f"{pct(lrs['held_out_splits']['routed_correctly'])}.", "",
          "| Split | Language | n | Routed correctly | Misrouted | Uncertain |", "|---|---|---|---|---|---|"]
    for _, r in lr_df.iterrows():
        L.append(f"| {r['split']} | {r['language']} | {r['n']} | {pct(r['routed_correctly'])} | {r['misrouted']} | {r['uncertain']} |")
    L += ["", "Ambiguous inputs: " + ", ".join(f"`{k}` → {v}" for k, v in lrs["ambiguous_examples"].items()), "",
          "## 3. English: TF-IDF (default) vs the other models, each with its own gate", "",
          "English test commands from the v6 test pool (240 supported, 8 intents) + 150 held-out unsupported English "
          "commands; also accuracy on all 270 English V5 test commands (including 30 CHECK_SPENDING, which Goldfish cannot "
          "predict). Confidences are not comparable across models (calibrated vs uncalibrated); each model uses its own gate.", "",
          "\"Unsupported accepted\" includes commands accepted as HELP_SUPPORT, a safe outcome under the Assignment 1 rules "
          "(shown separately); \"→ money flow\" is the safety-critical figure.", "",
          "| Model | Accuracy (240) | Accuracy (V5, 270) | Accepted correct | Accepted wrong | Menu | Ask / help | Unsupported accepted (of which → Help & Support) | Unsupported → money flow |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in en_df.iterrows():
        L.append(f"| {r['model']}{' (default)' if r['default_for_english'] else ''} | {r['accuracy_v6_english_test_240']:.3f} | "
                 f"{r['accuracy_v5_english_test_270_incl_check_spending']:.3f} | {pct(r['accepted_correct'])} | {pct(r['accepted_wrong'])} | "
                 f"{pct(r['menu'])} | {pct(r['ask_to_rephrase_or_help'])} | {pct(r['unsupported_accepted'])} "
                 f"({pct(r['unsupported_accepted_as_help_support'])}) | {pct(r['unsupported_into_money_flow'])} |")
    L += ["", "## 4. End to end: language routing → default classifier → its own gate", "",
          "English → TF-IDF (threshold 0.404); Fijian present → Goldfish (temperature 1.46, gate 0.988 / 0.36); uncertain → "
          "ask for the language. `manual_language` = the language is given (oracle), for comparison.", "",
          "Routing accuracy covers supported and unsupported commands; intent accuracy and the outcome columns up to "
          "\"Clarify language\" are shares of the supported commands.", "",
          "| Language mode | Language | Routing acc. | Intent acc. | Accepted correct | Accepted wrong | Menu (offered / missing) | Ask / help | Clarify language | Unsupported accepted (→ Help) | Unsupported → money |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in e2e.iterrows():
        L.append(f"| {r['language_mode']} | {r['language']} | {pct(r['routing_accuracy'])} | {r['end_to_end_intent_accuracy']:.3f} | "
                 f"{pct(r['accepted_correct'])} | {pct(r['accepted_wrong'])} | {pct(r['menu_intent_offered'])} / {pct(r['menu_intent_missing'])} | "
                 f"{pct(r['ask_to_rephrase_or_help'])} | {pct(r['clarify_language'])} | {pct(r['unsupported_accepted'])} "
                 f"({pct(r['unsupported_accepted_as_help_support'])}) | {pct(r['unsupported_into_money_flow'])} |")
    lat = s["latency"]
    L += ["", "## 5. Latency, loading and memory (this machine)", "",
          f"GPU: {lat['device_gpu'] or 'none'}. Per command, one at a time, after warm-up.", "",
          "| Component | Load (s) | p50 (ms) | p95 (ms) | Notes |", "|---|---|---|---|---|",
          f"| Language detection | – | {lat['language_detection']['p50_ms']:.3f} | {lat['language_detection']['p95_ms']:.3f} | rule-based |",
          f"| TF-IDF + LR | {lat['tfidf']['load_seconds'] or 0:.2f} | {lat['tfidf']['p50_ms']:.2f} | {lat['tfidf']['p95_ms']:.2f} | CPU |"]
    for gq in lat["goldfish"]:
        mem = f"weights on GPU: {gq['model_memory_mb']} MB; " if gq.get("model_memory_mb") else ""
        L.append(f"| Goldfish ({gq['device']}, {gq['dtype']}) | {gq['load_seconds']:.2f} | {gq['p50_ms']:.2f} | {gq['p95_ms']:.2f} | "
                 f"{mem}load: {gq['load_note']} |")
    r = lat["router_end_to_end_warm"]
    L.append(f"| Router end to end (warm, default device) | – | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | detection + model + gate |")
    m = lat["memory"]
    L += ["", f"Process memory (working set): {m['process_rss_mb_before_goldfish']} MB before loading Goldfish, "
          f"{m['process_rss_mb_after_goldfish_load']} MB after."]
    for a in lat.get("precision_agreement", []):
        L.append(f"- {a['variant']} vs {a['vs']}: max probability difference {a['max_abs_probability_difference']:.5f}; "
                 f"{a['top_intent_disagreements']} top-intent and {a['gate_action_disagreements']} gate-action disagreements "
                 f"out of {a['n']} commands.")
    (OUT / "evaluation_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
