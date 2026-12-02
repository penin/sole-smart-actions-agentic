"""Evaluate the self-hosted speech recognition service on recorded audio with reference transcripts.

    python -m scripts.evaluate_asr                                   # evaluation/asr/manifest.csv, service from .env
    python -m scripts.evaluate_asr --manifest evaluation/asr/synthetic_manifest.csv --prompt-mode contacts
    python -m scripts.evaluate_asr --e2e                              # also run each transcript through the agent

Results go to results/asr/<label>/ (rows.csv, summary.json, report.md). Recordings are read from disk and sent to the
ASR service exactly as the backend would; nothing is copied or stored. Rows whose audio file is missing are listed
as "not run" (never invented). Summaries are given per category (English, English with a Fijian accent, Fijian,
mixed, ...) because they must not be averaged together.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sole_smart_actions.config import rel, resolve
from sole_smart_actions.mock_sole import MockSoleBank
from sole_smart_actions.speech import AsrError, AsrSettings, WhisperClient
from sole_smart_actions.speech.evaluation import score_row, summarise

TYPES = {".wav": "audio/wav", ".webm": "audio/webm", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".m4a": "audio/mp4",
         ".mp4": "audio/mp4", ".mp3": "audio/mpeg", ".flac": "audio/flac"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="evaluation/asr/manifest.csv")
    ap.add_argument("--label", default=None)
    ap.add_argument("--language", choices=["en", "auto"], default="en", help="en (default) or auto (experimental)")
    ap.add_argument("--prompt-mode", choices=["off", "contacts"], default="off",
                    help="contacts: the demo customer's synthetic contact names as context (compare with off)")
    ap.add_argument("--e2e", action="store_true", help="also process each transcript with the agent (mock provider)")
    args = ap.parse_args(argv)
    settings = AsrSettings.from_env()
    client = WhisperClient(settings)
    status = client.status()
    if not status.get("ready"):
        print(f"ASR service not ready at the configured ASR_SERVICE_URL: {status}")
        return 1
    manifest = resolve(args.manifest)
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    label = args.label or f"{status.get('model')}_{args.language}_prompt-{args.prompt_mode}_{datetime.now().strftime('%Y%m%d_%H%M')}"
    out_dir = resolve(f"results/asr/{label}")
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = MockSoleBank()
    router = None
    try:
        from sole_smart_actions.multilingual.router import MultilingualRouter
        router = MultilingualRouter()
    except Exception as exc:                      # intent preservation is skipped, not faked
        print("classifier router unavailable:", exc)
    assistant = None
    if args.e2e:
        from sole_smart_actions.agent.settings import Settings
        from sole_smart_actions.execution import SoleAssistant
        assistant = SoleAssistant(Settings(provider="mock"), bank=bank)

    prompt = None
    if args.prompt_mode == "contacts":
        prompt = "Contacts: " + ", ".join(c["name"] for c in bank.data["CUST-001"]["contacts"]) + "."
    results, not_run = [], []
    for row in rows:
        audio_path = resolve(Path(manifest).parent / row["audio_file"]) if not Path(row["audio_file"]).is_absolute() \
            else Path(row["audio_file"])
        if not audio_path.exists():
            not_run.append(row["id"])
            continue
        data = audio_path.read_bytes()
        t = time.perf_counter()
        try:
            res = client.transcribe(data, TYPES.get(audio_path.suffix.lower(), "application/octet-stream"),
                                    args.language, None, prompt)
        except AsrError as exc:
            results.append({**row, "error": exc.code})
            continue
        latency = (time.perf_counter() - t) * 1000
        text = res["text"]
        scored = score_row(row, text, bank=bank, router=router)
        rec = {**{k: row.get(k, "") for k in ("id", "category", "language", "speaker", "reference_text")},
               "transcript": text, **scored, "latency_ms": round(latency, 1),
               "inference_ms": res["timings_ms"].get("inference"), "preprocess_ms": res["timings_ms"].get("preprocess"),
               "audio_duration_s": res["audio"]["duration_s"], "real_time_factor": res.get("real_time_factor")}
        if assistant is not None:
            assistant.reset()
            r = assistant.handle("CUST-001", text)["response"]
            rec["agent_response_type"] = r["type"]
            want = (row.get("expected_response_type") or "").strip()
            if want:
                rec["task_completed"] = r["type"] == want
        results.append(rec)
        flag = "" if rec.get("amount_critical_error") is not True else "  <-- WRONG AMOUNT"
        print(f"{row['id']:14s} WER {rec['wer']:.2f}  {text!r}{flag}", flush=True)

    by_cat: dict[str, list] = {}
    for r in results:
        if "error" not in r:
            by_cat.setdefault(r.get("category", "uncategorised"), []).append(r)
    summary = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "manifest": rel(manifest),
               "model": status.get("model"), "device": status.get("device"), "compute_type": status.get("compute_type"),
               "language": args.language, "prompt_mode": args.prompt_mode,
               "host": {"platform": platform.platform(), "processor": platform.processor()},
               "overall": summarise([r for r in results if "error" not in r]),
               "by_category": {k: summarise(v) for k, v in sorted(by_cat.items())},
               "errors": [{"id": r["id"], "error": r["error"]} for r in results if "error" in r], "not_run": not_run}
    if assistant is not None:
        done = [r["task_completed"] for r in results if "task_completed" in r]
        summary["task_completion_rate"] = sum(done) / len(done) if done else None
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    keys = sorted({k for r in results for k in r})
    with (out_dir / "rows.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in results:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    lines = [f"# ASR evaluation: {status.get('model')} on {status.get('device')}", "",
             f"Manifest `{rel(manifest)}` · {len(results)} recordings · not run (missing audio): {len(not_run)}", "",
             "| Category | n | WER | CER | Name correct | Amount correct | WRONG amount | Biller | Intent kept | Contact recovered | Latency ms | RTF |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def f(v, pct=True):
        return "n/a" if v is None else (f"{v:.0%}" if pct else f"{v:,.2f}")
    for cat, s in [*summary["by_category"].items(), ("ALL", summary["overall"])]:
        lines.append(f"| {cat} | {s['recordings']} | {f(s['wer_mean'], False)} | {f(s['cer_mean'], False)} | "
                     f"{f(s['recipient_transcribed_correctly'])} | {f(s['amount_correct'])} | {f(s['amount_critical_error'])} | "
                     f"{f(s['biller_correct'])} | {f(s['intent_preserved'])} | {f(s.get('contact_recovered_rate'))} | "
                     f"{f(s['latency_ms_mean'], False)} | {f(s['real_time_factor_mean'], False)} |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {rel(out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
