"""Check Sole's official website for new or changed customer-support content (schedulable, e.g. daily).

    python scripts/monitor_sole_website.py                  # real website (sole-fintech.com), polite crawl
    python scripts/monitor_sole_website.py --simulate v1    # labelled simulation: baseline (local synthetic fixtures)
    python scripts/monitor_sole_website.py --simulate v2    # labelled simulation: after a simulated update
    python scripts/monitor_sole_website.py --max-pages 10 --json

Detected changes go to the review queue in the Knowledge Base admin page; nothing is published automatically. If the
website is unavailable the knowledge base is left unchanged and nothing is treated as removed.

Exit codes: 0 = checked (changes or not), 2 = website unavailable (knowledge base unchanged), 1 = configuration error.

Windows Task Scheduler (local testing), daily at 06:00 - see docs/support_rag.md:

    schtasks /Create /TN "Sole website monitor" /SC DAILY /ST 06:00 ^
      /TR "\"<project>\\.venv\\Scripts\\python.exe\" \"<project>\\scripts\\monitor_sole_website.py\""

``run_once()`` is the entry point an Azure Functions Timer Trigger would call in a future deployment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def run_once(simulate: str | None = None, max_pages: int | None = None, trigger: str = "scheduled") -> dict:
    from sole_smart_actions.agent.settings import _load_dotenv
    from sole_smart_actions.support import KnowledgeBaseService
    from sole_smart_actions.support.website import WebsiteMonitor
    _load_dotenv()                                     # same .env as the app (support settings only; no secrets needed)
    kb = KnowledgeBaseService()
    return WebsiteMonitor(kb, simulation=simulate).run("simulation" if simulate else trigger, max_pages=max_pages)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--simulate", choices=["v1", "v2"], help="use the labelled local simulation instead of the website")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--json", action="store_true", help="print the full run summary as JSON")
    args = ap.parse_args(argv)
    try:
        summary = run_once(args.simulate, args.max_pages, trigger="manual" if sys.stdin.isatty() else "scheduled")
    except Exception as exc:                            # noqa: BLE001
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"status: {summary['status']}{' (baseline recorded)' if summary.get('baseline_run') else ''}"
              f"{' [SIMULATION ' + args.simulate + ']' if args.simulate else ''}")
        print(f"pages checked: {summary['pages_checked']}, changes: {len(summary['changes'])}, "
              f"new review items: {len(summary['review_items_added'])}, requests: {summary['requests']}")
        for c in summary["changes"]:
            print(f"  {c['change_type']:20} {c['url']}")
        for e in summary["errors"][:10]:
            print(f"  error {e['url']}: {e['error']}")
        if summary.get("note"):
            print(summary["note"])
    return 2 if summary["status"] == "website_unavailable" else 0


if __name__ == "__main__":
    raise SystemExit(main())
