"""Merge an updated FAQ file into the knowledge base by FAQ id (field-level, versioned, with a backup).

    python scripts/import_kb.py --file ../sole_faq_bilingual_revised.json --base ../sole_faq.json --dry-run
    python scripts/import_kb.py --file ../sole_faq_bilingual_revised.json --base ../sole_faq.json

``--base`` is the file both versions started from (three-way merge: local administrator edits such as added aliases
are kept wherever the incoming file did not change that field). Imports never grant approval; blocked records stay
blocked; approved content that changes goes back to draft. A backup is written to <runtime>/backups/ first, and
every changed record keeps its previous version in <runtime>/faq_history.jsonl.

``--dry-run`` merges into a temporary copy and prints what would change, without touching the knowledge base.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--actor", default="import-script")
    ap.add_argument("--note", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    from sole_smart_actions.support import KnowledgeBaseService, SupportSettings
    doc = json.loads(Path(args.file).read_text(encoding="utf-8"))
    base = json.loads(Path(args.base).read_text(encoding="utf-8")) if args.base else None
    if args.dry_run:
        live = KnowledgeBaseService()
        tmp = Path(tempfile.mkdtemp(prefix="kb_import_dry_"))
        shutil.copy(ROOT / live.snapshot.path, tmp / "kb.json")
        kb = KnowledgeBaseService(SupportSettings.load(env={**os.environ, "SUPPORT_KB_PATH": str(tmp / "kb.json"),
                                                            "SUPPORT_RUNTIME_DIR": str(tmp / "rt")}))
    else:
        kb = KnowledgeBaseService()
    before = {r.id: r for r in kb.snapshot.records}
    res = kb.merge_document(doc, base=base, actor=args.actor, note=args.note or f"merge import of {Path(args.file).name}")
    after = {r.id: r for r in kb.snapshot.records}
    print(json.dumps({k: res[k] for k in ("added", "updated", "unchanged", "needs_review_again", "backup", "three_way",
                                          "version")}, indent=1))
    for fid in res["updated"][:60]:
        a, b = before[fid], after[fid]
        diffs = [f for f in ("question", "aliases", "answer", "status", "category") if getattr(a, f) != getattr(b, f)]
        trs = {lang: f"{t.status}/{t.source_type}" for lang, t in b.translations.items()}
        print(f"  {fid}: v{a.version}->v{b.version} status {a.status}->{b.status} fields {diffs} translations {trs}")
    print("dry run: nothing changed" if args.dry_run else f"knowledge base now {kb.snapshot.version} ({kb.snapshot.path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
