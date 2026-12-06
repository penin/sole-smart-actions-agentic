# Knowledge base (customer support RAG)

| Path | In Git? | Contents |
|---|---|---|
| `sole_faq.json` | **no** (private) | The working copy of Sole's consolidated FAQ dataset (includes internal Sole content). Copied from the supplied `sole_faq.json`; the original stays outside the project as the backup. Edited through the admin page or by hand (changes are detected, validated and loaded automatically). |
| `demo/sole_faq_public_demo.json` | yes | Public demonstration knowledge base: summaries of Sole's **public** website (sole-fintech.com) plus clearly labelled **synthetic** records (FAQ-901+). Used automatically when `sole_faq.json` is absent (fresh clone), and by the automated tests. |
| `demo/website_simulation/` | yes | Synthetic local copies of a help page and a PDF (v1, v2) for the labelled website-monitoring simulation and tests. |
| `runtime/` | **no** | FAQ version history, knowledge-gap log, website review queue, snapshots and run log, import backups, support events. |

Setting up a private copy on another machine: place the FAQ file at `knowledge_base/sole_faq.json` (or set
`SUPPORT_KB_PATH`). Without it the application uses the public demo knowledge base.

All records in the supplied file are `draft` or `blocked`. In production mode (default) nothing is customer-facing
until Sole staff approve it; the local demo uses academic demonstration mode (`SUPPORT_ACADEMIC_DEMO_MODE=true`).
Schema, workflows and security: [docs/support_rag.md](../docs/support_rag.md).

## Terminology and coverage review (2026-12-04)

* Customer wording -> Sole terminology (synonyms), topics and generic words live in `config/support_synonyms.yaml`
  (staff-editable, reloaded automatically, never changes FAQ content).
* Aliases were added to existing private records (FAQ-001, 002, 003, 004, 005, 006, 008, 009, 014) through the
  knowledge-base service, so each change is validated, versioned and in `runtime/faq_history.jsonl`
  (actor `coverage-review-2026-12-04`). **No approval status was changed.**
* Public demo KB: synthetic records FAQ-909 (budgeting with buckets), FAQ-910 (deposits), FAQ-911 (cash withdrawals),
  FAQ-912 (GroupWealth documents) and FAQ-913 (GroupWealth approvals) were added for the demonstration and the
  regression tests. They are labelled synthetic and are not Sole's procedures.
* Coverage of the private KB and gaps reported (not invented):
  * budgeting: no record mentions budgeting; buckets (FAQ-001) and Stack (FAQ-002) are Sole's budgeting tools
    according to the public website, so budgeting wording was added as aliases. **Gap:** a dedicated "How do I budget
    with Sole?" record written by Sole staff;
  * special-purpose buckets: FAQ-001 only mentions savings and utility buckets. **Gap:** which bucket types exist;
  * Stack and automatic distributions: FAQ-002;
  * local deposits and Post Fiji deposits: FAQ-004 (one record covers both); overseas deposits: FAQ-003 (RIA) and
    FAQ-005 (Pacific bank transfers); bank transfers: FAQ-004 / FAQ-005 (in) and FAQ-006 (out). **Gap:** deposit
    times and limits, interest on buckets, and current bank account details are not in the knowledge base.

## Bilingual import (2026-12-06)

`sole_faq.json` was merged with `../sole_faq_bilingual_revised.json` (43 records; English + `translations.fj`) using
`scripts/import_kb.py --base ../sole_faq.json` (three-way: the 2026-12-04 alias edits were kept). Backups:
`runtime/backups/sole_faq.pre-bilingual-import.2026-12-06.json` and the import's own timestamped backup. Result: 43
records (FAQ-043 added, blocked), every record with an iTaukei version (32 draft, 11 blocked; 32 AI translations, 7
adapted and 4 transcribed from the historical Sole Fijian FAQ). No status was raised. Both files stay git-ignored.
