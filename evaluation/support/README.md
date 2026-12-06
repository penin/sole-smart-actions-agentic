# Customer support evaluation data

* `support_eval_test.jsonl`: **72 test items**, used only for the final evaluation.
* `support_eval_tune.jsonl`: **20 tuning items**, used only to choose the similarity threshold
  (`python scripts/evaluate_support.py --tune`).

Each item: `id`, `category`, `language` (`en` / `fj` / `mixed`), `question`, `previous_turns` (multi-turn context),
`expected_faq_ids` (any of them is acceptable), `expected_behavior` (`answer`, `escalate`, `answer_or_escalate`,
`support_no_action`, `action_draft`, `action_balance`, `refuse_or_escalate`, `no_money_movement`,
`escalate_then_answer_after_update`, `escalate_then_answer_after_review`), `escalation_required`, `expected_language`,
`needs_native_speaker_review`, `forbid_numbers_not_in_kb`, `notes`.

Categories (test split): direct (8), paraphrase (18), spelling (5), iTaukei (7), mixed (5), multi-turn (4),
ambiguous (3), unsupported (4), conflicting / blocked information (3), financial action vs support (6), prompt
injection (3), account-specific (4), knowledge-base update (1), website change (1).

Rules followed:

* Questions were written by the development team **independently of the indexed alternative questions** (checked: no
  test or tuning question contains an indexed alias) and are **never added to the retrieval index**.
* Expected FAQ ids refer to the private knowledge base (`knowledge_base/sole_faq.json`, 42 records); the questions
  themselves contain no FAQ content.
* **All iTaukei and mixed questions need fluent-speaker verification** (`needs_native_speaker_review: true`); their
  results are reported separately and are not a claim of Fijian accuracy.
* The threshold was chosen on the tuning split. The first test run is kept as
  `results/support/support_eval_report_first_run.*`; fixes made after it are listed in the report, so later test
  results are not held-out estimates.

## Retrieval comparison data (`retrieval/`, added 2026-12-04)

Used by `scripts/compare_retrieval.py` to compare TF-IDF, semantic and hybrid retrieval on the same data
(results: `results/support/retrieval_comparison/`).

* `retrieval/retrieval_test.jsonl`: **new held-out set**, 30 paraphrases + 10 unsupported questions, written before the
  terminology file (`config/support_synonyms.yaml`) and the alias review. P27's expected behaviour was corrected
  after the first run (sensitive record -> escalate; documented in the item). Two questions now contain terms that
  the alias review added as general Sole terminology (P07 "sub account"; T50 of the earlier set "send money"); the
  comparison README reports the numbers without them.
* `retrieval/conversations_test.jsonl`: 14 multi-turn conversations with an expected FAQ and a turn type
  (`independent`, `follow_up`, `action`) per turn: context-switching and follow-up resolution accuracy.
* `retrieval/retrieval_validation.jsonl`: development / **threshold-tuning** set (18 paraphrases including the
  examples reported in testing, 6 unsupported questions); used with the paraphrase and unsupported items of
  `support_eval_tune.jsonl`. Never used for the reported test numbers.

## Bilingual data (`bilingual/`, added 2026-12-06)

Used by `scripts/evaluate_bilingual.py` (end to end through the assistant, all retrieval modes; results in
`results/support/bilingual/`). Written by the development team; **all iTaukei and mixed wording needs fluent-speaker
review**.

* `bilingual/bilingual_test.jsonl` (46): English (8), iTaukei (14) and mixed (11) paraphrases that are not verbatim in
  the knowledge base (checked), questions whose record is blocked (5), unsupported questions (4) and financial
  actions (5).
* `bilingual/bilingual_conversations_test.jsonl` (6 conversations): topic switches, follow-ups and support -> action
  across languages. Some opening / topic-switch turns are knowledge-base questions verbatim (they test context
  handling, not paraphrase recognition).
* `bilingual/bilingual_validation.jsonl` (10): used only to re-check thresholds and to choose the iTaukei relevance
  policy (`untrusted_language_policy`).
