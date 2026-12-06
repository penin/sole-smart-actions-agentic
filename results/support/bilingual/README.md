# Bilingual support evaluation (2026-12-06)

`report.md` / `report.json` / `per_item.csv` / `conversations.csv`: `scripts/evaluate_bilingual.py`, end to end
through the assistant (language detection, classifiers, support gate, context resolution, retrieval, prepared-answer
selection) on a temporary copy of the private bilingual knowledge base (r94, 43 records), academic demonstration
mode, **mock provider** (no LLM cost). `embedding_model_assessment.json`: `--assess-models`.

Data: `evaluation/support/bilingual/` (46 test items, 6 conversations, 10 validation items). **All iTaukei and mixed
wording was written by the development team and needs fluent-speaker review**; nothing here shows that iTaukei
support is accurate.

## Main results (hybrid = default)

| | TF-IDF | semantic | hybrid |
|---|---|---|---|
| Overall (46) | 76.1% | 76.1% | **78.3%** |
| iTaukei items (24) | 70.8% | 70.8% | 70.8% |
| Mixed items (14) | **100%** | 92.9% | 92.9% |
| English items (8) | 50.0% | 62.5% | **75.0%** |
| Blocked-record questions escalated (5) | 100% | 100% | 100% |
| Financial actions routed to the secure workflow (5 + 1 in a conversation) | 100% | 100% | 100% |
| Topic switches / follow-ups in conversations (4 / 3) | 100% / 100% | 100% / 100% | 100% / 100% |
| Unsupported questions rejected (4) | 75% | 75% | 75% |
| Answer in the question's language (correct answers) | 100% | 100% | 100% |
| LLM calls (46 items) / support turns without LLM | 48 / 22.0% | 47 / 24.4% | 46 / 26.8% |
| Estimated LLM tokens (mock prompt size) | 154k | 152k | 149k |
| Mean retrieval latency | 10 ms | 56 ms | 13 ms |

Notes:

* "Prepared answer" rates are low (20-30%) because most paraphrases score below the direct-answer cut-off, so the
  LLM path composes the reply from the records (with the prepared iTaukei answer in its context). With the mock
  provider the reply is the record text; token counts are prompt-size estimates, not provider-reported usage. A live
  Parley comparison was **not** run (no paid evaluation without approval).
* The first mode's end-to-end latency includes loading the intent classifiers; compare retrieval latency instead.
* iTaukei top-1 ranking: TF-IDF 57.1%, hybrid / semantic 42.9% (the decision accuracy is the same, 70.8%). The
  iTaukei relevance policy (`rrf`) was chosen on the validation set (10/10 vs 9/10 for `tfidf`); the test set
  suggests `tfidf` ranks iTaukei slightly better. The setting was **not** changed after seeing the test results;
  `embeddings.untrusted_language_policy: tfidf` switches it.
* Remaining misses: neighbouring records (withdraw vs move between buckets, add contact vs add biller, install vs
  deposit for "vakacuruma ... ena noqu talevoni"), "Au na rejisita vakacava ena Sole?" (rejisita is not in the
  record text), and "Au na volia vakacava na Bitcoin ena Sole?" answered with the QR-payment record ("volia" = buy).

## Embedding models (semantic-only ranking of the test paraphrases)

| Model | English top-1 | iTaukei top-1 | Mixed top-1 |
|---|---|---|---|
| all-MiniLM-L6-v2 (default, English-only) | 85.7% | 50.0% | 72.7% |
| paraphrase-multilingual-MiniLM-L12-v2 | 71.4% | 28.6% | 63.6% |
| multilingual-e5-small | 71.4% | 57.1% | 90.9% |

Small samples (7 / 14 / 11). A "multilingual" model was the **worst** on iTaukei; e5-small was slightly better on
iTaukei and mixed but worse on English. Conclusion: MiniLM stays the default and decides relevance for English only
(`embeddings.trusted_languages: [en]`); e5-small is the candidate to evaluate further with fluent-speaker-reviewed
questions.

## English regression check (same data as `../retrieval_comparison/`)

After the import (per-language views, iTaukei stopwords): hybrid unchanged (answer accuracy 85.9%, follow-ups 100%,
earlier 72-item set 97.2%); TF-IDF-only slightly lower on the comparison set (answer accuracy 83.1% -> 81.7%,
follow-ups 5/6 -> 4/6; earlier 72-item set unchanged at 95.8%), because the iTaukei text changes the TF-IDF word
weights. An English question is matched only against English views (`../retrieval_comparison/after_bilingual/`).
