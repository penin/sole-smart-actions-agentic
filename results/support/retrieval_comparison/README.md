# Support retrieval: context fix and TF-IDF vs semantic vs hybrid (2026-12-04)

Produced by `scripts/compare_retrieval.py` on a temporary copy of the private knowledge base, academic demonstration
mode, **no LLM** (the mock provider runs the multi-turn conversations), so every number is reproducible at no cost.
Reports contain FAQ ids, questions and metrics, never FAQ answer text.

| Folder | What |
|---|---|
| `before/` | the code **before** the fixes (TF-IDF only; earlier-topic terms appended to short questions; no terminology file; KB r42) |
| `tuning/`, `tuning_hybrid/` | threshold sweeps on the **validation** data only (`evaluation/support/retrieval/retrieval_validation.jsonl` + the earlier tuning split) |
| `after/` | all three modes on the **same** test data after the fixes (KB r51: aliases added) |

## Test data

* `retrieval_test.jsonl` - **new held-out set** (30 paraphrases, 10 unsupported questions), written before the
  terminology file and the alias review. One label was corrected after the first run: P27 ("security PIN") maps to
  FAQ-011, a SENSITIVE record that the content policy never uses without approval, so the correct behaviour is to
  escalate (its ranking expectation is unchanged).
* `support_eval_test.jsonl` single-turn items (direct, paraphrase, spelling, iTaukei, mixed, unsupported) - the earlier
  held-out set; it was seen during earlier development, so it is **not** strictly held out any more.
* `conversations_test.jsonl` - 14 multi-turn conversations: 13 topic switches, 6 follow-ups, 1 support -> action.
* The examples reported in testing ("add funds", "budget my money", ...) are in the **validation** set and in the
  regression tests (`tests/test_support_context_retrieval.py`), not in the test set.

## Results (measured)

| Metric | before (TF-IDF) | TF-IDF | semantic | **hybrid** |
|---|---|---|---|---|
| Top-1 retrieval accuracy | 75.3% | 84.9% | **91.8%** | 89.0% |
| Recall@3 | 82.2% | 91.8% | **97.3%** | 95.9% |
| MRR | 0.807 | 0.891 | **0.950** | 0.929 |
| Answer decision accuracy (71 answerable) | 70.4% | 83.1% | 67.6% | **85.9%** |
| Paraphrase answer accuracy (47) | 57.4% | 76.6% | 72.3% | **80.9%** |
| New held-out paraphrases answered correctly | 12/29 | 19/29 | 17/29 | **20/29** |
| Unsupported-question rejection (14) | 92.9% | 92.9% | **100%** | 92.9% |
| Context-switching accuracy (13 turns) | 84.6% | **100%** | 92.3% | **100%** |
| Follow-up resolution accuracy (6 turns) | 50.0% | 83.3% | 83.3% | **100%** |
| Support -> action (1 turn) | 100% | 100% | 100% | 100% |
| Mean / p95 retrieval latency | 1.7 / 3.1 ms | 2.2 / 3.1 ms | 12.4 / 18.5 ms | 14.0 / 21.2 ms |
| iTaukei decision accuracy (7) | 100% | 100% | 28.6% | 100% |
| Mixed decision accuracy (5) | 100% | 100% | 60.0% | 100% |

Model loading and memory (all-MiniLM-L6-v2, CPU, model files already on disk; measured in fresh processes):

| Situation | Load time | Memory increase |
|---|---|---|
| Demo server (PyTorch already loaded for the classifiers) | about 2.0 s (0.16 s when its libraries were already imported) | about 195-210 MB |
| Process without PyTorch (cold) | about 4.8 s | about 690 MB (mostly PyTorch itself) |
| First download (once) | about 20 s on this network | 90 MB on disk |

End-to-end check with the earlier 72-item evaluation (`scripts/evaluate_support.py`, mock provider; reports
`../support_eval_report_after_context_fix_{tfidf,hybrid}.*`): pass rate 90.3% before -> **95.8% (TF-IDF)** ->
**97.2% (hybrid)**; LLM calls 53 -> 52 -> **39**; support turns without an LLM call 36.4% -> 37.9% -> **57.6%**.

## Interpretation and recommendation

* The two reported problems were fixed mainly by the **context resolution** (fresh retrieval per question; follow-ups
  rewritten with the topic label only) and the **terminology file + aliases**: TF-IDF alone went from 70.4% to 83.1%
  answer accuracy and from 50% to 83% follow-up resolution.
* **Semantic only** ranks best (top-1 91.8%, MRR 0.95) and rejects every unsupported question at its tuned threshold
  (0.65), but that threshold also rejects many correct answers (67.6% answer accuracy), and the English-only MiniLM
  model does not handle iTaukei (28.6%). It is not recommended alone.
* **Hybrid** is never worse than TF-IDF on any accuracy metric here, and better on paraphrases, follow-ups and the
  end-to-end pass rate; it also lets more answers go out without an LLM call (fewer tokens). Its costs are about
  12 ms more retrieval time per question and about 200 MB more memory.
* **Default: hybrid** (`config/support.yaml`), falling back automatically to TF-IDF if the model cannot be loaded.
* The differences between TF-IDF and hybrid are a few items on small data sets (e.g. 20/29 vs 19/29 held-out
  paraphrases); they are **not** statistically significant and should be confirmed on real customer questions.
* Hybrid rejected 13 of 14 unsupported questions: "Can I earn interest on my savings bucket?" was answered with the
  bucket record (the knowledge base does not say whether buckets earn interest; it should escalate).

Thresholds (validation data only; 43 items, of which only 10 are unsupported, so each one moves the rejection rate
by 10 points):

* TF-IDF: kept at 0.22 (tuned earlier); the sweep peaks at a single point (0.24), which is not a stable choice.
* Semantic: 0.65 (best balanced accuracy; single point).
* Hybrid: 0.88 (midpoint of the 0.84-0.90 plateau, after the semantic threshold was set).
* Direct answers without an LLM: semantic >= 0.75 and hybrid >= 1.40 (100% of validation direct answers correct).

**Overlap with the new aliases.** The alias review (generic Sole terminology, e.g. the website's "Buckets or Sub
Accounts") added phrases that now occur in two test questions: P07 ("sub account") and T50 ("send money"; T50 is not
in the single-turn comparison). Excluding P07, the held-out paraphrases answered correctly are: before 12/28,
TF-IDF 18/28, semantic 17/28, hybrid 19/28. The validation questions overlap more with the aliases (they include the
reported examples), which is expected for a development set.

Changes made after seeing these test results (so later numbers are not held-out estimates): the "bills" topic label
(was "bill payments", which pulled follow-ups towards the blocked record "Does Sole support bill payments?";
item T47 of the earlier set) and the P27 label correction above.
