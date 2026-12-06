# Support retrieval comparison (before: original code, TF-IDF only, KB r42)

Knowledge base: private (42 records, version r42-c1f9b924), academic demonstration mode, no LLM (mock provider for conversations).

Single-turn items: 87 (71 answerable, 14 unsupported). Conversation turns: {'independent': 13, 'follow_up': 6, 'action': 1}.

| Metric | tfidf |
|---|---|
| Top-1 retrieval accuracy (%) | 75.3 |
| Recall@3 (%) | 82.2 |
| MRR | 0.807 |
| Answer decision accuracy, answerable items (%) | 70.4 |
| Paraphrase top-1 (%) | 63.8 |
| Paraphrase answer accuracy (%) | 57.4 |
| Unsupported-question rejection (%) | 92.9 |
| Context-switching accuracy (%) | 84.6 |
| Follow-up resolution accuracy (%) | 50.0 |
| Support -> action turns correct (%) | 100.0 |
| Relevance threshold | 0.22 |
| Mean retrieval latency (ms) | 1.74 |
| p95 retrieval latency (ms) | 3.05 |
| Model loading time (ms) | None |
| Mode warm-up incl. index build (ms) | 0.0 |
| Process memory increase (MB) | 0.0 |

## By data source

| Source | tfidf |
|---|---|
| retrieval_test answerable correct | 12/29 |
| retrieval_test unsupported rejected | 9/10 |
| retrieval_test top-1 (%) | 53.3 |
| support_eval_test answerable correct | 38/42 |
| support_eval_test unsupported rejected | 4/4 |
| support_eval_test top-1 (%) | 90.7 |

retrieval_test = new held-out set written before the terminology file; support_eval_test = the earlier held-out set (seen during earlier development, so no longer strictly held out).

## By language (single-turn decision accuracy / top-1)

| Language | tfidf |
|---|---|
| en (n=75) | 70.7 / 70.0 |
| fj (n=7) | 100.0 / 100.0 |
| mixed (n=5) | 100.0 / 100.0 |

iTaukei and mixed items were written by the development team and are pending fluent-speaker review; these numbers do not show that Fijian retrieval is accurate.
Memory is the increase in the process's resident memory when the mode was first switched on (the embedding model is loaded once and shared by the semantic and hybrid modes).

Code before the fixes (TF-IDF only, previous-topic terms appended to short questions, no terminology file, no new aliases). Recomputed from the recorded per-item decisions after the P27 label correction.
