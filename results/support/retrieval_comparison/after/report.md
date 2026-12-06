# Support retrieval comparison (after)

Knowledge base: private (42 records, version r51-56d587a1), academic demonstration mode, no LLM (mock provider for conversations).

Single-turn items: 87 (71 answerable, 14 unsupported). Conversation turns: {'independent': 13, 'follow_up': 6, 'action': 1}.

| Metric | tfidf | semantic | hybrid |
|---|---|---|---|
| Top-1 retrieval accuracy (%) | 84.9 | 91.8 | 89.0 |
| Recall@3 (%) | 91.8 | 97.3 | 95.9 |
| MRR | 0.891 | 0.95 | 0.929 |
| Answer decision accuracy, answerable items (%) | 83.1 | 67.6 | 85.9 |
| Paraphrase top-1 (%) | 78.7 | 89.4 | 85.1 |
| Paraphrase answer accuracy (%) | 76.6 | 72.3 | 80.9 |
| Unsupported-question rejection (%) | 92.9 | 100.0 | 92.9 |
| Context-switching accuracy (%) | 100.0 | 92.3 | 100.0 |
| Follow-up resolution accuracy (%) | 83.3 | 83.3 | 100.0 |
| Support -> action turns correct (%) | 100.0 | 100.0 | 100.0 |
| Relevance threshold | 0.22 | 0.65 | 0.88 |
| Mean retrieval latency (ms) | 2.2 | 12.35 | 14.04 |
| p95 retrieval latency (ms) | 3.06 | 18.52 | 21.18 |
| Model loading time (ms) | None | 188.7 | 188.7 |
| Mode warm-up incl. index build (ms) | 0.0 | 467.7 | 0.0 |
| Process memory increase (MB) | 0.0 | 194.3 | 0.0 |

## By data source

| Source | tfidf | semantic | hybrid |
|---|---|---|---|
| retrieval_test answerable correct | 19/29 | 17/29 | 20/29 |
| retrieval_test unsupported rejected | 9/10 | 10/10 | 9/10 |
| retrieval_test top-1 (%) | 70.0 | 86.7 | 76.7 |
| support_eval_test answerable correct | 40/42 | 31/42 | 41/42 |
| support_eval_test unsupported rejected | 4/4 | 4/4 | 4/4 |
| support_eval_test top-1 (%) | 95.3 | 95.3 | 97.7 |

retrieval_test = new held-out set written before the terminology file; support_eval_test = the earlier held-out set (seen during earlier development, so no longer strictly held out).

## By language (single-turn decision accuracy / top-1)

| Language | tfidf | semantic | hybrid |
|---|---|---|---|
| en (n=75) | 82.7 / 81.7 | 78.7 / 90.0 | 85.3 / 86.7 |
| fj (n=7) | 100.0 / 100.0 | 28.6 / 100.0 | 100.0 / 100.0 |
| mixed (n=5) | 100.0 / 100.0 | 60.0 / 100.0 | 100.0 / 100.0 |

iTaukei and mixed items were written by the development team and are pending fluent-speaker review; these numbers do not show that Fijian retrieval is accurate.
Memory is the increase in the process's resident memory when the mode was first switched on (the embedding model is loaded once and shared by the semantic and hybrid modes).
