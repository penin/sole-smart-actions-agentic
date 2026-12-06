# Support retrieval comparison (after_bilingual)

Knowledge base: private (43 records, version r94-7057d24b), academic demonstration mode, no LLM (mock provider for conversations).

Single-turn items: 87 (71 answerable, 14 unsupported). Conversation turns: {'independent': 13, 'follow_up': 6, 'action': 1}.

| Metric | tfidf | semantic | hybrid |
|---|---|---|---|
| Top-1 retrieval accuracy (%) | 82.2 | 90.4 | 87.7 |
| Recall@3 (%) | 90.4 | 95.9 | 94.5 |
| MRR | 0.874 | 0.939 | 0.916 |
| Answer decision accuracy, answerable items (%) | 81.7 | 77.5 | 85.9 |
| Paraphrase top-1 (%) | 74.5 | 89.4 | 85.1 |
| Paraphrase answer accuracy (%) | 74.5 | 72.3 | 80.9 |
| Unsupported-question rejection (%) | 92.9 | 100.0 | 92.9 |
| Context-switching accuracy (%) | 100.0 | 92.3 | 100.0 |
| Follow-up resolution accuracy (%) | 66.7 | 83.3 | 100.0 |
| Support -> action turns correct (%) | 100.0 | 100.0 | 100.0 |
| Relevance threshold | 0.22 | 0.65 | 0.88 |
| Mean retrieval latency (ms) | 6.39 | 34.74 | 36.08 |
| p95 retrieval latency (ms) | 11.88 | 52.37 | 61.85 |
| Model loading time (ms) | None | 356.7 | 356.7 |
| Mode warm-up incl. index build (ms) | 0.0 | 1494.1 | 1.0 |
| Process memory increase (MB) | 0.0 | 230.2 | 0.0 |

## By data source

| Source | tfidf | semantic | hybrid |
|---|---|---|---|
| retrieval_test answerable correct | 18/29 | 17/29 | 20/29 |
| retrieval_test unsupported rejected | 9/10 | 10/10 | 9/10 |
| retrieval_test top-1 (%) | 66.7 | 86.7 | 76.7 |
| support_eval_test answerable correct | 40/42 | 38/42 | 41/42 |
| support_eval_test unsupported rejected | 4/4 | 4/4 | 4/4 |
| support_eval_test top-1 (%) | 93.0 | 93.0 | 95.3 |

retrieval_test = new held-out set written before the terminology file; support_eval_test = the earlier held-out set (seen during earlier development, so no longer strictly held out).

## By language (single-turn decision accuracy / top-1)

| Language | tfidf | semantic | hybrid |
|---|---|---|---|
| en (n=75) | 81.3 / 78.3 | 78.7 / 90.0 | 85.3 / 86.7 |
| fj (n=7) | 100.0 / 100.0 | 100.0 / 83.3 | 100.0 / 83.3 |
| mixed (n=5) | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |

iTaukei and mixed items were written by the development team and are pending fluent-speaker review; these numbers do not show that Fijian retrieval is accurate.
Memory is the increase in the process's resident memory when the mode was first switched on (the embedding model is loaded once and shared by the semantic and hybrid modes).
