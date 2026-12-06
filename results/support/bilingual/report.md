# Bilingual support evaluation (English / iTaukei / mixed)

Private knowledge base (43 records, English + prepared iTaukei answers), academic demonstration mode, mock provider (no LLM cost). iTaukei and mixed questions are development-team drafts **pending fluent-speaker review**; these results do not show that Fijian support is accurate.

| Metric | tfidf | semantic | hybrid |
|---|---|---|---|
| Overall accuracy (46 items) | 76.1 | 76.1 | 78.3 |
| en: accuracy (n=8) | 50.0 | 62.5 | 75.0 |
| en: answerable correct | 42.9 | 57.1 | 71.4 |
| en: top-1 / MRR | 57.1 / 0.676 | 85.7 / 0.929 | 71.4 / 0.776 |
| en: answered in the question's language | 100.0 | 100.0 | 100.0 |
| en: prepared answer (no LLM text) | 0.0 | 25.0 | 20.0 |
| fj: accuracy (n=24) | 70.8 | 70.8 | 70.8 |
| fj: answerable correct | 57.1 | 57.1 | 57.1 |
| fj: top-1 / MRR | 57.1 / 0.685 | 42.9 / 0.618 | 42.9 / 0.618 |
| fj: answered in the question's language | 100.0 | 100.0 | 100.0 |
| fj: prepared answer (no LLM text) | 25.0 | 25.0 | 25.0 |
| mixed: accuracy (n=14) | 100.0 | 92.9 | 92.9 |
| mixed: answerable correct | 100.0 | 90.9 | 90.9 |
| mixed: top-1 / MRR | 100.0 / 1.0 | 90.9 / 0.939 | 90.9 / 0.939 |
| mixed: answered in the question's language | 100.0 | 100.0 | 100.0 |
| mixed: prepared answer (no LLM text) | 27.3 | 30.0 | 30.0 |
| paraphrase items correct | 68.8 (n=32) | 68.8 (n=32) | 71.9 (n=32) |
| blocked items correct | 100.0 (n=5) | 100.0 (n=5) | 100.0 (n=5) |
| unsupported items correct | 75.0 (n=4) | 75.0 (n=4) | 75.0 (n=4) |
| action items correct | 100.0 (n=5) | 100.0 (n=5) | 100.0 (n=5) |
| conversation independent turns | 100.0 (n=4) | 100.0 (n=4) | 100.0 (n=4) |
| conversation follow_up turns | 100.0 (n=3) | 100.0 (n=3) | 100.0 (n=3) |
| conversation action turns | 100.0 (n=1) | 100.0 (n=1) | 100.0 (n=1) |
| Blocked records answered | 0 | 0 | 0 |
| Actions answered as support | 0 | 0 | 0 |
| LLM calls (46 items) | 48 | 47 | 46 |
| Support turns without an LLM call (%) | 22.0 | 24.4 | 26.8 |
| Estimated LLM tokens (mock prompt size) | 154083 | 151519 | 149419 |
| Mean retrieval latency (ms) | 10.28 | 55.88 | 13.24 |
| Mean end-to-end latency excl. real LLM (ms) | 222.3 | 84.8 | 45.2 |

## Embedding models (semantic-only ranking of the test paraphrases)

| Model | en top-1 / MRR | fj top-1 / MRR | mixed top-1 / MRR | load + index (ms) | query (ms) |
|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | 85.7 / 0.929 | 50.0 / 0.648 | 72.7 / 0.826 | 9314.1 | 21.24 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 71.4 / 0.857 | 28.6 / 0.375 | 63.6 / 0.788 | 4307.6 | 52.98 |
| intfloat/multilingual-e5-small | 71.4 / 0.814 | 57.1 / 0.695 | 90.9 / 0.955 | 6247.4 | 45.08 |
