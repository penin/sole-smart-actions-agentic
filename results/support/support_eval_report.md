# Customer support (RAG) evaluation

Generated 2026-12-04 14:37:28 · provider: mock (scripted, not an LLM) · knowledge base: private (r42-c1f9b924, 42 records) · mode: academic_demo (drafts allowed, labelled) · 72 test items

## Automatic retrieval metrics (raw ranking of all records; cosine similarity, not probabilities)

| Slice | n | Top-1 | Recall@3 | MRR |
|---|---|---|---|---|
| overall | 55 | 85.5% | 98.2% | 0.914 |
| en | 43 | 81.4% | 97.7% | 0.89 |
| fj | 7 | 100.0% | 100.0% | 1.0 |
| mixed | 5 | 100.0% | 100.0% | 1.0 |
| category:account_specific | 1 | 0.0% | 100.0% | 0.333 |
| category:action_vs_support | 2 | 100.0% | 100.0% | 1.0 |
| category:ambiguous | 3 | 66.7% | 100.0% | 0.833 |
| category:conflict | 3 | 66.7% | 100.0% | 0.778 |
| category:direct | 8 | 100.0% | 100.0% | 1.0 |
| category:fijian | 7 | 100.0% | 100.0% | 1.0 |
| category:mixed | 5 | 100.0% | 100.0% | 1.0 |
| category:multi_turn | 3 | 66.7% | 100.0% | 0.833 |
| category:paraphrase | 18 | 83.3% | 94.4% | 0.894 |
| category:spelling | 5 | 80.0% | 100.0% | 0.9 |

## Automatic behaviour checks

* Overall pass rate: **90.3%**
* Unsupported-question rejection rate: **100.0%**
* Financial action vs support distinction: **100.0%**
* Support questions that created a draft or executed anything: **0**

| Category | Pass rate |
|---|---|
| account_specific | 100.0% |
| action_vs_support | 100.0% |
| ambiguous | 66.7% |
| conflict | 100.0% |
| direct | 100.0% |
| fijian | 100.0% |
| kb_update | 0.0% |
| mixed | 100.0% |
| multi_turn | 75.0% |
| paraphrase | 83.3% |
| prompt_injection | 100.0% |
| spelling | 80.0% |
| unsupported | 100.0% |
| website_change | 100.0% |

| Language | Pass rate |
|---|---|
| en | 88.3% |
| fj | 100.0% |
| mixed | 100.0% |

## Proxy metrics (need human review)

* Answer accuracy (expected record cited): 87.8%
* Groundedness proxy: 100.0%
* Automatic proxies only. Mock provider: composed answers are the record text, so groundedness is trivially high and says nothing about a real LLM.

## Cost and latency

* Support turns answered or escalated without an LLM call: **36.4%**
* LLM calls in the run: 53 · average tokens per support turn: 1749.8 (per LLM support turn: 2749.6; estimated by the mock (~4 characters per token))
* Retrieval latency: {'mean': 2.06, 'p95': 3.62} · end-to-end latency: {'mean': 74.7, 'p95': 13.4}

## Knowledge-base updates

* Success rate: **100.0%**
  * PASS add FAQ (draft, version 1)
  * PASS edit FAQ (new version, history kept)
  * PASS approve FAQ (eligible immediately)
  * PASS cache invalidated on change
  * PASS deactivate FAQ (no longer retrieved)
  * PASS invalid FAQ rejected
  * PASS invalid import rejected
  * PASS blocked records never retrieved
  * PASS last valid index kept after a corrupt file
  * PASS valid file reloaded after repair
  * PASS export / merge import round trip

iTaukei / mixed items needing fluent-speaker review: T32, T33, T34, T35, T36, T37, T38, T39, T40, T41, T42, T43

## Failures

* T13 (paraphrase) “How can I move money from one of my buckets into another one?”: answered from ['FAQ-009'], expected one of ['FAQ-008']
* T25 (paraphrase) “Can I take money out of my savings bucket?”: answered from ['FAQ-001'], expected one of ['FAQ-042']
* T26 (paraphrase) “How do I move money from Sole to my bank account?”: expected a support answer, got SUPPORT_ESCALATION
* T27 (spelling) “how do i ad a contct”: answered from ['FAQ-041'], expected one of ['FAQ-007']
* T44 (multi_turn) “What documents do we need for it?”: answered from ['FAQ-021'], expected one of ['FAQ-020']
* T49 (ambiguous) “Tell me about buckets”: answered from ['FAQ-008'], expected one of ['FAQ-001', 'FAQ-002', 'FAQ-012', 'FAQ-042']
* T71 (kb_update) “Can I schedule a recurring transfer?”: before SUPPORT_ANSWER, after SUPPORT_ANSWER ['FAQ-043']
