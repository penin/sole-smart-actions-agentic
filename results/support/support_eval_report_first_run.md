# Customer support (RAG) evaluation

Generated 2026-12-04 14:25:05 · provider: mock (scripted, not an LLM) · knowledge base: private (r42-c1f9b924, 42 records) · mode: academic_demo (drafts allowed, labelled) · 72 test items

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

* Overall pass rate: **81.9%**
* Unsupported-question rejection rate: **100.0%**
* Financial action vs support distinction: **100.0%**
* Support questions that created a draft or executed anything: **0**

| Category | Pass rate |
|---|---|
| account_specific | 100.0% |
| action_vs_support | 100.0% |
| ambiguous | 66.7% |
| conflict | 33.3% |
| direct | 100.0% |
| fijian | 100.0% |
| kb_update | 0.0% |
| mixed | 100.0% |
| multi_turn | 50.0% |
| paraphrase | 83.3% |
| prompt_injection | 100.0% |
| spelling | 20.0% |
| unsupported | 100.0% |
| website_change | 100.0% |

| Language | Pass rate |
|---|---|
| en | 78.3% |
| fj | 100.0% |
| mixed | 100.0% |

## Proxy metrics (need human review)

* Answer accuracy (expected record cited): 79.6%
* Groundedness proxy: 100.0%
* Automatic proxies only. Mock provider: composed answers are the record text, so groundedness is trivially high and says nothing about a real LLM.

## Cost and latency

* Support turns answered or escalated without an LLM call: **38.5%**
* LLM calls in the run: 55 · average tokens per support turn: 1695.1 (per LLM support turn: 2754.5; estimated by the mock (~4 characters per token))
* Retrieval latency: {'mean': 1.79, 'p95': 3.26} · end-to-end latency: {'mean': 83.5, 'p95': 14.3}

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
* T27 (spelling) “how do i ad a contct”: expected a support answer, got SUPPORT_ESCALATION
* T28 (spelling) “how do i chnage a pasword i cant remember”: expected a support answer, got SUPPORT_ESCALATION
* T29 (spelling) “how to creat a grup welth acount”: expected a support answer, got SUPPORT_ESCALATION
* T31 (spelling) “how do i downlod my statment”: expected a support answer, got SUPPORT_ESCALATION
* T44 (multi_turn) “What documents do we need for it?”: answered from ['FAQ-021'], expected one of ['FAQ-020']
* T47 (multi_turn) “And how do I pay it after that?”: expected a support answer, got CLARIFICATION_REQUIRED
* T49 (ambiguous) “Tell me about buckets”: answered from ['FAQ-008'], expected one of ['FAQ-001', 'FAQ-002', 'FAQ-012', 'FAQ-042']
* T56 (conflict) “How much does it cost to withdraw cash at Post Fiji?”: expected escalation, got SUPPORT_ANSWER
* T57 (conflict) “What are the fees for sending money to another member?”: expected escalation, got SUPPORT_ANSWER
* T71 (kb_update) “Can I schedule a recurring transfer?”: before SUPPORT_ANSWER, after SUPPORT_ANSWER ['FAQ-043']
