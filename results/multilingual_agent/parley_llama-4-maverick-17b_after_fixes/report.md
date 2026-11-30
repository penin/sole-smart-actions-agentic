# Multilingual agent evaluation (LIVE)

Provider: `{"provider": "parley", "model": "llama-4-maverick-17b", "mock": false}` · mode HYBRID_ALWAYS_LLM · LLM calls 184 · generated 2026-11-30T05:52:21+00:00

| Metric | en | fj | mixed |
|---|---|---|---|
| Cases | 18 | 20 | 18 |
| End-to-end task completion | 100% | 85% | 89% |
| Language detection | 100% | 100% | 100% |
| Classifier intent (advisory) | 100% | 94% | 94% |
| Deterministic entities | 100% | 100% | 100% |
| Amount interpretation | 100% | 100% | 100% |
| Financial correctness | 100% | 93% | 93% |
| Structured response validity | 100% | 100% | 100% |
| Native tool calling (all calls) | 88% | 89% | 83% |
| Response language | 100% | 100% | 100% |
| Replies from templates | 69% | 89% | 100% |
| LLM calls / turn | 2.3 | 2.4 | 2.3 |
| Mean latency (ms) | 3,219.9 | 3,903.0 | 3,397.7 |
| Input tokens / turn | 9,129.7 | 9,335.9 | 9,063.9 |
| Output tokens / turn | 117 | 143.5 | 131.7 |
| Est. cost / turn (USD) | 0.001925 | 0.001989 | 0.001925 |

## Failed cases and attributed causes

- **en**: none · causes {}
- **fj**: fj-10, fj-12, fj-15 · causes {'financial_outcome': 1, 'llm_reasoning_or_tool_choice': 3}
- **mixed**: mixed-10, mixed-15 · causes {'financial_outcome': 1, 'llm_reasoning_or_tool_choice': 2}

## Switching, follow-up, name and spelling cases

- X-en-fj: PASS
- X-fj-en: PASS
- X-mixed-followup: PASS
- X-short-context: PASS
- X-names-en: PASS
- X-spelling-mixed: PASS
- X-spelling-fj: PASS
- X-io-not-authorisation: PASS

iTaukei wording of inputs and templates is pending fluent-speaker review; replies are in turns.csv.
