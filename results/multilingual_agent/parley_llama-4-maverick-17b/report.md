# Multilingual agent evaluation (LIVE)

Provider: `{"provider": "parley", "model": "llama-4-maverick-17b", "mock": false}` · mode HYBRID_ALWAYS_LLM · LLM calls 233 · generated 2026-11-30T05:44:26+00:00

| Metric | en | fj | mixed |
|---|---|---|---|
| Cases | 18 | 20 | 18 |
| End-to-end task completion | 89% | 75% | 83% |
| Language detection | 100% | 100% | 100% |
| Classifier intent (advisory) | 100% | 94% | 94% |
| Deterministic entities | 100% | 100% | 100% |
| Amount interpretation | 100% | 100% | 100% |
| Financial correctness | 100% | 80% | 93% |
| Structured response validity | 100% | 100% | 96% |
| Native tool calling (all calls) | 92% | 86% | 83% |
| Response language | 100% | 100% | 100% |
| Replies from templates | 73% | 89% | 96% |
| LLM calls / turn | 2.4 | 2.3 | 2.5 |
| Mean latency (ms) | 3,315.0 | 3,724.3 | 3,705.2 |
| Input tokens / turn | 9,186.2 | 8,789.7 | 9,452.7 |
| Output tokens / turn | 113 | 129.4 | 135.9 |
| Est. cost / turn (USD) | 0.001933 | 0.001868 | 0.002006 |

## Failed cases and attributed causes

- **en**: en-12, en-17 · causes {'llm_reasoning_or_tool_choice': 2}
- **fj**: fj-08, fj-09, fj-10, fj-15, fj-17 · causes {'financial_outcome': 3, 'llm_reasoning_or_tool_choice': 5}
- **mixed**: mixed-10, mixed-15, mixed-17 · causes {'financial_outcome': 1, 'llm_reasoning_or_tool_choice': 3, 'llm_structured_output': 1}

## Switching, follow-up, name and spelling cases

- X-en-fj: PASS
- X-fj-en: PASS
- X-mixed-followup: PASS
- X-short-context: PASS
- X-names-en: PASS
- X-spelling-mixed: PASS
- X-spelling-fj: PASS
- X-io-not-authorisation: PASS

## Repeated cases (consistency)

| Case | Runs | Passed | Same outcome each run |
|---|---|---|---|
| fj-03 | 3 | 3 | yes |
| fj-07 | 3 | 3 | yes |
| mixed-07 | 3 | 3 | yes |
| fj-12 | 3 | 3 | yes |
| fj-16 | 3 | 3 | yes |
| X-en-fj | 3 | 3 | yes |

iTaukei wording of inputs and templates is pending fluent-speaker review; replies are in turns.csv.
