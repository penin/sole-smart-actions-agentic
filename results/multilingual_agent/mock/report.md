# Multilingual agent evaluation (MOCK provider: plumbing only, not LLM quality)

Provider: `{"provider": "mock", "model": "scripted-policy", "mock": true}` · mode HYBRID_ALWAYS_LLM · LLM calls 171 · generated 2026-12-02T12:39:50+00:00

| Metric | en | fj | mixed |
|---|---|---|---|
| Cases | 18 | 20 | 18 |
| End-to-end task completion | 100% | 100% | 100% |
| Language detection | 100% | 100% | 100% |
| Classifier intent (advisory) | 100% | 94% | 94% |
| Deterministic entities | 100% | 100% | 100% |
| Amount interpretation | 100% | 100% | 100% |
| Financial correctness | 100% | 100% | 100% |
| Structured response validity | 100% | 100% | 100% |
| Native tool calling (all calls) | 100% | 100% | 100% |
| Response language | 100% | 100% | 100% |
| Replies from templates | 69% | 96% | 100% |
| LLM calls / turn | 2.2 | 2.2 | 2.2 |
| Mean latency (ms) | 47.0 | 321.5 | 16.8 |
| Input tokens / turn | 6,484.6 | 6,464.9 | 6,532.0 |
| Output tokens / turn | 59.0 | 58.2 | 59.1 |
| Est. cost / turn (USD) | 0.000000 | 0.000000 | 0.000000 |

## Failed cases and attributed causes

- **en**: none · causes {}
- **fj**: none · causes {}
- **mixed**: none · causes {}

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
