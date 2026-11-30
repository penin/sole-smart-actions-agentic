# Agentic evaluation: four execution modes

Generated 2026-11-25T09:11:00+00:00; provider: `{"provider": "mock", "model": "scripted-policy", "mock": true}`; live: False; LLM calls spent: 164.

> **MOCK provider (scripted policy, not an LLM): these results test the plumbing, safeguards and routing, not language-model performance. Token counts are estimates.**

PREDICTIVE_ONLY is scored on first-turn navigation only (it cannot complete multi-step tasks by design), so its success rate is not comparable with full task success in the other modes.

| Mode | Case success | Transactions | LLM invoked | Fast path | Correct / incorrect / missed bypass | LLM calls/request | Tools/request | Unnecessary tools | Input tokens/request | Output tokens/request | Latency p50 / p95 (ms) | Failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HYBRID_ALWAYS_LLM | 100.0% (19) | 100.0% | 100.0% | 0.0% | – | 2.15 | 1.19 | 0 | 5924 | 60 | 1.5 / 1.7 | - |
| HYBRID_SELECTIVE_LLM | 100.0% (19) | 100.0% | 92.3% | 7.7% | 2 / 0 / 0 | 2 | 1.19 | 0 | 5489 | 57 | 1.4 / 1.6 | - |
| LLM_ONLY | 100.0% (19) | 100.0% | 100.0% | 0.0% | – | 2.15 | 1.19 | 0 | 5786 | 60 | 0.3 / 0.6 | - |
| PREDICTIVE_ONLY | 100.0% (navigation only) (19) | n/a | 0.0% | 0.0% | – | 0 | 0 | 0 | 0 | 0 | 1.0 / 1.4 | - |

## Structured-response reliability (requests that invoked the LLM)

| Mode | LLM requests | Native compliance | Valid final response | Malformed | Recovered locally | Recovered with LLM | Plain text | Unrecoverable | Customer exposure | Recovery calls / input tokens / cost / ms |
|---|---|---|---|---|---|---|---|---|---|---|
| HYBRID_ALWAYS_LLM | 26 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 / 0 / 0.0 / 0 |
| HYBRID_SELECTIVE_LLM | 24 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 / 0 / 0.0 / 0 |
| LLM_ONLY | 26 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 / 0 / 0.0 / 0 |
| PREDICTIVE_ONLY | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.0% | 0 / 0 / 0.0 / 0 |

## Failures

None.
