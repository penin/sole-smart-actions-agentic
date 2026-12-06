# Live budget / bucket-creation smoke test

Provider: parley / llama-4-maverick-17b. Mock Sole backend, synthetic data. Deterministic checks on backend state only. One run; LLM behaviour varies between runs.

Scenarios passed: **2/2** (shortcuts 0/0, LLM-only 2/2); turns passed: 2/2; LLM calls: 8 (budget 12); tokens in/out: 86161/392; estimated cost: USD 0.017565 (pricing-table estimate, not a provider charge).

| Scenario | Mode | Turn | Input | Result | Type | LLM calls | Tokens in/out | Latency ms | Failures |
|---|---|---|---|---|---|---|---|---|---|
| B6 LLM: create a Netflix bucket | llm | 1 | Create a Netflix bucket | pass | NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION | 4 | 43010/221 | 6492.53 |  |
| B8 LLM: create-and-fund never assumes the funding bucket | llm | 1 | Create a Netflix bucket and put $15 in it | pass | BUCKET_SELECTION_REQUIRED | 4 | 43151/171 | 7038.27 |  |
