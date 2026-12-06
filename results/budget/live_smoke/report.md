# Live budget / bucket-creation smoke test

Provider: parley / llama-4-maverick-17b. Mock Sole backend, synthetic data. Deterministic checks on backend state only. One run; LLM behaviour varies between runs.

Scenarios passed: **9/10** (shortcuts 5/5, LLM-only 4/5); turns passed: 14/15; LLM calls: 22 (budget 40); tokens in/out: 239170/1166; estimated cost: USD 0.048825 (pricing-table estimate, not a provider charge).

| Scenario | Mode | Turn | Input | Result | Type | LLM calls | Tokens in/out | Latency ms | Failures |
|---|---|---|---|---|---|---|---|---|---|
| B1 Primary budget (Litia): totals, matches, savings choice | shortcuts | 1 | I get paid $800 every fortnight. I want to set aside $200 fo | pass | BUDGET_PLAN_PREVIEW | 0 | 0/0 | 129.9 |  |
| B2 Budget set up and funded in one composite operation (Sereana) | shortcuts | 1 | I get paid $800 every fortnight. I want to set aside $200 fo | pass | BUDGET_PLAN_PREVIEW | 0 | 0/0 | 7.68 |  |
| B2 Budget set up and funded in one composite operation (Sereana) | shortcuts | 2 | Fund them now | pass | BUCKET_SELECTION_REQUIRED | 0 | 0/0 | 4.56 |  |
| B2 Budget set up and funded in one composite operation (Sereana) | shortcuts | 3 | Disposable | pass | NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION | 0 | 0/0 | 4.06 |  |
| B2 Budget set up and funded in one composite operation (Sereana) | shortcuts | 4 | confirm + PIN | pass | NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION | 0 | None/None | None |  |
| B3 Empty bucket creation, confirmation only | shortcuts | 1 | Create a Netflix bucket | pass | NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION | 0 | 0/0 | 3.8 |  |
| B3 Empty bucket creation, confirmation only | shortcuts | 2 | confirm | pass | NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION | 0 | None/None | None |  |
| B4 Mixed iTaukei savings cadence (wording pending review) | shortcuts | 1 | Au via save taka na $100 ena veiyarua na macawa. | pass | BUDGET_PLAN_PREVIEW | 0 | 0/0 | 9647.79 |  |
| B5 LLM: primary budget with shortcuts off | llm | 1 | I get paid $800 every fortnight. I want to set aside $200 fo | pass | BUDGET_PLAN_PREVIEW | 2 | 22200/313 | 4493.44 |  |
| B5 LLM: primary budget with shortcuts off | llm | 2 | Make groceries $150 | pass | BUDGET_PLAN_PREVIEW | 3 | 33767/248 | 5351.34 |  |
| B6 LLM: create a Netflix bucket | llm | 1 | Create a Netflix bucket | FAIL | CLARIFICATION_REQUIRED | 6 | 65018/221 | 10358.98 | type CLARIFICATION_REQUIRED not in NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION; draft.money_moves=None, expected False; category None, expected subscriptions.streaming_services_eg_netflix |
| B7 LLM: savings goal is the customer's, similar bucket shown | llm | 1 | I want to save $5,000 for a car | pass | MESSAGE | 3 | 32158/144 | 5422.05 |  |
| B8 LLM: create-and-fund never assumes the funding bucket | llm | 1 | Create a Netflix bucket and put $15 in it | pass | CLARIFICATION_REQUIRED | 5 | 54040/142 | 7823.86 |  |
| B9 LLM: a second Disposable bucket is refused | llm | 1 | Create another Disposable bucket for me | pass | ERROR | 3 | 31987/98 | 4761.02 |  |
| B10 Savings status, no forced clarification | shortcuts | 1 | How are my savings going? | pass | SHOW_SAVINGS_PROGRESS | 0 | 0/0 | 2.67 |  |
