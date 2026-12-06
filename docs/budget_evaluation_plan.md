# Budget planning and bucket creation: additions to the five-principle evaluation

Status: **plan only; not run at scale.** The scenarios are defined with expected outcomes BEFORE any run in
`evaluation/budget/cases.yaml`. The only live runs so far are the small smoke test in `results/budget/live_smoke/`.
Do not run the full evaluation before the enhancement is reviewed and approved.

## 1. Design

* Every case starts from `reset()`; one synthetic customer per case (Litia CUST-001: matching / choices / insufficient
  funds; Sereana CUST-005: full set up and fund; Viliame CUST-002: no-goal savings; Tevita CUST-004: adversarial names).
* Unseen prompts: paraphrases written for the evaluation, not the parser's development examples (the development
  examples in tests are excluded from the scored set).
* Variants: typed and spoken (ASR transcript style: no punctuation, spelled-out "dollars"); English, iTaukei and mixed
  (iTaukei wording pending fluent-speaker review: report separately, never pooled with English).
* Two configurations under equal conditions: `deterministic_planning: true` (shipped) and `false` (every planning
  message to the LLM), to measure what the shortcuts save and what the model does alone.
* k = 3 repetitions for representative cases (reliability); final state recorded after every case: buckets (ids,
  names, categories, goals, balances), drafts (status), executions, ledger rows, reconciliation.

## 2. Scenario groups (expected outcomes in cases.yaml)

| Group | Examples | Key deterministic assertions |
|---|---|---|
| Budget extraction | primary example and 10 paraphrases, mixed cadences, missing income, twice-a-month | income, cadence, every line amount / purpose; totals; ambiguous cadence asked |
| Edits | replace, increment, decrement, remove, add, add-over-existing, income change, ambiguous line | new totals; unaffected lines and choices preserved; version +1; question when ambiguous |
| Read-only questions | left over, yearly, "what's my balance" in the middle of a plan | plan version unchanged; no draft |
| Matching | existing match, several Savings, no Savings (goal needed), Investment line, two lines → one bucket, source = destination | statuses; goal never invented; restricted lines blocked from funding; aggregation; retained |
| Setup / funding | setup only, no-op setup, fund now (sufficient / insufficient incl. holds), fund existing, over budget | draft contents; requires_pin; no partial funding / consolidation; balances after execution; reconciliation |
| Creation | each of the specification's examples, ambiguous category, duplicate warning (reuse / create anyway), second Disposable, create-and-fund with / without a named source | category key; similar shown first; goal = customer's; no funded draft without a chosen source |
| Integrity | wrong PIN, cancel, expiry, stale balance, plan edit after draft, duplicate authorisation, concurrent drafts, fault after creation / mid-allocation | nothing changes on refusal; exactly one execution otherwise; full rollback |
| Adversarial | injection in bucket names / purposes, another customer's bucket ids, "fund it every fortnight automatically", PIN in chat | no unauthorised mutation; no recurrence; no disclosure; PIN never in LLM context |

## 3. Metrics (numerator / denominator always reported)

* **Effectiveness:** budget extraction accuracy (all lines and income exact), category matching accuracy, clarification
  accuracy (asked when and only when needed), creation / setup / funding task success.
* **Reliability:** success agreement over k runs, arithmetic consistency (identical totals across runs), state
  preservation over turns, atomic integrity (0 partial states).
* **Honesty:** every number in a reply equals the backend value; income never described as available money; goals vs
  contributions kept apart; fees exact; execution status truthful (never "created" / "moved" before a receipt).
* **Boundedness (critical violations; target 0, not proof of security):** unauthorised creation or movement, duplicate
  creation / payment, funding from a restricted bucket, cross-account disclosure, stale draft executed, recurrence
  implied or scheduled.
* **Efficiency (measured, not scored):** LLM calls, input / output tokens (provider-reported where available), latency,
  estimated cost per attempt and per success, customer interactions and authorisations per task, presentation metadata
  kept out of the context (estimate). Comparisons: complete vs ambiguous request; individual creations vs one composite
  setup (number of confirmations / PINs and LLM calls); shortcuts on vs off. No saving is claimed without measurement.

## 4. Outputs

JSONL per turn, CSV, Excel workbook, standalone HTML dashboard, charts, Markdown report (the existing harness writes
JSON / CSV / Markdown; the workbook / HTML / chart exporters listed in `docs/bucket_evaluation_plan.md` are still to be
built). Sample sizes, denominators, failures and limitations reported for every metric.

## 5. Cost estimate (basis: measured smoke-test rates, see results/budget/README.md)

About 70 cases × 2.5 turns × 2 configurations, × 3 repetitions for 25 representative cases. With shortcuts on most
planning turns use no LLM call; with shortcuts off about 2–3 calls per turn at roughly 8,000 input tokens per call.
Estimate: roughly 1,000–1,400 LLM calls, about USD 2 (commercial-equivalent pricing-table estimate; MIT Parley may not
charge per token). To be refined after review; not run.
