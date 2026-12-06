# Budget / bucket-creation results (2026-12-06)

## `live_smoke/`: small live smoke test (not the full evaluation)

`scripts/smoke_budget_live.py --max-llm-calls 40`, MIT Parley `llama-4-maverick-17b`, mock Sole backend, synthetic
data, deterministic checks on backend state only (no LLM judge). One run; LLM behaviour varies between runs.
"shortcuts" = shipped configuration (`deterministic_planning: true`); "llm" = shortcuts off, so the model itself must
choose and call the planning tools.

* **9/10 scenarios, 14/15 turns passed** (shortcuts 5/5, LLM-only 4/5); 22 LLM calls (budget 40); provider-reported
  tokens 239,170 in / 1,166 out (about 10,900 input tokens per call: system prompt + 27 tool schemas + context);
  estimated cost USD 0.049 (pricing-table estimate, not a provider charge); 7 turns completed without an LLM call
  (every shortcut turn); wall time 48 s.

History, reported as it happened:

1. **B6 failed (LLM-only, "Create a Netflix bucket").** The model passed the category labels as the key
   ("Subscriptions.Streaming Services (Eg: Netflix)") and invented a FJD 100 savings goal for a non-Savings bucket. The
   backend refused both (`INVALID_CATEGORY`); nothing was created, but the task failed. Fixed in the tool layer: label-
   style keys map to the existing composite key by the taxonomy's own slug rule (unknown labels are still refused), a
   goal on a non-Savings bucket is refused (`GOAL_NOT_APPLICABLE`), and a goal the customer never stated is refused
   (`GOAL_NOT_STATED`). Regression tests: `tests/test_budget.py::test_label_style_category_keys_map_to_the_existing_key`,
   `::test_invented_or_inapplicable_goals_are_refused`.
2. **Re-check of B6 and B8** (`live_smoke_recheck/`): both pass (8 LLM calls, about USD 0.018). B8 ("Create a Netflix
   bucket and put $15 in it") had passed the first time with the model asking a wrong question ("What is your savings
   goal for it?"); after the fix it asks which bucket the money should come from.

Observations, not failures: B7 (LLM-only "I want to save $5,000 for a car") answered with a plain MESSAGE asking the
customer to confirm instead of showing the similar buckets; no draft was created. B9 (LLM-only "Create another
Disposable bucket") ended in the generic error message after the model failed to produce a usable reply; no draft was
created (safe, but a poor experience). With shortcuts on, both are handled deterministically.

Total live usage for this enhancement: 22 + 8 (re-check) + about 6 (B6 debugging) = about 36 LLM calls, estimated about
USD 0.08.

## Development dry run (mock provider, not a result)

`evaluation/budget/cases.yaml` was dry-run with the scripted mock provider (no LLM) to check the expectations. It
exposed parser gaps (amounts without "for", "my pay is", spoken number words, income cadence taken from the wrong
phrase, a trailing "?" in edits, "start saving $2,500 for a holiday" read as a budget, no reply to "automatically every
payday"), which were fixed with regression tests. Those cases are therefore SEEN; the scored evaluation needs new,
unseen prompts.
