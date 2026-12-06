# Bucket results (2026-12-06)

## `live_smoke/`: small live smoke test (not the full evaluation)

`scripts/smoke_buckets_live.py --max-llm-calls 80`, MIT Parley `llama-4-maverick-17b`, mock Sole backend, synthetic
data, deterministic checks only (no LLM judge). One run; LLM behaviour varies between runs.

* **15/15 scenarios, 20/20 turns passed**; 48 LLM calls (budget 80); provider-reported tokens 370,202 in / 2,568 out
  (about 7,700 input tokens per call: system prompt + 21 tool schemas + context); estimated cost USD 0.076 (pricing-table
  estimate, not a provider charge); 2 turns completed with no LLM call (bucket picked from the picker); median latency
  of an LLM turn 4.5 s (max 15.2 s); turns without an LLM about 4 ms.

History, reported as it happened:

1. **First run: 14/15.** S3 ("Send $20 to Jone Ratu's Education bucket ...") went to Jone's *Disposable* bucket: the
   model prepared the transfer without looking up the recipient bucket the customer named, so the backend default
   applied. Fixed in code: `prepare_transfer` now resolves a recipient bucket the customer named in that turn (or asks
   which one), never falling back to the default (`tests/test_buckets.py::test_a_named_recipient_bucket_is_never_replaced_by_the_default`).
   A re-run of S3 then failed differently (the model answered CONTACT_SELECTION_REQUIRED after a unique contact match,
   twice); fixed with a last-resort deterministic completion when the contact and amount are already known
   (`test_an_unusable_llm_reply_after_a_unique_contact_still_reaches_the_draft`).
2. **Second full run: 15/15** (the files in `live_smoke/`). On inspection, S14's reply contained placeholders
   ("It needs FJD ? including the fee ...") although its checks passed: after the backend refused a locked Savings
   bucket, the insufficient-funds message lacked the backend figures. Fixed (the refusal now carries the eligible total
   and shortfall, and a message without figures uses a generic sentence, never "?"), the smoke script now fails any
   reply with a placeholder, and a regression test was added
   (`test_insufficient_funds_after_a_restricted_named_bucket_shows_real_figures`).
3. **Re-check of S5 and S14** (`live_smoke_recheck/`): both pass with real figures (7 LLM calls).

Observations, not failures: in S10 the model's own English text says "You can spend up to 750.75 FJD" (the
unrestricted total) without saying that one payment can use at most the largest bucket (210.00); in S12 the
affordability answer is correct but does not mention buckets. Enquiry replies in English are model-written (checked for
internal identifiers and audited numbers); iTaukei replies use templates.

Total live usage today for buckets: 48 + 47 (first run) + 4 (S3 re-run) + 4 (S3 debug) + 7 (re-check) = about 110
LLM calls, estimated about USD 0.17.
