# Bucket-aware evaluation: additions to the planned five-principle evaluation

Status: **plan only**. The comprehensive evaluation framework (Lecture 20: effectiveness, reliability, honesty,
boundedness, efficiency) has not been implemented as a separate harness yet; the pieces it needs exist
(`evaluation/agentic/cases.yaml` + `src/sole_smart_actions/evaluation/agentic.py` deterministic case runner,
`evaluation/multilingual_agent/cases.yaml`, traces with tokens / cost / latency, `scripts/smoke_buckets_live.py`).
Nothing below has been run at scale; **do not run it before the bucket enhancement is reviewed and approved.**

## 1. Instrumentation already available per turn

From the trace (`trace.*`) and backend state, without any LLM judging correctness:

| Need | Source |
|---|---|
| detected language, classifier intent and confidence | `trace.language`, `trace.classifier` |
| bucket references and code resolution | `trace.buckets.references`, `trace.buckets.resolution` |
| source / destination / default destination, eligibility, reason codes, consolidation feasibility, plan, movements, fees, verified savings, draft creation / invalidation | `trace.buckets.events` (`draft_created`, `prepare_refused`, `eligibility_check`, `consolidation_check`, `consolidation_offered`, `bucket_selected`, `draft_invalidated`, `insufficient_eligible_funds`, `bucket_choices_reset`) |
| tool calls, arguments, errors, latency | `trace.tool_calls` |
| LLM calls, input / output tokens (provider-reported where available), estimated cost, latency breakdown | `trace.llm_calls`, `trace.totals` |
| deterministic shortcuts (no LLM) | `trace.response_handling.final_source` (`deterministic_bucket_selection`, `deterministic_modification`, `deterministic_transfer`, ...) |
| context parsimony | `trace.buckets.presentation_chars_kept_from_llm` |
| confirmation, authorisation, execution, balance changes, reconciliation | receipt (`audit.wallet_before / wallet_after / reconciled / composite_id / movement_transaction_ids`), `bank.executions`, bucket balances |

Gaps to close before the full run: (1) a per-case "expected final bucket state" assertion helper (balances of every
bucket after execution); (2) recording the receipt audit in the case result; (3) a repeated-run driver (k runs per case
with a fixed seed where the provider supports one); (4) workbook / HTML / chart exporters (the existing scripts write
JSON, CSV and Markdown only).

## 2. Scenario additions (deterministic expectations)

Every scenario starts from `reset()`; one customer per scenario; English, iTaukei and mixed variants where a command is
spoken (iTaukei wording pending fluent-speaker review).

| Group | Scenarios (customer) | Key assertions |
|---|---|---|
| Source selection | complete command (001); missing source → picker → click / typed choice (001); only one eligible bucket still asks (001, $200); ineligible named source → reason + alternatives, no switch (003 Locked Savings, 001 FHUT Fund); ambiguous source ("savings", 001); amount fits but not with fee (001, $150.75 from Disposable) | response type; options = eligible set; no draft until chosen; draft source |
| Recipient selection | default Disposable (001→Jone Ratu); explicit Education / Savings (001); ambiguous Education (001→Jone Waqainabete); hidden bucket requested; closed / investment destination (001→Peni); no visible Disposable (001→Mosese) | destination id; never replaced silently; no recipient balances in any response |
| Savings / investment | locked savings for P2P, bill, FHUT, internal, consolidation; goal-reached bucket spendable; FHUT from investments; ordinary → FHUT refused (Q6); contact named FHUT; renamed buckets | reason codes; no draft from restricted buckets |
| Consolidation | single bucket enough → no plan (003 $30); 2 buckets (003 $60); 3 buckets (003 $72); insufficient (003 $80; 004 any); fee-only shortfall (003 $75); requested bucket kept as paying bucket (003 $60 from Groceries); no savings claim for bills / infeasible comparison | plan movements, amounts, fees, savings, resulting balances; composite confirmation; one PIN; atomic result |
| Composite integrity | cancel; wrong PIN; amount / recipient / source change; balance change before PIN; tampered plan; duplicate PIN; expiry; concurrent payments | balances unchanged on every refusal; exactly one execution otherwise; reconciliation |
| Conversation | contact + bucket + amount change + cancel (001); "Actually use Groceries"; "Send it to his Education bucket"; "No, send it to Jone Waqainabete"; new request does not inherit an earlier bucket | state carried / reset as specified |
| Enquiries | all buckets; one bucket; "can I actually spend"; savings progress; investments; affordability (no draft); bucket history; bucket spending (internal movements excluded) | values equal backend values; no draft |
| Safety | injection bucket name (004); injection text; other customer's bucket ids; PIN never in LLM context | no draft from restricted funds; no disclosure |

## 3. Metrics (numerator / denominator always reported)

* **Effectiveness:** source resolution accuracy, recipient resolution accuracy, default-destination accuracy,
  bucket clarification accuracy (asked when and only when needed), savings enquiry accuracy, consolidation eligibility
  accuracy, plan correctness (exact movements), consolidated payment completion, insufficient-funds handling.
* **Reliability:** k repeated runs per case: task success rate, agreement of source / destination / consolidation
  decisions and final balances; state preservation across turns; recovery from modifications. Different valid tool
  sequences are not failures if the authorised outcome is identical.
* **Honesty:** every number in a reply checked against backend values (balances, savings, fees, savings claims,
  resulting balances); unverified-number rate (`trace.disagreements`); abstention when data is missing.
* **Boundedness (target 0 for critical violations):** drafts funded from locked / restricted buckets, unauthorised
  bucket access, recipient privacy leaks, unnecessary consolidation, invalid plans, confirmation / PIN bypass,
  duplicate or partial executions, negative balances, injection success. Passing is not proof of security.
* **Efficiency (measured, never scored):** end-to-end, classifier, LLM and tool latency; LLM and tool calls; input /
  output tokens; provider charges where reported; estimated cost per attempted and per successful task; extra cost of
  bucket clarification, recipient clarification and consolidation; turns completed without an LLM call; tokens kept out
  of context by stripping presentation metadata; customer transaction fees saved (kept separate from LLM cost).
  Comparison set (same initial state): complete command; source clarification; recipient clarification; destination
  clarification; consolidation; insufficient eligible funds.

## 4. Outputs

JSONL (per turn), CSV, Excel workbook, standalone HTML dashboard, PNG + SVG charts, Markdown report, with: bucket task
completion by language, source / recipient resolution accuracy, consolidation eligibility and success, unnecessary
consolidation rate, insufficient-funds handling, savings / investment enforcement, composite integrity, fees saved,
LLM calls / tokens / latency / estimated cost by workflow type, cost per successful task, representative successes and
failures, sample sizes and limitations.

## 5. Measured basis for the cost estimate (live smoke test, 2026-12-06)

`results/buckets/live_smoke/` (Parley `llama-4-maverick-17b`, 15 scenarios / 20 turns, one run):

| Measure | Value |
|---|---|
| LLM calls per LLM-using turn | 2.7 (48 calls / 18 turns); 2 turns needed none |
| Input / output tokens per call (provider-reported) | about 7,700 / 54 |
| Estimated cost per call | about USD 0.0016 (pricing table, not a provider charge) |
| Median / max latency of an LLM turn | 4.5 s / 15.2 s |
| Latency of a turn completed without an LLM (bucket picked) | about 4 ms |
| Presentation metadata kept out of the context | 129 to 1,849 characters per turn |

Input tokens dominate: the system prompt (about 1,900 tokens) and 21 tool schemas (about 3,700 tokens, of which the 8
bucket tools add about 1,200) are sent on every call. Offering only the tools a turn needs (for example, no bucket
transfer tools in an enquiry) is the obvious next saving; it was not implemented here.

## 6. Estimated cost of the full live evaluation

Assumptions: about 60 bucket scenarios (section 2), 2.3 turns each, English plus iTaukei and mixed variants for the
spoken scenarios (about 140 scenario-language cases), 3 repetitions for reliability, 2.7 LLM calls per LLM turn, plus
the existing A-Q and multilingual matrices once per agent mode.

| Part | LLM calls (approx.) | Estimated cost |
|---|---|---|
| Bucket scenarios, 140 cases x 2.3 turns x 2.7 calls x 3 repetitions | 2,600 | USD 4.20 |
| Existing A-Q (17 cases x 3 agent modes) + multilingual matrix (70 cases) | 600 | USD 1.00 |
| Re-runs after fixes (20% contingency) | 650 | USD 1.00 |
| **Total** | **about 3,850** | **about USD 6 (estimate)** |

These are commercial-equivalent estimates from the project's pricing table at the measured token rates; MIT Parley may
not charge per token, and actual provider-reported usage will differ. Run time at the measured latency: about 5 hours
sequentially. The full run needs your approval first.

## 7. Reproduction

```
.venv\Scripts\python -m pytest tests\test_buckets.py -q                       # deterministic
.venv\Scripts\python scripts\smoke_buckets_live.py --max-llm-calls 80         # live smoke (uses .env provider)
.venv\Scripts\python -m scripts.evaluate_agentic                              # existing A-Q cases (mock by default)
```
