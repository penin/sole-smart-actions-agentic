# Conversational bucket creation and budget allocation

Status: prototype on the **mock** Sole backend with synthetic data. Nothing here connects to production Sole. Rules
marked *UNCONFIRMED* are configurable prototype assumptions that Sole must confirm (section 8).

## 1. What the customer can do

| Action | Example | Result | Money moves? | Confirmation |
|---|---|---|---|---|
| Plan only | "I get paid $800 every fortnight. I want to set aside $200 for rent, $100 for groceries ..." | Budget card: income, lines, totals, % allocated, stacked bar, yearly estimate, matched / new / undecided buckets | No | none (preview) |
| Edit the plan | "Make groceries $150", "Remove rent", "Add $40 for transport", "Put another $20 towards savings" (or the card controls) | New plan version; old setup drafts invalidated | No | none |
| Ask about the plan | "How much will I have left?", "What is that annually?" | Answer from the plan (read-only; the plan is not changed) | No | none |
| Set up buckets | "Set up the buckets" / **Set up buckets only** | ONE draft creating every missing bucket | No | one confirmation (no PIN, see Q14) |
| Set up and fund now | "Fund them now" / **Set up and fund now** (+ funding bucket chosen by the customer) | ONE composite draft: creations + every allocation | Yes (between own buckets) | one confirmation + one PIN |
| Fund existing buckets | **Fund existing buckets only** | ONE composite draft, existing buckets only | Yes | one confirmation + one PIN |
| Create one bucket | "Create a Netflix bucket", "Create a bucket for investing in FHUT" | Similar buckets shown first; otherwise a creation draft | No | one confirmation (no PIN, Q14) |
| Savings goal | "I want to save $5,000 for a car" | Savings / General Savings bucket with the customer's goal (never invented) | No | one confirmation |
| Create and fund | "Create a groceries bucket and put $50 in it from Disposable" | ONE composite draft | Yes | one confirmation + one PIN |
| Savings status | "How are my savings going?" | Every Savings bucket's progress (no forced question) | No | none |

Not implemented (out of scope, section 26 of the specification): deleting, renaming, goal changes, early unlocking,
recurring or scheduled transfers, salary detection, automatic allocation, notifications, production integration.
"Every fortnight" is a cadence for the plan, never permission to schedule a movement.

## 2. Architecture

```
customer text / voice transcript / card control
        │
        ▼
service.handle ──► planning turn? (agent/planning.py: budget, edit, creation, savings status) ──► skip the FAQ gate
        │
        ▼
orchestrator.run ──► PlanningFlow.handle (agent/planning_flow.py)
        │                  │ parser read it with confidence → SAME validated tools, recorded as deterministic tool
        │                  │ calls, no LLM call; reply = template filled with backend values
        │                  ▼
        │            tools/planning_tools.py ──► mock_sole/budget.py (plan arithmetic, classification, matching)
        │                                     └► mock_sole/bank.py (prepare_bucket_setup → ONE draft)
        └─ otherwise ──► LLM chooses tools (same 6 planning tools + the existing ones) → respond
                                     │
confirmation screen ──► confirm (version + plan_hash) ──► PIN (if money moves) / execute (empty creation only)
                                     └► bank._execute_setup: revalidate, create, allocate, reconcile, or roll back ALL
```

* **Arithmetic, permissions, fees, eligibility and accounting are backend code** (`mock_sole/budget.py`, `bank.py`,
  `buckets.py`). The model interprets language and chooses tools; it never executes and never supplies figures that
  reach the customer: planning replies are templates filled with backend values (English and draft iTaukei).
* **Deterministic planning shortcuts** (`config/execution_policy.yaml: deterministic_planning: true`): budget requests,
  edits, plan questions, card controls, creation requests and savings-status questions that the advisory parser reads
  with confidence go through the same validated tools without an LLM call. Everything else is handled by the model
  with the same tools. Setting the flag to `false` sends every planning message to the model (used by the live smoke
  test to exercise the LLM path, and available for the evaluation comparison).
* **Plan state** lives in the backend conversation state (`ConversationState.budget_plan`, integer cents, versioned).
  The model sees a compact summary (no presentation metadata, no balances). Card controls send
  `{plan_id, version, op}`; a stale version is refused and the current plan is shown.

## 3. Budget arithmetic (`mock_sole/budget.py`)

* Integer cents; amounts validated (positive, finite, at most 2 decimals, at most `budget.max_amount`).
* Cadences: weekly 52, fortnightly 26, monthly 12, annual 1 periods a year (`budget.frequencies`). **Fortnightly is
  not twice monthly**; "twice a month", "bi-weekly", "bi-monthly" are flagged as ambiguous and the customer is asked.
* Plan cadence = income cadence (else the lines' cadence). A line with another cadence is normalised through the year:
  `amount × periods(line) / periods(plan)`, rounded half-up to the cent (integer arithmetic). The original amount and
  cadence are kept and labelled on the card.
* Totals: allocated, unallocated (or shortfall when over budget), % allocated (2 dp, half-up), yearly estimate
  (`× periods`; labelled an estimate at the stated cadence, not guaranteed income).
* Edits produce a new plan version: `set` replaces, `increase` / `decrease` change a line, `remove`, `add` (refused
  with a question if the purpose already exists: increase or replace?), `set_income`, `choose`. Unaffected lines and
  choices are preserved; ambiguous line references are reported, never guessed.
* Over budget: shown with the shortfall; funding is blocked (`OVER_BUDGET`) until the customer changes an amount;
  setup-only is still allowed. Missing income: allocation-only plan, no remainder invented.

Primary example (verified by tests): income 800.00 / fortnight; allocated 530.00; unallocated 270.00; 66.25%; yearly
20,800.00 / 13,780.00 / 7,020.00. Groceries 150 → 580 / 220; remove rent → 330 / 470; add transport 40 → 570 / 230.

## 4. Matching lines to buckets

For each line (authenticated customer's buckets only): one strong match (exact name, subcategory / category, alias) →
**existing** (proposed for reuse and shown for review); several → **choose** (customer picks, or a new bucket);
none → a **new** bucket proposal from the taxonomy (name, category, subcategory, restrictions, fee, required fields);
unclassifiable / ambiguous purpose → **needs_category**; a new Savings bucket without a goal → **needs_goal** (the
plan's contribution is not a goal); a destination that cannot receive money under the policy → **restricted**.
Litia's example: groceries → Weekly Shopping, electricity → My EFL Money, rent → new Rent, tithe → new Tithe, savings
→ choose New Car Fund / Emergency Fund / new Savings bucket. Existing goals never change. Several lines into one bucket
are aggregated into one allocation and labelled "combined". If the funding source is also a destination, that amount
stays where it is (shown as retained, no self-transfer). Execution buttons are hidden while any line is undecided.

## 5. Bucket creation

* Category: `classify_purpose` maps the purpose to taxonomy composite keys (never invents one); ambiguous (e.g.
  Wedding: Obligations vs Special Occasion) → the customer chooses. A savings intent ("save $5,000 for a car") →
  Savings / General Savings; without it "car" is Vehicle.
* Similar buckets (same subcategory or a near-identical name) are shown first; the customer reuses one or asks for a
  new one. The tool ignores `confirm_new_despite_similar` until the customer has actually seen the question.
* Savings / Investment buckets are created only when the customer's own words ask for saving / investing (cue words
  in `creation.restricted_class_cues`); a vague request gets a question.
* Exactly one Disposable bucket: creating another, or naming a bucket "Disposable", is refused (`DUPLICATE_DISPOSABLE`).
* Validation: name 1–40 characters with a letter (control characters / markup stripped), bucket limit, goal only for
  Savings (positive, within the limit), creation fee (0.00), restriction text shown on the confirmation card.

## 6. One composite operation (`bank.prepare_bucket_setup` / `_execute_setup`)

One immutable draft (`type: bucket_setup`) holds the exact creations (draft-local refs `NEW-1` ...), the funding
source, every allocation (aggregated per destination), retained amounts, fees, projected balances and lock changes,
owner, expiry, version, `plan_hash` and a fingerprint of the balances and buckets the customer reviewed.

* Confirmation checks the version and `plan_hash`. Money moving → one simulated PIN (`authorize`). Empty creation →
  `POST /drafts/{id}/execute`, which refuses anything that moves money or charges a fee (`PIN_REQUIRED`).
* Execution (under the bank lock): expiry; fingerprint (any balance / bucket change → `PLAN_CHANGED`, nothing done);
  revalidates taxonomy, names, limits, Disposable rule, source permission and availability (holds), destination
  incoming policy; creates buckets; moves each allocation; marks goals reached (unlock) — a later debit below the goal
  relocks (existing policy); checks no negative balance, wallet reconciliation (wallet changes only by fees; 0.00 here)
  and exactly one Disposable. Any failure restores every bucket list, balance and ledger row (tested with faults after
  creation and mid-allocation). Idempotent by `draft_id:plan_hash`; concurrent drafts cannot overspend (lock +
  revalidation). One receipt: created buckets, allocations, fees, wallet balance, reference; internal rows share one
  composite id and are excluded from spending summaries.
* Funding never consolidates and never funds in part: insufficient available money (after holds) is explained with the
  figures; the customer can set up only, change amounts, or choose another bucket.
* Investments: outgoing only to FHUT (unchanged); incoming internal funding is not permitted by the current policy
  (`incoming.investment.internal: false`, Q3/Q4), so investment lines are `restricted` and creation-with-funding into
  an Investments bucket is refused. An allocation is never treated as buying units.

Production: the real Sole APIs' transactional guarantees are **not verified**. A production adapter needs either an
atomic multi-step endpoint (create + transfers in one transaction) or a saga with compensating actions, plus
idempotency keys and balance preconditions.

## 7. Tools (registry: 27 = 25 banking + 1 support + respond)

New: `get_bucket_categories`, `prepare_bucket_creation`, `prepare_bucket_creation_with_funding`,
`calculate_budget_plan`, `resolve_budget_buckets`, `prepare_budget_setup`. One shared composite implementation
(`prepare_bucket_setup`) serves all three prepare tools. No execution tool exists (the registry refuses one).
Reason codes: `AMBIGUOUS_LINE`, `LINE_NOT_FOUND`, `LINE_EXISTS`, `GOAL_REQUIRED`, `GOAL_NOT_APPLICABLE`,
`INVALID_CATEGORY`, `DUPLICATE_DISPOSABLE`, `INVALID_NAME`, `BUCKET_LIMIT_REACHED`, `SIMILAR_BUCKETS_EXIST`,
`RESTRICTED_CATEGORY_NEEDS_CONFIRMATION`, `SOURCE_BUCKET_REQUIRED`, `INSUFFICIENT_AVAILABLE_FUNDS`, `RESTRICTED_SOURCE`,
`INVALID_DESTINATION`, `OVER_BUDGET`, `BUDGET_UNRESOLVED`, `NO_CHANGES_NEEDED`, `DRAFT_EXPIRED`, `PLAN_CHANGED`,
`PIN_REQUIRED`, `AMBIGUOUS_FREQUENCY`.

## 8. Production rules requiring confirmation (all configurable in `config/bucket_policy.yaml`)

| # | Question | Prototype default (conservative) |
|---|---|---|
| Q11 | Bucket name length / characters | 40 characters, at least one letter, markup stripped |
| Q12 | Maximum buckets per customer | 20 |
| Q13 | Bucket creation fee | 0.00 |
| Q14 | **PIN for creating an EMPTY bucket?** | No PIN, explicit confirmation (`pin_required_for_empty_creation: false`); any money movement always needs the PIN |
| Q15 | **Mandatory fields** for Savings / Investment buckets | Savings: positive goal required; Investments: none beyond name/category |
| Q3/Q4 | **Incoming funding of Investment buckets** | Not permitted (internal and P2P) |
| Q7 | Internal allocation fee | 0.00 (fee-free internal transfers) |
| — | **Composite (create + fund) transactions in production** | Not verified; see section 6 |
| Q1 | Savings relock below the goal after a debit | Relocks (existing setting) |

## 9. Dependencies, data, reset

No new dependencies (backend or frontend). New synthetic customer **CUST-005 Sereana Lewa** (PIN 1593): pay day
(Disposable 820.00), Groceries, Power (electricity), ONE Savings bucket (Holiday Savings 400 / 2,000), Unit Trust; no
Rent or Tithe bucket. Litia (CUST-001) is the matching / insufficient-funds demonstration. `Reset demo data` restores
the fixtures and clears new buckets, plans, drafts, authorisations, idempotency keys and ledger rows.

## 10. Reproduction

```
.venv\Scripts\python -m pytest tests\test_budget.py -q                 # deterministic backend + conversation tests
cd demo\frontend && npx vitest run src/__tests__/Budget.test.tsx         # UI components
.venv\Scripts\python scripts\smoke_budget_live.py --max-llm-calls 40     # small live smoke test (uses .env provider)
```
Demo: sign in as Litia (matching, savings choice, insufficient funds) or Sereana (full set up and fund), then use the
"Budget & new buckets" sample tab.
