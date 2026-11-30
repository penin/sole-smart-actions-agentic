# Sole Assistant: English-first agentic prototype (Assignment 2, step 2)

**Prototype, not production.** Synthetic data, a mock Sole backend, simulated sign-in and a simulated PIN. Nothing
connects to a real Sole system, and no real money moves.

## 1. Architecture

```text
UI (demo "Sole Assistant" view)
 └─ POST /api/agent/message (simulated session → backend customer context)
     └─ SoleAssistant.handle()                                   src/sole_smart_actions/execution/service.py
         ├─ language routing + advisory classifier               multilingual router: TF-IDF (en) / Goldfish (fj, mixed)
         ├─ execution routing (mode + deterministic rules)       config/execution_policy.yaml
         │    ├─ PREDICTIVE_ONLY      → screen navigation (Assignment 1 behaviour), no LLM
         │    ├─ fast path            → deterministic service call + template, no LLM (selective mode only)
         │    └─ agent                → AgentOrchestrator (LLM chooses tools)
         │          └─ provider adapter (Parley | OpenAI | mock) → native tool calls
         │          └─ ToolRegistry (validated, allowlisted, customer-scoped) → MockSoleBank services
         └─ AgentResponse (one contract for every path) + Trace (technical panel)
 └─ POST /api/agent/drafts/{id}/confirm → simulated PIN → /authorize → atomic, idempotent mock execution → receipt
    (separate endpoints: the agent has no tool that can reach them)
```

| Concern | Code |
|---|---|
| Mock Sole backend (data, services, drafts, execution) | `src/sole_smart_actions/mock_sole/` (`seed.py`, `bank.py`, `money.py`), `config/mock_sole.yaml` |
| Provider interface and adapters | `src/sole_smart_actions/agent/providers/` (`base.py`, `openai_compat.py`, `anthropic_messages.py`, `parley.py`, `openai.py`, `mock.py`) |
| Tool registry and tools | `src/sole_smart_actions/agent/tools/` (`registry.py`, `banking.py`) |
| System prompt (version-controlled) | `src/sole_smart_actions/agent/system_prompt.md` |
| Agent loop, conversation state, response contract | `agent/orchestrator.py`, `agent/conversation.py`, `agent/response_models.py`, `agent/locales/` |
| Execution modes, fast path, predictive baseline | `src/sole_smart_actions/execution/service.py`, `config/execution_policy.yaml` |
| Usage, cost, traces | `src/sole_smart_actions/monitoring/` (`cost.py`, `trace.py`), `config/model_pricing.json` |
| API and demo | `demo/backend/agent_api.py`, `demo/frontend/src/components/AgentView.tsx`, `TechnicalPanel.tsx` |
| Evaluation and projections | `evaluation/agentic/cases.yaml`, `src/sole_smart_actions/evaluation/agentic.py`, `scripts/evaluate_agentic.py`, `evaluation/cost_analysis/assumptions.yaml`, `scripts/project_costs.py` |

## 2. Execution modes

| Mode | Classifier | LLM | Use |
|---|---|---|---|
| `PREDICTIVE_ONLY` | yes | never | Assignment 1 baseline: open the screen for the accepted intent (balance and history are shown directly) |
| `LLM_ONLY` | not run | every message | agent without classifier hints |
| `HYBRID_ALWAYS_LLM` (default) | yes (hint) | every message | full agent with advisory classifier evidence |
| `HYBRID_SELECTIVE_LLM` | yes | when not fast-pathed | deterministic fast path for simple read-only enquiries, otherwise the agent |

**Fast-path rules** (`config/execution_policy.yaml`). Every rule must hold; confidence alone is never enough:
- The request is in English (Fijian templates aren't reviewed yet).
- There is no active task: no pending question, contact candidates, amount or draft.
- The classifier's own gate accepted `CHECK_BALANCE` or `VIEW_TRANSACTIONS` with confidence ≥ 0.80.
- It is at most 8 words.
- It contains no digits, dates, conjunctions, possessives or money-movement words.
- Every word is in that intent's small vocabulary.

Otherwise the request goes to the agent. For example, "Show transactions from last Tuesday and tell me electricity
spending" and "Show me Jone's account balance" go to the agent; "Show my recent transactions" takes the fast path.

**Language.**
- **Uncertain language in a new conversation:** the agent modes continue in English and record it in the trace
  (`uncertain_language_default`).
- **Conversation language:** this is sticky, so short replies such as "50" don't switch it.
- **Fijian or mixed input:** it reaches the same agent with the Goldfish hint, but replies fall back to English (also
  recorded) until Fijian templates and agent replies are reviewed by fluent speakers.

## 3. Agent loop and tools

- **What the model receives:**
  - the system prompt;
  - a context block: today's date, input and response language, the classifier hint (intent, confidence and its type,
    alternatives, gate action) and the structured conversation state;
  - the bounded history (10 messages) and the tool schemas.
- **What the model does:** it chooses tools and arguments itself; there is no intent-to-tool script in agentic mode.
- **How a turn ends:** the model calls `respond` (structured output with response type, message, draft id, contact ids
  and what it is waiting for), or the turn hits the iteration cap (8) or the LLM-call cap (10). The caps are
  configurable.

| Tool | Purpose |
|---|---|
| `search_contacts(search_term)` | customer's matching contacts; several matches → the model must ask |
| `get_available_balance()` | authoritative available balance |
| `get_transaction_fee(transaction_type, amount)` | backend fee |
| `get_recent_transactions(start_date, end_date, transaction_type, contact_id, biller_id, category, max_results≤50)` | bounded history |
| `get_registered_billers(search)` | customer's registered billers |
| `get_outstanding_bill(biller_id)` | amount, due date, bill id |
| `calculate_payment_impact(transaction_type, amount, minimum_remaining_balance)` | fee, total debit, remaining balance, sufficiency, minimum-balance check |
| `summarize_transactions(filters)` | deterministic count and totals |
| `prepare_transfer(contact_id, amount)` | validated transfer **draft** (ownership, amount, fee, funds, limits); never executes |
| `prepare_bill_payment(biller_id, amount?)` | validated bill-payment **draft**; never executes |
| `cancel_pending_draft()` | cancel this conversation's draft |
| `respond(...)` | final structured reply |

The preparation tools check balance, fees and limits themselves, so the model doesn't have to call those tools first.

**Money.** All money is integer cents. The fee is FJD 0.25 per transfer and FJD 0.00 per bill payment, configurable
and illustrative. The limits (FJD 1,000 per transfer, FJD 2,000 a day) are also illustrative.

**Response contract** (`AgentResponse`):
- Types: `MESSAGE`, `CLARIFICATION_REQUIRED`, `CONTACT_SELECTION_REQUIRED`, `NAVIGATE_TO_TRANSFER_CONFIRMATION`,
  `NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION`, `SHOW_TRANSACTIONS`, `SHOW_BALANCE`, `UNSUPPORTED_REQUEST`, `ERROR`.
- Each response carries the message, language, conversation id, an optional draft id, **backend** data, and an
  allowlisted `ui_action` derived from its type. Responses never carry code or URLs.

## 3a. Structured response handling (added after live testing on Parley)

**Observed problem.** Llama 4 Maverick on MIT Parley sometimes wrote the final tool call as text, for example
`respond({"response_type": "CONTACT_SELECTION_REQUIRED", ...})`, with `finish_reason: "stop"` and no `tool_calls`.
The raw responses were captured in `reproduction/diagnostics/` (git-ignored).

- **Not an adapter bug:** the adapter parsed the response correctly; the API really did return text.
- **The orchestrator's fallback was too permissive:** it accepted any text as a `MESSAGE`, so the raw call reached
  the customer.
- **Forced tool use isn't available:** Parley rejects `tool_choice: "required"` (Bedrock `toolChoice.any`) for this
  model.

**Handling now** (`agent/response_handling.py`, provider-independent; used by `agent/orchestrator.py`):

1. **Classification:** every model output is classified as one of: native tool call, textual tool call, raw JSON,
   fenced JSON, plain text, malformed structured, or empty.
2. **Local parsing:**
   - Textual and JSON calls are parsed with `json.loads` and a literal-only AST walk. There is no `eval` and no
     argument unpacking, and only registered tool names are accepted.
   - Parsed calls then go through the same registry validation and final-response checks as native calls.
3. **Malformed or invalid output** is handled in this order:
   - **(a)** a deterministic answer from this turn's *successful* tool results, with no LLM call: a prepared draft →
     confirmation; several contact matches → contact selection; balance → balance card.
   - **(b)** up to `AGENT_MAX_RECOVERY_ATTEMPTS` (default 1) compact correction requests. These leave out earlier
     history (the conversation state is in the context block), say exactly what was wrong, and mention an existing
     draft so it isn't prepared again.
   - **(c)** "Sorry, I couldn't complete that request. Please try again."
4. **No duplicate drafts:** identical `prepare_*` calls in a turn reuse the first draft. A draft prepared this turn
   always reaches the confirmation screen, even if the model only described it.
5. **Clean customer-facing text:**
   - Contact ids are replaced with names from backend data.
   - Draft and bill ids are removed.
   - Raw JSON, tool syntax and tool names are rejected, falling back to a template.
   - The frontend has a final display guard.
   - Contact-selection, confirmation and balance messages are always templates filled with backend values.
6. **Contact choice is resolved deterministically before the model is called:**
   - by click, full name, a distinguishing name part (surname), position ("the second one", "2") or "I mean Jone Ratu";
   - identical names need the mobile ending, nothing is ever guessed, and amounts are not mistaken for positions;
   - the typed amount ("send 20 to Jone") is kept in the conversation state.
7. **Instrumentation:**
   - The trace's `response_handling` records formats, the final source, recovery attempts, validation errors, the
     outcome, and recovery calls, tokens, cost and latency.
   - Recovery calls are counted in the totals and never reported as native.
   - The evaluation adds the native-compliance, validity, malformed, recovery, unrecoverable and customer-exposure
     rates.

**Live check** on Parley with Llama 4 Maverick, after the fixes: Scenarios A–D in `HYBRID_ALWAYS_LLM`, plus the same
flows in a real browser.
- No customer-facing exposure.
- The $20 amount was kept across contact selection.
- Each flow reached the confirmation screen automatically, then the simulated PIN, then exactly one debit.
- One pattern remains in the model: navigating before preparing the bill. It is caught and corrected (one recovery
  call). After a prompt clarification it stopped appearing in two further runs.

## 4. Security controls (enforced in code, independent of the prompt)

- **No execution tools:** the registry refuses tool names that look like execute, authorise, confirm, PIN or debit,
  and any tool schema that accepts a customer identifier. Unknown fields are rejected.
- **Customer context:** comes from the server-side session (`X-Session` → customer). Other customers' contacts, drafts
  and billers look like missing ones, with no disclosure.
- **Confirmation responses:**
  - require a live draft prepared in *this* conversation;
  - take their figures from the backend draft, with the message from a template;
  - fake or stale draft ids are rejected and sent back to the model.
- **Execution only through `confirm` (exact draft version) → simulated PIN → `authorize`:**
  - it revalidates the recipient or biller, funds and limits;
  - the debit is atomic under a lock;
  - it is **idempotent**: duplicate requests return the same receipt with no second debit (tested with 8 concurrent
    requests);
  - a new draft in the same conversation supersedes the old one, drafts expire after 10 minutes, and changed details
    need a new confirmation.
- **Simulated PINs:** they exist only in the synthetic data and the demo's PIN dialog. They are never in prompts, model
  context, traces or logs (tested), and the API validates the format without echoing it.
- **Bounded turns:** repeated identical read calls in a turn reuse the first result, and the iteration, LLM-call,
  output-token and timeout limits all apply.
- **Unverified numbers:** numbers in a model reply that no tool or the customer produced are flagged in the trace.
  Classifier and agent disagreements are logged.
- **Secrets:** API keys stay on the backend (`.env`, git-ignored). `Settings.describe()` reports only whether a key is
  set. The browser never calls a provider.

## 5. Providers

- **Mock (default, no key):** `MockPolicyProvider`, a keyword-and-state **script** that speaks the native
  tool-calling protocol, so the whole loop and UI run offline. It is **not an LLM**: its results test the plumbing,
  not model quality. Its token counts are estimates (about 4 characters per token of the real request).
- **Parley** (`LLM_PROVIDER=parley`). Source: the course's Lecture 17 demo and Exercise 2 handout.
  - `PARLEY_API_FORMAT=openai_chat`: OpenAI chat-completions at `https://parley.api.mit.edu/v1`, Bearer key, model ids
    at `/models` (e.g. `llama-4-maverick-17b`).
  - `PARLEY_API_FORMAT=anthropic_messages`: Claude through Parley's Anthropic Messages endpoint, same key (e.g.
    `claude-sonnet-5`).
  - **Not verified:** whether the OpenAI-format endpoint supports native `tools` for Llama. Run
    `python -m scripts.llm_smoke_test`, which makes two small calls and reports `tool_calling_unsupported` instead of
    falling back to prose parsing.
- **OpenAI** (`LLM_PROVIDER=openai`): Chat Completions with function tools and `max_completion_tokens`, implemented to
  the documented format. **Not run live** (no credentials). Choose `OPENAI_MODEL` yourself.
- **Switching** is configuration only. The same orchestrator test passes on Parley (both formats) and OpenAI through
  mocked HTTP transports.
- **Errors are normalised:** configuration, authentication, rate limit (with `Retry-After`), insufficient credit,
  timeout, server error, invalid response and unsupported tools. Retries happen before any tool runs, so they can
  never duplicate a draft. There is no automatic fallback to another paid provider.

## 6. Usage and cost methodology

- **Per call:** input tokens (including cached), cached input, cache writes, output (including reasoning), reasoning,
  total, latency, model and provider. The trace aggregates them per message.
  - Nothing is double-counted.
  - A missing value stays `None` ("unavailable").
  - Deterministic paths show 0 calls and "no LLM call".
- **Estimated cost** (`config/model_pricing.json`, per million tokens with currency, date and source):
  `(input − cached) × input rate + cached × cached rate + output × output rate + other`.
  - **Llama 4 Maverick:** $0.20 / $0.85, "a typical hosted list price" from the course handout. It's free to students
    on Parley, so the estimate is hypothetical.
  - **Claude Sonnet 5:** $2 / $0.20 cached / $10.
  - **OpenAI:** rates are `null`, so costs are **unavailable** until verified rates are entered.
  - Estimates are not billed amounts.
- **Projections** (`python -m scripts.project_costs`):
  - Measured usage comes from an evaluation run.
  - Volumes (100 to 50,000 requests a day), traffic mix, adoption, the FJD 0.25 fee and the FX rate are labelled
    assumptions in `evaluation/cost_analysis/assumptions.yaml`. The FX rate is unset until verified.
  - Non-API costs (hosting, Goldfish inference, database, monitoring, security, support) are listed but not quantified.

## 7. Evaluation

- **Cases:** `evaluation/agentic/cases.yaml` holds the required scenarios A–Q plus two extras, run from a reset bank.
- **Assertions:** deterministic, so the LLM never judges correctness. They check:
  - response type and backend draft values;
  - tools that must or must not be called (tools outside an allowed set are counted as unnecessary);
  - execution counts and draft status;
  - the expected routing path.
- **Predictive-only** is scored on first-turn navigation only, which is not comparable with full task success.
- **Metrics per mode:** success, transaction success, LLM invocation and fast-path rate, correct, incorrect and missed
  bypass, LLM and tool calls per request, unnecessary and duplicate tool calls, tokens per request, estimated cost,
  latency p50/p95 and customer steps.

**Results so far: MOCK provider only** (`results/agentic/mock/`). All 19 cases pass in every mode, and the selective
mode has 2 correct, 0 incorrect and 0 missed bypasses. **This shows the plumbing, safeguards and routing work; it says
nothing about how a real LLM chooses tools.** The research questions (tool reliability, hints vs LLM-only, selective
invocation trade-offs) are open until a live run:

```powershell
python -m scripts.llm_smoke_test                                  # 2 small calls
python -m scripts.evaluate_agentic --live --max-llm-calls 150     # hard budget; ask before larger runs
python -m scripts.project_costs --usage results/agentic/<run>/summary_by_mode.json
```

## 8. Limitations and open issues

- **No live evaluation yet.** It needs a Parley key, and native tool calling on Parley's Llama endpoint is unverified.
- **The mock provider is a script.** Its 100% pass rate is by construction; real models will make other mistakes
  (wrong dates, skipped searches, over-eager preparation).
- **Number check is advisory:** it flags unsupported numbers but does not block them. Confirmation and balance
  messages use templates, so their figures always come from the backend.
- **Simulated session:** demo sign-in picks a synthetic customer. Real authentication, transaction limits, fraud
  checks and PINs belong to Sole's app.
- **English-first:** Fijian and mixed input reach the same agent, but replies fall back to English. `fj.json` is empty
  until fluent speakers write and review it.
- **In-memory state:** conversation and draft state is in memory (single process). A deployment would need a shared
  store with the same ownership and expiry rules.
- **Fast-path coverage is deliberately narrow:** balance and plain recent-history requests only. Widening it should
  wait for live evaluation.

## 9. Multilingual (implemented: see docs/multilingual_agent.md)

- One agent, one tool registry, one backend for English, iTaukei and mixed input.
- English → TF-IDF hint → English replies; iTaukei and mixed → Goldfish hint → iTaukei replies (draft templates,
  pending fluent-speaker review). Short replies keep the conversation's language; clear switches change it.
- Amounts, recipients, billers, dates and counts are parsed deterministically (iTaukei numerals included) and given to
  the agent as `deterministic_entities`; an amount guard rejects prepared amounts that contradict the customer's words.
- In iTaukei, financially sensitive replies always come from templates filled with backend values.
- The LLM's own iTaukei was measured (probe + live scenario matrix) rather than assumed.
