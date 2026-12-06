# Sole Smart Actions API (v1): integration guide

Sole Smart Actions runs as an independent Python microservice. The Sole .NET application calls it (preferably
server-to-server) to add conversational banking, financial management and customer support to its own UI.

* Base path: `/api/v1`. Specification: [openapi.json](openapi.json) (regenerate with `python scripts/export_openapi.py`).
  Swagger UI: `http://127.0.0.1:8000/docs` in development (off in production unless `SMART_ACTIONS_DOCS_ENABLED=true`).
* Postman: [SoleSmartActions.postman_collection.json](SoleSmartActions.postman_collection.json).
  C#: [DOTNET_INTEGRATION_GUIDE.md](DOTNET_INTEGRATION_GUIDE.md) and the compiled example client in [dotnet/](dotnet/).
* **Status: prototype.** Only the MOCK Sole backend (synthetic data) exists. Nothing connects to production Sole.

## 1. Architecture

```
Sole PWA ──► Sole .NET backend ──(HTTPS, customer bearer token)──► Smart Actions /api/v1
                     ▲                                                  │  auth → session → limits → dedup → lock
                     │                                                  ▼
   native confirmation, PIN, execution             SoleAssistant.handle (the SAME agent as the demo):
   (Sole only)                                     language routing → TF-IDF / Goldfish (advisory) → LLM + tools
                                                   → mock Sole backend (drafts only) → normalised envelope
Speech: Sole ──multipart──► /api/v1/transcribe ──► separate Whisper service (optional) ──► text for review
```

* One agent implementation: `/api/v1` and the demo (`/api/agent/*`) both call `SoleAssistant.handle` and share the
  orchestrator, tools, conversation state, classifiers and backend.
* The normalisation layer (`src/sole_smart_actions/integration/normalize.py`) converts internal responses into the
  stable envelope below. Figures always come from backend results, never from model text.
* State (`integration/state.py`): sessions bound to the authenticated customer, single-use interactions, request
  deduplication, one request at a time per session, per-customer limits. **In-memory only: run ONE instance**, or
  implement `SessionStore` on a shared store (e.g. Azure Cache for Redis) before scaling out. The agent's
  conversation context (`ConversationStore`) is also in-memory and has the same limitation.

## 2. Local setup

```powershell
cd Assignment\sole-smart-actions-agentic
python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.lock; .venv\Scripts\python -m pip install -e . --no-deps
copy .env.example .env          # fill in an LLM key (or LLM_PROVIDER=mock for a scripted, non-LLM run)
$env:KERAS_BACKEND="torch"; .venv\Scripts\python demo\backend\main.py      # http://127.0.0.1:8000 (localhost only)
# optional speech service (separate venv): scripts\asr\start_asr_service.ps1   (http://127.0.0.1:8001)
```

Running next to the Sole .NET app on the same machine: point its configuration at `http://127.0.0.1:8000`
(`SmartActions:BaseAddress`). No public tunnel is needed. Browser access is not required (and not recommended); if a
local browser must call the service, add only its origin to `SMART_ACTIONS_CORS_ORIGINS`.

Configuration (all in [.env.example](../../.env.example)): `SMART_ACTIONS_ENV`, `SMART_ACTIONS_HOST`, `SMART_ACTIONS_PORT`,
`SOLE_BACKEND_MODE`, `SMART_ACTIONS_AUTH_MODE`, `SMART_ACTIONS_DIAGNOSTICS_ENABLED`, session / interaction TTLs, rate and
size limits, JWT settings. `SMART_ACTIONS_ENV` is independent of the demo's `APP_ENV`.

## 3. Authentication

Every endpoint except `health`, `ready` and `capabilities` needs `Authorization: Bearer <token>`. The customer is taken
from the verified token only; request bodies cannot name a customer (unknown fields are rejected).

| Mode | Use | Token |
|---|---|---|
| `mock` | local development, tests, evaluation | `Bearer mock:CUST-001` for a customer listed in `SMART_ACTIONS_MOCK_CUSTOMERS`. Refused at startup when `SMART_ACTIONS_ENV=production`. |
| `jwt` | integration | A signed JWT verified for signature (asymmetric key: `SMART_ACTIONS_JWT_PUBLIC_KEY_FILE` or `SMART_ACTIONS_JWT_JWKS_URL`), `iss`, `aud`, `exp` / `nbf` (leeway 30 s), required scope (`scope` or `scp` contains `SMART_ACTIONS_JWT_REQUIRED_SCOPE`) and a customer claim (`SMART_ACTIONS_JWT_CUSTOMER_CLAIM`, default `sole_customer_id`). Without this configuration the service is not ready and refuses every request (503). |

**Needed from the Sole .NET team** (not known to this project, so nothing is invented): token issuer and audience;
signing algorithm and key distribution (JWKS URL or PEM); the claim that carries the Sole customer id (and its format);
whether the PWA user's token is forwarded or Sole's backend mints a short-lived delegated token for Smart Actions (the
latter is recommended); scope name; token lifetime; how customer status (blocked, restricted) is signalled. A shared
API key alone is never accepted as a customer identity.

## 4. Endpoints

| Method | Path | Purpose | Auth | LLM |
|---|---|---|---|---|
| GET | `/api/v1/health` | liveness | no | no |
| GET | `/api/v1/ready` | dependency checks; 503 if a required one is down (speech and FAQ are optional) | no | no |
| GET | `/api/v1/capabilities` | languages, input methods, operations, response types, limits | no | no |
| POST | `/api/v1/sessions` | start a conversation (`preferred_language`: auto/en/fj, `channel`) | yes | no |
| DELETE | `/api/v1/sessions/{id}` | end it: context, interactions, unconfirmed drafts, budget plans cleared | yes | no |
| POST | `/api/v1/chat` | message (`language`: auto/en/fj/mixed; `input_method`: text/speech) | yes | usually |
| POST | `/api/v1/interactions` | structured choice from an offered `interaction_id` | yes | rarely |
| POST | `/api/v1/transcribe` | multipart audio → text for review (never sent to the agent) | yes | no |

### Response envelope (chat and interactions)

```json
{
  "api_version": "v1", "request_id": "req-0001", "session_id": "ses_...",
  "status": "clarification_required",            // completed | clarification_required | draft_ready | planning | error
  "response_type": "recipient_selection",         // choose the UI component from this
  "language": "en", "message": "Sure, I found 2 contacts named Jone. Which one would you like to send $50 to?",
  "data": {"options": [{"id": "CON-101", "label": "Jone Waqainabete"}, {"id": "CON-102", "label": "Jone Ratu"}]},
  "actions": [{"type": "select_recipient", "interaction_id": "int_...", "expires_at": "2026-12-06T21:03:29Z",
               "option_ids": ["CON-101", "CON-102"]},
              {"type": "cancel_pending_operation", "interaction_id": "int_...", "expires_at": "...", "option_ids": ["conversation"]}],
  "requires_confirmation": false, "authorization": null, "created_at": "2026-12-06T20:53:29Z",
  "diagnostics": null                               // development / evaluation only
}
```

Money: decimal strings with 2 decimals + `currency` (FJD). Timestamps: ISO 8601 UTC.

### Response types → data

| response_type | status | data |
|---|---|---|
| `message`, `clarification`, `unsupported` | completed / clarification_required | (text) |
| `available_balance` | completed | `balance` (wallet, holds, available, unrestricted, locked savings, investments, buckets) |
| `bucket_balances` | completed | `buckets[]`, `bucket_totals` |
| `savings_buckets` | completed | `savings.savings_buckets[]` (goal, progress %, remaining, goal reached, lock) |
| `transaction_history` / `transaction_summary` / `payment_impact` | completed | `transactions` / `summary` / `payment_impact` |
| `insufficient_funds` | completed | `funding` (required, eligible, shortfall, restricted funds) |
| `recipient_selection` | clarification_required | `options[]` (contacts) → `select_recipient` (+ `reject_recipients` for suggestions) |
| `source_bucket_selection` / `funding_bucket_selection` / `destination_bucket_selection` | clarification_required | `options[]` with `bucket` (balance, held, available, lock) and `presentation`, `selection` (amount, required, ineligible buckets) → `select_source_bucket` / `select_destination_bucket` |
| `recipient_bucket_selection` | clarification_required | `options[]` (recipient's shared buckets, never balances) → `select_destination_bucket` |
| `biller_selection` | clarification_required | `options[]` → `select_biller` |
| `bucket_category_selection` | clarification_required | `options[]` (taxonomy categories with presentation) → `select_bucket_category` |
| `similar_buckets` | clarification_required | `options[]` (existing buckets), `proposal` → `select_existing_bucket` / `create_new_bucket` |
| `transfer_draft`, `bill_payment_draft`, `bucket_transfer_draft`, `consolidated_payment_draft`, `bucket_creation_draft`, `budget_allocation_draft` | draft_ready | `draft` (below) + `authorization` |
| `budget_plan` | planning | `budget` (income, cadence, lines with resolution, totals, %, yearly estimate, funding options), `budget_problem` → budget actions |
| `support_answer` / `support_escalation` | completed | `support` (sources, escalation) |
| `navigation` | completed | `screen` (predictive-only mode) |

Buckets carry `bucket_id`, `name`, `category`, `subcategory`, `category_id`, `subcategory_id`, `presentation`
(`background_class`, `icon_class`, `fallback`; from the backend taxonomy, re-validated against the allowlists),
`balance`, `held`, `available_balance`, `locked`, `restrictions`, `savings_goal`.

### Drafts and the execution boundary

```json
"draft": {"draft_id": "DRF-...", "operation": "transfer", "version": 1, "amount": "50.00", "currency": "FJD",
          "fee": "0.25", "total_fees": "0.25", "total_deduction": "50.25",
          "recipient": {"type": "contact", "id": "CON-102", "name": "Jone Ratu"},
          "source_bucket": {"bucket_id": "BKT-101", "name": "Disposable", "balance_before": "180.75", "balance_after": "130.50", "presentation": {...}},
          "destination_bucket": {"name": "Disposable", "default_destination": true, "owner": "recipient"},
          "movements": [...], "new_buckets": [...], "allocations": [...], "expected_balance_changes": [...],
          "wallet_balance_before": "1280.75", "wallet_balance_after": "1230.50",
          "expires_at": "2026-12-06T21:03:28Z", "integrity_hash": "…", "authoritative_source": "mock_sole_backend"},
"authorization": {"type": "sole_native_confirmation", "confirmation_required": true, "pin_required": true, "note": "…"}
```

* `/api/v1` never executes, confirms or authorises, and has no PIN field (requests with unknown fields are rejected).
  Sole shows its native confirmation, collects the PIN and executes. PINs, tokens and credentials never reach the LLM.
* **Production prerequisite:** drafts here come from the mock backend. In production the authoritative draft must be
  created or validated by the Sole backend (amounts, fees, balances, permissions, atomicity of composite operations).
* The demo's simulated confirm / PIN / execute endpoints (`/api/agent/drafts/*`) are separate and return 403 unless
  `SOLE_BACKEND_MODE=mock`, `SMART_ACTIONS_AUTH_MODE=mock` and not production.

### Interactions

Answer only with an offered `interaction_id` + `action`. Rules: same customer and session; not expired
(`SMART_ACTIONS_INTERACTION_TTL_SECONDS`); single use; valid only for the latest response (a newer turn makes older ones
stale); the option must be one the backend offered; amounts are validated by the backend. Invalid submissions do not
use up the interaction. No interaction executes anything or accepts a PIN.

| action | data |
|---|---|
| `select_recipient`, `select_source_bucket`, `select_destination_bucket`, `select_biller`, `select_option`, `select_bucket_category`, `select_existing_bucket` | `{"option_id": "<offered id>"}` |
| `reject_recipients`, `create_new_bucket` | `{}` |
| `update_budget_allocation` | `{"line_id": "L2", "amount": "150.00"}` |
| `add_budget_line` | `{"purpose": "transport", "amount": "40.00"}` |
| `remove_budget_line` | `{"line_id": "L1"}` |
| `select_budget_bucket` | `{"line_id": "L5", "option_id": "BKT-105" \| "new", "goal": "2000.00" (new Savings), "category_key": "…"}` |
| `set_savings_goal` | `{"line_id": "L5", "goal": "2000.00"}` |
| `setup_budget_buckets` | `{}` (prepares a draft creating the missing buckets; no money moves) |
| `fund_budget` | `{"source_option_id": "BKT-501", "scope": "all" \| "existing_only"}` (prepares a funding draft) |
| `cancel_pending_operation` | `{}` (cancels unconfirmed drafts / the pending task; no LLM call) |

## 5. Examples (cURL; mock auth, local)

```bash
H='Authorization: Bearer mock:CUST-001'
curl -s http://127.0.0.1:8000/api/v1/ready
SID=$(curl -s -X POST http://127.0.0.1:8000/api/v1/sessions -H "$H" -H 'Content-Type: application/json' \
      -d '{"preferred_language":"auto","channel":"sole-pwa"}' | python -c "import sys,json;print(json.load(sys.stdin)['session_id'])")
# 1) ambiguous recipient
curl -s -X POST http://127.0.0.1:8000/api/v1/chat -H "$H" -H 'Content-Type: application/json' \
     -d "{\"session_id\":\"$SID\",\"request_id\":\"req-1\",\"message\":\"Send \$50 to Jone\"}"
# 2) choose Jone Ratu (interaction_id from step 1's actions)
curl -s -X POST http://127.0.0.1:8000/api/v1/interactions -H "$H" -H 'Content-Type: application/json' \
     -d "{\"session_id\":\"$SID\",\"request_id\":\"req-2\",\"interaction_id\":\"INT_FROM_STEP_1\",\"action\":\"select_recipient\",\"data\":{\"option_id\":\"CON-102\"}}"
# 3) choose the source bucket → transfer_draft (open Sole's native confirmation)
curl -s -X POST http://127.0.0.1:8000/api/v1/interactions -H "$H" -H 'Content-Type: application/json' \
     -d "{\"session_id\":\"$SID\",\"request_id\":\"req-3\",\"interaction_id\":\"INT_FROM_STEP_2\",\"action\":\"select_source_bucket\",\"data\":{\"option_id\":\"BKT-101\"}}"
# speech (text comes back for the customer to review; it is NOT submitted)
curl -s -X POST http://127.0.0.1:8000/api/v1/transcribe -H "$H" -F request_id=req-4 -F language=en -F "audio=@recording.webm;type=audio/webm"
curl -s -X DELETE http://127.0.0.1:8000/api/v1/sessions/$SID -H "$H"
```

Multi-turn budget (customer CUST-005): chat "I get paid $800 every fortnight. I want to set aside $200 for rent, $100
for groceries, $50 for electricity, $80 for tithe and $100 for savings." → `budget_plan` (530.00 / 270.00 / 66.25%) →
`update_budget_allocation` L2 150.00 → `budget_plan` (580.00 / 220.00) → `fund_budget` (BKT-501, all) →
`budget_allocation_draft` (one confirmation and one PIN in Sole).

## 6. Errors

```json
{"request_id": "req-1", "error": {"code": "SESSION_EXPIRED", "message": "Your conversation has expired. Please start a new one.", "retryable": false}}
```

| HTTP | codes |
|---|---|
| 401 | `UNAUTHENTICATED`, `TOKEN_EXPIRED` |
| 403 | `FORBIDDEN` (scope / customer claim), `CUSTOMER_NOT_AVAILABLE` |
| 404 | `SESSION_NOT_FOUND` (also another customer's session), `INTERACTION_NOT_FOUND` |
| 409 | `DUPLICATE_REQUEST_ID` (same id, different payload), `INTERACTION_USED`, `INTERACTION_STALE`, `SESSION_BUSY` (retryable), `CONVERSATION_TOO_LONG` |
| 410 | `SESSION_EXPIRED`, `INTERACTION_EXPIRED` |
| 413 / 415 | `AUDIO_TOO_LARGE`, `AUDIO_TOO_LONG` / `UNSUPPORTED_AUDIO` |
| 422 | `INVALID_REQUEST`, `MESSAGE_TOO_LONG`, `INVALID_OPTION`, `INVALID_AMOUNT`, `ACTION_NOT_PERMITTED`, `EMPTY_AUDIO` |
| 429 | `RATE_LIMITED`, `TOO_MANY_CONCURRENT_REQUESTS` (retryable) |
| 500 | `INTERNAL_ERROR` (with a reference; details only in protected server logs) |
| 502 | `LLM_PROVIDER_ERROR`, `AGENT_ERROR`, `REQUEST_LIMIT_REACHED` (retryable) |
| 503 | `AUTH_UNAVAILABLE`, `SPEECH_UNAVAILABLE`, ASR service errors |
| 504 | `TIMEOUT` |

Resending the same `request_id` with the same body returns the stored response (no second agent turn, no second
draft). Stack traces, prompts, credentials and internal exceptions are never returned.

## 7. Limits and resource protection

Per authenticated customer (across all sessions): requests per minute, concurrent requests, at most N sessions (oldest
ends). Per session: one request at a time, maximum turns. Per request: message length, timeout, the agent's existing
LLM-call / iteration / output-token caps (`AGENT_*`). Audio: size, duration, accepted formats, per-customer rate,
concurrency and duplicate guard of the speech service. All configurable (`.env.example`).

## 8. Observability

One structured JSON log line per request (`sole_smart_actions.api`): endpoint, request id, correlation id
(`X-Correlation-ID`), status, response type, language, total latency, classifier latency, LLM calls, tool calls,
input/output tokens with their source (`provider` = provider-reported, otherwise estimated), estimated cost (pricing
table; labelled `estimated`), provider-reported cost when available (none of the current providers report one),
error category. Never logged: message text, tokens, PINs, audio, credentials; the customer appears only as the last 4
characters of the id. `diagnostics` in responses only when `SMART_ACTIONS_DIAGNOSTICS_ENABLED=true` and not production.

## 9. Deployment

`Dockerfile` (CPU, non-root, healthcheck on `/api/v1/health`, graceful shutdown) and `.dockerignore` (excludes `.env`,
the private knowledge base, results, frontend). **The image has not been built or run in this project (Docker is not
installed on the development machine).** Speech recognition stays a separate service (`asr_service/`, its own
requirements; GPU strongly recommended for Whisper large-v3-turbo; set `ASR_ENABLED=false` without it).
Resource estimates (not measured in a container): the English TF-IDF classifier is small; the Goldfish iTaukei
classifier (about 240 MB of weights) and PyTorch dominate memory, roughly 1.5–2.5 GB per instance; one or two CPU
cores. Set `SMART_ACTIONS_PRELOAD_MODELS=true` to load classifiers at startup instead of on the first request.

## 10. Production prerequisites and open decisions

1. A Sole backend adapter (`SOLE_BACKEND_MODE=sole`) for balances, buckets, contacts, billers, history and draft
   creation / validation. Not implemented; readiness fails in that mode.
2. Sole's authentication contract (section 3) and a decision on forwarded vs delegated tokens.
3. A shared `SessionStore` / conversation store (e.g. Azure Cache for Redis) before running more than one instance.
4. Confirmation that composite operations (consolidation, create-and-fund, budget funding) are atomic in Sole's APIs.
5. Network placement: private network / service-to-service authentication between Sole's backend and this service
   (mTLS or a private endpoint), TLS termination, secret storage (e.g. Key Vault).
6. Data-protection review: what conversation content may be sent to the LLM provider and retained.
7. Rate-limit values, session TTLs and timeouts tuned with Sole; centralised log collection and alerting.
8. iTaukei wording review by a fluent speaker.
