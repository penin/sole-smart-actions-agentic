# Sole Smart Actions 2.0 — A Multilingual Agentic AI Financial Assistant

**MIT 15.071 AI Edge, Assignment 2.**

Sole Smart Actions 2.0 builds upon the multilingual intent classification capabilities developed in Assignment 1 of
MIT's 15.071 AI Edge course. Assignment 2 will extend the solution into a conversational financial assistant capable
of understanding natural language commands in English, iTaukei Fijian and mixed English-Fijian, extracting relevant
parameters, maintaining conversation context, asking clarifying questions and interacting with simulated financial
services through secure tool calling.

> **Status: English-first agentic prototype.**
> - **Step 1, multilingual predictive foundation:** English → TF-IDF; Fijian and mixed → Ricardo's Goldfish Fijian;
>   language routing.
> - **Step 2, the Sole Assistant:** an LLM agent with validated Sole tools, clarification, multi-turn state and secure
>   draft → confirmation → simulated PIN → mock execution, in four execution modes. See
>   [docs/agentic_architecture.md](docs/agentic_architecture.md).
>
> So far it has been evaluated only with a **mock provider** (a scripted policy, not an LLM). A live Parley run needs
> a key. Everything from Assignment 1 still runs unchanged.

> **Safety scope.** This is a course project. It does not execute real transactions, connect to live financial
> systems or handle real credentials or PINs. All financial services in Assignment 2 will be simulated.

## Assignment 1 (the starting point)

- Original repository: **[penin/sole-smart-actions](https://github.com/penin/sole-smart-actions)**. It is kept unchanged
  as submitted for assessment.
- Technical documentation for everything inherited from Assignment 1: **[README_ASSIGNMENT1.md](README_ASSIGNMENT1.md)**
  (dataset, methodology, results, installation, commands, demo, reproducibility, safety, team contributions).

What this repository contains today, from Assignment 1:

| Component | Where |
|---|---|
| Four intent classifiers trained on Dataset V5 (9 Sole intents): Bag of Words + LR, TF-IDF + LR, Custom Transformer, fine-tuned DistilBERT | `src/sole_smart_actions/`, trained models in `artifacts/` (neural weights via Git LFS) |
| Dataset V5 (English commands, fixed train / validation / test / unknown splits) and V4 | `data/raw/` |
| Training, evaluation, comparison and reproduction CLI | `scripts/` |
| Evaluation results and the four-model comparison | `results/` |
| Interactive demo (FastAPI backend + React frontend) with Compare All Models and a simulated, confirmation-gated workflow | `demo/` |
| Teammates' original experiments | `research/original_experiments/` |
| Tests and documentation | `tests/`, `demo/backend/tests/`, `docs/` |

The Assignment 1 classifiers and the V5 dataset are English-language. The commands include Fijian names but not
iTaukei sentences.

## Multilingual foundation (Assignment 2, step 1)

| Input language | Default classifier | Confidence and gate | Response language |
|---|---|---|---|
| English | TF-IDF + Logistic Regression (Assignment 1) | raw probability; single threshold 0.404 (95% validation coverage) | English |
| Fijian | Fine-tuned Goldfish Fijian (Ricardo, notebook v6) | calibrated (temperature 1.46); open ≥ 0.988, menu ≥ 0.36, otherwise not understood | Fijian |
| Mixed Fijian-English | Fine-tuned Goldfish Fijian | as above | Fijian |

- **Language routing:** a transparent rule-based detector separates *English only* from *Fijian present*; it doesn't
  tell Fijian from mixed. When the language is unclear ("Balance", "Jone Ratu", "50", "$100", "EFL"), it uses the
  customer's known language or asks; it never guesses.
- **Manual overrides:** language and model selection can be overridden for testing and benchmarking. All Assignment 1
  models remain available.
- **Design and assessment:** [docs/multilingual_integration.md](docs/multilingual_integration.md).

| Added | Where |
|---|---|
| Goldfish model (config, tokenizer, `routing.json`; the 250 MB weights are **not in Git**, see the folder README) | `artifacts/goldfish_fijian/` |
| Fijian V1 and Mixed V1 workbooks (synthetic) | `data/raw/` |
| Ricardo's notebook v6, figures, tables, demo notes (read-only copy) | `research/multilingual_v6/` |
| Goldfish classifier, language detection, router and unified interface | `src/sole_smart_actions/multilingual/`, `config/multilingual.yaml` |
| Evaluation (reproduction, routing, end to end, latency) | `scripts/evaluate_multilingual.py` → `results/multilingual/` |
| Demo: "Multilingual Router" view (`?view=multilingual`) | `demo/` |

**Measured** (`results/multilingual/evaluation_report.md`, no retraining):

- **Goldfish reproduction:** all 37 of Ricardo's reported test figures were reproduced within rounding. Test accuracy:
  0.983 overall, 0.954 English, 1.000 Fijian, 0.996 mixed.
- **Language routing:** 0 of 2,520 held-out commands sent to the wrong model; 31 English commands were "uncertain"
  and would be asked.
- **End to end with automatic routing:** intent accuracy 0.971 English (TF-IDF), 1.000 Fijian, 0.996 mixed (Goldfish).
- **Speed:** about 12 ms per command on the GPU.

> **Caveat.** The Fijian and mixed data are synthetic and repetitive (even bag of words scores 1.000 on Fijian). These
> figures do not show real-customer accuracy. We will evaluate on independently written commands reviewed by fluent
> iTaukei speakers.

## Sole Assistant: agentic prototype (Assignment 2, step 2)

```text
UI → language routing → classifier (advisory hint) → execution routing ─┬─ PREDICTIVE_ONLY: navigation, no LLM
                                                                          ├─ fast path: deterministic read-only answer, no LLM
                                                                          └─ agent: LLM chooses validated Sole tools
   → structured response → (drafts only) confirmation screen → simulated PIN → atomic, at-most-once mock execution
```

- **Modes** (`EXECUTION_MODE` or the demo selector): `PREDICTIVE_ONLY`, `LLM_ONLY`, `HYBRID_ALWAYS_LLM` (default),
  `HYBRID_SELECTIVE_LLM`. The selective fast path only takes simple English balance and recent-transaction enquiries,
  using conservative rules in `config/execution_policy.yaml`.
- **Tools:**
  - `search_contacts`, `get_available_balance`, `get_transaction_fee`, `get_recent_transactions`,
    `get_registered_billers`, `get_outstanding_bill`, `calculate_payment_impact`, `summarize_transactions`;
  - `prepare_transfer` and `prepare_bill_payment`, which produce drafts only;
  - `cancel_pending_draft`.

  There is no execution tool. Confirmation and simulated authorisation are separate endpoints the agent cannot reach.
- **Mock Sole backend:** synthetic FJD data for five customers with buckets (contacts include two called Jone; billers
  EFL, WAF, Vodafone, Digicel and FHUT). Amounts are integer cents. The FJD 0.25 transfer fee and the limits are illustrative. The
  bank resets to a known state.
- **Providers:** MIT Parley, either OpenAI-compatible (e.g. Llama 4 Maverick) or Anthropic Messages (e.g. Claude
  Sonnet 5); OpenAI (implemented, not run live); and a mock. Switching is configuration only (`.env`).
- **Instrumentation:** a technical panel and trace per request covering language, classifier, mode, path and reason,
  tools with arguments and results, LLM calls, tokens (input, cached, output, reasoning), estimated cost and latency.
  Deterministic paths show 0 LLM calls.
- **Evaluation:** `python -m scripts.evaluate_agentic` runs the A–Q scenarios across the four modes with deterministic
  assertions. `python -m scripts.project_costs` projects API cost from 100 to 50,000 requests a day.

**Mock-provider results** (`results/agentic/mock/report.md`): all 19 cases pass in all modes, and the selective mode
makes 2 correct bypasses with 0 incorrect. These figures test plumbing and safeguards, **not LLM quality**. Cost
projections built from them use estimated tokens and are labelled as such.

### Quick start for the agent

```powershell
Copy-Item .env.example .env            # then set PARLEY_API_KEY (parley.mit.edu → Parley API); never commit .env
python -m scripts.llm_smoke_test       # 2 small calls: connectivity + native tool calling (prints tokens, cost estimate)
.\demo\start-demo.cmd                  # choose "Sole Assistant" (or open /?view=agent); without a key it runs on the mock
python -m pytest                       # all tests use the mock provider (no paid calls)
python -m scripts.evaluate_agentic     # mock evaluation; live: --live --max-llm-calls 150 (asks for a hard budget)
python -m scripts.project_costs        # projections from the latest evaluation summary
```

## Multilingual agent: English, iTaukei and mixed (Assignment 2, step 3)

The same agent, tools, backend and confirmation flow serve all three languages (details:
[docs/multilingual_agent.md](docs/multilingual_agent.md)).

- **Language detection v2** (rule-based, no LLM, no trained model): `en` / `fj` / `mixed` / `uncertain`; contact names
  and brands are never language evidence. English → TF-IDF, iTaukei and mixed → Goldfish (advisory hint).
- **Deterministic iTaukei and English number parsing** ("lima na dola" = 5.00, "dua na drau" = 100.00) and entity
  extraction (recipient, biller, dates, count, balance to keep). An **amount guard** rejects any prepared amount that
  differs from what the customer wrote. The probe found the LLM misreads iTaukei numerals.
- **Replies**: English → English, iTaukei or mixed → iTaukei. Short replies keep the conversation's language; a clear
  switch changes it. In iTaukei, financially sensitive replies always come from templates filled with backend values.
  The confirmation card, PIN dialog and receipt are localised.
- **Evaluation**: `python -m scripts.probe_llm_fijian` (the LLM alone) and `python -m scripts.evaluate_multilingual_agent`
  (17 scenarios × 3 languages + switching cases; `--live` for Parley).
- **All iTaukei text is a draft pending fluent-speaker review.**

## Voice input: self-hosted Whisper (Assignment 2, step 4, optional)

A microphone beside the Sole Assistant textbox records audio (standard `MediaRecorder`) and uploads it to the Sole
backend, which forwards it to a private, self-hosted **Whisper** service (faster-whisper, `large-v3-turbo`, native
Windows on the GPU, or CPU). The transcript fills the textbox for the customer to edit and send; nothing is submitted
automatically, the PIN dialog has no microphone, and no audio is stored or sent to the LLM. Misheard iTaukei names
("Joan" for Jone) lead to contact **suggestions** the customer must choose from.

**Voice is optional:** the core application needs none of the speech packages (they live in
`asr_service/requirements.txt` and their own `.venv-asr`). Without the ASR service the app runs normally with typed
English, iTaukei and mixed commands, and the microphone reports that voice input is unavailable. Setup, results and
limitations: [docs/asr_service.md](docs/asr_service.md), [docs/voice_input.md](docs/voice_input.md).

## Customer support with RAG (Assignment 2, step 5)

The Sole Assistant also answers **how-to and product questions** from Sole's FAQ knowledge base (Retrieval-Augmented
Generation), next to the financial actions. Full documentation: **[docs/support_rag.md](docs/support_rag.md)**.

```mermaid
flowchart LR
  TXT[Typed question] --> LD
  MIC[Speech] --> ASR["Whisper ASR (self-hosted)"] --> LD[Language detection<br/>en / fj / mixed]
  LD --> CL["Intent classifiers<br/>TF-IDF + LR (en) · Goldfish (fj, mixed)"]
  CL --> GATE{Support gate<br/>in code}
  GATE -- "How do I ...?" --> CTX[Context resolution<br/>new topic / follow-up / unclear]
  CTX --> RET[search_support_knowledge<br/>TF-IDF · semantic · hybrid]
  RET <--> KB[(FAQ knowledge base)]
  RET -- clear approved match --> DIRECT[Direct FAQ answer, no LLM]
  RET -- wording / translation / follow-up --> LLMS["LLM agent (support tool only)"]
  RET -- no reliable answer --> ESC[Escalate to Sole support]
  GATE -- "Where is my money?" --> ESC
  ESC --> GAPS[(Knowledge gaps)]
  GATE -- "Send / Pay / Check, or: do it for me" --> AGENT[LLM agent + financial tools] --> CONF[Confirmation + PIN]
  WEB[Website monitor<br/>sole-fintech.com] --> QUEUE[(Review queue)]
  ADMIN[Knowledge Base admin<br/>staff, local] <--> KB
  ADMIN <--> QUEUE
  ADMIN <--> GAPS
```

- **Retrieval, three modes:** TF-IDF (words + character n-grams), **semantic** (local sentence-transformers
  all-MiniLM-L6-v2 embeddings, stored locally, only changed FAQs re-embedded) and **hybrid** (default: reciprocal rank
  fusion of both, with calibrated relevance rejection). Each mode has its own threshold tuned on validation data only;
  scores are similarities, never probabilities. Staff-editable Sole terminology (`config/support_synonyms.yaml`: "add
  funds" → deposit, "group account" → GroupWealth, ...) is added to the customer's words. Independent of the intent
  classifiers (nothing is retrained); no paid API or vector database. Development switch between modes in the admin
  page and the assistant's technical panel. Comparison: `results/support/retrieval_comparison/`.
- **Conversation context:** every question gets a fresh retrieval; a question that names its own topic is searched as
  asked (a previous GroupWealth answer never carries over), while follow-ups ("What documents do I need?") are rewritten
  into a standalone query ("... for GroupWealth?"); unclear first questions get a clarifying question.
- **Instructions vs actions, enforced in code:** "How do I send $50 to Jone?" gets instructions; "Send $50 to Jone"
  starts the transfer workflow. In an instructions turn only the support tool is offered and the tool registry refuses
  every financial tool. "Can you do it for me?" after an answer uses the existing workflow (draft → confirmation → PIN).
- **Grounded answers:** answers come only from retrieved records (cited FAQ ids checked, no numbers that are not in the
  records, never a PIN request), with source references; conflicting, unapproved or
  missing information is escalated, never guessed. Retrieved text is treated as data.
- **Content policy:** production mode uses approved records only; **academic demonstration mode**
  (`SUPPORT_ACADEMIC_DEMO_MODE=true`) also uses non-sensitive drafts; the app then shows one *Academic Demo Mode* indicator at the top, and approval
  status stays visible in the technical panel and the admin page.
  Blocked records are never used; fees, bank details and account recovery always need approval.
- **Escalation:** no / low / unapproved / conflicting match, possible fraud, missing or delayed payments, account access.
  Contact details only from the knowledge base; no ticket is ever claimed.
- **Bilingual knowledge base:** every record can carry a prepared iTaukei version (`translations.fj`: question,
  answer, iTaukei / mixed aliases, its own approval status, provenance, source type, audit-only original source text).
  English questions get the English answer and iTaukei / mixed questions the prepared iTaukei answer (directly, no LLM
  call, when the match is clear and its status allows it); a blocked record is blocked in every language and a blocked
  iTaukei answer is never replaced by a runtime translation. Imports merge by FAQ id without losing local edits or
  granting approval (`scripts/import_kb.py`). The admin page edits and approves each language separately. Details,
  routing limits and the embedding-model assessment: [docs/support_rag.md §6](docs/support_rag.md),
  [results/support/bilingual/](results/support/bilingual/). **iTaukei content and test questions are not yet reviewed
  by fluent speakers.**
- **Cost:** clear questions are answered from the record with **no LLM call**; account problems and unsupported
  questions escalate with no LLM call; otherwise usually one LLM call with the records already in the context; cache
  of general answers per knowledge-base version; nonsense filter; per-session rate limit.

**Knowledge base** (`knowledge_base/`, schema in [docs/support_rag.md](docs/support_rag.md#3-knowledge-base-schema)):
the supplied FAQ file is copied to `knowledge_base/sole_faq.json` (**git-ignored**: it includes internal Sole content;
the original stays outside the project as the backup). A fresh clone uses the committed **public demo knowledge base**
(`knowledge_base/demo/`: summaries of Sole's public website plus clearly labelled synthetic records), so the app always
runs.

**Staff workflows** (admin page `http://127.0.0.1:8000/?view=kb-admin`, local development only):

- *Add / edit / approve / deactivate FAQs*: FAQs tab → New FAQ or select one → Save, Approve, Deactivate. Every change
  is validated, versioned (previous versions kept), written atomically and **live immediately without a restart**.
- *Import / export*: Export JSON / Import JSON (merge or replace; validated, backed up, imports arrive as drafts).
- *Thresholds*: `config/support.yaml` or `SUPPORT_RETRIEVAL_THRESHOLD` / `SUPPORT_TOP_K`; the Test a question tab shows
  scores and can apply a threshold to the assistant in development.
- *Direct answers without an LLM*: `direct_answer` in `config/support.yaml` or `SUPPORT_DIRECT_ANSWERS=false`.
- *Website monitoring*: Website updates → **Check Sole website for updates**, or
  `python scripts/monitor_sole_website.py` (schedule daily with Windows Task Scheduler: see
  [docs/support_rag.md](docs/support_rag.md#scheduling-on-windows-local-testing)). Changes become review items
  (previous / new content, proposed FAQ, conflicts); nothing is published until an administrator approves it. A
  clearly labelled **simulation** with local fixtures demonstrates the flow (`--simulate v1`, then `--simulate v2`).
- *Knowledge gaps*: Unanswered questions tab: sanitised, grouped by similarity, most frequent first; create an FAQ, add
  an alternative question, resolve or dismiss.
- *Access*: the admin API exists only with `APP_ENV=development` (or `SUPPORT_ADMIN_ENABLED=true`), only from the local
  machine, optionally with `SUPPORT_ADMIN_TOKEN`. This is not production authentication (see Security below).

**Evaluation** (`python scripts/evaluate_support.py`, `--tune`, `--live`; data in `evaluation/support/`, reports in
`results/support/`): 72 test items (direct, paraphrased, misspelled, English, iTaukei, mixed, multi-turn, ambiguous,
unsupported, conflicting, action vs support, prompt injection, account-specific, knowledge-base update, website
change) plus a separate 20-item tuning split. Results are in
[results/support/support_eval_report.md](results/support/support_eval_report.md) (mock provider) and
[results/support/support_eval_report_live.md](results/support/support_eval_report_live.md) (Parley); the first
held-out run is kept in `support_eval_report_first_run.md`. After the context and retrieval fix (mock provider):
pass rate 90.3% → 95.8% (TF-IDF) / 97.2% (hybrid). Retrieval-mode comparison on a new held-out set, 14
conversations and validation-tuned thresholds (`python scripts/compare_retrieval.py`):
[results/support/retrieval_comparison/README.md](results/support/retrieval_comparison/README.md).

**Security:** private FAQ content, internal documents, `.env`, runtime logs (history, gaps, review queue, website
snapshots, backups) and live evaluation answers are git-ignored; with `APP_ENV=production` the debugging trace is not
returned to customers; website monitoring only reaches approved Sole hosts (https, public addresses, robots.txt); no
PINs, passwords or OTPs in chat; support questions cannot reach transaction tools.

**Known limitations:** some paraphrases are still missed (hybrid answered 20 of 29 new held-out paraphrases
correctly, TF-IDF 19, before the fix 12); the semantic model is English-only (hybrid keeps TF-IDF's iTaukei results);
no approved records exist yet in the
supplied data (the demo uses academic demonstration mode); iTaukei text is unreviewed; the admin page has no staff
identities. **Future production option (not implemented):** Azure SQL for FAQs, versions, review queue and gaps; an
Azure Functions Timer Trigger running `scripts/monitor_sole_website.py:run_once()`; Azure AI Search (hybrid) if needed;
Sole's backend APIs and Sole staff authentication / role-based approval.

## Buckets: bucket-aware banking (Assignment 2, step 6)

Sole keeps a customer's money in **buckets** (Disposable, Electricity, Groceries, Savings, Investments, ...). The
assistant now works with them (design, rules and open questions: [docs/buckets.md](docs/buckets.md)).

- **One source of truth:** the 43-row bucket taxonomy with icon and colour classes lives in
  `config/bucket_taxonomy.yaml`; business rules in `config/bucket_policy.yaml`. The wallet balance is derived from the
  buckets, never stored separately. The UI renders the classes the backend returns (Bootstrap Icons, compatibility
  colours in `demo/frontend/src/styles/sole-buckets.css`, approximate until Sole's stylesheet is available).
- **Rules in code, not in the prompt:** locked Savings (below goal) and Investments (FHUT payments only) can never fund
  ordinary payments, whatever a bucket is called; unconfirmed permissions default to "no".
- **Every payment names its source bucket** (offered as clickable options, even when only one is eligible; never chosen
  silently); P2P transfers go to the recipient's Disposable bucket unless the customer names another of their shared
  buckets (recipient balances are never shown).
- **Consolidation:** when no single bucket can pay but eligible buckets together can, the backend proposes a plan
  (fewest movements, only the missing amount moved, fee saving shown only when verifiable) and the customer approves
  the whole plan on one confirmation screen with one PIN; execution is atomic with rollback.
- **Tools:** 8 new (`get_customer_buckets`, `search_buckets`, `get_eligible_source_buckets`, `get_savings_goal_status`,
  `prepare_bucket_transfer`, `get_recipient_buckets`, `get_consolidation_options`, `prepare_consolidated_payment`);
  19 banking tools in total, plus the support tool and `respond`. Still no execution tool.
- **Fewer LLM calls:** choosing a bucket from the picker, or "Actually use Groceries" on a live draft, completes without
  an LLM call. Presentation metadata is stripped from tool results before they reach the LLM (about 27% of a bucket
  list).
- **New fixtures:** Salote (`CUST-003`, the specification's consolidation example) and Tevita (`CUST-004`, a large total
  balance with only FJD 5 spendable, and a bucket named like a prompt injection).
- **Tests:** `tests/test_buckets.py` (deterministic), `demo/frontend/src/__tests__/Buckets.test.tsx`, and a small live
  smoke test, `scripts/smoke_buckets_live.py` (results in `results/buckets/live_smoke/`). The planned five-principle
  evaluation additions are in [docs/bucket_evaluation_plan.md](docs/bucket_evaluation_plan.md) (not run yet).

## Budgets and new buckets (Assignment 2, step 7)

Customers can plan their income and create buckets conversationally (design, rules and open questions:
[docs/budget.md](docs/budget.md)).

- **Plan only:** "I get paid $800 every fortnight. I want to set aside $200 for rent, $100 for groceries ..." gives a
  budget card (allocated FJD 530.00, unallocated FJD 270.00, 66.25%, stacked bar, yearly estimate) that matches existing
  buckets, proposes missing ones and asks which Savings bucket to use. Planning figures only: income is never treated
  as available money, and a cadence never schedules anything.
- **Edit** by chat ("Make groceries $150", "Remove rent", "Put another $20 towards savings") or on the card; questions
  ("How much will I have left?") never change the plan.
- **Set up buckets only** (no money moves; confirmation only) or **Set up and fund now** from a bucket the customer
  chooses: ONE composite draft, one confirmation and one PIN, executed atomically with full rollback.
- **Create a bucket:** "Create a Netflix bucket", "I want to save $5,000 for a car", "Create a bucket for investing in
  FHUT", "Create a groceries bucket and put $50 in it from Disposable". Categories come from the 43-row taxonomy;
  similar existing buckets are shown first; Savings goals are the customer's own; a second Disposable is refused.
- **Tools:** 6 new (`get_bucket_categories`, `prepare_bucket_creation`, `prepare_bucket_creation_with_funding`,
  `calculate_budget_plan`, `resolve_budget_buckets`, `prepare_budget_setup`): 25 banking tools, plus the support tool
  and `respond` (27 registered). Still no execution tool. Common phrasings are completed through these tools without an
  LLM call (`deterministic_planning` in `config/execution_policy.yaml`); everything else goes to the model.
- **Also fixed:** the payment receipt heading shows the amount received ("FJD 220.00 sent to Mere Tawake") with the fee
  and total debit separately; bucket rows label balance, held and available amounts; list cards get a short
  introduction instead of a model-written list; "How are my savings going?" shows every Savings bucket without asking.
- **New fixture:** Sereana (`CUST-005`, PIN 1593): pay day, so the example budget can be set up and funded.
- **Tests:** `tests/test_budget.py`, `demo/frontend/src/__tests__/Budget.test.tsx`, and a small live smoke test,
  `scripts/smoke_budget_live.py` (results in `results/budget/`). Evaluation plan:
  [docs/budget_evaluation_plan.md](docs/budget_evaluation_plan.md) (not run).

## Integration API for the Sole .NET application (Assignment 2, step 8)

A versioned REST API under **`/api/v1`** lets the existing Sole .NET application use Smart Actions as an independent
Python microservice (guide: [docs/integration/SOLE_SMART_ACTIONS_API.md](docs/integration/SOLE_SMART_ACTIONS_API.md)).

- Endpoints: `health`, `ready`, `capabilities`, `sessions` (create / delete), `chat`, `interactions`, `transcribe`.
  Same agent as the demo (`SoleAssistant`); a normalisation layer returns a stable envelope (`status`,
  `response_type`, structured `data`, single-use `actions`).
- Drafts only: no confirm / authorise / execute endpoint and no PIN field; Sole confirms, authorises and executes.
- Authentication: local mock mode (synthetic customers, refused in production) or JWT verification (issuer, audience,
  expiry, scope, customer claim; fails closed until Sole provides its configuration).
- Customer-bound sessions with expiry, request deduplication, one request at a time per session, per-customer rate
  and concurrency limits, consistent error contract, structured request telemetry (measured vs estimated labelled).
- [OpenAPI](docs/integration/openapi.json) (`scripts/export_openapi.py`), Swagger UI at `/docs` in development,
  [Postman collection](docs/integration/SoleSmartActions.postman_collection.json),
  [.NET guide](docs/integration/DOTNET_INTEGRATION_GUIDE.md) with a compiled C# client and sample, `Dockerfile`.
- Tests: `demo/backend/tests/test_api_v1.py`. New dependencies: `python-multipart`, `PyJWT[crypto]`.

## Planned for Assignment 2

- ~~Integration of existing English, Fijian and mixed-language intent classification models~~ (done: see above)
- ~~LLM-based agent orchestration, amount and recipient extraction (through tools), conversation memory and
  clarification, tool calling, simulated Sole backend APIs, secure transaction preparation and simulated
  authorisation, guardrails, a conversational user interface~~ (English-first prototype done)
- ~~Customer support with RAG, escalation to human support, knowledge-gap detection, website monitoring~~ (done:
  see above)
- **Still to do:**
  - fluent-speaker review of every iTaukei string (templates, UI labels, samples, test inputs, word lists, glossary);
  - approval of the FAQ records by Sole (the supplied knowledge base contains drafts and blocked records only);
  - harness engineering, selective LLM invocation, context optimisation and inference-cost protection (next phase).

## Getting started

Setup is the same as in Assignment 1 (details in [README_ASSIGNMENT1.md](README_ASSIGNMENT1.md#8-installation)).
From the repository root, with Python 3.13, Git LFS and (for the demo frontend) Node.js:

```powershell
git lfs install; git lfs pull          # neural model weights
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu126   # CPU only: omit the extra index
python -m pip install -e . --no-deps
python -m scripts.validate_data        # "All 14 checks passed."
# Goldfish weights (not in Git): copy model.safetensors into artifacts\goldfish_fijian\ and check its SHA-256
#   (instructions: artifacts/goldfish_fijian/README.md). Everything else works without it.
python -m scripts.evaluate_multilingual   # reproduces the multilingual results -> results/multilingual/
.\demo\start-demo.cmd                  # demo at http://127.0.0.1:8000; choose "Multilingual Router" (or add ?view=multilingual)
```

No new Python packages are needed: the Goldfish model loads with the pinned `transformers` 5.22.1.

Using the router from Python:

```python
from sole_smart_actions.multilingual.router import MultilingualRouter
router = MultilingualRouter()                     # models load on first use, once
router.predict("Au via send taka $50 vei Jone").to_dict()          # -> Goldfish, response language "fj"
router.predict("Send $50 to Jone").to_dict()                       # -> TF-IDF, response language "en"
router.predict("Balance").to_dict()                                # -> CLARIFY_LANGUAGE (no model run)
router.predict("50 dollars", preferred_language="fj").to_dict()    # conversation language resolves it
```

## Team

All contributions, including Ricardo's multilingual notebook v6 and the deployed Goldfish model, are listed in
[docs/team_contributions.md](docs/team_contributions.md). See also
[README_ASSIGNMENT1.md](README_ASSIGNMENT1.md#13-team-contributions).
