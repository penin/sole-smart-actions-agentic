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
- **Mock Sole backend:** synthetic FJD data for two customers (contacts include two called Jone; billers EFL, WAF,
  Vodafone and Digicel). Amounts are integer cents. The FJD 0.25 transfer fee and the limits are illustrative. The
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

## Planned for Assignment 2

- ~~Integration of existing English, Fijian and mixed-language intent classification models~~ (done: see above)
- ~~LLM-based agent orchestration, amount and recipient extraction (through tools), conversation memory and
  clarification, tool calling, simulated Sole backend APIs, secure transaction preparation and simulated
  authorisation, guardrails, a conversational user interface~~ (English-first prototype done)
- **Still to do:**
  - escalation to human support;
  - fluent-speaker review of every iTaukei string (templates, UI labels, samples, test inputs, word lists);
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
