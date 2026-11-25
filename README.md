# Sole Smart Actions 2.0 — A Multilingual Agentic AI Financial Assistant

**MIT 15.071 AI Edge, Assignment 2.**

Sole Smart Actions 2.0 builds upon the multilingual intent classification capabilities developed in Assignment 1 of
MIT's 15.071 AI Edge course. Assignment 2 will extend the solution into a conversational financial assistant capable
of understanding natural language commands in English, iTaukei Fijian and mixed English-Fijian, extracting relevant
parameters, maintaining conversation context, asking clarifying questions and interacting with simulated financial
services through secure tool calling.

> **Status: starting point.** This repository is an independent copy of the Assignment 1 project, with its full commit
> history. None of the Assignment 2 capabilities below are implemented yet. Everything currently in the repository is
> the Assignment 1 work, which still runs unchanged.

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

The Assignment 1 classifiers and dataset are English-language. The commands include Fijian names but not iTaukei
sentences. The English, iTaukei Fijian and mixed-language models planned below are not in this repository yet.

## Planned for Assignment 2 (not yet implemented)

- Integration of existing English, Fijian and mixed-language intent classification models
- LLM-based agent orchestration
- Financial parameter extraction, including amounts and recipients
- Conversation memory and clarification
- Tool calling
- Simulated Sole backend APIs
- Secure transaction preparation and authorisation
- Grounding, guardrails and escalation policies
- End-to-end evaluation of agentic workflows
- A conversational user interface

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
.\demo\start-demo.cmd                  # demo at http://127.0.0.1:8000
```

## Team

Assignment 1 contributions are listed in [docs/team_contributions.md](docs/team_contributions.md) and in
[README_ASSIGNMENT1.md](README_ASSIGNMENT1.md#13-team-contributions).
