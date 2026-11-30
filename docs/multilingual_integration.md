# Multilingual integration (Assignment 2, step 1)

How Ricardo's multilingual work (notebook v6, fine-tuned Goldfish Fijian) was added next to the Assignment 1 English
models. It forms the predictive foundation the agent will build on. Nothing was retrained.

## 1. What routes where

```text
customer command
   │
   ├─ language: manual selection > automatic detection > customer's preferred language > ask
   │
   ├─ english         → TF-IDF + Logistic Regression (Assignment 1)   own threshold 0.404 (uncalibrated)  → reply "en"
   ├─ fijian_present  → Fine-tuned Goldfish Fijian (Ricardo, v6)      temperature 1.46, gate 0.988 / 0.36  → reply "fj"
   └─ uncertain       → no model; CLARIFY_LANGUAGE (ask English or iTaukei)                                → reply unknown
   │
   └─ UnifiedPrediction (one JSON shape for the demo, an API, and later the agent)
```

| Input language | Default classifier | Response language |
|---|---|---|
| English | TF-IDF + Logistic Regression (Assignment 1) | English (`en`) |
| Fijian | Fine-tuned Goldfish Fijian | Fijian (`fj`) |
| Mixed Fijian-English | Fine-tuned Goldfish Fijian | Fijian (`fj`) |

- Defaults are set in `config/multilingual.yaml` (`models.english_default`, `models.fijian_default`).
- Goldfish handles English too, but it is **not** the English default.
- Every Assignment 1 model and Goldfish stays selectable through a manual model override, for benchmarking only.
- Each model keeps **its own** confidence and gate:
  - Goldfish: calibrated confidence with the three-tier gate from `routing.json`.
  - TF-IDF: raw probability with the Assignment 1 single threshold.
- Neither model's thresholds are ever applied to the other. Confidences from different models are never compared to
  choose a model.

## 2. Code

| Component | File | Notes |
|---|---|---|
| Language detection | `src/sole_smart_actions/multilingual/language.py` | rule-based, word lists in `config/multilingual.yaml` |
| Goldfish classifier | `src/sole_smart_actions/multilingual/goldfish.py` | loads once (thread-safe), CPU or CUDA, float32 or float16 (CUDA) |
| English classifiers | `src/sole_smart_actions/multilingual/english.py` | wraps the Assignment 1 models and rule unchanged |
| Router + unified interface | `src/sole_smart_actions/multilingual/router.py` | `MultilingualRouter.predict()` / `.compare()` |
| v6 data and splits | `src/sole_smart_actions/multilingual/data.py` | Ricardo's exact splits (see §6) |
| Notebook outcome measures | `src/sole_smart_actions/multilingual/evaluation.py` | `gate_outcomes`, `tiered_outcomes` (verbatim logic) |
| Evaluation | `scripts/evaluate_multilingual.py` | writes `results/multilingual/` |
| Demo API | `demo/backend/main.py` | `POST /api/route`, `POST /api/route/compare`, `GET /api/multilingual/config` |
| Demo UI | `demo/frontend/src/components/MultilingualView.tsx`, `src/lib/gate.ts` | "Multilingual Router" in the Classifier menu |

### Goldfish, as implemented in the notebook (checked against the code, not only the README)

- **Loading:** `AutoModelForSequenceClassification.from_pretrained` + `AutoTokenizer.from_pretrained` on
  `artifacts/goldfish_fijian`.
  - The saved tokenizer is a transformers-5 `TokenizersBackend` (saved with 5.22.1, our pinned version). It adds
    `[CLS]` at the start **and** `[SEP]` at the end, as in training.
  - Truncation is at 40 tokens; the pad token matches the model's `pad_token_id`.
- **Calibration:** the notebook's `apply_temperature` is copied verbatim: `softmax(log(clip(p, 1e-12, 1)) / T)` with
  T = 1.4605 from `routing.json`.
- **Abstention:** the notebook's `predict_labels` rule is kept: if all probabilities are equal (`np.isclose(max, min)`),
  no intent is chosen ("not understood"), whatever the thresholds.
- **Three-tier gate** (`route()`, Section 14):
  - calibrated confidence ≥ 0.988 → open the intent;
  - ≥ 0.36 → menu of the top 3 intents + "something else";
  - otherwise → not understood.

  Thresholds are read from `routing.json` and can be overridden per request.
- **Precision:** inference defaults to float32 (the weights are upcast in memory; the files are never changed).
  - It reproduces the notebook's float32 evaluation, and CPU and GPU agree within 2e-7.
  - float16 on CUDA halves GPU memory (253 vs 477 MB) with the same speed on this GPU. It moves probabilities by up to
    0.0018: 1 of 1,170 test-pool commands changes top intent, and no gate outcome changes.
  - Half precision is not used on CPU.
- **Mac vs Windows:** the "tested on a Mac" note holds on Windows too. It loads with our existing dependencies
  (no new packages, no upgrades) on the RTX 4080 Laptop GPU and on CPU.

## 3. Unified prediction interface

`MultilingualRouter.predict(text, language="auto", model=None, preferred_language=None, english_threshold=None,
open_threshold=None, menu_threshold=None) -> UnifiedPrediction`; `.to_dict()` is what `/api/route` returns.

| Field | Meaning |
|---|---|
| `original_input` | the command as received |
| `input_language` | `en` / `fj` / `mixed` (manual or automatic; detector v2 tells Fijian from mixed, see docs/multilingual_agent.md) or `undetermined` |
| `input_language_source` | `manual`, `automatic`, or `preferred_language` (an uncertain input resolved by the customer's language) |
| `language_route` | `english`, `fijian_present` or `uncertain` |
| `language_confidence` | always `null`: the rule-based detector has no probability. Its evidence is in `language_detection` (matched words, reason) |
| `model`, `model_name`, `model_selection` | the classifier that ran; `default_for_language`, `manual_override`, or `none` |
| `intent`, `confidence`, `confidence_type` | top intent and its confidence. `calibrated` (Goldfish) or `uncalibrated` (Assignment 1 models) |
| `uncalibrated_confidence`, `uncalibrated_probabilities` | Goldfish's raw softmax, kept next to the calibrated values |
| `top_predictions` | the top 3 `{intent, confidence}` |
| `routing_action` | `ACCEPT_INTENT`, `SHOW_MENU`, `ASK_TO_REPHRASE_OR_HELP` or `CLARIFY_LANGUAGE` |
| `menu_options` | for `SHOW_MENU`: the top 3 + `SOMETHING_ELSE`; for `CLARIFY_LANGUAGE`: `["en", "fj"]` |
| `gate` | the model-specific gate: type, thresholds, temperature and reason |
| `response_language` | `en`, `fj`, or `null` (ask) |
| `language_switch_detected` | the text confidently disagrees with the preferred language (the agent decides) |
| `supported_intents`, `probabilities` | the model's own classes and probabilities |
| `latency_ms`, `latency_breakdown` | total time, plus language detection, model load (first request only) and inference |
| `notes` | plain-language caveats (e.g. "does not distinguish Fijian from mixed", "does not support CHECK_SPENDING") |

**Intent sets differ.**
- Assignment 1 models have 9 intents.
- Goldfish has 8: notebook v6 set `CHECK_SPENDING` aside (`INCLUDE_STRETCH = False`). The other 8 labels are
  identical strings.
- Goldfish can therefore never return `CHECK_SPENDING`. On the 90 `CHECK_SPENDING` test commands (30 per language) it
  mostly predicts `VIEW_TRANSACTIONS`, `CHECK_BALANCE` or `HELP_SUPPORT`. The gate shows a menu for most, but **opens
  a (read-only) workflow for 10 of 30 Fijian and 3 of 30 English ones**.
- `supported_intents` and `notes` make the gap visible to the agent.

## 4. Language detection and routing: assessment

| Approach | Assessment | Used |
|---|---|---|
| 1. TF-IDF + LR binary classifier (English vs Fijian present) | Feasible on the existing workbooks (3,000 commands per language with fixed splits). Not trained, since the brief requires approval. Its accuracy on this synthetic data would mostly reflect template differences | proposed (needs approval) |
| 2. Vocabulary / rule-based | Transparent, no training, reviewable by a fluent speaker; measured below | **yes** |
| 3. Off-the-shelf language-ID libraries | Not assumed to support Fijian or code-switching. Common libraries target major languages. Dedicated low-resource language-ID models (e.g. GlotLID) claim much wider coverage, but they are a separate large download, were not tested here, and are untested on short code-mixed commands | not adopted |
| 4. Manual language selection | Always available (`language="en" / "fj" / "mixed"`); overrides detection; also the fallback when detection is uncertain | **yes** |

**Rule-based detector** (`config/multilingual.yaml: language_detection`):

- **Fijian present:** any iTaukei marker word. Markers are particles, pronouns, possessives, numerals and common verbs
  and nouns: `na, ena, ni, au, noqu, vei, taka, mada, ilavo, dola, vula, kerekere, …`.
- **English:** no iTaukei marker, and either one English grammar word or request verb, or **two or more** English
  banking nouns.
- **Uncertain:** anything else, i.e. names, numbers, amounts, brand names or a single banking noun.
- Words that are also English or names are excluded from the Fijian list (`via, me, i, a, tale, ira`; Jone, Mere,
  Ratu, …).
- The lists were checked against the **train split only**.

**Measured** (`results/multilingual/language_routing.csv`, all three workbooks):

| | Commands | Misrouted | Uncertain (asks) |
|---|---|---|---|
| Held-out splits (validation, test, evaluation-only) | 2,520 | **0** | 31, all English (e.g. "Look up priya", "Spending", "Calculate 70 times 125") |
| of which test | 810 | 0 | 1 |
| Train (used to check the lists) | 6,480 | 0 | 1 |

- Every Fijian and mixed command was detected as Fijian-present.
- The brief's ambiguous inputs all give `uncertain`: `Balance`, `Jone Ratu`, `50`, `$100`, `EFL`, and also `EFL bill`
  and `50 dollars`.
- **Limitation:** the mixed dataset is synthetic and always contains iTaukei function words. Real code-switching may
  contain only one or two Fijian content words, or none (e.g. a Fijian speaker typing "Balance pls"). So this is
  reliable *on this data*. It needs re-checking on real, fluent-speaker-reviewed commands, and the word lists should be
  reviewed by a fluent speaker.

**Safe fallback for uncertain language.**
1. A manual selection wins.
2. Otherwise the customer's preferred or conversation language is used (`preferred_language`).
3. Otherwise no model runs, and `routing_action = CLARIFY_LANGUAGE`: ask the customer.

Nothing is silently sent to an arbitrary model.

## 5. Response language strategy (metadata only in this phase)

- **Three separate fields:** input language, model route (`language_route`) and response language. Mixed input gets a
  Fijian reply; mixed replies are never generated.
- **`preferred_language` is sticky:** when it is given (in the agent: the conversation's language), it fixes
  `response_language`. A short reply such as "50 dollars" or "Jone" is uncertain and so keeps the conversation's
  language.
- **Confident disagreement:** if the text clearly looks like the other language, the classifier still follows the
  text (e.g. English text → TF-IDF), but the response language stays and `language_switch_detected = true`. The agent
  then decides whether the customer really switched.
- **Not in this phase:** no response text is generated (no LLM). Conversation state belongs to the agentic phase.

## 6. Evaluation (`python -m scripts.evaluate_multilingual`, results in `results/multilingual/`)

- **Data:** Ricardo's v6 splits are reproduced exactly: the three workbooks; 8 intents + `UNKNOWN_INTENT`; whitespace
  normalisation; deduplication (0 removed); each workbook's `split` column; and a per-language 50/50 split of the
  unsupported commands with `RandomState(1234)`. Counts: 1,920 / 240 / 240 per language, plus 150 + 150 unsupported.
- **Clean evaluation data:** the deployed Goldfish model was **refit on train + validation**, so it is evaluated only
  on the test split plus the held-out unsupported half (the "test pool": 720 + 450).
- **No training:** nothing was trained on evaluation data.

**Goldfish: reported vs reproduced.** All 37 compared values match within rounding
(`goldfish_reproduction_vs_reported.csv`):

| Test accuracy | Reported (v6) | Reproduced here |
|---|---|---|
| Overall (720) | 0.983 | 0.983 |
| English (240) | 0.954 | 0.954 |
| Fijian (240) | 1.000 | 1.000 |
| Mixed (240) | 0.996 | 0.996 |

- **Three-tier gate on the test pool:**
  - opened correctly 81.1%, menu containing the intent 18.1%, menu without it 0.6%, not understood 0.3%;
  - 0 wrong workflows;
  - unsupported commands: 92.9% get a menu, 3.1% open a workflow, 0.0% open a money workflow.

  These are all identical to Ricardo's table.
- **Documented demo outputs** (12 commands): every intent and gate action matches. Ten confidences match to 0.1%; two
  differ by under 0.07 points (49.76% vs 49.7%, 48.44% vs 48.5%), most likely because the documented run used the
  float32 model before it was saved in half precision.

**End to end** (automatic routing → default model → its own gate, test pool; `end_to_end_by_language.csv`):

| Language | Routed to | Intent accuracy | Opened correctly | Menu | Opened wrong | Unsupported → money workflow |
|---|---|---|---|---|---|---|
| English | TF-IDF | 0.971 | 96.7% | – | 2.1% | 4.0% |
| Fijian | Goldfish | 1.000 | 100.0% | 0.0% | 0.0% | 0.0% |
| Mixed | Goldfish | 0.996 | 65.8% | 34.2% (intent always in the menu) | 0.0% | 0.0% |
| All | | 0.989 | 87.5% | 11.4% | 0.7% | 1.3% |

- Routing put every supported test command on its default model (240 TF-IDF / 480 Goldfish). The few uncertain cases
  were unsupported English commands.
- **English, compared on the same 240 commands** (`english_model_comparison.csv`), test accuracy:
  - TF-IDF 0.971, Transformer 0.971, DistilBERT 0.975, Bag of Words 0.938, Goldfish 0.954.
- **Safety cost of keeping TF-IDF for English:** 2.1% of supported English commands open a wrong workflow, and 4.0% of
  held-out unsupported English commands open a money workflow. Goldfish on English: 0.0% and 0.0%, but 21.7% of
  supported commands get a menu instead.

  TF-IDF stays the English default as decided; confirmation steps must catch these cases.

**Latency** (RTX 4080 Laptop GPU; one command at a time; `latency.json`):

| Component | p50 |
|---|---|
| Language detection | 0.006 ms |
| TF-IDF | 1.6 ms |
| Goldfish, GPU float32 | 11.4 ms |
| Goldfish, GPU float16 | 12.0 ms |
| Goldfish, CPU float32 | 28.4 ms |
| Router end to end (warm) | 12.1 ms |

- **Goldfish loading:** 2.6 s on the first load (including CUDA start-up), about 0.6 s afterwards.
- **Memory:** about 477 MB of GPU memory in float32. The process working set grew from 634 MB to 1,399 MB.

## 7. Model artifacts, licensing and redistribution

**Goldfish weights:** `artifacts/goldfish_fijian/model.safetensors` (250 MB) is excluded from Git (`.gitignore`). The
config, tokenizer and `routing.json` are tracked; the SHA-256 of every file is in
`artifacts/goldfish_fijian/model_card.json`. Placement instructions: `artifacts/goldfish_fijian/README.md`. Without the
weights, everything except Goldfish keeps working and its tests skip.

**Distribution options** (decision pending):

| Option | For | Against |
|---|---|---|
| Git LFS (already used for the Assignment 1 weights, ~280 MB) | one `git clone` + `git lfs pull`; versioned with the code | GitHub LFS storage and bandwidth quotas are limited, and every clone downloads the file |
| Hugging Face Hub (private model repo), pinned revision | made for `from_pretrained`; versioned; no Git bloat | needs an account/token for private access; one more service |
| Shared drive / release asset + checksum | simplest | manual step; easy to lose track of versions |

**Recommendation:** a private Hugging Face model repository pinned to a commit (like DistilBERT's pinned revision), or
Git LFS if the quota allows.

**Licences.** Goldfish base model `goldfish-models/fij_latn_full`: Apache-2.0. A fine-tuned derivative may be
redistributed with the licence and notice, crediting Chang et al. (2024), arXiv:2408.10441. Agree with Ricardo before
publishing his weights outside the private team repository.

**Datasets.** The Fijian and Mixed workbooks are synthetic team data; their README sheets record no external source.
The names are common first names, not customer data. Keep the repository private unless the team agrees otherwise.

**Scan.** No credentials or tokens were found in the copied files. The notebook's Colab cell prompts for a token at
run time and stores none. No personal paths were found.

## 8. Limitations and risks

- **Synthetic, repetitive Fijian and mixed data.** Bag of words already scores 1.000 on Fijian in v6. The 1.000
  Fijian accuracy says nothing about real customers. Final evaluation must use independently written commands reviewed
  by fluent iTaukei speakers.
- **Language detection** depends on iTaukei function words being present (see §4); the word lists need fluent-speaker
  review.
- **The `CHECK_SPENDING` gap** in Goldfish (see §3).
- **TF-IDF's unsupported-command behaviour** on English (see §6).
- **Mixed commands get the menu a third of the time**, because Goldfish's open threshold is very high (0.988). This is
  a deliberate value-based choice from v6 that can be tuned.
- **Calibration** was fitted by Ricardo on the train-only model's validation predictions and applied to the refit
  model (as in v6); it was not re-estimated.
- **Two copies of an English model** may be loaded if both the Assignment 1 view and the router use it (small for
  TF-IDF; about 270 MB for DistilBERT).
- **Inference only.** Re-running the full v6 notebook needs TensorFlow and Colab; it is kept as a record.

## 9. Next steps toward the agent

1. Agree the Goldfish distribution (§7) and ask Ricardo about publishing.
2. Have a fluent speaker review the iTaukei marker list and a sample of the Fijian and mixed data. Write an independent,
   human-authored test set (English, Fijian, mixed, unsupported, and short ambiguous replies).
3. Decide whether to train the small English-vs-Fijian language classifier (approach 1) as a second opinion next to
   the rules. Approval needed.
4. Agent, English first: consume `UnifiedPrediction` as evidence (intent, confidence and type, top 3, routing action,
   language). Add entity extraction (amount, recipient, biller) and mock Sole tools (contacts, balance, fees, history,
   billers, bills, prepare transfer or payment). Sole keeps authentication, validation, confirmation, PIN and execution.
5. Then enable Fijian and mixed in the **same** agent, using `response_language` and conversation-level
   `preferred_language`.
6. Decide how to handle `CHECK_SPENDING` for Fijian and mixed commands. Options: retrain Goldfish with 9 intents
   (needs approval), or route spending questions to the agent and its tools.
