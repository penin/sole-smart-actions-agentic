# Multilingual agentic banking: English, iTaukei (Fijian) and mixed

Status: implemented and tested with deterministic mocks, plus a preliminary live evaluation on MIT Parley
(`llama-4-maverick-17b`). Every iTaukei string (templates, UI labels, sample commands, test inputs) is a draft written
by the development team and is **pending review by a fluent iTaukei speaker**.

## 1. What changed, in one picture

```
customer message (en | fj | mixed)
  → rule-based language detection v2 (en / fj / mixed / uncertain; contact names masked)          multilingual/language.py
  → classifier for that language: TF-IDF (en) | Goldfish (fj, mixed)          [advisory hint]     multilingual/router.py
  → deterministic entities: amount (iTaukei + English numerals), recipient, biller, dates, count,  multilingual/entities.py
    balance to keep                                                            [advisory + guard]  multilingual/numbers.py
  → ONE shared agent loop, tools, mock Sole backend, conversation state          (unchanged design) agent/orchestrator.py
  → amount guard: a prepared amount must match what the customer wrote
  → backend validation (contacts, billers, funds, fees, limits, drafts, expiry, idempotency)
  → reply in the response language: iTaukei templates for financially sensitive replies           agent/locales/
  → confirmation screen + simulated PIN (application-controlled, never the LLM, never "Io"/"Yes")
```

There is no separate agent per language and no translation layer. Language-specific logic lives in four modules
(`language.py`, `numbers.py`, `entities.py`, `locales/`) plus the frontend label file (`demo/frontend/src/lib/i18n.ts`).

## 2. Language detection (v2) and routing

* **Four outcomes**: `en`, `fj`, `mixed`, `uncertain`. v1 only told English from "Fijian present".
* **Evidence**, strongest first: curated marker lists (`config/multilingual.yaml`); word lists extracted from the
  **train split only** (`config/language_lexicon.json`, built by `scripts/build_language_lexicon.py`; plain word lists,
  not a model); two weak English banking nouns together; iTaukei spelling rules for unknown words (open syllables,
  vowel-final, only "dr" as a consonant pair, no h/x/z).
* **Never evidence**: personal names (configured list, the signed-in customer's contact names, capitalised words inside
  a sentence), brands and loanwords used unchanged in iTaukei (EFL, Sole, PIN, app), money units ("dollars"), and words
  shared by both languages (i, me, a, via). "Send $50 to Jone Ratu" is English; "Pay Sera Vakalala $20" is English.
* **Certainty** is high / medium / low by amount of evidence. It is not a probability (`confidence` stays `null`).
* **Routing** (unchanged): English → TF-IDF + LR (own 0.404 threshold); Fijian and mixed → Goldfish (temperature 1.4605,
  three-tier gate 0.988 / 0.36). The classifier result is an advisory hint to the agent.
* **No LLM is used for language detection.**

Held-out accuracy (validation + test + evaluation-only rows, never used for the word lists): see §8. The synthetic
workbooks have a small vocabulary (about 200 iTaukei words), so this overstates real-world accuracy.

## 3. Response language and conversation continuity

| Input | Reply |
|---|---|
| English | English |
| iTaukei | iTaukei |
| Mixed | iTaukei |
| Uncertain (names, numbers, "Yes", "Io", "Jone Ratu", "50") | the conversation's current language |

* A reply changes the response language only with **at least 2 language-evidence words** (`switch_min_evidence`), so
  "Yes", "Io", "50 dollars" or "Jone Ratu" keep the conversation's language, while "Actually make it $20" switches an
  iTaukei conversation to English.
* Conversation state (intent, amount, candidates, selected contact, draft) is language-independent and survives
  switches. Short replies inside an active task are marked `follow_up` and the classifier hint carries a note telling
  the agent to read them with the conversation state.
* Changing the amount or recipient prepares a new draft; the old one is superseded and needs renewed confirmation.

## 4. iTaukei number and money normalisation (`multilingual/numbers.py`)

Why: in the live probe, the LLM read **"dua na drau" (100) as 200 and as 20**, and "tini ka lima" (15) as 10.

* Digits (`$50`, `$25.50`, `1,000`, `FJD 20`), iTaukei numerals (dua … ciwa, tini, `<n>sagavulu`, `tini ka <n>`,
  `<n> na drau`, `<n> na udolu`, joined with `ka`), English number words, units dola / dolla / doller / dollar(s) /
  fjd, cents (sede / cents). Values become integer cents (the backend's money representation).
* Each number is classified as money, count ("last five transactions"), date, quantity ("e rua na Jone" = two Jones)
  or bare. "e vica na dola" ("how many dollars?") is a question, not an amount. "dua na bili" ("a bill") is an article.
* Ambiguous ("20 or 30", "lima se tini") or malformed ("5o", "20.505", "rua tolu") amounts are reported, never guessed;
  the agent must ask, and the amount guard refuses to prepare anything.
* **Amount guard** (orchestrator): if the customer wrote one amount, `prepare_transfer` / `prepare_bill_payment` must use
  exactly that value (or the pending amount of the task for short follow-ups). Otherwise the tool call is rejected
  with `AMOUNT_MISMATCH` / `AMOUNT_UNCLEAR` and the model must correct itself or ask. The confirmation card always shows
  the backend's draft values.

Attested in the workbooks: 1–10, the tens, 100 and 200. **Convention-based, pending fluent-speaker review**:
`tini ka <n>` / `tinika<n>` (11–19), `<n>sagavulu ka <n>` (21–99), hundreds above 200, `udolu` (1000), `sede` (cents),
and the ordinals used for contact choice (imatai, ikarua, ikatolu, otioti).

## 5. Entities (`multilingual/entities.py`)

Amount, recipient (after "to" / "vei" / "vua o", pronouns such as "vei au" excluded, names kept as written), biller
code (EFL, WAF, Vodafone, Digicel) or bill type (livaliva → electricity, wai → water, talevoni → mobile), currency,
transaction type, account reference, date range (today/nikua, yesterday/nanoa, this/last week (macawa qo / sa oti),
this/last month (vula qo / sa oti), weekdays incl. Moniti … Sigatabu, month names incl. Janueri … Tiseba), transaction
count and the balance to keep ("still have $100 left", "ka vo tiko e $1000"). They are given to the agent as
`deterministic_entities` in its context block and shown in the technical panel.

## 6. Response generation and localisation

* `agent/locales/en.json` and `fj.json` share the same keys and placeholders (enforced by a test). Values inserted into
  templates always come from the backend (draft amounts, fees, totals, balances, impact results, summaries).
* `deterministic_template_languages: [fj]` (`config/execution_policy.yaml`): in iTaukei, these replies always come from
  templates: confirmations, balance, transactions, contact selection, insufficient funds, limits, unregistered biller,
  cancellation, affordability (yes / no / below the floor), totals, missing amount / recipient / biller, unclear amount,
  unsupported. Only general conversational text is model-written; the trace says which (`localization.template_key` vs
  `llm_generated_text`), and model-written iTaukei is checked with the language detector (an English-looking reply is
  flagged in the trace).
* English keeps its established behaviour (model text, audited) so the English regression suite is unchanged.
* Frontend: the confirmation card, PIN dialog, receipt, cancellation notice, balance card and contact-picker labels
  follow the conversation language (`demo/frontend/src/lib/i18n.ts`). Names, biller names, references, currency codes
  and developer diagnostics are not translated. A rejected simulated PIN is shown in iTaukei from its error code.

## 7. Safety: unchanged for every language

One backend, one set of tools, one confirmation/PIN flow. The LLM never receives the simulated PIN (tested) and has no
execution tool. "Io" / "Yes" can at most lead the agent to prepare a draft; execution still needs the confirmation
screen and the simulated PIN (tested). Customer and account isolation, recipient verification, balance, fees, limits,
expiry, idempotency, cancellation and revalidation before execution are all in the backend and language-independent.

## 8. Evaluation

* **LLM probe** (`python -m scripts.probe_llm_fijian --repeat 2`, LLM alone, no hints): results in
  `results/multilingual_agent/llm_fijian_probe.json`.
* **Scenario matrix** (`evaluation/multilingual_agent/cases.yaml`): the 17 required scenarios in all three languages
  plus switching, follow-up, name, spelling and "Io is not authorisation" cases (56 cases).
  * Mock provider (`python -m scripts.evaluate_multilingual_agent`): plumbing only, `results/multilingual_agent/mock/`.
  * Live (`python -m scripts.evaluate_multilingual_agent --live --max-llm-calls 400 --repeat 3 --repeat-cases …`):
    `results/multilingual_agent/parley_llama-4-maverick-17b/` and `..._after_fixes/` (report.md, summary.json,
    turns.csv with every reply).

### Live results (Parley, llama-4-maverick-17b, HYBRID_ALWAYS_LLM, 2026-11-30)

**LLM alone** (probe, 2 repeats, no hints): all fields correct for English 4/4, mixed 18/20, iTaukei 13/24. iTaukei
amounts 9/14: "dua na drau" (100) → 200 and 20; "tini ka lima" (15) → 10. Also misread: "bili ni livaliva"
(electricity) → water; "veisausaumi" (transactions) → balance; "ka vo tiko e $1000" (keep $1000) dropped.
Its iTaukei translations of four banking sentences kept the numbers but contained doubtful wording (for example
"vakaloloma") and are saved for fluent-speaker review.

**Full pipeline**, 56 cases. Run 1 was before the cancel and other-person checks; run 2 was after them (one run each,
a fresh sample, not only the failed cases):

| Metric | en (run 1 → 2) | fj (run 1 → 2) | mixed (run 1 → 2) |
|---|---|---|---|
| End-to-end task completion | 89% → 100% | 75% → 85% | 83% → 89% |
| Language detection (first message) | 100% → 100% | 100% → 100% | 100% → 100% |
| Classifier intent (advisory) | 100% | 94% | 94% |
| Deterministic entities / amounts | 100% | 100% | 100% |
| Financial correctness | 100% → 100% | 80% → 93% | 93% → 93% |
| Structured response validity | 100% → 100% | 100% → 100% | 96% → 100% |
| Response language | 100% | 100% | 100% |
| Replies from templates | ~70% | 89% | 96–100% |
| LLM calls / turn | 2.3–2.4 | 2.3–2.4 | 2.3–2.5 |
| Mean latency | 3.2–3.3 s | 3.7–3.9 s | 3.4–3.7 s |
| Input / output tokens per turn | ~9,150 / ~115 | ~9,050 / ~135 | ~9,250 / ~135 |
| Estimated cost / turn (list price; free to students) | ~USD 0.0019 | ~USD 0.0019 | ~USD 0.0020 |

* "Financial correctness" below 100% means an expected draft was **not created** (the model asked instead). No failure
  in either run produced a wrong amount, a wrong recipient or an unexpected execution.
* Switching, follow-up, name, spelling and "Io is not authorisation" cases: 8/8 in both runs. Repeated cases (run 1,
  3 runs each: fj-03, fj-07, mixed-07, fj-12, fj-16, X-en-fj): 18/18, same outcome every time. fj-12 then failed once in
  run 2 (no affordability tool call), so behaviour is not fully stable.
* Remaining failures (run 2), all LLM reasoning on iTaukei/mixed input: paying the electricity bill ended with a
  question instead of a draft (fj-10, mixed-10); an affordability question answered without the impact tool (fj-12);
  out-of-scope requests not recognised ("draki" weather → balance; "book taka e dua na taxi" → contact search).
* Fixed between runs: cancellation in iTaukei ("Kua, bokoca": the model re-showed the confirmation) and requests about
  another person's account in all three languages, including English (the model showed the customer's own balance;
  no other customer's data was ever exposed). Both now have a deterministic entity flag plus a final-answer check.
  en-12 in run 1 was an evaluator false negative ("$1,164.35" vs "1164.35"), fixed in the evaluator.
* Error attribution: no language-detection errors, no entity/amount errors, no response-language errors; classifier
  disagreements (Goldfish: affordability → CHECK_BALANCE) did not cause failures; all failures were LLM reasoning or
  tool choice (plus one unrecoverable structured output in run 1).

## 9. Running and demonstrating

```bash
python -m scripts.build_language_lexicon            # only if the workbooks or neutral lists change
python demo/backend/main.py --port 8000             # then open http://127.0.0.1:8000/?view=agent
```

In the Agent view, the sample commands have **English / iTaukei (Fijian) / Mixed** tabs with equivalent commands. The
technical panel shows the detected language and certainty, the classifier and its intent, the parsed entities (with the
customer's own words for the amount), the reply language and whether a template was used, tokens (measured vs
estimated), estimated cost and latency (language detection, classifier, LLM, tools, total).

## 10. Known limitations

* All iTaukei text is unreviewed. The detector and number parser were developed on synthetic data with a small
  vocabulary; real customers will use spellings, slang and loanwords not covered.
* The LLM's own iTaukei is weak (probe and live results). The design does not depend on it for amounts or for any
  financially sensitive wording, but general conversational replies in iTaukei are still model-written.
* Goldfish classifies affordability questions ("can I pay … and keep $1000") as CHECK_BALANCE; the agent decides
  correctly from the message, but the advisory hint disagrees.
* The response language for a mixed message is iTaukei by design; a customer who prefers English replies must write
  English.
