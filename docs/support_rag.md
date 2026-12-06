# Customer support with Retrieval-Augmented Generation (RAG)

The Sole Assistant answers customer-support questions ("How do I create a GroupWealth account?") from Sole's FAQ
knowledge base, next to the existing financial actions ("Send $50 to Mere"). This document covers the design, the
staff workflows, configuration, evaluation, security and the path to production.

* Code: `src/sole_smart_actions/support/` (independent of the intent classifiers), agent tool
  `src/sole_smart_actions/agent/tools/support.py`, routing in `src/sole_smart_actions/execution/service.py`, admin API
  `demo/backend/support_api.py`, admin page `demo/frontend/src/components/KnowledgeAdminView.tsx`.
* Configuration: `config/support.yaml` (+ environment overrides in `.env`, see `.env.example`).
* Data: `knowledge_base/` (private FAQ copy and runtime files are git-ignored; the public demo KB is committed).

## 1. Architecture

```mermaid
flowchart LR
  subgraph Customer["Customer (Sole app / demo UI)"]
    T[Typed question or command]
    V[Voice: browser recording]
  end
  V --> W[Self-hosted Whisper ASR<br/>asr_service] --> T
  T --> LD[Language detection<br/>en / fj / mixed]
  LD --> IC["Intent classifiers<br/>TF-IDF + LogReg (en)<br/>Goldfish (fj / mixed)"]
  IC --> G{Support gate<br/>code, not prompt}
  G -- "instructions<br/>(How do I ...?)" --> CR[Context resolution<br/>independent / follow-up / ambiguous]
  CR --> R[search_support_knowledge<br/>TF-IDF · semantic · hybrid]
  R <--> KB[(FAQ knowledge base<br/>versioned JSON)]
  R -- "clear approved match" --> DA[Direct FAQ answer<br/>no LLM call]
  R -- "needs wording / translation / follow-up" --> LLM["LLM agent (Parley)<br/>support tool only"]
  R -- "no / low / conflicting / unapproved match" --> ESC[Escalation to Sole support<br/>+ knowledge gap]
  G -- "account problem<br/>(Where is my money?)" --> ESC
  G -- "action<br/>(Send / Pay / Check)" --> AG[LLM agent<br/>financial tools]
  G -- "Can you do it for me?" --> AG
  AG --> FT[Financial tools<br/>drafts only] --> CONF[Confirmation screen<br/>+ simulated PIN] --> EXE[Mock Sole backend]
  ESC --> GAP[(Knowledge gaps<br/>sanitised, grouped)]
  subgraph Staff["Sole support staff (local admin page)"]
    ADM[Knowledge Base admin]
  end
  ADM <--> KB
  ADM <--> GAP
  WM[Website monitor<br/>sole-fintech.com, daily] --> RQ[(Review queue)] --> ADM
```

Request flow for a support question:

1. Receive the typed (or Whisper-transcribed and customer-reviewed) question.
2. Detect the language (existing rule-based detector) and run the existing classifier (TF-IDF for English, Goldfish
   for iTaukei / mixed). The classifier's `HELP_SUPPORT` intent is a routing hint.
3. **Support gate** (`support/gate.py`): instructions vs action vs account-specific problem vs "do it for me".
4. **Resolve the question against the conversation** (`support/context.py`): an independent question is searched
   exactly as asked (fresh retrieval, no previous FAQ / category / topic); a follow-up is rewritten into a standalone
   query with the previous topic's label ("What documents do I need?" -> "What documents do I need for
   GroupWealth?"); an ambiguous first question gets a clarifying question; an action request after a support answer
   goes to the secure workflow and clears the support topic.
5. Normalise the query: remove amounts and contact names, add Sole terminology from `config/support_synonyms.yaml`
   ("add funds" -> + "deposit"), expand iTaukei words with a draft glossary, correct likely misspellings against the
   knowledge-base vocabulary and (only if still weak, for iTaukei / mixed) translate with the LLM.
6. Retrieve ranked FAQ records with the configured mode: TF-IDF, semantic embeddings or hybrid (default).
7. Decide: answer directly (no LLM), let the LLM compose a grounded answer from the retrieved records, or escalate.

## 2. Retrieval: TF-IDF and cosine similarity

Every FAQ record becomes one document: the question (counted twice), alternative questions, keywords, category and
answer (plus reviewed translations). Two TF-IDF spaces are built in memory:

* **word level** (unigrams and bigrams, sublinear term frequency): exact vocabulary such as *GroupWealth*, *biller*;
* **character level** (3-5 character n-grams inside words): spelling variations and shared word forms.

A question is vectorised the same way and compared with every record by **cosine similarity** (the angle between the
two vectors: 1 = same weighted vocabulary, 0 = nothing in common). The score is
`0.6 * cosine(word) + 0.4 * cosine(char)`. **It measures vocabulary overlap; it is not a probability that the answer
is correct**, and the UI labels it that way, separately from the intent classifier's confidence.

Decision rules (`support/service.py`):

| Situation | Decision |
|---|---|
| Best eligible record ≥ threshold (0.22) | answer (direct if clear, otherwise LLM-composed) |
| Nothing eligible ≥ threshold | escalate (`no_relevant_faq` / `low_retrieval_confidence`) |
| The best match is blocked, retired, unapproved (production) or a sensitive draft | escalate (`best_match_not_approved`), never answer from a weaker record |
| Two near-equal relevant records disagree (different numbers, negation) | escalate (`conflicting_information`) |
| A fee / charge / cost question and no approved fee record | escalate (`sensitive_unverified`) |

The threshold was chosen on a **separate tuning split** (`python scripts/evaluate_support.py --tune`: 19/20 correct
on the 0.19-0.24 plateau, midpoint 0.22) and is never tuned on the test questions.

The retriever sits behind a small `Retriever` protocol (`build`, `search`, `describe`); the semantic and hybrid
retrievers below implement the same protocol.

### 2.1 Conversation context (fix for "the GroupWealth answer is repeated")

**Root cause (found in testing).** For any question of 8 words or fewer, the previous support topic's FAQ words
("groups create GroupWealth account") were appended to the query as a candidate variant, and that variant was chosen
whenever it scored higher - which it almost always did, because those words match the previous FAQ itself. "How do I
add funds to my account?" (7 words, shares "account") therefore retrieved the GroupWealth record again. An
escalation also left the old topic in place, so it kept colouring later questions; and the agent tool told the model
to "include the topic of earlier turns", so the model could re-add GroupWealth itself.

**Fix** (`support/context.py`, code not prompt):

| Question | Type | Retrieval query |
|---|---|---|
| names its own topic ("How do I add funds to my account?") | independent | the question as asked |
| continuation ("And from locked buckets?") or reference ("Can I delete it later?", "How much does it cost?") | follow-up | rewritten with the previous topic **label** only ("How much does GroupWealth cost?") |
| no topic of its own, no reference ("What documents do I need?") | follow-up only if the record found shares a content word with the customer's own question and scores higher; otherwise independent | rewrite, or the question as asked |
| no topic, no earlier topic, nothing to search ("How do I set it up?") | ambiguous | none: clarifying question, no LLM call |
| action after a support answer ("Send $50 to Jone") | action transition | none: secure workflow (confirmation + PIN); support topic cleared |

Topics and generic words come from `config/support_synonyms.yaml`. An escalation replaces the stored topic with the
new question's topic (or clears it). In a support turn the agent tool does not search a query in which the model
re-added the earlier topic to a new question: it searches the customer's own question and notes this in the trace.
The answer cache is used only for independent questions (keyed on the question, KB version, retrieval mode and
terminology version).

### 2.2 Sole terminology (`config/support_synonyms.yaml`)

Staff-editable synonyms ("add funds", "top up", "put money in" -> deposit; "cash out" -> withdraw; "group account" ->
GroupWealth; "electricity bill" -> EFL bill; "spending plan" -> budget buckets; ...). Canonical terms are **added**
to the customer's words (never substituted), `not_with` stops a rule when another phrase changes the meaning ("top up
FHUT" is a bill payment), and the trace lists every rule applied. The file is reloaded automatically when it changes.

### 2.3 Semantic and hybrid retrieval (`support/semantic.py`)

* **Semantic:** a local sentence-transformers model (default `sentence-transformers/all-MiniLM-L6-v2`, configurable;
  `intfloat/multilingual-e5-small` and `paraphrase-multilingual-MiniLM-L12-v2` are listed for later multilingual
  evaluation and are **not** assumed to handle iTaukei). Each record is embedded as several views (question, each
  alias, keywords, question + the start of the answer, reviewed translations); a record's score is its best view's
  cosine similarity. Embeddings are stored locally (`knowledge_base/runtime/embeddings/`, git-ignored) and loaded into
  memory; only new or changed texts are embedded when the knowledge base changes, and the index for a new version is
  built on the next question (or in the background), so new approved FAQs are searchable without a restart. No paid
  API, no vector database.
* **Hybrid (default):** the TF-IDF and semantic rankings are fused with **Reciprocal Rank Fusion** (k = 60), which
  uses ranks only, so the two score scales are never added directly. **Relevance rejection** uses a calibrated score:
  each retriever's score divided by its own tuned threshold, averaged (1.0 = "at both thresholds"); a record is
  relevant at >= 0.88. Eligibility, blocked-record protection and every escalation rule are the same in all modes.
* **Mode selection:** `retrieval.mode` in `config/support.yaml` or `SUPPORT_RETRIEVAL_MODE`; in development the admin
  page and the assistant's technical panel can switch modes at runtime. If the model cannot be loaded, TF-IDF is used
  and the trace says so.

| Mode | Threshold (validation-tuned) | Direct answer (no LLM) |
|---|---|---|
| TF-IDF | 0.22 cosine | >= 0.45, margin 0.10 |
| Semantic | 0.65 cosine | >= 0.75, margin 0.08 |
| Hybrid | 0.88 calibrated relevance | >= 1.40, margin 0.30 |

Measured comparison: `results/support/retrieval_comparison/README.md`. Hybrid is the default because it was never
worse than TF-IDF on any accuracy metric and better on paraphrases and follow-ups, at about +12 ms per question and
about +200 MB of memory.

## 3. Knowledge base schema

The supplied `sole_faq.json` schema is kept; version 2 adds optional fields (defaults are filled in when reading
version 1):

| Field | Meaning |
|---|---|
| `id` | `FAQ-001` style, unique |
| `category`, `question`, `answer`, `language` (`en`/`fj`/`mixed`) | content |
| `aliases` | alternative ways customers ask the question |
| `keywords` | extra search terms |
| `sources` | `[{id, section, url?, title?}]`, ids refer to the top-level `sources` map |
| `status` | `draft` (unverified) · `approved` (customer-facing) · `blocked` (never used) · `retired` (deactivated) |
| `version` | increases with every change; previous versions are kept in the history log |
| `created_at`, `updated_at`, `last_reviewed_at`, `reviewed_by`, `review_note`, `effective_date` | review metadata |
| `sensitive` | explicit override; otherwise derived (fees / security categories, stated fees, bank details, account recovery) |
| `synthetic` | clearly labelled synthetic demonstration content |
| `translations` | `{fj: {question, answer, status}}`: a reviewed translation is preferred over machine translation |

Validation (`support/schema.py`) checks the whole document on every change and on every reload; errors are collected
and shown in the admin page.

## 4. Content policy: production vs academic demonstration mode

* **Production (default):** only `approved` records are used in customer-facing answers.
* **Academic demonstration mode** (`SUPPORT_ACADEMIC_DEMO_MODE=true`): non-sensitive `draft` records may also be used;
  the app shows a single, subtle **"Academic Demo Mode"** indicator at the top (not a badge on each answer); the
  "Based on" sources stay under every answer, and each record's approval status is shown in the technical panel and
  the Knowledge Base admin page. The supplied dataset has no approved records yet, so the local demo enables this
  mode in `.env`.
* `blocked` and `retired` records are excluded in both modes.
* **Sensitive information** (fees, bank account details, account recovery, financial policy) always needs explicit
  approval, even in demonstration mode.

## 5. Agent integration and safety

* Tool `search_support_knowledge(question, language?, category?, max_results?)`, category `support`: read-only and
  non-financial.
* **Separation of instructions and actions is enforced in code.** In an instructions turn the orchestrator offers only
  `search_support_knowledge` and `respond`, and the tool registry refuses every other tool (`NOT_PERMITTED`), whatever
  the model asks for. Account / transaction response types are replaced by a support answer.

  | Message | Result |
  |---|---|
  | How do I send $50 to Jone? | instructions (nothing prepared) |
  | Send $50 to Jone | existing transfer workflow |
  | How do I pay my EFL bill? | instructions + offer to start the payment |
  | Pay $50 to EFL | existing bill payment workflow |
  | How do I check my balance? | instructions / escalation (never the balance) |
  | Check my balance | the customer's real balance (tools) |
  | Can you do it for me? (after a support answer) | existing workflow: draft → confirmation screen → PIN |

* **Grounding checks** on LLM-written support answers: cited FAQ ids must be records retrieved this turn; every number
  in the reply must appear in those records or the question; replies asking for a PIN, password or code are replaced.
  A failing reply is replaced by the record's own text, without an extra LLM call.
* Retrieved FAQ and website text is treated as data: the system prompt says so, and nothing in a record can unlock a
  tool.
* Escalations come from templates, include contact details only from an eligible knowledge-base record, and never
  claim a ticket was created (`EscalationAdapter` is the integration point for a future Sole help-desk system).

## 6. Multilingual support (bilingual knowledge base)

English, iTaukei and mixed questions use the same pipeline (typed or spoken). Since 2026-12-06 the knowledge base
holds **prepared iTaukei answers** (`translations.fj`), imported from `sole_faq_bilingual_revised.json`.

**Schema** (backward compatible; English-only records are unchanged). `translations.fj` = question, answer, aliases
(iTaukei and mixed wording), its OWN `status` (draft / approved / blocked / retired), `provenance`, `source_type`
(`official_source_transcription`, `official_source_adapted`, `ai_translation`, `human_translation`, `manual`),
`sources`, and `source_answer` (the original source text, **audit only**: never indexed, never in the answer path,
shown only in the admin page). Record-level `query_variants_fj_draft` holds draft mixed-language ways of asking
(search only).

**Import** (`scripts/import_kb.py --file ... --base ... [--dry-run]`, or Import in the admin page): field-level merge
by FAQ id with a backup. With a base document it is three-way, so local administrator edits survive (the 9 alias
lists added in the 2026-12-04 coverage review were kept). Imports never grant approval; `blocked` in the import always
applies; approved content that changes (in any language, or an English change under an approved translation) goes
back to draft.

**Retrieval.** Each record is indexed as one TF-IDF view per language (English; iTaukei question / aliases / prepared
answer; mixed variants) and scored by its best view, so results are **deduplicated by FAQ id** and adding iTaukei text
does not dilute English matches. The semantic index embeds every language variant of the question. iTaukei function
words (vakacava, cava, niu, ...) are stopwords (draft list). The embedding model decides relevance only for languages
it was assessed on (`embeddings.trusted_languages: [en]`): for iTaukei / mixed questions, semantic and hybrid modes rank
with reciprocal rank fusion but accept or reject on the TF-IDF score (`untrusted_language_policy: rrf`, chosen on the
bilingual validation set). Assessment (`results/support/bilingual/`): all-MiniLM-L6-v2 ranked iTaukei paraphrases no
better than TF-IDF and scored unrelated iTaukei questions above its threshold; paraphrase-multilingual-MiniLM-L12-v2
was worse on iTaukei; multilingual-e5-small was slightly better on iTaukei / mixed but worse on English. **A
"multilingual" model does not imply good iTaukei retrieval.**

**Answers.** English question -> the English record. iTaukei or mixed question -> the reply language from the existing
language router (iTaukei for both), and the **prepared iTaukei answer** if its own status allows it (approved; or an
eligible draft in academic demonstration mode). A clear match is answered directly with no LLM call. If the prepared
answer may not be used (blocked / retired / unapproved in production), the English record is shown with an iTaukei
preface and is **not translated at runtime** (that would bypass the review). Without any iTaukei version, the LLM may
translate the grounded English answer (labelled unreviewed), as before.

**Safety.** A blocked or retired record blocks every language (and its iTaukei version cannot be approved);
production mode uses approved language versions only; an official (possibly historical) source is not approval;
`source_answer` never reaches customers. Example: the demo question "E rawa ni saumi na vei bili ni livaliva se wai?"
is the iTaukei question of FAQ-036 ("Does Sole support bill payments?"), which is blocked, so it escalates.

**Routing.** The support gate recognises iTaukei and mixed how-questions ("E rawa vakacava ...", "E caka vakacava ...",
"Au na deposit taka vakacava ...", "E tiko na ... ?") before the classifier is consulted, so they reach the FAQ even
when the classifiers (not retrained) predict a transaction intent (measured: "Au na deposit taka vakacava na ilavo ki
na noqu Sole account?" -> VIEW_TRANSACTIONS 0.99; "Au na create taka vakacava e dua na GroupWealth account?" ->
BILL_PAY 0.88). Actions ("Au via vakauta e 50 na dola vei Jone") still go to the secure workflow (confirmation +
PIN). "Au via kila na noqu ilavo" (balance) is treated as account data.

**Not verified:** all iTaukei answers are drafts (32 AI translations, 11 from the historical Sole Fijian FAQ, of which
the blocked ones are never used); the iTaukei stopwords, topic terms, gate patterns and evaluation questions were
written by the development team and need fluent-speaker review. Results are reported per language and are not a
claim of iTaukei accuracy.

## 7. Staff workflows (Knowledge Base admin page)

Open `http://127.0.0.1:8000/?view=kb-admin` (or choose **Knowledge Base Admin** in the header menu).

* **Add an FAQ:** FAQs → *+ New FAQ* → question, answer, other ways customers ask it, category, language, sources →
  *Create draft*. Possible duplicates and conflicts are shown at once.
* **Edit:** select the FAQ → change → *Save new version*. Editing an approved FAQ makes the new text a draft until it
  is approved again (the old version stays in the history).
* **Approve / deactivate / block / reopen:** buttons in the editor. Approval is live immediately (no restart).
* **Version history and sources:** shown in the editor; all changes in *Change history*.
* **Import / export:** *Export JSON* downloads the knowledge base (keep it private). *Import JSON* (merge or replace)
  validates the whole file first, makes a backup in `knowledge_base/runtime/backups/`, and imports changed or new
  records as drafts (imported approvals are not trusted).
* **Rebuild index:** reloads the file and rebuilds the index (normally automatic).
* **Test a question:** shows the ranked records, similarity scores, the decision and whether a direct answer applies;
  in development the threshold and number of results can be applied to the assistant until restart.
* **Unanswered questions:** grouped knowledge gaps, most frequent first, filter by language / category; *Create FAQ
  from this*, *Add as another way to ask an FAQ*, *Mark resolved*, *Dismiss*.
* **Website updates:** see section 9.

Changes made directly to `knowledge_base/sole_faq.json` (for example with a text editor) are detected within a few
seconds, validated and loaded; an invalid file is rejected and the last valid version stays in use.

### How updates are applied safely

All writes take a lock file, re-read the file, validate the whole document, keep the previous version of each changed
record (`knowledge_base/runtime/faq_history.jsonl`), write a temporary file and atomically replace the original
(retrying if OneDrive briefly holds the file). The new index is built separately and swapped in with a single
reference assignment, so requests in progress are never interrupted. The response cache is cleared on every new
version.

## 8. Configuration

| Setting | Where | Default |
|---|---|---|
| Retrieval mode | `retrieval.mode` / `SUPPORT_RETRIEVAL_MODE` (dev: runtime switch) | hybrid (TF-IDF fallback) |
| Thresholds per mode | `retrieval.modes.<mode>` (TF-IDF also `SUPPORT_RETRIEVAL_THRESHOLD`) | 0.22 / 0.65 / 0.88 |
| Embedding model | `embeddings.model` / `SUPPORT_EMBEDDING_MODEL` | sentence-transformers/all-MiniLM-L6-v2 (local) |
| Terminology (synonyms, topics) | `config/support_synonyms.yaml` | reloaded automatically |
| Results per search | `retrieval.top_k` / `SUPPORT_TOP_K` | 3 (max 5) |
| Retrieved text passed to the LLM | `retrieval.max_context_chars` | 1800 characters |
| Direct answers without an LLM | `direct_answer.*`, `retrieval.modes.<mode>.direct_*` / `SUPPORT_DIRECT_ANSWERS` | on: score and margin above the mode's values, English (or a reviewed translation) |
| Response cache | `cache.*` | on, 500 entries, 24 h, keyed by knowledge-base version (general FAQ answers only, never account data) |
| LLM query translation | `query_normalization.llm_translation` / `SUPPORT_QUERY_TRANSLATION` | on (only weak iTaukei / mixed queries) |
| Rate limit | `rate_limit.messages_per_minute` | 30 per session |
| Demonstration mode | `SUPPORT_ACADEMIC_DEMO_MODE` | false |
| Environment | `APP_ENV` | development |

## 9. Website monitoring

`src/sole_smart_actions/support/website/` checks Sole's official website for new or changed support content. No LLM is
needed for detection.

* Targets: the source URLs in the FAQ file, explicitly permitted URLs (`website_monitor.start_urls`), pages found
  before, the sitemap (robots.txt `Sitemap:` lines, `/sitemap.xml`, `/wp-sitemap.xml`) and relevant internal links
  (paths with faq, help, support, fees, contact, guide, ...).
* Safety: https only, approved hosts only (`sole-fintech.com`, `www.sole-fintech.com`), every resolved address must
  be public, redirects validated hop by hop, robots.txt respected, 15 s timeout, 2 s between requests, at most 40 pages
  and 20 MB per page (the FAQ PDFs exceed 5 MB). TLS certificates are verified against the operating system's trust
  store. Dated blog posts and spam-looking URLs are not crawled; pages with gambling / spam content are reported as
  *suspicious content* (possible website compromise) and never proposed as FAQs.
* Extraction: HTML main text without navigation, headers, footers, cookie banners and scripts; PDF text (`pypdf` if
  installed, otherwise a built-in reader for simple PDFs). Text is normalised and hashed, so cosmetic changes are
  ignored. Previous snapshots are kept in `knowledge_base/runtime/website/snapshots/`.
* Changes: new page, changed page (with diff), potentially removed (only after two consecutive 404/410 responses).
  A timeout, server error or unreachable site is reported as *website unavailable*: the knowledge base is unchanged
  and nothing is treated as removed.
* Each change produces review items: a proposed draft FAQ (question / answer pairs found in the new text), possible
  duplicates and conflicts with existing records, and existing FAQs whose source page changed. **Nothing is published
  automatically.** The first run records a baseline instead of reporting every page as new.
* Optional: `website_monitor.llm_structuring: true` lets the LLM turn changed text without a question / answer structure
  into candidates, only when a meaningful change was detected.

Run it:

* Admin page → *Website updates* → **Check Sole website for updates** (runs in the background).
* Command line: `python scripts/monitor_sole_website.py` (exit code 2 = website unavailable, knowledge base unchanged).
* **Simulation** (clearly labelled; synthetic local copies of a help page and PDF in
  `knowledge_base/demo/website_simulation/`): admin page buttons *1. Baseline* and *2. After Sole publishes an update*,
  or `python scripts/monitor_sole_website.py --simulate v1` then `--simulate v2`.

Review: open *Website updates*, read the previous / new content, edit the proposed FAQ if needed, then **Approve and
publish** (the FAQ is created, approved and immediately available), *Save as draft FAQ* or *Reject*.

### Scheduling on Windows (local testing)

```powershell
# daily at 06:00; adjust the project path
schtasks /Create /TN "Sole website monitor" /SC DAILY /ST 06:00 /TR "\"C:\path\to\sole-smart-actions-agentic\.venv\Scripts\python.exe\" \"C:\path\to\sole-smart-actions-agentic\scripts\monitor_sole_website.py\""
schtasks /Run /TN "Sole website monitor"       # run once now
schtasks /Delete /TN "Sole website monitor" /F  # remove
```

Or use Task Scheduler → *Create Basic Task* → Daily → *Start a program*: program = the project's
`.venv\Scripts\python.exe`, arguments = `scripts\monitor_sole_website.py`, start in = the project folder. Results
appear in the admin page and in `knowledge_base/runtime/website/runs.jsonl`.

## 10. Knowledge gaps

When the assistant escalates (no / low / unapproved / conflicting match, missing payment, fraud, account access), it
records a knowledge gap: the **sanitised** question, detected language, time, best similarity score and reason. No
customer id, session or conversation is stored. E-mail addresses, phone / account / card numbers, internal references
and the customer's contact names are replaced by placeholders; a question that appears to contain a PIN, password,
OTP or card number is not stored at all (only the fact that one was withheld). Similar questions are grouped (shared
support concepts with the same reason, or TF-IDF similarity), so "Why hasn't my RIA money arrived?" and "Why is my RIA
deposit delayed?" count as one recurring gap. Staff decide what becomes knowledge; conversations never do.

## 11. Escalation

Escalation messages are deterministic templates (English; iTaukei drafts pending review) for: no reliable answer,
unapproved best match, conflicting sources, unverified fees, possible fraud, missing / delayed payments and account
access. They distinguish general questions ("How long does a RIA transfer normally take?": answered only from approved
information, and no time is invented) from account-specific investigations ("Where is my RIA transfer from
yesterday?": escalated; the assistant can offer to show the customer's recent transactions). Contact details come only
from an eligible knowledge-base record. No ticket is claimed.

## 12. Cost and performance

* Retrieval is local and in memory: about 2 ms (TF-IDF), 12 ms (semantic) or 14 ms (hybrid) per question for 42
  records. The embedding model loads once (about 2 s in the demo server, in the background at start-up; about 200 MB),
  and only new or changed FAQ texts are embedded when the knowledge base changes.
* Clear questions are answered directly from an approved (or, in demo mode, labelled draft) record with **no LLM
  call**; account-specific problems, unsupported questions and unapproved matches are escalated with no LLM call.
* When the LLM is used, the retrieved records are already in its context, so one call usually suffices; at most 3
  records and 1,800 characters are passed; only the support tool is offered (smaller prompt).
* General answers are cached per knowledge-base version (never account data); nonsense input is filtered without an
  LLM call; messages are rate-limited per session; conversation history is bounded.
* The admin page and the trace count answers with and without LLM calls; token usage comes from the existing Parley
  monitoring.

## 13. Evaluation

```bash
python scripts/evaluate_support.py --tune   # threshold sweep on the tuning split (20 questions)
python scripts/evaluate_support.py          # test split (72 items), mock provider, no LLM cost
python scripts/evaluate_support.py --live   # test split with the LLM in .env (Parley); answers for human review
python scripts/evaluate_support.py --mode tfidf --tag my_run   # any retrieval mode; keeps earlier reports
python scripts/compare_retrieval.py --tune  # per-mode threshold sweep on the VALIDATION data only
python scripts/compare_retrieval.py         # TF-IDF vs semantic vs hybrid on the same test data (no LLM cost)
python scripts/evaluate_bilingual.py        # English / iTaukei / mixed, end to end, all modes (no LLM cost)
python scripts/evaluate_bilingual.py --assess-models   # semantic-only ranking with candidate embedding models
```

Datasets: `evaluation/support/` (see its README). Reports: `results/support/`. Automatic retrieval metrics (top-1,
recall@3, MRR), automatic behaviour checks (routing, escalation, safety, latency, tokens) and proxy metrics that need
human review (answer accuracy, groundedness) are reported separately. The first held-out run is kept as
`support_eval_report_first_run.*`; later runs follow fixes made after seeing it and are no longer held out.

## 14. Security considerations

* Not committed (`.gitignore`): the private FAQ file, internal source documents, `.env`, runtime files (history, gap
  log, review queue, website snapshots, backups, event log), live evaluation answers.
* The public demo knowledge base (`knowledge_base/demo/`) contains only summaries of Sole's public website and clearly
  labelled synthetic records.
* The admin API exists only in development (or when explicitly enabled), only from the local machine, optionally with
  a token; customer sessions grant nothing. **This is not production authentication.**
* With `APP_ENV=production` the trace (retrieval scores, prompts, tool calls, tokens) is removed from customer
  responses and the technical panel is hidden.
* Website monitoring cannot reach other hosts, private addresses or local files.
* The assistant never asks for or accepts PINs, passwords or one-time codes; support turns cannot reach transaction
  tools; every payment still needs the confirmation screen and the (simulated) PIN.

## 15. Known limitations

* Retrieval still misses some paraphrases (hybrid: 20 of 29 new held-out paraphrases answered correctly) and answered
  one unsupported question ("Can I earn interest on my savings bucket?") from the bucket record. The comparison data
  sets are small (10-14 unsupported questions, 6 follow-ups), so differences between modes are indicative only.
* Follow-up detection uses a topic lexicon: a new topic missing from `config/support_synonyms.yaml` is treated as a
  possible follow-up and only rewritten if the record found also matches the customer's own words. Rewrites are
  template-based ("... for GroupWealth?"), not LLM paraphrases.
* all-MiniLM-L6-v2 is an English model: semantic-only retrieval fails most iTaukei questions (hybrid keeps TF-IDF's
  iTaukei results). Multilingual models are configured as candidates but not yet evaluated.
* The supplied dataset has no approved records; the demo relies on academic demonstration mode.
* iTaukei glossary, templates and machine translations are unreviewed; Fijian results are indicative only.
* The admin page has no staff identities or roles (actor names are free text); the review queue and gaps are local
  JSON files (single server).
* The built-in PDF reader handles simple PDFs only; install `pypdf` for others.
* The live website crawl has been designed for sole-fintech.com's public pages; JavaScript-rendered content is not
  executed.

## 16. Future production deployment (not implemented)

* **Storage:** FAQ records, versions, review queue and knowledge gaps in **Azure SQL** (row versioning, audit tables);
  approvals recorded against staff identities.
* **Monitoring:** `scripts/monitor_sole_website.py:run_once()` as an **Azure Functions Timer Trigger** (daily), with
  snapshots in Blob Storage and alerts for website-unavailable runs.
* **Retrieval:** keep TF-IDF for cost, or move to **Azure AI Search** (keyword + vector hybrid) behind the same
  `Retriever` interface when the knowledge base grows or semantic matching is needed.
* **Integration:** existing **Sole backend APIs** for balances, transactions and payments (replacing the mock
  bank); escalation adapter connected to Sole's help desk / CRM so a ticket reference can be returned.
* **Access control:** existing **Sole authentication and authorisation** (staff SSO, role-based approval, separation
  of editor and approver), API gateway, rate limiting at the edge.
