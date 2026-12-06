# Customer support (RAG) evaluation results

Produced by `scripts/evaluate_support.py` on a temporary copy of the private knowledge base (42 records, version
`r42-c1f9b924`), academic demonstration mode. Reports contain FAQ ids, metrics and the test questions, never FAQ
answer text. Answers from live runs (for human review) are written to `live/`, which is git-ignored.

| File | Run |
|---|---|
| `threshold_tuning.json` | threshold sweep on the 20-item **tuning** split (best 19/20 on 0.19-0.24; 0.22 configured) |
| `support_eval_report_first_run.{md,json}`, `per_item_first_run.csv` | **first run on the 72-item test split** (mock provider), before any change informed by test results: the held-out estimate |
| `support_eval_report.{md,json}`, `per_item.csv` | latest test-split run, mock provider (no LLM cost; "LLM" answers are record text) |
| `support_eval_report_live.{md,json}`, `per_item_live.csv` | test split with MIT Parley (Llama 4 Maverick 17B), provider-reported tokens |
| `support_eval_report_after_context_fix_{tfidf,hybrid}.*`, `per_item_after_context_fix_*.csv` | same 72-item test split after the context fix, terminology file and alias review (KB r51), TF-IDF and hybrid retrieval, mock provider |
| `retrieval_comparison/` | **TF-IDF vs semantic vs hybrid** on the same data, before/after the context fix, threshold tuning on validation data (see its README) |

## Chronology (honest reporting)

1. Threshold tuned on the tuning split only. Before the first test run, tuning-split failures led to: "id" removed from
   the stopword list (it is the identity document), a small generic English synonym list, and "never answer from a
   weaker record when the best match is unusable".
2. **First test run (held out):** pass rate 81.9%, top-1 85.5%, recall@3 98.2%, MRR 0.914.
3. Changes made after seeing the first test run (so later test numbers are **not** held-out estimates):
   * "how do I pay **it**" was read as "do it for me" (gate bug) - fixed;
   * fee / cost questions answered from a how-to record although the fee records are blocked - now escalated unless an
     approved fee record exists (`sensitive_unverified`);
   * conservative spelling correction against the knowledge-base vocabulary, only for queries too weak to answer.
4. Latest mock run: pass rate 90.3%. Live run (Parley): pass rate 90.3%, answer-accuracy proxy 89.8%, groundedness
   proxy 96.1%, 0 support questions with a draft or execution.
5. After the live run: the live run's only new failure (T46, "Can you do it for me?", the model's malformed tool-call
   output ended in an error) led to a deterministic completion of plain "do it" requests through the same validated
   tools (draft → confirmation → PIN). Verified live twice (0 LLM calls, confirmation reached, no execution) and by
   unit tests; the full live evaluation was not re-run to save tokens.
6. In the live report the retrieval latency includes the optional LLM query translation for iTaukei / mixed questions;
   later runs report retrieval and translation time separately. Pure retrieval: about 2 ms (mock run).

7. **Context and retrieval fix (2026-12-04, after testing found two issues):** a GroupWealth answer was repeated for
   new questions (the previous topic's FAQ words were appended to every short question), and "add funds" did not find
   the deposit record. Fixed with context-aware query resolution, a staff-editable terminology file, an alias review
   (KB r42 -> r51) and semantic / hybrid retrieval. Same 72-item test split, mock provider: pass rate 90.3% ->
   **95.8% (TF-IDF)** / **97.2% (hybrid)**; LLM calls 53 -> 52 / 39. Not held out (this split had been seen before);
   the new held-out comparison is in `retrieval_comparison/`. One fix was informed by this split: the "bills" topic
   label (T47).

Earlier remaining failures were genuine TF-IDF limitations (paraphrases matched to a neighbouring topic, e.g. "move money
between my buckets" vs "send to another member"; "ad a contct" matched "contact Sole") and the knowledge-base update
item T71, whose question was already partly matched by a transfer record before the update (the update mechanism
itself passed 11/11 checks).

**iTaukei and mixed results (12 items) need fluent-speaker review** and are not a claim of Fijian accuracy.
