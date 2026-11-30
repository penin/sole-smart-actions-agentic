# Sole Smart Actions: Fijian + English (Ricardo, notebook v6)

**Data:** three workbooks in `data/`: English (`..._v5_Deduplicated.xlsx`), Fijian (`..._Fijian_V1.xlsx`) and mixed Fijian/English (`..._Mixed_V1.xlsx`).

**Protocol:**
- One model per approach is trained on the three languages together, then scored on each language separately.
- Thresholds and the model choice are made on validation.
- Every final model is refit on training + validation before it is scored on test.

**Models compared:**
- 2 benchmarks: always predict the most common intent; a keyword rule
- bag of words + logistic regression
- TF-IDF + logistic regression
- a Transformer trained from scratch
- fine-tuned DistilBERT, XLM-RoBERTa and Goldfish Fijian (pre-trained on Fijian text)
- for comparison: DistilBERT trained on English only (the earlier "English only" results)

## Contents
- `01_sole_intent_classifier_v6_fijian.html`: the executed notebook, readable in a browser
- `01_sole_intent_classifier_v6_fijian.ipynb`: the notebook to re-run (on Colab with a GPU, about 2–3 h)
- `figures/`: the figures, prefixed with their section. Key ones:
  - `s15_best_model_by_language`
  - `s13_accuracy_by_language`
  - `s13_three_tier_gate`
  - `s13_outcomes_summary`
  - `s13_confusion_matrices`
- `tables/`: key tables as CSV:
  - `best_model_by_language`
  - `english_only_vs_fijian_english`
  - `results_by_language`
  - `final_comparison_test`
  - `two_way_vs_three_tier_gate`
  - `cost_sensitivity`
  - `final_configurations`
  - `recall_test` / `precision_test`

  `all_intermediate/` holds the rest.
- `model/`: the deployed model (fine-tuned Goldfish Fijian, 250 MB) + its tokenizer + `routing.json` (thresholds 0.988 / 0.36, temperature 1.46)
- `demo/`: `route()` and an example run with English, Fijian and mixed commands

## Takeaways

- **An English-only model is not enough.** DistilBERT trained on English only gets 1.000 of the English test commands right, but only 0.179 of the Fijian and 0.467 of the mixed ones. Training one model on the three languages fixes this, at a small cost in English (0.954–0.979).
- **Deploy fine-tuned Goldfish Fijian.**
  - Test accuracy 0.983: English 0.954, Fijian 1.000, mixed 0.996.
  - No wrong workflows and no wrong money flows after the gate.
  - The best value: about **$115k a year** at 5,000 commands a day.
  - The choice holds for any cost of a money error from $0.50 to $50.
- **Managerial decision: three tiers.** Open the workflow at a calibrated confidence ≥ 0.988, show a menu between 0.36 and 0.988, and say "not understood" below 0.36. On test, "not understood" falls from 15.6% to 0.3% of commands, and value rises to about **$147k a year**.
- **Best model by language:**
  - English: DistilBERT (0.979).
  - Mixed: Goldfish Fijian (0.996).
  - Fijian: every learned model scores 1.000; Goldfish has the highest value.
- **Accuracy is not value.** XLM-RoBERTa is the most accurate model (0.986), but it accepts many unsupported commands, so it is worth only about $36k a year.
- **Caveats:**
  - The Fijian and mixed commands are synthetic and very repetitive: even bag of words scores 1.000 on Fijian. Before these numbers are trusted, test on real or hand-written Fijian commands checked by a fluent speaker.
  - The dollar values rest on illustrative costs that Sole should replace.
