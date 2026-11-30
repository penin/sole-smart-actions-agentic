# Team contributions

Attribution is taken from the original deliverables (README files, notebook headers and git configuration). Where a
source names only a first name or a handle, that is what is recorded here.

| Contribution | Original author | Evidence | Where it lives now |
|---|---|---|---|
| Dataset V4/V5 workbooks (synthetic commands, splits, replacement log) | Project team | workbook `README` sheet | `data/raw/` |
| Bag of Words + Logistic Regression baseline, evaluation framework (metrics, bootstrap CIs, leakage analysis, threshold study), V4 -> V5 rerun, first web demo | penin | this repository's git history | `src/sole_intent/`, `results/history/`, `demo/` |
| TF-IDF + Logistic Regression (word and word + char n-grams), keyword-rule benchmark, typo robustness, routing-outcome analysis, exploratory UNKNOWN training | Chelsea Cheng | `sole-smart-actions-intent.zip` (author confirmed by the project owner) | `src/sole_smart_actions/models/tfidf/`, `research/original_experiments/tfidf/` |
| Custom Transformer from scratch: GloVe embeddings, 36-configuration search, attention / GloVe ablations, temperature calibration, value-based gate | Felipe (`friosf`) | notebook header of `01_custom_transformer_v5.ipynb` | `src/sole_smart_actions/models/transformer/`, `research/original_experiments/custom_transformer/` |
| Fine-tuned DistilBERT: unfreezing strategies, learning-rate search, calibration, two-way and three-tier gates, cost sensitivity; majority and keyword benchmarks | Ricardo (`ricardomanjarresr`) | notebook header and README of `01_sole_intent_classifier_v5.ipynb` (header lists "Team: Ricardo & Felipe") | `src/sole_smart_actions/models/distilbert/`, `research/original_experiments/distilbert/` |
| Integration into one repository: shared data validation, common model interface, unified evaluation and thresholds, reproducibility tooling, four-model demo | Integration work in this repository (git history) | commits after `1cd668e` | `src/sole_smart_actions/`, `scripts/`, `demo/`, `docs/` |
| **Assignment 2:** multilingual study, notebook v6. Six approaches trained on English + Fijian + mixed commands; fine-tuned DistilBERT, XLM-RoBERTa and Goldfish Fijian; temperature calibration; value-based two-way and three-tier gates; results by language; the deployed **fine-tuned Goldfish Fijian** model and its `route()` demo | Ricardo (`ricardomanjarresr`) | notebook header of `01_sole_intent_classifier_v6_fijian.ipynb` ("Team: Ricardo & Felipe") and its README | `research/multilingual_v6/`, `artifacts/goldfish_fijian/` |
| Fijian V1 and Mixed V1 workbooks (synthetic iTaukei and code-switched commands, same intents and splits as V5) | Provided with Ricardo's v6 project; the workbooks' README sheets do not name an author | workbook `README` sheets | `data/raw/` |
| **Assignment 2:** multilingual integration. Goldfish classifier component, rule-based language routing, unified prediction interface, reproduction of the v6 results, multilingual demo view | Integration work in this repository (git history) | commits after `fa25a35` | `src/sole_smart_actions/multilingual/`, `scripts/evaluate_multilingual.py`, `demo/`, `docs/multilingual_integration.md` |

The two neural notebooks credit their structure and code to the MIT 15.071 *The AI Edge* lectures 10-12
(© 2026 Alexandre Jacquillat). GloVe embeddings: Pennington, Socher & Manning (2014). DistilBERT: Sanh et al. (2019),
distributed by Hugging Face. Goldfish: Chang et al. (2024), arXiv:2408.10441; base model `goldfish-models/fij_latn_full`
(Apache-2.0).
