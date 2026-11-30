# Provenance: Ricardo's multilingual notebook v6

This folder is a **read-only copy** of Ricardo's v6 project (`Fijian_English/`), copied byte for byte on
2026-11-25. Nothing here was edited. The notebook header reads *"15.071 The AI Edge · Project 1 · Fall 2026 · Team:
Ricardo & Felipe"*. Its structure and code are adapted from MIT 15.071 Lectures 10–12 (© 2026 Alexandre Jacquillat).

| Original location (in `Fijian_English/`) | Where it is in this repository |
|---|---|
| `README.md`, `01_sole_intent_classifier_v6_fijian.ipynb`, `.html` | here, unchanged |
| `demo/README.md` (the `route()` function and its documented output) | `demo/README.md` here, unchanged |
| `figures/`, `tables/` (including `all_intermediate/`) | here, unchanged |
| `data/Sole_Smart_Actions_Fijian_V1.xlsx`, `data/Sole_Smart_Actions_Mixed_V1.xlsx` | `data/raw/` (unchanged) |
| `data/Sole_Smart_Actions_Intent_Training_v5_Deduplicated.xlsx` | not copied: byte-identical to our canonical `data/raw/` V5 file (same SHA-256 `8dc9c89c…`) |
| `model/` (Goldfish weights, tokenizer, config, `routing.json`) | `artifacts/goldfish_fijian/` (unchanged; weights not in Git) |

When Ricardo's README mentions `data/`, `model/` or `demo/`, read those paths through this table.

## What the numbers here are

The tables and figures are **previously reported results** from Ricardo's Colab run. They were reproduced in this
repository *without retraining*, by running the saved Goldfish model on Ricardo's exact splits:
`results/multilingual/goldfish_reproduction_vs_reported.csv` (all 37 compared values match within rounding). The
other models in his tables (bag of words, TF-IDF, Transformer, DistilBERT and XLM-RoBERTa trained on three languages)
were not saved, so their v6 numbers remain reported, not reproduced.

## Notes when re-running the notebook

- It expects the original team repository layout (`data/raw/…`) and was run on Colab with a GPU (about 2–3 hours). It
  uses TensorFlow/Keras for the from-scratch Transformer; this repository uses Keras on PyTorch (see
  `docs/model_integration.md`), so the notebook is kept as a record, not as part of the pipeline.
- Its Colab cell asks for a GitHub token at run time. No token is stored in the notebook or its outputs (checked).
