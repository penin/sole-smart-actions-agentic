# Multilingual integration: evaluation report

Generated 2026-11-25T07:28:39+00:00 by `python -m scripts.evaluate_multilingual`. Every figure below comes from fresh predictions of the saved models; Ricardo's previously reported values are quoted from `research/multilingual_v6/` for comparison only.

> **Data caveat.** The Fijian and mixed commands are synthetic and repetitive (template-generated; fluent-speaker review still required). These numbers do not show how the models will do on real customers. Final evaluation needs independently written Fijian and mixed commands reviewed by fluent speakers.

## 1. Goldfish Fijian: reproduction of Ricardo's reported test results

Inference: cuda, float32 (half-precision weights upcast on load). Test pool = 720 supported test commands + 450 held-out unsupported commands (Ricardo's v6 splits, reproduced exactly).

| Metric | Reported (v6) | Reproduced | Difference | n |
|---|---|---|---|---|
| Test accuracy (all languages) | 0.983 | 0.983 | +0.0003 | 720 |
| Test macro F1 | 0.983 | 0.983 | +0.0001 | 720 |
| Test accuracy (English) | 0.954 | 0.954 | +0.0002 | 240 |
| Test accuracy (Fijian) | 1.000 | 1.000 | +0.0000 | 240 |
| Test accuracy (Mixed) | 0.996 | 0.996 | -0.0002 | 240 |
| Three-tier gate (test pool): Open, correct | 81.1% | 81.1% | +0.0001 | 1170 |
| Three-tier gate (test pool): Menu, intent offered | 18.1% | 18.1% | -0.0004 | 1170 |
| Three-tier gate (test pool): Menu, intent missing | 0.6% | 0.6% | -0.0004 | 1170 |
| Three-tier gate (test pool): Not understood | 0.3% | 0.3% | -0.0002 | 1170 |
| Three-tier gate (test pool): Wrong workflow | 0.0% | 0.0% | +0.0000 | 1170 |
| Three-tier gate (test pool): Wrong money workflow | 0.0% | 0.0% | +0.0000 | 1170 |
| Three-tier gate (test pool): Unsupported: not understood | 4.0% | 4.0% | +0.0000 | 1170 |
| Three-tier gate (test pool): Unsupported: menu | 92.9% | 92.9% | -0.0001 | 1170 |
| Three-tier gate (test pool): Unsupported accepted | 3.1% | 3.1% | +0.0001 | 1170 |
| Three-tier gate (test pool): Unsupported into money workflow | 0.0% | 0.0% | +0.0000 | 1170 |
| Two-way gate (Section 12) (test pool): Open, correct | 84.4% | 84.4% | +0.0004 | 1170 |
| Two-way gate (Section 12) (test pool): Menu, intent offered | 0.0% | 0.0% | +0.0000 | 1170 |
| Two-way gate (Section 12) (test pool): Menu, intent missing | 0.0% | 0.0% | +0.0000 | 1170 |
| Two-way gate (Section 12) (test pool): Not understood | 15.6% | 15.6% | -0.0004 | 1170 |
| Two-way gate (Section 12) (test pool): Wrong workflow | 0.0% | 0.0% | +0.0000 | 1170 |
| Two-way gate (Section 12) (test pool): Wrong money workflow | 0.0% | 0.0% | +0.0000 | 1170 |
| Two-way gate (Section 12) (test pool): Unsupported: not understood | 92.2% | 92.2% | +0.0002 | 1170 |
| Two-way gate (Section 12) (test pool): Unsupported: menu | 0.0% | 0.0% | +0.0000 | 1170 |
| Two-way gate (Section 12) (test pool): Unsupported accepted | 7.8% | 7.8% | -0.0002 | 1170 |
| Two-way gate (Section 12) (test pool): Unsupported into money workflow | 0.4% | 0.4% | +0.0004 | 1170 |
| Two-way gate by language (English): Correct | 80.0% | 80.0% | +0.0000 | 390 |
| Two-way gate by language (English): Fallback | 20.0% | 20.0% | +0.0000 | 390 |
| Two-way gate by language (English): Wrong | 0.0% | 0.0% | +0.0000 | 390 |
| Two-way gate by language (English): Unsupported accepted | 4.0% | 4.0% | +0.0000 | 390 |
| Two-way gate by language (Fijian): Correct | 100.0% | 100.0% | +0.0000 | 390 |
| Two-way gate by language (Fijian): Fallback | 0.0% | 0.0% | +0.0000 | 390 |
| Two-way gate by language (Fijian): Wrong | 0.0% | 0.0% | +0.0000 | 390 |
| Two-way gate by language (Fijian): Unsupported accepted | 0.7% | 0.7% | -0.0003 | 390 |
| Two-way gate by language (Mixed): Correct | 73.3% | 73.3% | +0.0003 | 390 |
| Two-way gate by language (Mixed): Fallback | 26.7% | 26.7% | -0.0003 | 390 |
| Two-way gate by language (Mixed): Wrong | 0.0% | 0.0% | +0.0000 | 390 |
| Two-way gate by language (Mixed): Unsupported accepted | 18.7% | 18.7% | -0.0003 | 390 |

**Documented demo outputs** (notebook Section 14, 12 commands): intents 12/12, gate actions 12/12, confidences equal to 0.1% 10/12. Remaining confidence differences are below 0.1 percentage point; the documented run most likely used the float32 model in memory before it was saved in half precision (Ricardo's demo README notes the same rounding on a Mac).

| Command | Documented | Reproduced |
|---|---|---|
| Send 20 to my mum | TRANSFER_MONEY 99.8% · open TRANSFER_MONEY | TRANSFER_MONEY 99.83% · open TRANSFER_MONEY |
| transfer didn't go through | VIEW_TRANSACTIONS 68.5% · menu: VIEW_TRANSACTIONS / HELP_SUPPORT / TRANSFER_MONEY / something else | VIEW_TRANSACTIONS 68.48% · menu: VIEW_TRANSACTIONS / HELP_SUPPORT / TRANSFER_MONEY / something else |
| how much do I have | CHECK_BALANCE 99.8% · open CHECK_BALANCE | CHECK_BALANCE 99.83% · open CHECK_BALANCE |
| show what I withdrew last week | VIEW_TRANSACTIONS 49.7% · menu: VIEW_TRANSACTIONS / CHECK_BALANCE / WITHDRAW_MONEY / something else | VIEW_TRANSACTIONS 49.76% · menu: VIEW_TRANSACTIONS / CHECK_BALANCE / WITHDRAW_MONEY / something else |
| pay fiji water | BILL_PAY 96.3% · menu: BILL_PAY / VIEW_GROUP / HELP_SUPPORT / something else | BILL_PAY 96.27% · menu: BILL_PAY / VIEW_GROUP / HELP_SUPPORT / something else |
| book me a taxi | BILL_PAY 65.1% · menu: BILL_PAY / CHECK_BALANCE / TRANSFER_MONEY / something else | BILL_PAY 65.06% · menu: BILL_PAY / CHECK_BALANCE / TRANSFER_MONEY / something else |
| E rawa niu raica na lisi ni noqu sausaumi ena siga Vakarauwa | VIEW_TRANSACTIONS 99.9% · open VIEW_TRANSACTIONS | VIEW_TRANSACTIONS 99.91% · open VIEW_TRANSACTIONS |
| Me saumi na bili ni livaliva e va na dola | BILL_PAY 99.9% · open BILL_PAY | BILL_PAY 99.93% · open BILL_PAY |
| Vakaraitaka na itukutuku ni veiyasai vuravura ena vula o Jan | VIEW_TRANSACTIONS 59.0% · menu: VIEW_TRANSACTIONS / VIEW_GROUP / CHECK_BALANCE / something else | VIEW_TRANSACTIONS 59.03% · menu: VIEW_TRANSACTIONS / VIEW_GROUP / CHECK_BALANCE / something else |
| Vukei au meu raica na payment history ena vula o December | VIEW_TRANSACTIONS 98.0% · menu: VIEW_TRANSACTIONS / BILL_PAY / HELP_SUPPORT / something else | VIEW_TRANSACTIONS 98.02% · menu: VIEW_TRANSACTIONS / BILL_PAY / HELP_SUPPORT / something else |
| E rawa niu settle taka na internet bill e dua na drau na dol | BILL_PAY 99.9% · open BILL_PAY | BILL_PAY 99.94% · open BILL_PAY |
| Au via download taka na movie ena vula qo | VIEW_TRANSACTIONS 48.5% · menu: VIEW_TRANSACTIONS / CHECK_BALANCE / MANAGE_CONTACTS / something else | VIEW_TRANSACTIONS 48.44% · menu: VIEW_TRANSACTIONS / CHECK_BALANCE / MANAGE_CONTACTS / something else |

**CHECK_SPENDING** is not one of Goldfish's 8 intents. Its test commands get:

- English (30): predicted {'VIEW_TRANSACTIONS': 20, 'CHECK_BALANCE': 6, 'HELP_SUPPORT': 4}; gate {'SHOW_MENU': 27, 'ACCEPT_INTENT': 3}
- Fijian (30): predicted {'VIEW_TRANSACTIONS': 16, 'CHECK_BALANCE': 13, 'HELP_SUPPORT': 1}; gate {'SHOW_MENU': 20, 'ACCEPT_INTENT': 10}
- Mixed (30): predicted {'HELP_SUPPORT': 27, 'VIEW_TRANSACTIONS': 3}; gate {'SHOW_MENU': 30}

## 2. Language routing (rule-based, no training)

Method `rule_based_lexicon` (word lists in `config/multilingual.yaml`, checked on the train split only). Held-out splits (validation, test, evaluation-only; 2520 commands): **0 misrouted**, 31 uncertain (the customer is asked which language), routing accuracy 98.8%.

| Split | Language | n | Routed correctly | Misrouted | Uncertain |
|---|---|---|---|---|---|
| evaluation_only | English | 300 | 94.3% | 0 | 17 |
| evaluation_only | Fijian | 300 | 100.0% | 0 | 0 |
| evaluation_only | Mixed | 300 | 100.0% | 0 | 0 |
| test | English | 270 | 99.6% | 0 | 1 |
| test | Fijian | 270 | 100.0% | 0 | 0 |
| test | Mixed | 270 | 100.0% | 0 | 0 |
| train | English | 2160 | 100.0% | 0 | 1 |
| train | Fijian | 2160 | 100.0% | 0 | 0 |
| train | Mixed | 2160 | 100.0% | 0 | 0 |
| validation | English | 270 | 95.2% | 0 | 13 |
| validation | Fijian | 270 | 100.0% | 0 | 0 |
| validation | Mixed | 270 | 100.0% | 0 | 0 |

Ambiguous inputs: `Balance` → uncertain, `Jone Ratu` → uncertain, `50` → uncertain, `$100` → uncertain, `EFL` → uncertain, `EFL bill` → uncertain, `50 dollars` → uncertain, `Wallet balance` → english, `Check balance` → english

## 3. English: TF-IDF (default) vs the other models, each with its own gate

English test commands from the v6 test pool (240 supported, 8 intents) + 150 held-out unsupported English commands; also accuracy on all 270 English V5 test commands (including 30 CHECK_SPENDING, which Goldfish cannot predict). Confidences are not comparable across models (calibrated vs uncalibrated); each model uses its own gate.

"Unsupported accepted" includes commands accepted as HELP_SUPPORT, a safe outcome under the Assignment 1 rules (shown separately); "→ money flow" is the safety-critical figure.

| Model | Accuracy (240) | Accuracy (V5, 270) | Accepted correct | Accepted wrong | Menu | Ask / help | Unsupported accepted (of which → Help & Support) | Unsupported → money flow |
|---|---|---|---|---|---|---|---|---|
| tfidf (default) | 0.971 | 0.974 | 96.7% | 2.1% | 0.0% | 1.2% | 42.7% (26.0%) | 4.0% |
| bow | 0.938 | 0.937 | 92.9% | 2.9% | 0.0% | 4.2% | 68.7% (26.7%) | 4.0% |
| transformer | 0.971 | 0.974 | 93.8% | 2.1% | 0.0% | 4.2% | 77.3% (8.7%) | 4.7% |
| distilbert | 0.975 | 0.978 | 96.2% | 0.8% | 0.0% | 2.9% | 59.3% (21.3%) | 4.0% |
| goldfish_fijian | 0.954 | 0.848 | 77.5% | 0.0% | 21.7% | 0.8% | 2.7% (0.0%) | 0.0% |

## 4. End to end: language routing → default classifier → its own gate

English → TF-IDF (threshold 0.404); Fijian present → Goldfish (temperature 1.46, gate 0.988 / 0.36); uncertain → ask for the language. `manual_language` = the language is given (oracle), for comparison.

Routing accuracy covers supported and unsupported commands; intent accuracy and the outcome columns up to "Clarify language" are shares of the supported commands.

| Language mode | Language | Routing acc. | Intent acc. | Accepted correct | Accepted wrong | Menu (offered / missing) | Ask / help | Clarify language | Unsupported accepted (→ Help) | Unsupported → money |
|---|---|---|---|---|---|---|---|---|---|---|
| automatic | English | 97.4% | 0.971 | 96.7% | 2.1% | 0.0% / 0.0% | 1.2% | 0.0% | 42.7% (26.0%) | 4.0% |
| automatic | Fijian | 100.0% | 1.000 | 100.0% | 0.0% | 0.0% / 0.0% | 0.0% | 0.0% | 0.0% (0.0%) | 0.0% |
| automatic | Mixed | 100.0% | 0.996 | 65.8% | 0.0% | 34.2% / 0.0% | 0.0% | 0.0% | 6.7% (0.7%) | 0.0% |
| automatic | All | 99.1% | 0.989 | 87.5% | 0.7% | 11.4% / 0.0% | 0.4% | 0.0% | 16.4% (8.9%) | 1.3% |
| manual_language | English | 100.0% | 0.971 | 96.7% | 2.1% | 0.0% / 0.0% | 1.2% | 0.0% | 42.7% (26.0%) | 4.0% |
| manual_language | Fijian | 100.0% | 1.000 | 100.0% | 0.0% | 0.0% / 0.0% | 0.0% | 0.0% | 0.0% (0.0%) | 0.0% |
| manual_language | Mixed | 100.0% | 0.996 | 65.8% | 0.0% | 34.2% / 0.0% | 0.0% | 0.0% | 6.7% (0.7%) | 0.0% |
| manual_language | All | 100.0% | 0.989 | 87.5% | 0.7% | 11.4% / 0.0% | 0.4% | 0.0% | 16.4% (8.9%) | 1.3% |

## 5. Latency, loading and memory (this machine)

GPU: NVIDIA GeForce RTX 4080 Laptop GPU. Per command, one at a time, after warm-up.

| Component | Load (s) | p50 (ms) | p95 (ms) | Notes |
|---|---|---|---|---|
| Language detection | – | 0.006 | 0.009 | rule-based |
| TF-IDF + LR | 0.08 | 1.56 | 1.88 | CPU |
| Goldfish (cuda, float32) | 2.57 | 11.44 | 12.52 | weights on GPU: 476.5 MB; load: first load in the process (includes CUDA initialisation) |
| Goldfish (cuda, float16) | 0.57 | 11.95 | 15.95 | weights on GPU: 253.0 MB; load: files already in the OS cache (second load) |
| Goldfish (cpu, float32) | 0.53 | 28.37 | 33.35 | load: files already in the OS cache (second load) |
| Router end to end (warm, default device) | – | 12.10 | 18.44 | detection + model + gate |

Process memory (working set): 633.7 MB before loading Goldfish, 1399.3 MB after.
- cuda/float16 vs cuda/float32: max probability difference 0.00180; 1 top-intent and 0 gate-action disagreements out of 1170 commands.
- cpu/float32 vs cuda/float32: max probability difference 0.00000; 0 top-intent and 0 gate-action disagreements out of 1170 commands.
