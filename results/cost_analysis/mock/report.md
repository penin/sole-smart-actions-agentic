# LLM API cost projections

Usage per request: `results/agentic/mock/summary_by_mode.json` (ESTIMATED from request size with the mock provider). Traffic mix, volumes, adoption, fee and FX are assumptions (`evaluation/cost_analysis/assumptions.yaml`).

> **These projections use mock token estimates (about 4 characters per token for the real prompt, tool schemas and messages). Re-run with a live evaluation's summary for measured tokens. Not a quote and not a budget.**

## Inputs per mode

| Mode | LLM invoked (assumed traffic) | Input tokens per LLM request | Output tokens per LLM request | LLM calls per LLM request |
|---|---|---|---|---|
| PREDICTIVE_ONLY | 0.0% | 0 | 0 | 0.00 |
| LLM_ONLY | 100.0% | 5,786 | 60 | 2.15 |
| HYBRID_ALWAYS_LLM | 100.0% | 5,924 | 60 | 2.15 |
| HYBRID_SELECTIVE_LLM | 65.0% | 5,947 | 62 | 2.17 |

## Monthly API cost (USD), pricing `parley/llama-4-maverick-17b`

| Requests/day | PREDICTIVE_ONLY | LLM_ONLY | HYBRID_ALWAYS_LLM | HYBRID_SELECTIVE_LLM | Fee revenue / month (FJD, assumed mix) |
|---|---|---|---|---|---|
| 100 | $0.00 | $3.63 | $3.71 | $2.42 | FJD 150.00 |
| 500 | $0.00 | $18.13 | $18.54 | $12.11 | FJD 750.00 |
| 1,000 | $0.00 | $36.25 | $37.08 | $24.22 | FJD 1,500.00 |
| 2,500 | $0.00 | $90.63 | $92.70 | $60.54 | FJD 3,750.00 |
| 5,000 | $0.00 | $181.26 | $185.40 | $121.09 | FJD 7,500.00 |
| 10,000 | $0.00 | $362.52 | $370.80 | $242.18 | FJD 15,000.00 |
| 50,000 | $0.00 | $1,812.58 | $1,854.00 | $1,210.89 | FJD 75,000.00 |

## Monthly API cost (USD), pricing `parley/claude-sonnet-5`

| Requests/day | PREDICTIVE_ONLY | LLM_ONLY | HYBRID_ALWAYS_LLM | HYBRID_SELECTIVE_LLM | Fee revenue / month (FJD, assumed mix) |
|---|---|---|---|---|---|
| 100 | $0.00 | $36.52 | $37.35 | $24.40 | FJD 150.00 |
| 500 | $0.00 | $182.61 | $186.76 | $121.99 | FJD 750.00 |
| 1,000 | $0.00 | $365.23 | $373.51 | $243.99 | FJD 1,500.00 |
| 2,500 | $0.00 | $913.07 | $933.78 | $609.97 | FJD 3,750.00 |
| 5,000 | $0.00 | $1,826.15 | $1,867.57 | $1,219.94 | FJD 7,500.00 |
| 10,000 | $0.00 | $3,652.29 | $3,735.14 | $2,439.87 | FJD 15,000.00 |
| 50,000 | $0.00 | $18,261.46 | $18,675.69 | $12,199.36 | FJD 75,000.00 |

## Monthly API cost (USD), pricing `openai/UNSET`

| Requests/day | PREDICTIVE_ONLY | LLM_ONLY | HYBRID_ALWAYS_LLM | HYBRID_SELECTIVE_LLM | Fee revenue / month (FJD, assumed mix) |
|---|---|---|---|---|---|
| 100 | $0.00 | unavailable | unavailable | unavailable | FJD 150.00 |
| 500 | $0.00 | unavailable | unavailable | unavailable | FJD 750.00 |
| 1,000 | $0.00 | unavailable | unavailable | unavailable | FJD 1,500.00 |
| 2,500 | $0.00 | unavailable | unavailable | unavailable | FJD 3,750.00 |
| 5,000 | $0.00 | unavailable | unavailable | unavailable | FJD 7,500.00 |
| 10,000 | $0.00 | unavailable | unavailable | unavailable | FJD 15,000.00 |
| 50,000 | $0.00 | unavailable | unavailable | unavailable | FJD 75,000.00 |

## Customer-based scenario (illustrative)

10,000 active of 40,000 registered customers; 30% use the assistant 0.5 times a day → about **1,500 requests/day** (read the nearest row above).

## Reading these numbers

- API cost is only the LLM bill. Hosting, classifier inference (Goldfish needs a GPU or a slow CPU tier), database, monitoring, security and support are separate: Application hosting and API gateway; Classifier inference hosting (TF-IDF on CPU; Goldfish ~125M parameters needs a GPU or a slower CPU tier); Database, logging and monitoring; Security reviews, fraud monitoring and customer support; Speech (if voice input is added).
- Balance and history enquiries earn no fee but still cost money in the always-LLM modes; the selective mode answers the simple ones without an LLM.
- Fee revenue assumes a share of requests becomes a completed FJD 0.25 transfer; it is not profit, and FJD vs USD needs a verified exchange rate (`usd_to_fjd`: None).
- Parley's Llama 4 Maverick is free to students; its row is a hypothetical list-price cost. OpenAI rows stay unavailable until verified rates are added to `config/model_pricing.json`, and would apply OpenAI rates to tokens measured on another model (an estimate).
