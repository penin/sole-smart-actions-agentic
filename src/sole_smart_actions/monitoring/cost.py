"""Usage aggregation and provider-independent cost estimation from ``config/model_pricing.json``.

Conventions (shared by every adapter): ``input_tokens`` includes cached input; ``output_tokens`` includes reasoning.
So cost = (input - cached) x input rate + cached x cached rate + output x output rate + other charges, and nothing is
counted twice. Unknown usage or unknown rates give ``None`` ("unavailable"), never 0. Mock calls are "not applicable".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from ..config import resolve

FIELDS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "reasoning_tokens")


@lru_cache
def load_pricing(path: str = "config/model_pricing.json") -> dict:
    return json.loads(resolve(path).read_text(encoding="utf-8"))["models"]


@dataclass
class CostEstimate:
    amount: float | None
    currency: str
    status: str               # estimated | unavailable | not_applicable
    reason: str = ""
    pricing_key: str | None = None
    source: str | None = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def pricing_for(provider: str, model: str, pricing: dict | None = None) -> tuple[str, dict | None]:
    pricing = pricing if pricing is not None else load_pricing()
    key = f"{provider}/{model}"
    return key, pricing.get(key)


def estimate_cost(usage: dict, provider: str, model: str, pricing: dict | None = None) -> CostEstimate:
    key, p = pricing_for(provider, model, pricing)
    if p is None:
        return CostEstimate(None, "USD", "unavailable", f"no pricing entry for {key}", key)
    if p.get("not_applicable"):
        return CostEstimate(0.0, p["currency"], "not_applicable", "mock provider: nothing billed", key, p.get("source"))
    rates = (p.get("input_per_million"), p.get("cached_input_per_million"), p.get("output_per_million"))
    if any(r is None for r in rates):
        return CostEstimate(None, p["currency"], "unavailable", f"rates for {key} are not verified", key, p.get("source"))
    inp, out = usage.get("input_tokens"), usage.get("output_tokens")
    if inp is None or out is None:
        return CostEstimate(None, p["currency"], "unavailable", "token usage not reported", key, p.get("source"))
    cached = usage.get("cached_input_tokens") or 0
    amount = ((inp - cached) * rates[0] + cached * rates[1] + out * rates[2]) / 1e6 + (p.get("other_per_call") or 0.0)
    return CostEstimate(round(amount, 8), p["currency"], "estimated", "", key, p.get("source"))


def aggregate_usage(records: list[dict]) -> dict:
    """Sum usage dicts. A field is None if any record lacks it (so missing data is visible, not silently 0)."""
    out: dict = {"calls": len(records)}
    for f in FIELDS:
        vals = [r.get(f) for r in records]
        if f in ("cached_input_tokens", "cache_write_input_tokens", "reasoning_tokens"):
            out[f] = sum(v or 0 for v in vals) if any(v is not None for v in vals) or not records else None
        else:
            out[f] = None if any(v is None for v in vals) else sum(vals)
    out["total_tokens"] = (None if out["input_tokens"] is None or out["output_tokens"] is None
                           else out["input_tokens"] + out["output_tokens"])
    sources = {r.get("source") for r in records}
    out["source"] = sources.pop() if len(sources) == 1 else ("mixed" if sources else "none")
    return out


def aggregate_costs(costs: list[dict]) -> dict:
    if not costs:
        return {"amount": 0.0, "currency": "USD", "status": "no_llm_calls"}
    statuses = {c["status"] for c in costs}
    if "unavailable" in statuses:
        return {"amount": None, "currency": costs[0]["currency"], "status": "unavailable"}
    if statuses == {"not_applicable"}:
        return {"amount": 0.0, "currency": costs[0]["currency"], "status": "not_applicable"}
    return {"amount": round(sum(c["amount"] or 0.0 for c in costs), 8), "currency": costs[0]["currency"],
            "status": "estimated"}
