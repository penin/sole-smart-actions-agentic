"""Cost projection: zero for no-LLM paths, unavailable (not zero) for unknown pricing, formula check."""

import json

import pytest

from scripts.project_costs import main, per_request_cost
from sole_smart_actions.config import resolve


def test_per_request_cost_formula_and_unknowns():
    rates = {"input_per_million": 2.0, "cached_input_per_million": 0.2, "output_per_million": 10.0}
    assert per_request_cost({"input": 1000, "cached": 400, "output": 100}, rates) == pytest.approx(
        (600 * 2.0 + 400 * 0.2 + 100 * 10.0) / 1e6)
    assert per_request_cost({"input": 1000, "cached": 0, "output": 100}, {"input_per_million": None}) is None
    assert per_request_cost({"input": None, "cached": 0, "output": 1}, rates) is None


def test_projection_outputs(tmp_path):
    if not resolve("results/agentic/mock/summary_by_mode.json").exists():
        pytest.skip("run python -m scripts.evaluate_agentic first")
    assert main([]) == 0
    data = json.loads(resolve("results/cost_analysis/mock/projections.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    assert all(r["api_cost_per_month_usd"] == 0.0 for r in rows if r["mode"] == "PREDICTIVE_ONLY")
    assert all(r["api_cost_per_month_usd"] is None and r["pricing_status"] == "unavailable"
               for r in rows if r["pricing"] == "openai/UNSET" and r["mode"] != "PREDICTIVE_ONLY")
    llama = {(r["mode"], r["requests_per_day"]): r for r in rows if r["pricing"] == "parley/llama-4-maverick-17b"}
    assert llama[("HYBRID_SELECTIVE_LLM", 1000)]["api_cost_per_month_usd"] < llama[("HYBRID_ALWAYS_LLM", 1000)]["api_cost_per_month_usd"]
    assert data["usage_is_live"] is False and "MOCK" in data["usage_warning"]
