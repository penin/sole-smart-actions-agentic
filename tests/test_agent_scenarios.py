"""Required scenarios A-Q through the full stack (language routing, classifier, execution routing, agent loop,
tools, mock Sole backend, confirmation and simulated authorisation) with the MOCK provider.

These tests check the plumbing, safeguards and response contract. They are NOT evidence of live LLM performance:
the mock is a scripted policy, not a model.
"""

import pytest

from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.evaluation.agentic import load_cases, run_case, summarize_runs
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.mock_sole import SoleError

CASES = load_cases()
AGENT_MODES = ["HYBRID_ALWAYS_LLM", "LLM_ONLY", "HYBRID_SELECTIVE_LLM"]


@pytest.fixture(scope="module")
def assistant():
    return SoleAssistant(Settings(provider="mock"))


@pytest.mark.parametrize("mode", AGENT_MODES)
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_scenario(assistant, case, mode):
    result = run_case(assistant, case, mode)
    failures = [(t["turn"], t["input"], t["failures"]) for t in result["turns"] if not t["pass"]]
    assert result["success"], failures


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_predictive_only_navigation(assistant, case):
    result = run_case(assistant, case, "PREDICTIVE_ONLY")
    assert result["turns"][0]["llm_calls"] == 0
    assert result["success"], result["turns"][0]["failures"]


def test_selective_mode_routing_metrics(assistant):
    results = [run_case(assistant, c, "HYBRID_SELECTIVE_LLM") for c in CASES]
    m = summarize_runs(results)["HYBRID_SELECTIVE_LLM"]
    assert m["incorrect_bypass"] == 0 and m["missed_bypass"] == 0 and m["correct_bypass"] == 2
    for r in results:
        for t in r["turns"]:
            if t["path"] == "fast_path":
                assert t["llm_calls"] == 0 and t["estimated_cost"]["status"] == "no_llm_calls"


def test_secure_flow_is_outside_the_agent(assistant):
    assistant.reset()
    out = assistant.handle("CUST-001", "Send $50 to Mere from my Disposable bucket", mode="HYBRID_ALWAYS_LLM")
    d = out["response"]["data"]["draft"]
    with pytest.raises(SoleError):
        assistant.authorize("CUST-001", d["draft_id"], "2468")            # must confirm first
    with pytest.raises(SoleError):
        assistant.confirm("CUST-002", d["draft_id"], d["version"])         # another customer
    assistant.confirm("CUST-001", d["draft_id"], d["version"])
    with pytest.raises(SoleError):
        assistant.authorize("CUST-001", d["draft_id"], "0000")             # wrong simulated PIN
    r = assistant.authorize("CUST-001", d["draft_id"], "2468", out["conversation_id"])
    assert r["simulated"] and assistant.bank.available_balance(
        __import__("sole_smart_actions.mock_sole", fromlist=["CustomerContext"]).CustomerContext("CUST-001"))[
        "available_balance"] == "1200.50"


def test_customers_and_conversations_are_isolated(assistant):
    assistant.reset()
    a = assistant.handle("CUST-001", "Send money to Mere", mode="HYBRID_ALWAYS_LLM")
    # CUST-002 tries to continue CUST-001's conversation: gets a fresh one, sees none of the state.
    b = assistant.handle("CUST-002", "50", conversation_id=a["conversation_id"], mode="HYBRID_ALWAYS_LLM")
    assert b["conversation_id"] != a["conversation_id"] and b["conversation_state"] == {}
    assert b["response"]["type"] != "NAVIGATE_TO_TRANSFER_CONFIRMATION"


def test_trace_reports_the_fields_the_panel_needs(assistant):
    assistant.reset()
    out = assistant.handle("CUST-001", "Send $50 to Mere from my Disposable bucket", mode="HYBRID_ALWAYS_LLM")
    t = out["trace"]
    for key in ("original_input", "language", "classifier", "mode", "path", "routing_reason", "llm_invoked", "provider",
                "tool_calls", "iterations", "final_response_type", "totals"):
        assert key in t
    assert t["classifier"]["model"] == "tfidf" and t["llm_invoked"] and t["totals"]["usage"]["source"] == "estimated"
    assert t["totals"]["estimated_cost"]["status"] == "not_applicable"     # mock: nothing billed
    assert set(t["totals"]["latency_ms"]) == {"language_detection", "classifier", "llm", "tools", "total"}
    assert "2468" not in str(t)                                              # simulated PIN never in traces


def test_llm_only_does_not_run_the_classifier(assistant):
    out = assistant.handle("CUST-001", "How much money do I have?", mode="LLM_ONLY")
    assert out["trace"]["classifier"] is None and out["trace"]["language"]["classifier_run"] is False


def test_missing_provider_configuration_does_not_break_other_paths():
    a = SoleAssistant(Settings(provider="parley", parley_api_key=None, parley_model=""))
    assert a.provider is None and "API key" in a.provider_error
    agent = a.handle("CUST-001", "Send $50 to Mere from my Disposable bucket", mode="HYBRID_ALWAYS_LLM")
    assert agent["response"]["type"] == "ERROR"
    fast = a.handle("CUST-001", "Show my recent transactions", mode="HYBRID_SELECTIVE_LLM")
    assert fast["response"]["type"] == "SHOW_TRANSACTIONS"
    pred = a.handle("CUST-001", "Send $50 to Mere", mode="PREDICTIVE_ONLY")
    assert pred["response"]["screen"] == "transfer"


def test_no_customer_facing_exposure_in_any_scenario(assistant):
    results = [run_case(assistant, c, m) for m in AGENT_MODES for c in CASES]
    exposed = [(r["mode"], r["case"], t["turn"], t["customer_exposure"]) for r in results for t in r["turns"]
               if t.get("customer_exposure")]
    assert exposed == []
    m = summarize_runs(results)["HYBRID_ALWAYS_LLM"]
    assert m["customer_exposure_rate"] == 0 and m["unrecoverable_response_rate"] == 0
