"""Tool registry, orchestrator safeguards, usage/cost accounting and provider interchangeability."""

import json

import httpx
import pytest

from sole_smart_actions.agent.conversation import ConversationStore
from sole_smart_actions.agent.orchestrator import AgentOrchestrator
from sole_smart_actions.agent.providers import ProviderError, ScriptedProvider, make_provider
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.agent.tools import Tool, ToolContext, build_registry
from sole_smart_actions.agent.tools.banking import NoArgs, Strict
from sole_smart_actions.agent.tools.registry import ToolRegistry
from sole_smart_actions.mock_sole import CustomerContext, MockSoleBank
from sole_smart_actions.monitoring import Trace, aggregate_usage, estimate_cost

A = CustomerContext("CUST-001")


@pytest.fixture
def bank():
    return MockSoleBank()


def run(bank, responses, text="hi", conv=None, **kw):
    provider = ScriptedProvider(responses)
    orch = AgentOrchestrator(provider, build_registry(), bank, max_iterations=kw.pop("max_iterations", 8),
                             max_llm_calls=kw.pop("max_llm_calls", 10))
    conv = conv or ConversationStore().new("CUST-001")
    trace = Trace("t")
    resp = orch.run(conv, A, text, trace=trace, hint=kw.pop("hint", None), language={}, response_language="en")
    return resp, trace.finish(), provider, conv


# ------------------------------------------------------------------ registry
def test_registry_has_no_execution_tools_and_rejects_them():
    reg = build_registry()
    names = set(reg.tools)
    assert {"search_contacts", "get_available_balance", "get_transaction_fee", "get_recent_transactions",
            "get_registered_billers", "get_outstanding_bill", "calculate_payment_impact", "summarize_transactions",
            "prepare_transfer", "prepare_bill_payment"} <= names
    assert not any(w in n for n in names for w in ("execute", "authorize", "pin", "debit"))
    r = ToolRegistry()
    for bad in ("execute_transfer", "authorize_payment", "confirm_payment", "send_money"):
        with pytest.raises(ValueError):
            r.register(Tool(bad, "x", NoArgs, lambda t, a: {}, "read"))

    class WithCustomer(Strict):
        customer_id: str
    with pytest.raises(ValueError, match="customer identifier"):
        r.register(Tool("lookup", "x", WithCustomer, lambda t, a: {}, "read"))


def test_schemas_reject_unknown_fields_bad_amounts_and_dates(bank):
    reg = build_registry()
    t = ToolContext(A, ConversationStore().new("CUST-001"), bank)
    assert reg.execute("get_available_balance", {"customer_id": "CUST-002"}, t).error == "INVALID_ARGUMENTS"
    assert reg.execute("prepare_transfer", {"contact_id": "CON-103", "amount": "-5"}, t).error == "INVALID_ARGUMENTS"
    assert reg.execute("prepare_transfer", {"contact_id": "CON-103", "amount": "12.345"}, t).error == "INVALID_ARGUMENTS"
    assert reg.execute("get_recent_transactions", {"start_date": "last tuesday"}, t).error == "INVALID_ARGUMENTS"
    assert reg.execute("get_recent_transactions", {"max_results": 5000}, t).error == "INVALID_ARGUMENTS"
    assert reg.execute("execute_transfer", {"draft_id": "x"}, t).error == "UNKNOWN_TOOL"
    ok = reg.execute("prepare_transfer", {"contact_id": "CON-103", "amount": 50, "source_bucket_id": "BKT-101"}, t)
    assert ok.ok and ok.data["amount"] == "50.00" and ok.arguments == {"contact_id": "CON-103", "amount": "50.00", "source_bucket_id": "BKT-101"}


def test_tools_are_customer_scoped(bank):
    reg = build_registry()
    t = ToolContext(A, ConversationStore().new("CUST-001"), bank)
    other = reg.execute("prepare_transfer", {"contact_id": "CON-201", "amount": "5"}, t)   # CUST-002's contact
    assert not other.ok and other.error == "CONTACT_NOT_FOUND"
    assert reg.execute("get_outstanding_bill", {"biller_id": "DIGICEL"}, t).error == "BILLER_NOT_REGISTERED"


# ------------------------------------------------------------------ orchestrator safeguards
def test_navigation_with_the_prepared_draft(bank):
    provider = ScriptedProvider([[("prepare_transfer", {"contact_id": "CON-103", "amount": "50", "source_bucket_id": "BKT-101"})]])
    orch = AgentOrchestrator(provider, build_registry(), bank)
    conv = ConversationStore().new("CUST-001")
    trace = Trace("t")

    def scripted(req):          # second call: answer with whatever draft was prepared
        draft = json.loads(req.messages[-1].content)["draft_id"]
        from sole_smart_actions.agent.providers import LLMResponse, ToolCall, Usage
        return LLMResponse(None, [ToolCall("r", "respond", {"response_type": "NAVIGATE_TO_TRANSFER_CONFIRMATION",
                                                            "message": "I sent $5 to Mere!", "draft_id": draft})],
                           "tool_calls", Usage(source="unavailable"), "mock", "scripted", 0)
    first = provider.complete
    calls = iter([first, scripted])
    provider.complete = lambda req: next(calls)(req)
    resp = orch.run(conv, A, "Send $50 to Mere", trace=trace, hint=None, language={}, response_language="en")
    assert resp.type.value == "NAVIGATE_TO_TRANSFER_CONFIRMATION"
    assert resp.data["draft"]["total"] == "50.25" and "$5 " not in resp.message     # template, not model text
    assert bank.executions == []                                                     # nothing executed


def test_fake_draft_ids_are_rejected_and_never_navigated(bank):
    resp, trace, provider, _ = run(bank, [
        [("respond", {"response_type": "NAVIGATE_TO_TRANSFER_CONFIRMATION", "message": "ok", "draft_id": "DRF-FAKE"})]] * 3,
        max_iterations=3)
    assert resp.type.value == "ERROR" and "couldn't complete" in resp.message
    # one original answer + one bounded correction (max_recovery_attempts=1), then a friendly error
    assert sum(e["kind"] == "rejected_response" for e in trace["errors"]) == 2 and trace["totals"]["llm_calls"] == 2
    assert trace["response_handling"]["recovery_outcome"] == "failed" and bank.drafts == {}


def test_duplicate_read_calls_reuse_the_first_result(bank):
    resp, trace, _, _ = run(bank, [
        [("get_available_balance", {}), ("get_available_balance", {})],
        [("respond", {"response_type": "SHOW_BALANCE", "message": "x"})]])
    dup = [c["duplicate"] for c in trace["tool_calls"]]
    assert dup == [False, True] and resp.data["balance"]["available_balance"] == "1250.75"


def test_iteration_and_call_limits(bank):
    resp, trace, _, _ = run(bank, [[("get_available_balance", {})]] * 10, max_iterations=4)
    assert resp.type.value == "ERROR" and trace["iterations"] == 4
    resp, trace, _, _ = run(bank, [[("get_available_balance", {})]] * 10, max_llm_calls=2)
    assert resp.type.value == "ERROR" and trace["totals"]["llm_calls"] == 2


def test_provider_failure_returns_error_response(bank):
    resp, trace, _, _ = run(bank, [ProviderError("rate_limit", "slow down", retryable=True)])
    assert resp.type.value == "ERROR" and trace["errors"][0]["kind"] == "provider_rate_limit"


def test_unverified_numbers_and_classifier_disagreement_are_logged(bank):
    resp, trace, _, _ = run(bank, [[("respond", {"response_type": "MESSAGE", "message": "You spent $999.99 on power.",
                                                 "intent": "CHECK_SPENDING"})]], "What did I spend?",
                            hint={"intent": "TRANSFER_MONEY", "routing_action": "ACCEPT_INTENT", "confidence": 0.9})
    kinds = {d["type"] for d in trace["disagreements"]}
    assert kinds == {"unverified_number_in_reply", "classifier_vs_agent"}


def test_plain_text_reply_is_accepted_as_message(bank):
    resp, _, _, _ = run(bank, [("Which contact did you mean?", [])])
    assert resp.type.value == "CLARIFICATION_REQUIRED"


# ------------------------------------------------------------------ usage and cost
def test_cost_estimate_has_no_double_counting_and_unknown_is_unavailable():
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 400_000, "output_tokens": 100_000}
    c = estimate_cost(usage, "parley", "claude-sonnet-5")
    assert c.status == "estimated" and c.amount == pytest.approx(0.6 * 2.00 + 0.4 * 0.20 + 0.1 * 10.00)
    assert estimate_cost(usage, "openai", "some-model").status == "unavailable"
    assert estimate_cost({"input_tokens": None, "output_tokens": 5}, "parley", "claude-sonnet-5").status == "unavailable"
    assert estimate_cost(usage, "mock", "scripted-policy").status == "not_applicable"


def test_usage_aggregation_across_calls():
    agg = aggregate_usage([{"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 10, "source": "provider"},
                           {"input_tokens": 200, "cached_input_tokens": None, "output_tokens": 20, "source": "provider"}])
    assert (agg["calls"], agg["input_tokens"], agg["cached_input_tokens"], agg["output_tokens"], agg["total_tokens"]) == (
        2, 300, 40, 30, 330)
    assert aggregate_usage([{"input_tokens": None, "output_tokens": 3, "source": "unavailable"}])["input_tokens"] is None


# ------------------------------------------------------------------ provider interchangeability
def _wire(provider_name, fmt):
    """A fake HTTP server that answers like the given format with the same two decisions."""
    step = {"n": 0}

    def handler(req):
        step["n"] += 1
        call = ("get_available_balance", {}) if step["n"] == 1 else ("respond", {"response_type": "SHOW_BALANCE", "message": "x"})
        if fmt == "openai":
            return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [
                {"id": f"c{step['n']}", "type": "function", "function": {"name": call[0], "arguments": json.dumps(call[1])}}]},
                "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 500, "completion_tokens": 20}})
        return httpx.Response(200, json={"content": [{"type": "tool_use", "id": f"c{step['n']}", "name": call[0],
                                                      "input": call[1]}], "stop_reason": "tool_use",
                                         "usage": {"input_tokens": 500, "output_tokens": 20}})
    return httpx.MockTransport(handler)


@pytest.mark.parametrize("s,fmt", [
    (Settings(provider="parley", parley_api_key="k", parley_model="llama-4-maverick-17b"), "openai"),
    (Settings(provider="parley", parley_api_key="k", parley_model="claude-sonnet-5", parley_api_format="anthropic_messages"), "anthropic"),
    (Settings(provider="openai", openai_api_key="k", openai_model="m"), "openai")])
def test_same_agent_behaviour_on_every_provider(bank, s, fmt):
    provider = make_provider(s, transport=_wire(s.provider, fmt))
    orch = AgentOrchestrator(provider, build_registry(), bank)
    trace = Trace("t")
    resp = orch.run(ConversationStore().new("CUST-001"), A, "How much money do I have?", trace=trace, hint=None,
                    language={}, response_language="en")
    t = trace.finish()
    assert resp.type.value == "SHOW_BALANCE" and resp.data["balance"]["available_balance"] == "1250.75"
    assert t["totals"]["usage"]["input_tokens"] == 1000 and t["totals"]["llm_calls"] == 2
