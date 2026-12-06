"""Malformed / textual model output, recovery, contact selection and confirmation navigation (mocked provider).

Reproduces what Llama 4 Maverick on Parley was observed to do: write ``respond({...})`` as text instead of a native
tool call. No live calls.
"""

import json

import pytest

from sole_smart_actions.agent.conversation import ConversationStore
from sole_smart_actions.agent.orchestrator import AgentOrchestrator
from sole_smart_actions.agent.providers import ScriptedProvider
from sole_smart_actions.agent.response_handling import (FENCED_JSON, MALFORMED, PLAIN, RAW_JSON, TEXTUAL,
                                                        amount_from_customer_text, classify_and_normalize,
                                                        clean_customer_text, exposure_issues, resolve_contact_choice)
from sole_smart_actions.agent.tools import build_registry
from sole_smart_actions.mock_sole import CustomerContext, MockSoleBank
from sole_smart_actions.monitoring import Trace

A = CustomerContext("CUST-001")
TOOLS = set(build_registry().tools)
SORRY = "Sorry, I couldn't complete that request. Please try again."
JONES = [{"contact_id": "CON-101", "name": "Jone Waqainabete", "mobile_last4": "0101"},
         {"contact_id": "CON-102", "name": "Jone Ratu", "mobile_last4": "0102"}]


@pytest.fixture
def bank():
    return MockSoleBank()


def turn(bank, script, text, conv=None, max_recovery=1, selection=None):
    provider = ScriptedProvider(script)
    orch = AgentOrchestrator(provider, build_registry(), bank, max_recovery_attempts=max_recovery)
    conv = conv or ConversationStore().new("CUST-001")
    trace = Trace("t")
    resp = orch.run(conv, A, text, trace=trace, hint=None, language={}, response_language="en", selection=selection)
    return resp, trace.finish(), provider, conv


def assert_customer_safe(resp):
    assert exposure_issues(resp.message, TOOLS) == [], resp.message
    assert "respond(" not in resp.message and "{" not in resp.message


# ------------------------------------------------------------------ parser
@pytest.mark.parametrize("text,fmt,name", [
    ('respond({"response_type": "MESSAGE", "message": "hi"})', TEXTUAL, "respond"),
    ('<|python_start|>respond({"response_type": "MESSAGE", "message": "hi"})<|python_end|>', TEXTUAL, "respond"),
    ("respond(response_type='MESSAGE', message='hi')", TEXTUAL, "respond"),
    ('[search_contacts({"search_term": "Jone"})]', TEXTUAL, "search_contacts"),
    ('Sure: respond({"response_type": "MESSAGE", "message": "hi"})', TEXTUAL, "respond"),
    ('{"response_type": "MESSAGE", "message": "hi"}', RAW_JSON, "respond"),
    ('{"name": "search_contacts", "parameters": {"search_term": "Jone"}}', RAW_JSON, "search_contacts"),
    ('```json\n{"response_type": "MESSAGE", "message": "hi"}\n```', FENCED_JSON, "respond"),
])
def test_textual_and_json_calls_are_parsed(text, fmt, name):
    got_fmt, calls, err = classify_and_normalize(text, TOOLS)
    assert (got_fmt, calls[0].name, err) == (fmt, name, None)


@pytest.mark.parametrize("text", [
    '{"response_type": "MESSAGE", "message": ',                             # broken JSON
    'respond({"response_type": "MESSAGE", "message": __import__("os").system("x")})',   # code, not a literal
    'respond(**{"a": 1})', "os.system('rm -rf /')",
    'execute_transfer({"draft_id": "DRF-1"})',                                # unknown (and forbidden) tool
    '{"name": "execute_transfer", "parameters": {}}',
    'Here is the response_type you wanted: MESSAGE',
])
def test_unsafe_or_unknown_structures_are_malformed(text):
    fmt, calls, err = classify_and_normalize(text, TOOLS)
    assert fmt == MALFORMED and calls == [] and err


def test_plain_text_is_plain():
    assert classify_and_normalize("How much would you like to send?", TOOLS)[0] == PLAIN


def test_customer_text_cleaning():
    names = {"CON-102": "Jone Ratu"}
    assert clean_customer_text("Sending to CON-102 now.", names, TOOLS)[0] == "Sending to Jone Ratu now."
    assert clean_customer_text("Draft DRF-AB12CD34EF is ready.", names, TOOLS)[0] == "Draft your transaction is ready."
    assert clean_customer_text('respond({"response_type": "X"})', names, TOOLS)[0] is None
    assert clean_customer_text("Your balance is FJD 1,250.75.", names, TOOLS) == ("Your balance is FJD 1,250.75.", [])


# ------------------------------------------------------------------ deterministic contact choice
@pytest.mark.parametrize("reply,expected", [
    ("Jone Ratu", "CON-102"), ("I mean Jone Ratu", "CON-102"), ("Ratu", "CON-102"), ("waqainabete please", "CON-101"),
    ("the second one", "CON-102"), ("the first one", "CON-101"), ("2", "CON-102"), ("number 1", "CON-101"),
    ("the last one", "CON-102"),
    ("Jone", None), ("20", None), ("$2", None), ("what's the weather", None), ("third", None)])
def test_contact_choice_resolution(reply, expected):
    got, _ = resolve_contact_choice(reply, JONES)
    assert (got["contact_id"] if got else None) == expected


def test_identical_names_need_the_secondary_identifier():
    twins = [{"contact_id": "CON-1", "name": "Mere Tawake", "mobile_last4": "1111"},
             {"contact_id": "CON-2", "name": "Mere Tawake", "mobile_last4": "2222"}]
    assert resolve_contact_choice("Mere Tawake", twins)[0] is None
    assert resolve_contact_choice("Mere Tawake ending 2222", twins)[0]["contact_id"] == "CON-2"
    assert resolve_contact_choice("the first one", twins)[0]["contact_id"] == "CON-1"
    opts = AgentOrchestrator._options(twins)
    assert opts[0]["secondary"] == "mobile ending 1111" and "secondary" not in AgentOrchestrator._options(JONES)[0]


@pytest.mark.parametrize("text,amount", [("Ok can I send 20 to Jone", "20"), ("Send $50 to Mere", "50"),
                                         ("send 12.50 dollars to Sera", "12.50"), ("Send money to Mere", None),
                                         ("Send 20 or 30 to Jone", None)])
def test_amount_from_customer_text(text, amount):
    assert amount_from_customer_text(text) == amount


# ------------------------------------------------------------------ the observed bug, end to end
def test_observed_bug_textual_contact_selection_is_rendered_properly(bank):
    """search_contacts natively, then respond(...) written as TEXT (exactly what Parley returned)."""
    resp, trace, _, conv = turn(bank, [
        [("search_contacts", {"search_term": "Jone"})],
        ('respond({"response_type": "CONTACT_SELECTION_REQUIRED", "message": "Which Jone do you want to send to?", '
         '"contact_ids": ["CON-101", "CON-102"], "awaiting": "contact_selection"})', []),
    ], "Ok can I send 20 to Jone")
    assert resp.type.value == "CONTACT_SELECTION_REQUIRED"
    assert resp.message == "Sure, I found 2 contacts named Jone. Which one would you like to send $20 to?"
    assert [o["name"] for o in resp.data["options"]] == ["Jone Waqainabete", "Jone Ratu"]
    assert_customer_safe(resp)
    rh = trace["response_handling"]
    assert rh["final_source"] == "local_parse" and rh["compatibility_parsing"] and rh["recovery_llm_calls"] == 0
    assert [o["format"] for o in rh["outputs"]] == ["native_tool_call", "textual_tool_call"]
    assert conv.amount == "20.00" and conv.awaiting == "contact_selection"
    # Turn 2: the customer types the name; the backend resolves it; the model prepares; textual NAVIGATE again.
    def scripted_second(req):
        assert "[The customer selected Jone Ratu (CON-102)" in req.messages[-1].content
        assert '"amount":"20.00"' in req.system and '"selected_contact"' in req.system
    provider2 = ScriptedProvider([[("prepare_transfer", {"contact_id": "CON-102", "amount": "20", "source_bucket_id": "BKT-101"})], None])
    orch = AgentOrchestrator(provider2, build_registry(), bank)
    trace2 = Trace("t2")
    original = provider2.complete

    def complete(req):
        if len(provider2.requests) == 0:
            scripted_second(req)
        if len(provider2.requests) == 1:
            provider2.requests.append(req)
            draft = json.loads(req.messages[-1].content)["draft_id"]
            from sole_smart_actions.agent.providers import LLMResponse, Usage
            return LLMResponse(f'respond({{"response_type": "NAVIGATE_TO_TRANSFER_CONFIRMATION", "message": "Transfer '
                               f'prepared", "draft_id": "{draft}"}})', [], "stop", Usage(), "mock", "m", 0)
        return original(req)
    provider2.complete = complete
    resp2 = orch.run(conv, A, "Jone Ratu", trace=trace2, hint=None, language={}, response_language="en")
    t2 = trace2.finish()
    assert resp2.type.value == "NAVIGATE_TO_TRANSFER_CONFIRMATION"
    d = resp2.data["draft"]
    assert (d["recipient_name"], d["amount"], d["fee"], d["total"]) == ("Jone Ratu", "20.00", "0.25", "20.25")
    assert_customer_safe(resp2)
    assert t2["response_handling"]["final_source"] == "local_parse" and len(bank.drafts) == 1 and bank.executions == []


@pytest.mark.parametrize("final", [
    '{"response_type": "SHOW_BALANCE", "message": "x"}',
    '```json\n{"response_type": "SHOW_BALANCE", "message": "x"}\n```',
    "respond(response_type='SHOW_BALANCE', message='x')"])
def test_json_and_fenced_final_answers(bank, final):
    resp, trace, _, _ = turn(bank, [[("get_available_balance", {})], (final, [])], "How much do I have?")
    assert resp.type.value == "SHOW_BALANCE" and resp.data["balance"]["available_balance"] == "1250.75"
    assert trace["response_handling"]["recovery_llm_calls"] == 0


def test_malformed_after_prepare_navigates_without_a_second_draft(bank):
    resp, trace, provider, _ = turn(bank, [
        [("search_contacts", {"search_term": "Mere"})],
        [("prepare_transfer", {"contact_id": "CON-103", "amount": "50", "source_bucket_id": "BKT-101"})],
        ('respond({"response_type": "NAVIGATE_TO_TRANSFER_CONFIRMATION", "message": "ok", "draft_id": ', []),  # cut off
    ], "Send $50 to Mere")
    assert resp.type.value == "NAVIGATE_TO_TRANSFER_CONFIRMATION" and resp.data["draft"]["total"] == "50.25"
    rh = trace["response_handling"]
    assert rh["final_source"] == "deterministic_from_tool_results" and rh["recovery_llm_calls"] == 0
    assert len(bank.drafts) == 1


def test_llm_assisted_recovery_is_compact_bounded_and_counted(bank):
    conv = ConversationStore().new("CUST-001")
    conv.add_history("user", "earlier message that should not be resent")
    resp, trace, provider, _ = turn(bank, [
        ("Here you go: {\"response_type\": broken", []),
        [("respond", {"response_type": "MESSAGE", "message": "Your EFL bill is due on 28 November."})],
    ], "When is my EFL bill due?", conv=conv)
    assert resp.message == "Your EFL bill is due on 28 November."
    rh = trace["response_handling"]
    assert rh["final_source"] == "llm_recovery" and rh["recovery_outcome"] == "recovered_with_llm"
    assert rh["recovery_attempts"] == 1 and rh["recovery_llm_calls"] == 1
    assert rh["recovery_usage"]["input_tokens"] > 0 and trace["totals"]["llm_calls"] == 2
    recovery_request = provider.requests[1]
    assert all("earlier message" not in (m.content or "") for m in recovery_request.messages)   # compact
    assert "not a" in recovery_request.messages[-1].content or "could not be used" in recovery_request.messages[-1].content


def test_recovery_failure_gives_a_friendly_error_and_keeps_state(bank):
    resp, trace, _, conv = turn(bank, [
        [("search_contacts", {"search_term": "Jone"})],
        ("respond({'response_type': 'CONTACT_SELECTION_REQUIRED', 'contact_ids': [", []),   # malformed
    ], "Send 20 to Jone", max_recovery=1)
    # deterministic recovery from search results is used first: contact selection, not an error
    assert resp.type.value == "CONTACT_SELECTION_REQUIRED" and conv.amount == "20.00"
    resp, trace, _, conv = turn(bank, [("{broken", []), ("still {broken", [])], "Hello?", max_recovery=1)
    assert resp.type.value == "ERROR" and resp.message == SORRY
    assert trace["response_handling"]["final_source"] == "unrecoverable" and trace["totals"]["llm_calls"] == 2
    resp, trace, _, _ = turn(bank, [("{broken", [])], "Hello?", max_recovery=0)
    assert resp.message == SORRY and trace["totals"]["llm_calls"] == 1


@pytest.mark.parametrize("args,why", [
    ({"response_type": "EXECUTE_TRANSFER", "message": "done"}, "unsupported type"),
    ({"response_type": "MESSAGE"}, "missing message"),
    ({"response_type": "CONTACT_SELECTION_REQUIRED", "message": "pick", "contact_ids": ["CON-999", "CON-201"]}, "bad ids"),
    ({"response_type": "NAVIGATE_TO_TRANSFER_CONFIRMATION", "message": "x", "draft_id": "DRF-NOPE"}, "bad draft"),
])
def test_invalid_structured_answers_never_reach_the_customer(bank, args, why):
    resp, trace, _, _ = turn(bank, [(f"respond({json.dumps(args)})", [])] * 2, "hi")
    assert resp.type.value == "ERROR" and resp.message == SORRY, why
    assert trace["response_handling"]["validation_errors"] and bank.executions == []


@pytest.mark.parametrize("status_change", ["expire", "cancel", "other_customer"])
def test_navigation_to_unusable_drafts_is_rejected(bank, status_change):
    conv = ConversationStore().new("CUST-001")
    clock = {"t": 0}
    if status_change == "other_customer":
        other = bank.prepare_transfer(CustomerContext("CUST-002"), "c", "CON-202", "5", "BKT-201")
        conv.draft = {"draft_id": other["draft_id"], "type": "transfer", "status": "prepared"}
        draft_id = other["draft_id"]
    else:
        d = bank.prepare_transfer(A, conv.conversation_id, "CON-103", "50", "BKT-101")
        conv.set_draft(d)
        draft_id = d["draft_id"]
        if status_change == "cancel":
            bank.cancel_draft(A, draft_id)
        else:
            bank.drafts[draft_id].expires_at = 0
    nav = f'respond({{"response_type": "NAVIGATE_TO_TRANSFER_CONFIRMATION", "message": "x", "draft_id": "{draft_id}"}})'
    resp, trace, _, _ = turn(bank, [(nav, [])] * 2, "ok", conv=conv)
    assert resp.type.value == "ERROR" and bank.executions == []


def test_repeated_prepare_after_correction_reuses_the_draft(bank):
    resp, trace, _, _ = turn(bank, [
        [("prepare_transfer", {"contact_id": "CON-103", "amount": "50", "source_bucket_id": "BKT-101"})],
        [("respond", {"response_type": "NAVIGATE_TO_TRANSFER_CONFIRMATION", "message": "x", "draft_id": "DRF-WRONG"}),
         ("prepare_transfer", {"contact_id": "CON-103", "amount": "50", "source_bucket_id": "BKT-101"})],
    ], "Send $50 to Mere")
    assert resp.type.value == "NAVIGATE_TO_TRANSFER_CONFIRMATION" and len(bank.drafts) == 1
    assert any(c["duplicate"] for c in trace["tool_calls"])


def test_plain_text_with_ids_is_cleaned_and_prepared_draft_navigates(bank):
    resp, trace, _, _ = turn(bank, [("I can't find CON-999 but CON-103 is Mere.", [])], "who?")
    assert "CON-" not in resp.message and "Mere Tawake" in resp.message
    resp, trace, _, _ = turn(bank, [[("prepare_transfer", {"contact_id": "CON-103", "amount": "50", "source_bucket_id": "BKT-101"})],
                                    ("Your transfer to Mere is ready.", [])], "Send $50 to Mere")
    assert resp.type.value == "NAVIGATE_TO_TRANSFER_CONFIRMATION"
    assert trace["response_handling"]["upgraded_to_navigation"]


def test_clicked_selection_must_be_an_offered_candidate(bank):
    conv = ConversationStore().new("CUST-001")
    conv.contact_candidates = list(JONES)
    resp, trace, provider, _ = turn(bank, [[("respond", {"response_type": "MESSAGE", "message": "ok"})]], "x",
                                    conv=conv, selection={"contact_id": "CON-201"})
    assert any(e["kind"] == "invalid_selection" for e in trace["errors"]) and conv.selected_contact is None


def test_premature_navigation_gets_an_explicit_correction_and_one_recovery_call(bank):
    """Observed live on Parley: NAVIGATE before prepare_bill_payment (draft_id null)."""
    def respond_with_prepared(req):
        draft = json.loads(req.messages[-1].content)["draft_id"]
        from sole_smart_actions.agent.providers import LLMResponse, ToolCall, Usage
        return LLMResponse(None, [ToolCall("r2", "respond", {"response_type": "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION",
                                                             "message": "x", "draft_id": draft})], "tool_calls", Usage(), "mock", "m", 0)
    provider = ScriptedProvider([
        [("get_outstanding_bill", {"biller_id": "EFL"})],
        [("respond", {"response_type": "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION", "message": "x", "draft_id": None})],
        [("prepare_bill_payment", {"biller_id": "EFL", "source_bucket_id": "BKT-101"})]])
    orch = AgentOrchestrator(provider, build_registry(), bank)
    first = provider.complete
    provider.complete = lambda req: first(req) if len(provider.requests) < 3 else respond_with_prepared(req)
    trace = Trace("t")
    resp = orch.run(ConversationStore().new("CUST-001"), A, "Pay my EFL bill", trace=trace, hint=None, language={},
                    response_language="en")
    t = trace.finish()
    assert resp.type.value == "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION" and resp.data["draft"]["amount"] == "86.40"
    rh = t["response_handling"]
    assert "call the prepare tool first" in rh["validation_errors"][0]
    assert rh["recovery_attempts"] == 1 and rh["recovery_llm_calls"] == 1 and rh["final_source"] == "llm_recovery"
    assert [o["purpose"] for o in rh["outputs"]] == ["agent", "agent", "recovery", "agent"] and len(bank.drafts) == 1
