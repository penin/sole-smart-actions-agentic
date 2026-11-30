"""Provider adapters against mocked HTTP transports (no live calls): wire format, tool calls, usage, errors,
configuration and interchangeability."""

import json

import httpx
import pytest

from sole_smart_actions.agent.providers import (LLMRequest, Message, ProviderError, ToolCall, ToolSpec, make_provider)
from sole_smart_actions.agent.settings import Settings

TOOLS = [ToolSpec("get_available_balance", "balance", {"type": "object", "properties": {}, "additionalProperties": False})]


def request():
    return LLMRequest(system="SYS", messages=[
        Message("user", "How much money do I have?"),
        Message("assistant", None, tool_calls=[ToolCall("c1", "get_available_balance", {})]),
        Message("tool", '{"available_balance":"1250.75"}', tool_call_id="c1", name="get_available_balance"),
    ], tools=TOOLS, max_output_tokens=123)


def openai_reply(calls=None, text=None, usage=None):
    msg = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = [{"id": f"t{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in enumerate(calls)]
    return {"id": "r1", "model": "m", "choices": [{"message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": usage or {"prompt_tokens": 1000, "completion_tokens": 50,
                               "prompt_tokens_details": {"cached_tokens": 800},
                               "completion_tokens_details": {"reasoning_tokens": 10}}}


def transport(handler, seen):
    def h(req: httpx.Request):
        seen.append(req)
        return handler(req)
    return httpx.MockTransport(h)


def settings(**kw):
    base = dict(provider="parley", parley_api_key="sk-test", parley_model="llama-4-maverick-17b",
                openai_api_key="sk-openai-test", openai_model="test-model", max_retries=2, timeout_seconds=5)
    base.update(kw)
    return Settings(**base)


@pytest.mark.parametrize("provider,url,cap_field", [
    ("parley", "https://parley.api.mit.edu/v1/chat/completions", "max_tokens"),
    ("openai", "https://api.openai.com/v1/chat/completions", "max_completion_tokens")])
def test_openai_format_request_and_response(provider, url, cap_field):
    seen = []
    p = make_provider(settings(provider=provider),
                      transport(lambda r: httpx.Response(200, json=openai_reply([("respond", {"response_type": "SHOW_BALANCE",
                                                                                               "message": "ok"})])), seen))
    resp = p.complete(request())
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == url and seen[0].headers["authorization"].startswith("Bearer ")
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    assert body["messages"][2]["tool_calls"][0]["function"]["name"] == "get_available_balance"
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": '{"available_balance":"1250.75"}'}
    assert body["tools"][0]["type"] == "function" and body[cap_field] == 123 and body["tool_choice"] == "auto"
    assert resp.tool_calls[0].name == "respond" and resp.tool_calls[0].arguments["response_type"] == "SHOW_BALANCE"
    u = resp.usage
    assert (u.input_tokens, u.cached_input_tokens, u.output_tokens, u.reasoning_tokens, u.source) == (1000, 800, 50, 10, "provider")
    assert u.total_tokens == 1050        # cached is part of input, reasoning part of output: no double counting


def test_parley_anthropic_format():
    seen = []
    reply = {"id": "m1", "model": "claude-sonnet-5", "stop_reason": "tool_use",
             "content": [{"type": "text", "text": "checking"},
                         {"type": "tool_use", "id": "tu1", "name": "get_available_balance", "input": {}}],
             "usage": {"input_tokens": 200, "cache_read_input_tokens": 700, "cache_creation_input_tokens": 100,
                       "output_tokens": 40}}
    p = make_provider(settings(parley_api_format="anthropic_messages", parley_model="claude-sonnet-5"),
                      transport(lambda r: httpx.Response(200, json=reply), seen))
    resp = p.complete(request())
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://parley.api.mit.edu/v1/messages" and seen[0].headers["x-api-key"] == "sk-test"
    assert body["system"] == "SYS" and body["tools"][0]["input_schema"]["type"] == "object"
    assert body["messages"][1]["content"][0]["type"] == "tool_use"
    assert body["messages"][2]["content"][0] == {"type": "tool_result", "tool_use_id": "c1",
                                                 "content": '{"available_balance":"1250.75"}'}
    assert resp.tool_calls[0].name == "get_available_balance" and resp.text == "checking"
    assert (resp.usage.input_tokens, resp.usage.cached_input_tokens, resp.usage.output_tokens) == (1000, 700, 40)


@pytest.mark.parametrize("status,kind", [(401, "authentication"), (403, "authentication"), (402, "insufficient_credit"),
                                         (400, "bad_request")])
def test_errors_are_normalised_without_retry(status, kind):
    seen = []
    p = make_provider(settings(), transport(lambda r: httpx.Response(status, text="nope"), seen))
    with pytest.raises(ProviderError) as e:
        p.complete(request())
    assert e.value.kind == kind and len(seen) == 1


def test_rejected_tools_are_reported_not_worked_around():
    p = make_provider(settings(), transport(lambda r: httpx.Response(400, text="tools are not supported"), []))
    with pytest.raises(ProviderError) as e:
        p.complete(request())
    assert e.value.kind == "tool_calling_unsupported"


def test_rate_limit_and_server_errors_retry_then_succeed(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    seen, replies = [], [httpx.Response(429, headers={"retry-after": "1"}, text="slow down"),
                         httpx.Response(503, text="busy"), httpx.Response(200, json=openai_reply(text="hi"))]
    p = make_provider(settings(), transport(lambda r: replies.pop(0), seen))
    assert p.complete(request()).text == "hi" and len(seen) == 3


def test_retries_are_bounded(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    seen = []
    p = make_provider(settings(max_retries=2), transport(lambda r: httpx.Response(500, text="x"), seen))
    with pytest.raises(ProviderError) as e:
        p.complete(request())
    assert e.value.kind == "server" and len(seen) == 3


def test_timeout_is_reported(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)

    def boom(r):
        raise httpx.ReadTimeout("slow")
    p = make_provider(settings(max_retries=0), httpx.MockTransport(boom))
    with pytest.raises(ProviderError) as e:
        p.complete(request())
    assert e.value.kind == "timeout"


def test_invalid_tool_arguments_are_flagged():
    reply = openai_reply()
    reply["choices"][0]["message"]["tool_calls"] = [{"id": "x", "type": "function",
                                                     "function": {"name": "search_contacts", "arguments": "{not json"}}]
    p = make_provider(settings(), transport(lambda r: httpx.Response(200, json=reply), []))
    tc = p.complete(request()).tool_calls[0]
    assert tc.arguments == {} and "not valid JSON" in tc.parse_error


@pytest.mark.parametrize("kw,needle", [(dict(parley_api_key=None), "API key"), (dict(parley_model=""), "model"),
                                       (dict(provider="openai", openai_api_key=None), "API key"),
                                       (dict(provider="openai", openai_model=""), "model")])
def test_missing_configuration_gives_a_clear_error(kw, needle):
    with pytest.raises(ProviderError) as e:
        make_provider(settings(**kw))
    assert e.value.kind == "configuration" and needle in e.value.message


def test_settings_never_expose_secrets(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "parley")
    monkeypatch.setenv("PARLEY_API_KEY", "sk-secret-value")
    s = Settings.from_env(load_file=False)
    assert "sk-secret-value" not in json.dumps(s.describe()) and s.describe()["parley_key_set"] is True
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError):
        Settings.from_env(load_file=False)


def test_mock_is_the_default_provider(monkeypatch):
    for k in ("LLM_PROVIDER", "PARLEY_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = Settings.from_env(load_file=False)
    p = make_provider(s)
    assert p.is_mock and p.describe()["provider"] == "mock"
