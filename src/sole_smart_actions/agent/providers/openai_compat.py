"""OpenAI chat-completions wire format over HTTPS (httpx). Shared by the OpenAI adapter and Parley's
OpenAI-compatible endpoint (the course's Lecture 17 demo uses Parley this way).

Request: ``POST {base_url}/chat/completions`` with ``model``, ``messages`` (system first), ``tools``
(``{"type": "function", "function": {name, description, parameters}}``), ``tool_choice`` and an output-token cap.
Response: ``choices[0].message.content`` / ``.tool_calls[].function.{name, arguments}``; usage ``prompt_tokens``
(includes cached), ``prompt_tokens_details.cached_tokens``, ``completion_tokens`` (includes reasoning),
``completion_tokens_details.reasoning_tokens``.
"""

from __future__ import annotations

import json
import random
import time

import httpx

from .base import (LLMProvider, LLMRequest, LLMResponse, Message, ProviderError, ToolCall, Usage,
                   parse_arguments, tls_context)


def to_openai_messages(request: LLMRequest) -> list[dict]:
    out = [{"role": "system", "content": request.system}]
    for m in request.messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content or ""})
        elif m.role == "assistant" and m.tool_calls:
            out.append({"role": "assistant", "content": m.content,
                        "tool_calls": [{"id": tc.id, "type": "function",
                                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                                       for tc in m.tool_calls]})
        else:
            out.append({"role": m.role, "content": m.content or ""})
    return out


def to_openai_tools(request: LLMRequest) -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in request.tools]


def parse_openai_response(data: dict, provider: str, model: str, latency_ms: float) -> LLMResponse:
    try:
        choice = data["choices"][0]
        msg = choice["message"]
    except (KeyError, IndexError, TypeError):
        raise ProviderError("invalid_response", f"{provider} returned no choices") from None
    calls = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args, err = parse_arguments(fn.get("arguments"))
        calls.append(ToolCall(id=tc.get("id") or f"call_{i}", name=fn.get("name") or "", arguments=args, parse_error=err))
    u = data.get("usage") or {}
    usage = Usage(source="unavailable")
    if u:
        usage = Usage(input_tokens=u.get("prompt_tokens"),
                      cached_input_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                      output_tokens=u.get("completion_tokens"),
                      reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                      source="provider")
    return LLMResponse(text=msg.get("content"), tool_calls=calls, finish_reason=choice.get("finish_reason"),
                       usage=usage, provider=provider, model=model, latency_ms=latency_ms,
                       response_id=data.get("id"), served_model=data.get("model"))


def classify_http_error(provider: str, status: int, body: str) -> ProviderError:
    detail = body[:300]
    if status in (401, 403):
        return ProviderError("authentication", f"{provider} rejected the API key (HTTP {status}).", status=status)
    if status == 402:
        return ProviderError("insufficient_credit", f"{provider}: insufficient credit or quota (HTTP 402).", status=status)
    if status == 429:
        kind = "insufficient_credit" if "quota" in detail.lower() or "credit" in detail.lower() else "rate_limit"
        return ProviderError(kind, f"{provider}: {('quota exhausted' if kind != 'rate_limit' else 'rate limited')} "
                             "(HTTP 429).", retryable=kind == "rate_limit", status=status)
    if status >= 500:
        return ProviderError("server", f"{provider} server error (HTTP {status}).", retryable=True, status=status)
    if status == 400 and "tool" in detail.lower():
        return ProviderError("tool_calling_unsupported", f"{provider} rejected the tool definitions (HTTP 400): {detail}",
                             status=status)
    return ProviderError("bad_request", f"{provider} rejected the request (HTTP {status}): {detail}", status=status)


class OpenAICompatibleChatProvider(LLMProvider):
    max_tokens_field = "max_tokens"

    def __init__(self, *, name: str, api_key: str | None, base_url: str, model: str, timeout: float = 30.0,
                 max_retries: int = 2, transport: httpx.BaseTransport | None = None):
        if not api_key:
            raise ProviderError("configuration", f"{name}: API key is not set (see .env.example).")
        if not model:
            raise ProviderError("configuration", f"{name}: model is not set (see .env.example).")
        if not base_url:
            raise ProviderError("configuration", f"{name}: base URL is not set (see .env.example).")
        self.name, self.model, self.base_url = name, model, base_url.rstrip("/")
        self.timeout, self.max_retries = timeout, max_retries
        self._client = httpx.Client(timeout=timeout, transport=transport, verify=tls_context(),
                                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})

    def body(self, request: LLMRequest) -> dict:
        body = {"model": self.model, "messages": to_openai_messages(request),
                self.max_tokens_field: request.max_output_tokens}
        if request.tools:
            body["tools"] = to_openai_tools(request)
            body["tool_choice"] = request.tool_choice
        if request.temperature is not None:
            body["temperature"] = request.temperature
        return body

    def complete(self, request: LLMRequest) -> LLMResponse:
        body = self.body(request)
        attempt = 0
        while True:
            start = time.perf_counter()
            retry_after = None
            try:
                r = self._client.post(f"{self.base_url}/chat/completions", json=body)
            except httpx.TimeoutException:
                err = ProviderError("timeout", f"{self.name} did not answer within {self.timeout:.0f} s.", retryable=True)
            except httpx.HTTPError as exc:
                err = ProviderError("server", f"{self.name} could not be reached: {type(exc).__name__}.", retryable=True)
            else:
                latency = (time.perf_counter() - start) * 1000
                if r.status_code == 200:
                    try:
                        return parse_openai_response(r.json(), self.name, self.model, latency)
                    except ValueError:
                        raise ProviderError("invalid_response", f"{self.name} returned invalid JSON.") from None
                err = classify_http_error(self.name, r.status_code, r.text)
                retry_after = r.headers.get("retry-after")
            # Controlled retries happen BEFORE any tool runs, so they can never duplicate a draft or transaction.
            if not err.retryable or attempt >= self.max_retries:
                raise err
            attempt += 1
            try:
                wait = float(retry_after) if retry_after else 0.5 * 2 ** attempt + random.random() * 0.2
            except ValueError:
                wait = 0.5 * 2 ** attempt
            time.sleep(min(8.0, wait))
