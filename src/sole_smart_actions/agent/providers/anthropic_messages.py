"""Anthropic Messages wire format over HTTPS (httpx), used for Claude through Parley (the course's Lecture 17 demo
calls Parley's root URL with the Anthropic SDK and a Parley key).

Request: ``POST {base_url}/v1/messages`` with ``x-api-key``, ``anthropic-version``; body ``model``, ``system``,
``messages`` (tool calls are ``tool_use`` content blocks, results are ``tool_result`` blocks in a user turn),
``tools`` (``name``, ``description``, ``input_schema``), ``max_tokens``. Usage: ``input_tokens`` (uncached),
``cache_read_input_tokens``, ``cache_creation_input_tokens``, ``output_tokens`` (includes thinking).
"""

from __future__ import annotations

import time

import httpx

from .base import LLMProvider, LLMRequest, LLMResponse, ProviderError, ToolCall, Usage, parse_arguments, tls_context
from .openai_compat import classify_http_error

ANTHROPIC_VERSION = "2023-06-01"


def to_anthropic_messages(request: LLMRequest) -> list[dict]:
    out: list[dict] = []
    for m in request.messages:
        if m.role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content or ""}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)        # results of parallel calls go in one user turn
            else:
                out.append({"role": "user", "content": [block]})
        elif m.role == "assistant":
            blocks = ([{"type": "text", "text": m.content}] if m.content else []) + [
                {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments} for tc in m.tool_calls]
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        else:
            out.append({"role": "user", "content": m.content or ""})
    return out


class AnthropicMessagesProvider(LLMProvider):
    def __init__(self, *, name: str, api_key: str | None, base_url: str, model: str, timeout: float = 30.0,
                 max_retries: int = 2, transport: httpx.BaseTransport | None = None):
        if not api_key:
            raise ProviderError("configuration", f"{name}: API key is not set (see .env.example).")
        if not model or not base_url:
            raise ProviderError("configuration", f"{name}: model and base URL must be set (see .env.example).")
        self.name, self.model, self.base_url = name, model, base_url.rstrip("/")
        self.timeout, self.max_retries = timeout, max_retries
        self._client = httpx.Client(timeout=timeout, transport=transport, verify=tls_context(), headers={
            "x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"})

    def body(self, request: LLMRequest) -> dict:
        body = {"model": self.model, "system": request.system, "messages": to_anthropic_messages(request),
                "max_tokens": request.max_output_tokens}
        if request.tools:
            body["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                             for t in request.tools]
            body["tool_choice"] = {"type": {"auto": "auto", "required": "any", "none": "none"}[request.tool_choice]}
        if request.temperature is not None:
            body["temperature"] = request.temperature
        return body

    def complete(self, request: LLMRequest) -> LLMResponse:
        body = self.body(request)
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                r = self._client.post(f"{self.base_url}/v1/messages", json=body)
            except httpx.TimeoutException:
                err = ProviderError("timeout", f"{self.name} did not answer within {self.timeout:.0f} s.", retryable=True)
            except httpx.HTTPError as exc:
                err = ProviderError("server", f"{self.name} could not be reached: {type(exc).__name__}.", retryable=True)
            else:
                latency = (time.perf_counter() - start) * 1000
                if r.status_code == 200:
                    return self._parse(r.json(), latency)
                err = classify_http_error(self.name, r.status_code, r.text)
            if not err.retryable or attempt >= self.max_retries:
                raise err
            time.sleep(min(8.0, 0.5 * 2 ** (attempt + 1)))
        raise ProviderError("server", f"{self.name}: retries exhausted")

    def _parse(self, data: dict, latency: float) -> LLMResponse:
        text, calls = [], []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                args, err = parse_arguments(block.get("input"))
                calls.append(ToolCall(id=block.get("id") or "", name=block.get("name") or "", arguments=args,
                                      parse_error=err))
        u = data.get("usage") or {}
        usage = Usage(source="unavailable")
        if u:
            uncached = u.get("input_tokens") or 0
            read = u.get("cache_read_input_tokens") or 0
            write = u.get("cache_creation_input_tokens") or 0
            # Normalise to the shared convention: input INCLUDES cached reads and cache writes.
            usage = Usage(input_tokens=uncached + read + write, cached_input_tokens=read,
                          cache_write_input_tokens=write, output_tokens=u.get("output_tokens"),
                          reasoning_tokens=None, source="provider")
        return LLMResponse(text="".join(text) or None, tool_calls=calls, finish_reason=data.get("stop_reason"),
                           usage=usage, provider=self.name, model=self.model, latency_ms=latency,
                           response_id=data.get("id"), served_model=data.get("model"))
