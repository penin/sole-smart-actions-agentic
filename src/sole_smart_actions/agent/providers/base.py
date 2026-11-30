"""Provider-neutral LLM interface. The agent, tools, frontend and conversation code only ever see these types.

Adapters (``parley.py``, ``openai.py``, ``mock.py``) translate to and from each provider's wire format: system
instructions, messages, native tool definitions, tool calls and results, usage (including cached and reasoning
tokens), model identifiers, errors, rate limits and timeouts.
"""

from __future__ import annotations

import json
import ssl
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict          # JSON Schema (object)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict           # parsed JSON; {} if the model sent invalid JSON (see parse_error)
    parse_error: str | None = None


@dataclass
class Message:
    role: Literal["user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None        # for role == "tool"
    name: str | None = None                # tool name, for role == "tool"


@dataclass
class Usage:
    """Token counts as reported by the provider. ``input_tokens`` INCLUDES cached input; ``output_tokens`` INCLUDES
    reasoning tokens (so neither is double-counted). Unknown values are None, never invented."""
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    source: Literal["provider", "estimated", "unavailable"] = "unavailable"
    billed_cost: float | None = None        # only if the provider reports what it actually charged

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict:
        return {**asdict(self), "total_tokens": self.total_tokens}


@dataclass
class LLMRequest:
    system: str
    messages: list[Message]
    tools: list[ToolSpec]
    max_output_tokens: int = 1000
    temperature: float | None = 0.0
    tool_choice: Literal["auto", "required", "none"] = "auto"


@dataclass
class LLMResponse:
    text: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    usage: Usage
    provider: str
    model: str
    latency_ms: float
    response_id: str | None = None
    served_model: str | None = None     # what the provider reports serving (may be an internal id)


class ProviderError(Exception):
    """kind: configuration | authentication | rate_limit | insufficient_credit | timeout | bad_request | server |
    invalid_response | tool_calling_unsupported"""

    def __init__(self, kind: str, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.kind, self.message, self.retryable, self.status = kind, message, retryable, status

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message, "retryable": self.retryable, "status": self.status}


class LLMProvider(ABC):
    name: str = "base"
    model: str = ""
    is_mock: bool = False

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        ...

    def describe(self) -> dict:
        return {"provider": self.name, "model": self.model, "mock": self.is_mock}


def parse_arguments(raw: Any) -> tuple[dict, str | None]:
    """Tool-call arguments arrive as a JSON string (OpenAI format) or an object (Anthropic format)."""
    if isinstance(raw, dict):
        return raw, None
    if raw in (None, ""):
        return {}, None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return {}, f"arguments are not valid JSON: {exc}"
    return (value, None) if isinstance(value, dict) else ({}, "arguments must be a JSON object")


def tls_context() -> ssl.SSLContext:
    """Certificate verification against the operating system's trust store (verification stays ON).

    httpx's default bundle (certifi) does not include roots added to the OS, e.g. by antivirus HTTPS scanning or a
    corporate proxy; the OS store does. Hostname and certificate checks are unchanged."""
    return ssl.create_default_context()
