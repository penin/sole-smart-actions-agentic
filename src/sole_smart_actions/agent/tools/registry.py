"""Validated, allowlisted tool registry.

Every tool has a unique name, a description, a strict input schema (pydantic, unknown fields rejected), a handler
that receives the backend-injected customer context (never a customer id from the model), structured output, safe
error codes and sanitised logging. There is deliberately no tool that executes, authorises or debits anything:
registering one raises an error.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ...mock_sole import CustomerContext, MockSoleBank, SoleError
from ..providers.base import ToolSpec

FORBIDDEN = re.compile(r"execute|authori[sz]e|confirm|pin|debit|withdraw_funds|send_money|transfer_funds|pay_now|"
                       r"set_balance|override|admin", re.I)
SENSITIVE_KEYS = {"pin", "simulated_pin", "password", "token", "api_key", "authorization"}


@dataclass
class ToolContext:
    customer: CustomerContext
    conversation: Any            # ConversationState
    bank: MockSoleBank
    extras: dict = field(default_factory=dict)       # per-turn data (support lookups, provider for query translation)
    allowed_categories: tuple | None = None         # None = all; a support (instructions) turn allows support only


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[ToolContext, BaseModel], dict]
    category: str                # read | prepare | state | support | final

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, compact_schema(self.input_model.model_json_schema()))


@dataclass
class ToolResult:
    name: str
    ok: bool
    data: dict
    arguments: dict = field(default_factory=dict)        # validated (sanitised) arguments
    error: str | None = None
    latency_ms: float = 0.0
    duplicate: bool = False

    def for_model(self) -> dict:
        """What the LLM sees: compact data, or a safe error code + message. Presentation metadata (icon / background
        classes) is removed: the model does not need it to reason, and the UI gets it from the backend result."""
        data = strip_presentation(self.data)
        return data if self.ok else {"ok": False, **data}


PRESENTATION_KEYS = {"display", "category_key"}


def strip_presentation(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_presentation(v) for k, v in value.items() if k not in PRESENTATION_KEYS and v is not None}
    if isinstance(value, list):
        return [strip_presentation(v) for v in value]
    return value


def compact_schema(schema: Any) -> Any:
    """Drop titles and defaults-noise so tool definitions cost fewer tokens."""
    if isinstance(schema, dict):
        return {k: compact_schema(v) for k, v in schema.items() if k not in ("title",)}
    if isinstance(schema, list):
        return [compact_schema(v) for v in schema]
    return schema


def sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("***" if k.lower() in SENSITIVE_KEYS else sanitize(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool name {tool.name}")
        if FORBIDDEN.search(tool.name) and tool.category != "final":
            raise ValueError(f"tool '{tool.name}' looks like an execution/authorisation tool; these are not allowed")
        if tool.input_model.model_config.get("extra") != "forbid":
            raise ValueError(f"tool '{tool.name}' must reject unknown fields (extra='forbid')")
        fields = set(tool.input_model.model_fields)
        if fields & {"customer_id", "customer", "account_id", "session_id"}:
            raise ValueError(f"tool '{tool.name}' must not accept a customer identifier")
        self.tools[tool.name] = tool

    def specs(self, names: list[str] | None = None) -> list[ToolSpec]:
        return [t.spec() for n, t in self.tools.items() if names is None or n in names]

    def execute(self, name: str, raw_args: dict, tctx: ToolContext) -> ToolResult:
        start = time.perf_counter()
        tool = self.tools.get(name)
        if tool is None or tool.category == "final":
            return ToolResult(name, False, {"error": "UNKNOWN_TOOL", "message": f"No tool named '{name}'."},
                              error="UNKNOWN_TOOL", latency_ms=(time.perf_counter() - start) * 1000)
        if tctx.allowed_categories is not None and tool.category not in tctx.allowed_categories:
            # Authorisation in code, not in the prompt: a request for instructions can never reach account or
            # transaction tools, whatever the model asks for.
            return ToolResult(name, False, {"error": "NOT_PERMITTED", "message": "This is a request for instructions: "
                                            "account and transaction tools are not available in this turn. Answer from "
                                            "the support knowledge instead."},
                              arguments=sanitize(raw_args or {}), error="NOT_PERMITTED",
                              latency_ms=(time.perf_counter() - start) * 1000)
        try:
            args = tool.input_model.model_validate(raw_args or {})
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}" for e in exc.errors())
            return ToolResult(name, False, {"error": "INVALID_ARGUMENTS", "message": problems[:400]},
                              arguments=sanitize(raw_args or {}), error="INVALID_ARGUMENTS",
                              latency_ms=(time.perf_counter() - start) * 1000)
        clean = args.model_dump(exclude_none=True)
        try:
            data = tool.handler(tctx, args)
            return ToolResult(name, True, data, arguments=sanitize(clean), latency_ms=(time.perf_counter() - start) * 1000)
        except SoleError as exc:
            return ToolResult(name, False, exc.to_dict(), arguments=sanitize(clean), error=exc.code,
                              latency_ms=(time.perf_counter() - start) * 1000)
