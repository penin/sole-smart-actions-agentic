"""Execution trace for one request: observable steps and decision summaries only (no private chain of thought).

Records the language and classifier result, the execution mode and routing reason, every LLM call (provider, model,
usage, latency), every tool call (validated arguments, sanitised result summary, latency), the final response type,
errors, disagreements and totals (LLM calls, tokens, estimated cost, latency breakdown).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .cost import aggregate_costs, aggregate_usage, estimate_cost


def _summary(data: dict, limit: int = 600) -> dict:
    """Compact, sanitised view of a tool result for the panel and logs."""
    keep = {}
    for k, v in data.items():
        if k in ("note",):
            continue
        if isinstance(v, list):
            keep[k] = v[:5] + ([f"... {len(v) - 5} more"] if len(v) > 5 else [])
        else:
            keep[k] = v
    return keep


@dataclass
class Trace:
    request_id: str
    started: float = field(default_factory=time.perf_counter)
    original_input: str = ""
    mode: str = ""
    path: str = ""                       # predictive | fast_path | agent | language_clarification
    routing_reason: str = ""
    fast_path: dict = field(default_factory=dict)
    language: dict = field(default_factory=dict)
    classifier: dict | None = None
    classifier_ms: float = 0.0
    llm_calls: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    iterations: int = 0
    final_response_type: str | None = None
    errors: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    disagreements: list = field(default_factory=list)
    provider: dict | None = None
    total_ms: float | None = None
    language_ms: float = 0.0
    input: dict = field(default_factory=lambda: {"method": "typed"})
    entities: dict | None = None
    support: dict | None = None          # customer support (RAG): gate, retrieval, decision, grounding, escalation
    buckets: dict | None = None          # bucket references, resolution, eligibility, consolidation, drafts
    localization: dict = field(default_factory=lambda: {
        "response_language": None, "template_key": None, "deterministic_template": False, "template_review": None,
        "llm_generated_text": False, "reply_language_detected": None, "normalization_used": False})
    response_handling: dict = field(default_factory=lambda: {
        "outputs": [], "final_source": None, "normalization_required": False, "compatibility_parsing": False,
        "regeneration": False, "recovery_attempts": 0, "validation_errors": [], "recovery_outcome": "not_needed",
        "exposure_cleaned": [], "template_fallback": False, "upgraded_to_navigation": False, "navigation": None})

    def add_llm_call(self, resp, pricing=None, purpose: str = "agent") -> None:
        usage = resp.usage.to_dict()
        cost = estimate_cost(usage, resp.provider, resp.model, pricing).to_dict()
        self.llm_calls.append({"provider": resp.provider, "model": resp.model,
                               "served_model": getattr(resp, "served_model", None), "latency_ms": round(resp.latency_ms, 2),
                               "finish_reason": resp.finish_reason, "usage": usage, "estimated_cost": cost,
                               "tool_calls_requested": [tc.name for tc in resp.tool_calls], "purpose": purpose})

    def add_tool_call(self, result, recovered: bool = False) -> None:
        self.tool_calls.append({"tool": result.name, "ok": result.ok, "arguments": result.arguments,
                                "result": _summary(result.data), "error": result.error,
                                "latency_ms": round(result.latency_ms, 3), "duplicate": result.duplicate,
                                "from_recovered_call": recovered})

    def finish(self) -> dict:
        self.total_ms = (time.perf_counter() - self.started) * 1000
        return self.to_dict()

    def to_dict(self) -> dict:
        usage = aggregate_usage([c["usage"] for c in self.llm_calls])
        cost = aggregate_costs([c["estimated_cost"] for c in self.llm_calls])
        llm_ms = sum(c["latency_ms"] for c in self.llm_calls)
        tool_ms = sum(c["latency_ms"] for c in self.tool_calls)
        rec = [c for c in self.llm_calls if c.get("purpose") == "recovery"]
        rh = dict(self.response_handling)
        rh.update({"recovery_llm_calls": len(rec), "recovery_usage": aggregate_usage([c["usage"] for c in rec]),
                   "recovery_estimated_cost": aggregate_costs([c["estimated_cost"] for c in rec]),
                   "recovery_latency_ms": round(sum(c["latency_ms"] for c in rec), 2),
                   "native_tool_calling_used": any(o["native"] for o in rh["outputs"]),
                   "all_outputs_native": bool(rh["outputs"]) and all(o["native"] for o in rh["outputs"])})
        return {"request_id": self.request_id, "original_input": self.original_input, "mode": self.mode,
                "path": self.path, "routing_reason": self.routing_reason, "fast_path": self.fast_path,
                "language": self.language, "classifier": self.classifier, "provider": self.provider,
                "entities": self.entities, "localization": self.localization, "input": self.input,
                "llm_invoked": bool(self.llm_calls), "llm_calls": self.llm_calls, "tool_calls": self.tool_calls,
                "iterations": self.iterations, "final_response_type": self.final_response_type, "errors": self.errors,
                "notes": self.notes, "disagreements": self.disagreements, "response_handling": rh,
                "support": self.support, "buckets": self.buckets,
                "totals": {"llm_calls": len(self.llm_calls), "tool_calls": len(self.tool_calls), "usage": usage,
                           "estimated_cost": cost,
                           "latency_ms": {"language_detection": round(self.language_ms, 3),
                                          "classifier": round(self.classifier_ms, 2), "llm": round(llm_ms, 2),
                                          "tools": round(tool_ms, 3),
                                          "total": round(self.total_ms, 2) if self.total_ms is not None else None}}}
