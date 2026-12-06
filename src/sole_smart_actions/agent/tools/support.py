"""``search_support_knowledge``: retrieval over the Sole FAQ knowledge base for the agent.

Read-only and non-financial (category ``support``): it never touches the customer's account, so it is the one tool
available in a request-for-instructions turn. It returns only records the content policy allows (approved, or
labelled demo drafts in academic demonstration mode), bounded in size, with a decision (answer / escalate).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .banking import Strict
from .registry import Tool, ToolContext, ToolRegistry


class SupportSearch(Strict):
    question: str = Field(..., min_length=2, max_length=300,
                          description="The customer's CURRENT question as a standalone search query. Add an earlier "
                                      "topic only if the customer refers back to it ('what documents do I need?' "
                                      "after GroupWealth); never add it to a question about something new")
    language: Literal["en", "fj", "mixed"] | None = Field(None, description="Language of the question, if known")
    category: str | None = Field(None, max_length=40, description="Optional FAQ category, e.g. bills, groups, deposits")
    max_results: int | None = Field(None, ge=1, le=5, description="Maximum records to return (default 3)")


def register_support_tool(registry: ToolRegistry, service) -> None:
    def handler(t: ToolContext, a: SupportSearch) -> dict:
        from ...support.lexicon import get_lexicon
        conv = t.conversation
        question, note = a.question, None
        server = t.extras.get("support_resolution") or {}
        prev = server.get("previous_topic")
        if server.get("kind") == "independent" and prev and prev in get_lexicon().topics_in(a.question)                 and prev not in (server.get("question_topics") or []):
            # The customer asked about something new; the model added the earlier topic to the search. Search the
            # customer's own question instead (code-level guard against carrying an old topic forward).
            question = server.get("question") or a.question
            note = f"model query re-introduced the earlier topic '{prev}'; the customer's question was searched"
        res = service.lookup(question, language=a.language or t.extras.get("input_language"), category=a.category,
                             top_k=a.max_results, support_context=conv.support_context,
                             provider=t.extras.get("provider"), names=t.extras.get("names"),
                             allow_llm_translation=t.extras.get("allow_llm_translation", True))
        if note:
            res.normalization["tool_query_guard"] = {"model_query": a.question, "note": note}
        t.extras.setdefault("support_lookups", []).append(res)
        return res.for_model(service.settings.cfg["retrieval"].get("max_context_chars", 1800),
                             t.extras.get("response_language", "en"))

    registry.register(Tool(
        "search_support_knowledge",
        "Search Sole's customer-support FAQ knowledge base (how-to instructions, product information, contact "
        "details). Use it for questions about HOW Sole works; it never acts on the account. Answer only from the "
        "records it returns.", SupportSearch, handler, "support"))
