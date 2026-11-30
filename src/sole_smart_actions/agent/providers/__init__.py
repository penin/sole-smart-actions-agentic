"""Provider factory: switching between implemented providers is configuration only (LLM_PROVIDER)."""

from .base import LLMProvider, LLMRequest, LLMResponse, Message, ProviderError, ToolCall, ToolSpec, Usage  # noqa: F401
from .mock import MockPolicyProvider, ScriptedProvider  # noqa: F401


def make_provider(settings, transport=None) -> LLMProvider:
    if settings.provider == "mock":
        return MockPolicyProvider()
    if settings.provider == "parley":
        from .parley import make_parley
        return make_parley(settings, transport)
    if settings.provider == "openai":
        from .openai import make_openai
        return make_openai(settings, transport)
    raise ProviderError("configuration", f"unknown LLM_PROVIDER '{settings.provider}'")
