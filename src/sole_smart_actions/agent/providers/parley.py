"""MIT Parley adapter.

Source: the course's Lecture 17 demo (``Lectures/Lecture 17/app.py`` and README): Parley serves the OpenAI
chat-completions API at ``https://parley.api.mit.edu/v1`` (Bearer key from parley.mit.edu → Parley API; model ids
listed at ``{base_url}/models``; e.g. ``llama-4-maverick-17b``), and Claude in Anthropic's Messages format at
``https://parley.api.mit.edu`` with the same key (e.g. ``claude-sonnet-5``).

NOT verified from documentation: whether Parley's OpenAI-compatible endpoint accepts native ``tools`` for every
model. ``scripts/llm_smoke_test.py`` checks it with one small request; a rejection is reported as
``tool_calling_unsupported`` rather than worked around by parsing prose.
"""

from __future__ import annotations

from .anthropic_messages import AnthropicMessagesProvider
from .openai_compat import OpenAICompatibleChatProvider


class ParleyChatProvider(OpenAICompatibleChatProvider):
    max_tokens_field = "max_tokens"


def make_parley(settings, transport=None):
    common = dict(name="parley", api_key=settings.parley_api_key, model=settings.parley_model,
                  timeout=settings.timeout_seconds, max_retries=settings.max_retries, transport=transport)
    if settings.parley_api_format == "anthropic_messages":
        root = settings.parley_base_url.rstrip("/").removesuffix("/v1")
        return AnthropicMessagesProvider(base_url=root, **common)
    if settings.parley_api_format != "openai_chat":
        from .base import ProviderError
        raise ProviderError("configuration", "PARLEY_API_FORMAT must be openai_chat or anthropic_messages")
    return ParleyChatProvider(base_url=settings.parley_base_url, **common)
