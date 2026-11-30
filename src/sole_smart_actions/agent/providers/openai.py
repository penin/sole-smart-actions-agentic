"""OpenAI adapter (Chat Completions API with native function tools).

Implemented against OpenAI's documented Chat Completions format (``POST /v1/chat/completions``; ``tools`` of type
``function``; ``tool_calls`` in the response; ``usage.prompt_tokens_details.cached_tokens`` and
``usage.completion_tokens_details.reasoning_tokens``; ``max_completion_tokens`` as the output cap). It has NOT been
run against the live OpenAI API in this project (no credentials); tests use a mocked HTTP transport. Pick
``OPENAI_MODEL`` from OpenAI's current model list; nothing is assumed here.
"""

from __future__ import annotations

from .openai_compat import OpenAICompatibleChatProvider


class OpenAIChatProvider(OpenAICompatibleChatProvider):
    max_tokens_field = "max_completion_tokens"


def make_openai(settings, transport=None):
    return OpenAIChatProvider(name="openai", api_key=settings.openai_api_key, base_url=settings.openai_base_url,
                              model=settings.openai_model, timeout=settings.timeout_seconds,
                              max_retries=settings.max_retries, transport=transport)
