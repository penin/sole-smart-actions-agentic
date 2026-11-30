"""Backend-only settings from environment variables (optionally a local, git-ignored ``.env`` file).

Secrets are read here and passed only to provider adapters. They are never logged, returned by the API, put in
prompts or sent to the browser; ``describe()`` reports only whether a key is present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from ..config import PROJECT_ROOT

MODES = ("PREDICTIVE_ONLY", "LLM_ONLY", "HYBRID_ALWAYS_LLM", "HYBRID_SELECTIVE_LLM")
PROVIDERS = ("mock", "parley", "openai")


def _load_dotenv() -> None:
    path = PROJECT_ROOT / ".env"
    if path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(path, override=False)
        except ImportError:
            pass


def _int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return int(default)


@dataclass
class Settings:
    provider: str = "mock"
    parley_api_key: str | None = None
    parley_base_url: str = "https://parley.api.mit.edu/v1"
    parley_api_format: str = "openai_chat"          # openai_chat (e.g. Llama) | anthropic_messages (e.g. Claude)
    parley_model: str = ""
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = ""
    max_iterations: int = 8
    max_output_tokens: int = 1000
    timeout_seconds: int = 30
    max_retries: int = 2
    execution_mode: str = "HYBRID_ALWAYS_LLM"
    max_llm_calls_per_request: int = 10
    max_recovery_attempts: int = 1         # extra LLM correction requests per turn for unusable model output
    tool_choice: str = "auto"              # auto | required (falls back to auto if the provider rejects it)

    @classmethod
    def from_env(cls, load_file: bool = True) -> "Settings":
        if load_file:
            _load_dotenv()
        e = os.environ.get
        s = cls(provider=(e("LLM_PROVIDER") or "mock").strip().lower(),
                parley_api_key=e("PARLEY_API_KEY") or None,
                parley_base_url=(e("PARLEY_BASE_URL") or cls.parley_base_url).strip(),
                parley_api_format=(e("PARLEY_API_FORMAT") or "openai_chat").strip().lower(),
                parley_model=(e("PARLEY_MODEL") or "").strip(),
                openai_api_key=e("OPENAI_API_KEY") or None,
                openai_base_url=(e("OPENAI_BASE_URL") or cls.openai_base_url).strip(),
                openai_model=(e("OPENAI_MODEL") or "").strip(),
                max_iterations=_int("AGENT_MAX_ITERATIONS", 8), max_output_tokens=_int("AGENT_MAX_OUTPUT_TOKENS", 1000),
                timeout_seconds=_int("AGENT_REQUEST_TIMEOUT_SECONDS", 30), max_retries=_int("AGENT_MAX_RETRIES", 2),
                execution_mode=(e("EXECUTION_MODE") or "HYBRID_ALWAYS_LLM").strip().upper(),
                max_llm_calls_per_request=_int("AGENT_MAX_LLM_CALLS_PER_REQUEST", 10),
                max_recovery_attempts=_int("AGENT_MAX_RECOVERY_ATTEMPTS", 1),
                tool_choice=(e("AGENT_TOOL_CHOICE") or "auto").strip().lower())
        if s.provider not in PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, got '{s.provider}'")
        if s.execution_mode not in MODES:
            raise ValueError(f"EXECUTION_MODE must be one of {MODES}, got '{s.execution_mode}'")
        return s

    def describe(self) -> dict:
        """Safe to show anywhere: no secret values."""
        return {"provider": self.provider, "parley_key_set": bool(self.parley_api_key),
                "parley_base_url": self.parley_base_url, "parley_api_format": self.parley_api_format,
                "parley_model": self.parley_model or None, "openai_key_set": bool(self.openai_api_key),
                "openai_model": self.openai_model or None, "max_iterations": self.max_iterations,
                "max_output_tokens": self.max_output_tokens, "timeout_seconds": self.timeout_seconds,
                "execution_mode": self.execution_mode, "max_recovery_attempts": self.max_recovery_attempts,
                "tool_choice": self.tool_choice}
