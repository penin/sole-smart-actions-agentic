"""Integration settings from the environment (names documented in .env.example and docs/integration).

Safety rules enforced at load time (fail closed):
* mock authentication can never be enabled when SMART_ACTIONS_ENV=production;
* the mock Sole backend is reported NOT ready in production (there is no production backend adapter yet);
* JWT mode without issuer / audience / key configuration is not ready (requests are refused, never let through).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


class ConfigError(ValueError):
    pass


def _env(name: str, default: str | None = None, *fallbacks: str) -> str | None:
    for n in (name, *fallbacks):
        v = os.environ.get(n)
        if v not in (None, ""):
            return v.strip()
    return default


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        raise ConfigError(f"{name} must be an integer") from None


def _bool(name: str, default: bool) -> bool:
    return str(_env(name, "true" if default else "false")).lower() in ("1", "true", "yes", "on")


def _list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in (_env(name, default) or "").split(",") if x.strip()]


@dataclass
class IntegrationSettings:
    env: str = "development"                       # development | test | production
    host: str = "127.0.0.1"
    port: int = 8000
    backend_mode: str = "mock"                     # mock (synthetic data) | sole (not implemented: fails readiness)
    auth_mode: str = "mock"                        # mock (synthetic customers, local only) | jwt
    diagnostics_enabled: bool = True               # technical diagnostics in API responses (never in production)
    docs_enabled: bool = True                      # Swagger UI / OpenAPI at /docs (off in production unless set)
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    session_ttl_seconds: int = 1800
    interaction_ttl_seconds: int = 600
    max_message_chars: int = 500
    max_turns_per_session: int = 100
    requests_per_minute: int = 30                  # per authenticated customer (all sessions together)
    max_concurrent_per_customer: int = 2
    max_sessions_per_customer: int = 5
    request_timeout_seconds: int = 45
    session_lock_wait_seconds: float = 2.0
    request_cache_size: int = 50                   # remembered request_ids per session (deduplication)
    mock_customers: list[str] = field(default_factory=lambda: ["CUST-001", "CUST-002", "CUST-003", "CUST-004",
                                                                "CUST-005"])
    # JWT (integration mode): Sole must supply these (docs/integration/SOLE_SMART_ACTIONS_API.md, "Authentication")
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    jwt_algorithms: list[str] = field(default_factory=lambda: ["RS256"])
    jwt_public_key_file: str | None = None
    jwt_jwks_url: str | None = None
    jwt_customer_claim: str = "sole_customer_id"
    jwt_required_scope: str | None = "smart_actions"
    jwt_leeway_seconds: int = 30

    @classmethod
    def from_env(cls) -> "IntegrationSettings":
        s = cls(
            # Independent of the demo's APP_ENV (which only hides demo debug output): production deployments of the
            # integration API must set SMART_ACTIONS_ENV=production explicitly.
            env=(_env("SMART_ACTIONS_ENV") or "development").lower(),
            host=_env("SMART_ACTIONS_HOST", "127.0.0.1"),
            port=_int("SMART_ACTIONS_PORT", 8000),
            backend_mode=(_env("SOLE_BACKEND_MODE", "mock") or "mock").lower(),
            auth_mode=(_env("SMART_ACTIONS_AUTH_MODE", "mock") or "mock").lower(),
            session_ttl_seconds=_int("SMART_ACTIONS_SESSION_TTL_SECONDS", 1800),
            interaction_ttl_seconds=_int("SMART_ACTIONS_INTERACTION_TTL_SECONDS", 600),
            max_message_chars=_int("SMART_ACTIONS_MAX_MESSAGE_CHARS", 500),
            max_turns_per_session=_int("SMART_ACTIONS_MAX_TURNS_PER_SESSION", 100),
            requests_per_minute=_int("SMART_ACTIONS_REQUESTS_PER_MINUTE", 30),
            max_concurrent_per_customer=_int("SMART_ACTIONS_MAX_CONCURRENT_PER_CUSTOMER", 2),
            max_sessions_per_customer=_int("SMART_ACTIONS_MAX_SESSIONS_PER_CUSTOMER", 5),
            request_timeout_seconds=_int("SMART_ACTIONS_REQUEST_TIMEOUT_SECONDS", 45),
            mock_customers=_list("SMART_ACTIONS_MOCK_CUSTOMERS", "CUST-001,CUST-002,CUST-003,CUST-004,CUST-005"),
            cors_origins=_list("SMART_ACTIONS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"),
            jwt_issuer=_env("SMART_ACTIONS_JWT_ISSUER"),
            jwt_audience=_env("SMART_ACTIONS_JWT_AUDIENCE"),
            jwt_algorithms=_list("SMART_ACTIONS_JWT_ALGORITHMS", "RS256"),
            jwt_public_key_file=_env("SMART_ACTIONS_JWT_PUBLIC_KEY_FILE"),
            jwt_jwks_url=_env("SMART_ACTIONS_JWT_JWKS_URL"),
            jwt_customer_claim=_env("SMART_ACTIONS_JWT_CUSTOMER_CLAIM", "sole_customer_id"),
            jwt_required_scope=_env("SMART_ACTIONS_JWT_REQUIRED_SCOPE", "smart_actions"),
            jwt_leeway_seconds=_int("SMART_ACTIONS_JWT_LEEWAY_SECONDS", 30),
        )
        prod = s.env == "production"
        s.diagnostics_enabled = _bool("SMART_ACTIONS_DIAGNOSTICS_ENABLED", not prod) and not prod
        s.docs_enabled = _bool("SMART_ACTIONS_DOCS_ENABLED", not prod)
        s.validate()
        return s

    @property
    def production(self) -> bool:
        return self.env == "production"

    def validate(self) -> None:
        if self.auth_mode not in ("mock", "jwt"):
            raise ConfigError("SMART_ACTIONS_AUTH_MODE must be 'mock' or 'jwt'")
        if self.backend_mode not in ("mock", "sole"):
            raise ConfigError("SOLE_BACKEND_MODE must be 'mock' or 'sole'")
        if self.production and self.auth_mode == "mock":
            raise ConfigError("Mock authentication cannot be enabled when SMART_ACTIONS_ENV=production")
        if any(a.lower() == "none" or a.upper().startswith("HS") for a in self.jwt_algorithms):
            # Shared-secret (HS*) tokens would let any holder of the secret mint customer identities; 'none' is
            # unsigned. Only asymmetric algorithms (RS*, PS*, ES*) are accepted (decision to confirm with Sole).
            raise ConfigError("SMART_ACTIONS_JWT_ALGORITHMS must be asymmetric (e.g. RS256 / ES256)")

    def jwt_configured(self) -> bool:
        return bool(self.jwt_issuer and self.jwt_audience and (self.jwt_public_key_file or self.jwt_jwks_url))

    def mock_execution_allowed(self) -> bool:
        """The demo's simulated confirmation / PIN / execution endpoints (never part of /api/v1)."""
        return self.backend_mode == "mock" and self.auth_mode == "mock" and not self.production

    def public(self) -> dict:
        return {"environment": self.env, "backend_mode": self.backend_mode, "auth_mode": self.auth_mode,
                "diagnostics_enabled": self.diagnostics_enabled}
