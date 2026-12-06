"""Authentication for /api/v1. The customer identity ALWAYS comes from verified authentication, never from a request
body or a browser-supplied customer id.

* ``mock`` (local development only): ``Authorization: Bearer mock:<CUSTOMER_ID>`` for an explicitly configured
  synthetic customer (SMART_ACTIONS_MOCK_CUSTOMERS). Refused by configuration when SMART_ACTIONS_ENV=production.
* ``jwt`` (integration): a signed token issued by Sole (or its identity provider), verified for signature (asymmetric
  key from a PEM file or a JWKS URL), issuer, audience, expiry / not-before and the required scope. The customer id is
  read from a configurable claim. Sole's real token format is NOT known: these settings must be supplied by Sole, and
  without them every request is refused (fail closed).

A shared API key alone is never accepted as proof of an individual customer's identity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import IntegrationSettings

CUSTOMER_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


class AuthError(Exception):
    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


@dataclass(frozen=True)
class Principal:
    customer_id: str
    subject: str
    auth_mode: str
    scopes: tuple = field(default_factory=tuple)


def _bearer(header: str | None) -> str:
    if not header or not header.lower().startswith("bearer "):
        raise AuthError("UNAUTHENTICATED", "Authentication is required.", 401)
    token = header[7:].strip()
    if not token or len(token) > 8192:
        raise AuthError("UNAUTHENTICATED", "Authentication is required.", 401)
    return token


class MockAuthenticator:
    mode = "mock"

    def __init__(self, settings: IntegrationSettings, known_customers: set[str]):
        if settings.production:
            raise AuthError("AUTH_MISCONFIGURED", "Mock authentication is not allowed in production.", 503)
        self.allowed = {c for c in settings.mock_customers if c in known_customers}

    def ready(self) -> tuple[bool, str]:
        return bool(self.allowed), "mock authentication (synthetic customers, local development only)"

    def authenticate(self, authorization: str | None) -> Principal:
        token = _bearer(authorization)
        if not token.startswith("mock:"):
            raise AuthError("UNAUTHENTICATED", "Mock authentication expects 'Bearer mock:<customer id>'.", 401)
        cid = token[5:]
        if cid not in self.allowed:
            raise AuthError("FORBIDDEN", "This synthetic customer is not enabled.", 403)
        return Principal(cid, f"mock:{cid}", "mock", ("smart_actions",))


class JwtAuthenticator:
    mode = "jwt"

    def __init__(self, settings: IntegrationSettings):
        self.s = settings
        self._key = None
        self._jwks = None
        self.problem = None
        if not settings.jwt_configured():
            self.problem = ("JWT mode needs SMART_ACTIONS_JWT_ISSUER, SMART_ACTIONS_JWT_AUDIENCE and a public key "
                            "(SMART_ACTIONS_JWT_PUBLIC_KEY_FILE or SMART_ACTIONS_JWT_JWKS_URL)")
            return
        try:
            import jwt  # PyJWT
            if settings.jwt_public_key_file:
                with open(settings.jwt_public_key_file, encoding="utf-8") as f:
                    self._key = f.read()
            else:
                self._jwks = jwt.PyJWKClient(settings.jwt_jwks_url, cache_keys=True, lifespan=300, timeout=5)
        except Exception as exc:                      # noqa: BLE001 - reported as not ready (fail closed)
            self.problem = f"JWT key could not be loaded ({type(exc).__name__})"

    def ready(self) -> tuple[bool, str]:
        return (self.problem is None, self.problem or "JWT verification configured")

    def authenticate(self, authorization: str | None) -> Principal:
        if self.problem:
            raise AuthError("AUTH_UNAVAILABLE", "Authentication is not configured on this service.", 503)
        import jwt
        token = _bearer(authorization)
        try:
            key = self._key if self._key is not None else self._jwks.get_signing_key_from_jwt(token).key
            claims = jwt.decode(token, key, algorithms=self.s.jwt_algorithms, audience=self.s.jwt_audience,
                                issuer=self.s.jwt_issuer, leeway=self.s.jwt_leeway_seconds,
                                options={"require": ["exp", "iss", "aud", "sub"]})
        except jwt.ExpiredSignatureError:
            raise AuthError("TOKEN_EXPIRED", "The authentication token has expired.", 401) from None
        except jwt.PyJWKClientError:
            raise AuthError("AUTH_UNAVAILABLE", "The signing keys could not be retrieved.", 503) from None
        except jwt.InvalidTokenError:
            raise AuthError("UNAUTHENTICATED", "The authentication token is not valid.", 401) from None
        scopes = tuple(str(claims.get("scope") or "").split()) + tuple(claims.get("scp") or ())
        if self.s.jwt_required_scope and self.s.jwt_required_scope not in scopes:
            raise AuthError("FORBIDDEN", "The token does not grant access to Smart Actions.", 403)
        cid = claims.get(self.s.jwt_customer_claim)
        if not isinstance(cid, str) or not CUSTOMER_ID.match(cid):
            raise AuthError("FORBIDDEN", "The token does not identify a customer.", 403)
        return Principal(cid, str(claims["sub"]), "jwt", scopes)


def build_authenticator(settings: IntegrationSettings, known_customers: set[str]):
    return MockAuthenticator(settings, known_customers) if settings.auth_mode == "mock" else JwtAuthenticator(settings)
