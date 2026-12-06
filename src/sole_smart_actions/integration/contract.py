"""External /api/v1 contract (typed; documented in OpenAPI and docs/integration/SOLE_SMART_ACTIONS_API.md).

Money is always a decimal STRING with two decimals ("50.00") plus a currency code; timestamps are ISO 8601 UTC. The
frontend chooses a component from ``response_type`` and reads figures from ``data`` (never from ``message``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

API_VERSION = "v1"

Status = Literal["completed", "clarification_required", "draft_ready", "planning", "error"]
ResponseTypeV1 = Literal[
    "message", "clarification", "unsupported", "error",
    "available_balance", "bucket_balances", "savings_buckets", "transaction_history", "transaction_summary",
    "payment_impact", "insufficient_funds",
    "recipient_selection", "source_bucket_selection", "destination_bucket_selection", "recipient_bucket_selection",
    "funding_bucket_selection", "biller_selection", "bucket_category_selection", "similar_buckets",
    "transfer_draft", "bill_payment_draft", "bucket_transfer_draft", "consolidated_payment_draft",
    "bucket_creation_draft", "budget_allocation_draft",
    "budget_plan", "support_answer", "support_escalation", "navigation"]
RESPONSE_TYPES_V1 = list(ResponseTypeV1.__args__)                      # type: ignore[attr-defined]
ActionType = Literal[
    "select_recipient", "reject_recipients", "select_source_bucket", "select_destination_bucket", "select_biller",
    "select_option", "select_bucket_category", "select_existing_bucket", "create_new_bucket",
    "update_budget_allocation", "add_budget_line", "remove_budget_line", "select_budget_bucket", "set_savings_goal",
    "setup_budget_buckets", "fund_budget", "cancel_pending_operation"]
ACTION_TYPES = list(ActionType.__args__)                                # type: ignore[attr-defined]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- requests
class SessionCreate(Strict):
    preferred_language: Literal["auto", "en", "fj"] = "auto"
    channel: str = Field("sole-pwa", max_length=40, pattern=r"^[A-Za-z0-9_.-]+$")


class ChatRequest(Strict):
    session_id: str = Field(..., max_length=64)
    request_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$",
                            description="Client-generated unique id; resending the same id returns the same response")
    message: str = Field(..., min_length=1, max_length=2000)
    language: Literal["auto", "en", "fj", "mixed"] = "auto"
    input_method: Literal["text", "speech"] = "text"

    @field_validator("message")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("message must not be empty")
        return v


class InteractionRequest(Strict):
    session_id: str = Field(..., max_length=64)
    request_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")
    interaction_id: str = Field(..., max_length=64)
    action: ActionType
    data: dict[str, Any] = Field(default_factory=dict, description="e.g. {\"option_id\": \"CON-102\"}; amounts as "
                                 "decimal strings. Validated against the options the backend offered.")

    @field_validator("data")
    @classmethod
    def small(cls, v):
        if len(v) > 8 or any(len(str(x)) > 80 for x in v.values()):
            raise ValueError("data is too large")
        return v


# ---------------------------------------------------------------- responses
class Presentation(BaseModel):
    background_class: str
    icon_class: str
    fallback: bool = False


class Option(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    label: str
    description: str | None = None
    presentation: Presentation | None = None


class Action(BaseModel):
    type: ActionType
    interaction_id: str
    expires_at: str
    option_ids: list[str] | None = None
    fields: dict[str, str] | None = Field(None, description="Inputs this action accepts in data (name -> type)")


class AuthorizationRequirement(BaseModel):
    type: Literal["sole_native_confirmation"] = "sole_native_confirmation"
    confirmation_required: bool = True
    pin_required: bool
    note: str = ("Smart Actions never executes, confirms or accepts a PIN. Sole's own application confirms, "
                 "authorises and executes; in production the draft must be created / validated by the Sole backend.")


class ResponseData(BaseModel):
    """Structured, authoritative backend values. Which fields are present depends on response_type."""
    model_config = ConfigDict(extra="allow")
    options: list[Option] | None = None
    draft: dict[str, Any] | None = None
    buckets: list[dict[str, Any]] | None = None
    balance: dict[str, Any] | None = None
    transactions: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    budget: dict[str, Any] | None = None
    support: dict[str, Any] | None = None


class Envelope(BaseModel):
    api_version: Literal["v1"] = "v1"
    request_id: str
    session_id: str
    status: Status
    response_type: ResponseTypeV1
    language: str
    message: str
    data: ResponseData
    actions: list[Action]
    requires_confirmation: bool
    authorization: AuthorizationRequirement | None = None
    created_at: str
    diagnostics: dict[str, Any] | None = Field(None, description="Development / evaluation only; never in production")


class SessionResponse(BaseModel):
    session_id: str
    status: Literal["active"]
    preferred_language: str
    channel: str
    created_at: str
    expires_at: str


class SessionEnded(BaseModel):
    session_id: str
    status: Literal["ended"]
    cancelled_drafts: int
    note: str = "Completed transactions are not affected."


class Transcription(BaseModel):
    request_id: str
    text: str
    detected_language: str | None = None
    duration_ms: int | None = None
    confidence: float | None = Field(None, description="Only when the recogniser provides a meaningful score")
    empty: bool = False


class ErrorBody(BaseModel):
    code: str
    message: str
    retryable: bool = False


class ErrorResponse(BaseModel):
    request_id: str | None = None
    error: ErrorBody


class Health(BaseModel):
    status: Literal["healthy"]
    service: str
    api_version: str


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    api_version: str
    checks: dict[str, dict[str, Any]]


ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Invalid request"},
    401: {"model": ErrorResponse, "description": "Missing or invalid authentication"},
    403: {"model": ErrorResponse, "description": "Not permitted"},
    404: {"model": ErrorResponse, "description": "Session / interaction not found (or another customer's)"},
    409: {"model": ErrorResponse, "description": "Conflict: duplicate request_id, used / stale interaction, busy session"},
    410: {"model": ErrorResponse, "description": "Expired session or interaction"},
    422: {"model": ErrorResponse, "description": "Validation error"},
    429: {"model": ErrorResponse, "description": "Rate limited"},
    502: {"model": ErrorResponse, "description": "LLM provider or backend failure"},
    503: {"model": ErrorResponse, "description": "Service or dependency unavailable"},
    504: {"model": ErrorResponse, "description": "Timed out"},
}
