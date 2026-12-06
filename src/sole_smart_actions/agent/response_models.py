"""The one response contract shared by the agent and the deterministic fast path.

Financial data in a response (draft details, balances, transactions) always comes from the backend, never from
model-generated text. ``ui_action`` is chosen from an allowlist; responses never carry code or URLs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class ResponseType(str, Enum):
    MESSAGE = "MESSAGE"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    CONTACT_SELECTION_REQUIRED = "CONTACT_SELECTION_REQUIRED"
    NAVIGATE_TO_TRANSFER_CONFIRMATION = "NAVIGATE_TO_TRANSFER_CONFIRMATION"
    NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION = "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION"
    SHOW_TRANSACTIONS = "SHOW_TRANSACTIONS"
    SHOW_BALANCE = "SHOW_BALANCE"
    UNSUPPORTED_REQUEST = "UNSUPPORTED_REQUEST"
    SUPPORT_ANSWER = "SUPPORT_ANSWER"              # grounded answer from the FAQ knowledge base (with sources)
    SUPPORT_ESCALATION = "SUPPORT_ESCALATION"      # no reliable answer / investigation needed: hand over to Sole support
    SHOW_BUCKETS = "SHOW_BUCKETS"                  # bucket balances (cards with backend presentation metadata)
    BUCKET_SELECTION_REQUIRED = "BUCKET_SELECTION_REQUIRED"                    # choose a source bucket
    RECIPIENT_BUCKET_SELECTION_REQUIRED = "RECIPIENT_BUCKET_SELECTION_REQUIRED"  # choose the recipient's bucket
    SHOW_SAVINGS_PROGRESS = "SHOW_SAVINGS_PROGRESS"
    NAVIGATE_TO_BUCKET_TRANSFER_CONFIRMATION = "NAVIGATE_TO_BUCKET_TRANSFER_CONFIRMATION"
    NAVIGATE_TO_CONSOLIDATED_PAYMENT_CONFIRMATION = "NAVIGATE_TO_CONSOLIDATED_PAYMENT_CONFIRMATION"
    INSUFFICIENT_ELIGIBLE_FUNDS = "INSUFFICIENT_ELIGIBLE_FUNDS"
    BUDGET_PLAN_PREVIEW = "BUDGET_PLAN_PREVIEW"                                # planning figures (no money moves)
    BUCKET_CATEGORY_SELECTION_REQUIRED = "BUCKET_CATEGORY_SELECTION_REQUIRED"  # several taxonomy categories fit
    SIMILAR_BUCKETS_FOUND = "SIMILAR_BUCKETS_FOUND"                            # reuse an existing bucket or create anyway
    NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION = "NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION"
    NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION = "NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION"
    ERROR = "ERROR"


# Allowlisted UI actions, derived from the response type (the model cannot choose arbitrary actions).
UI_ACTIONS = {
    ResponseType.CONTACT_SELECTION_REQUIRED: "SHOW_CONTACT_PICKER",
    ResponseType.NAVIGATE_TO_TRANSFER_CONFIRMATION: "OPEN_TRANSFER_CONFIRMATION",
    ResponseType.NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION: "OPEN_BILL_PAYMENT_CONFIRMATION",
    ResponseType.SHOW_TRANSACTIONS: "SHOW_TRANSACTION_LIST",
    ResponseType.SHOW_BALANCE: "SHOW_BALANCE_CARD",
    ResponseType.SUPPORT_ANSWER: "SHOW_SUPPORT_ANSWER",
    ResponseType.SUPPORT_ESCALATION: "SHOW_SUPPORT_ESCALATION",
    ResponseType.SHOW_BUCKETS: "SHOW_BUCKET_LIST",
    ResponseType.BUCKET_SELECTION_REQUIRED: "SHOW_SOURCE_BUCKET_PICKER",
    ResponseType.RECIPIENT_BUCKET_SELECTION_REQUIRED: "SHOW_RECIPIENT_BUCKET_PICKER",
    ResponseType.SHOW_SAVINGS_PROGRESS: "SHOW_SAVINGS_PROGRESS",
    ResponseType.NAVIGATE_TO_BUCKET_TRANSFER_CONFIRMATION: "OPEN_BUCKET_TRANSFER_CONFIRMATION",
    ResponseType.NAVIGATE_TO_CONSOLIDATED_PAYMENT_CONFIRMATION: "OPEN_CONSOLIDATED_PAYMENT_CONFIRMATION",
    ResponseType.INSUFFICIENT_ELIGIBLE_FUNDS: "SHOW_INSUFFICIENT_FUNDS",
    ResponseType.BUDGET_PLAN_PREVIEW: "SHOW_BUDGET_PLAN",
    ResponseType.BUCKET_CATEGORY_SELECTION_REQUIRED: "SHOW_CATEGORY_PICKER",
    ResponseType.SIMILAR_BUCKETS_FOUND: "SHOW_SIMILAR_BUCKETS",
    ResponseType.NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION: "OPEN_BUCKET_CREATION_CONFIRMATION",
    ResponseType.NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION: "OPEN_BUDGET_SETUP_CONFIRMATION",
}
NAVIGATE_TYPES = {"NAVIGATE_TO_TRANSFER_CONFIRMATION": "transfer", "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION": "bill_payment",
                  "NAVIGATE_TO_BUCKET_TRANSFER_CONFIRMATION": "internal_transfer",
                  "NAVIGATE_TO_CONSOLIDATED_PAYMENT_CONFIRMATION": "composite",
                  "NAVIGATE_TO_BUCKET_CREATION_CONFIRMATION": "bucket_setup",
                  "NAVIGATE_TO_BUDGET_SETUP_CONFIRMATION": "bucket_setup"}
# Screens a predictive-only navigation may open (Assignment 1 behaviour).
SCREENS = {"TRANSFER_MONEY": "transfer", "CHECK_BALANCE": "balance", "VIEW_TRANSACTIONS": "transactions",
           "WITHDRAW_MONEY": "withdraw", "BILL_PAY": "bill_payment", "HELP_SUPPORT": "help",
           "MANAGE_CONTACTS": "contacts", "VIEW_GROUP": "groups", "CHECK_SPENDING": "spending"}


@dataclass
class AgentResponse:
    type: ResponseType
    message: str
    language: str
    conversation_id: str
    draft_id: str | None = None
    data: dict = field(default_factory=dict)
    ui_action: str | None = None
    screen: str | None = None            # PREDICTIVE_ONLY navigation target (allowlisted)

    def __post_init__(self):
        self.type = ResponseType(self.type)
        if self.ui_action is None:
            self.ui_action = UI_ACTIONS.get(self.type)
        if self.screen is not None and self.screen not in SCREENS.values():
            raise ValueError(f"screen '{self.screen}' is not allowlisted")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = self.type.value
        return d
