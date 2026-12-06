"""Safe escalation to human Sole support.

Escalate when: no relevant FAQ, low retrieval similarity, the best match is not approved for customer use, relevant
records conflict, possible fraud, a missing / delayed payment that needs investigation, account access beyond the
published steps, or a request that needs data or functions the assistant does not have.

The message never invents account facts and never says a ticket was created: the prototype has no ticket system, so
``EscalationAdapter.create_ticket`` returns ``None`` and the response carries ``ticket_created: false``. A real Sole
integration (CRM / help desk) can implement the adapter later; only then may a message mention a reference number.
Contact details come only from an eligible knowledge-base record (see ``SupportService.contact_details``).
"""

from __future__ import annotations

import re

from ..agent.locales import render

INVESTIGATION = {"fraud", "missing_payment", "account_access"}
BALANCE_WORDS = re.compile(r"\b(balance|how much (money )?(do )?i have|ilavo e tiko)\b", re.I)
TRANSACTION_WORDS = re.compile(r"\b(transactions?|history|transfer|deposit|remittance|ria|payment|veisausaumi)\b", re.I)


class EscalationAdapter:
    """Integration point for Sole's customer support systems. Not connected in this prototype."""
    name = "none"

    def create_ticket(self, *, reason: str, language: str, sanitized_question: str | None) -> str | None:
        return None


def contact_sentence(contact: dict | None, lang: str) -> tuple[str, bool]:
    """(sentence, verified). Verified = taken from an eligible knowledge-base record."""
    if contact and (contact.get("emails") or contact.get("phones")):
        details = " / ".join([*contact.get("emails", []), *contact.get("phones", [])])
        return render("support_contact_verified", lang, details=details)[0], True
    return render("support_contact_generic", lang)[0], False


def build(reason: str, lang: str, contact: dict | None, question: str = "",
          adapter: EscalationAdapter | None = None, sanitized_question: str | None = None) -> dict:
    sentence, verified = contact_sentence(contact, lang)
    key = f"support_escalate_{reason}"
    try:
        message = render(key, lang, contact=sentence)[0]
    except KeyError:
        message = render("support_escalate_no_relevant_faq", lang, contact=sentence)[0]
    ticket = (adapter or EscalationAdapter()).create_ticket(reason=reason, language=lang,
                                                            sanitized_question=sanitized_question)
    choices = []
    # Offer what the assistant CAN do with the customer's own data (never an investigation result).
    if reason == "missing_payment" or (reason in ("no_relevant_faq", "low_retrieval_confidence")
                                       and TRANSACTION_WORDS.search(question or "")):
        choices.append({"label": render("support_choice_transactions", lang)[0]})
    if reason in ("no_relevant_faq", "low_retrieval_confidence", "best_match_not_approved") and BALANCE_WORDS.search(question or ""):
        choices.append({"label": render("support_choice_balance", lang)[0]})
    return {"message": " ".join(message.split()), "reason": reason, "contact_verified": verified,
            "contact_source_faq": (contact or {}).get("faq_id") if verified else None,
            "contact_demo_content": bool(verified and (contact or {}).get("demo_content")),
            "investigation": reason in INVESTIGATION, "ticket_created": ticket is not None, "ticket_reference": ticket,
            "handoff": "contact_sole_support", "choices": choices}
