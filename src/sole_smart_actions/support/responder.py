"""Customer-facing support responses (shared by the direct path, the deterministic fallbacks and the LLM agent).

Grounding checks on an LLM-written support answer (code, not prompt), before it reaches the customer:

* the cited FAQ ids must be records this turn's retrieval returned (eligible records only);
* every number in the reply (fees, amounts, days, phone digits ...) must appear in those records or in the customer's
  own message, otherwise the reply is replaced by the top record's text (no invented fees / timings / policies);
* a reply that asks for a PIN, password or one-time code is replaced;
* an empty or unusable reply is replaced.

Escalations are built from templates (never model text), record a sanitised knowledge gap and never claim a ticket.
"""

from __future__ import annotations

import re

from ..agent.locales import render
from ..agent.response_models import AgentResponse, ResponseType
from . import escalation
from .context import Resolution, context_from_question
from .service import ACTIONS_BY_CATEGORY, LookupResult, SupportHit, SupportService

UNSAFE_ASK = re.compile(r"\b(enter|share|send|tell|give|provide|type|confirm|reply with|what is|what's)\b[^.?!]{0,30}\b"
                        r"(pin|password|passcode|otp|one[- ]time (pass)?code|verification code)\b", re.I)
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _nums(text: str) -> set[str]:
    out = set()
    for m in NUM.findall(text or ""):
        v = m.replace(",", "").rstrip(".")
        try:
            out.add(f"{float(v):g}")
        except ValueError:
            pass
    return out


def lookup_trace(res: LookupResult) -> dict:
    d = res.to_dict()
    keep = ("original_query", "retrieval_query", "language", "normalization", "follow_up", "threshold", "top_k",
            "latency_ms", "decision", "reason", "kb_version", "mode", "withheld_match", "conflict", "category_filter",
            "direct", "hits", "candidates", "resolution", "retrieval_mode", "mode_note", "diagnostics")
    return {k: d.get(k) for k in keep}


def sources_payload(hits: list[SupportHit]) -> list[dict]:
    return [{"faq_id": h.faq_id, "question": h.question, "category": h.category, "status": h.status,
             "version": h.version, "demo_content": h.demo_content, "synthetic": h.synthetic, "similarity": h.score,
             "sources": [{k: s.get(k) for k in ("id", "title", "url", "section", "type") if s.get(k)} for s in h.sources]}
            for h in hits]


def _finish(conv, trace, question: str, response: AgentResponse) -> AgentResponse:
    conv.add_history("user", question)
    conv.add_history("assistant", response.message)
    conv.turns += 1
    trace.final_response_type = response.type.value
    trace.response_handling["navigation"] = response.ui_action
    return response


def answer_response(support: SupportService, *, conv, trace, lang: str, question: str, lookup: LookupResult,
                    hits: list[SupportHit], message: str, answer_source: str, gate_kind: str | None,
                    entities: dict | None, translation: str | None = None, notes: list[str] | None = None,
                    append_offer: bool = True, answer_info: dict | None = None) -> AgentResponse:
    top = hits[0]
    if answer_info is None:                       # LLM-composed (or cached) reply
        answer_info = {"answer_language": lang, "translation": translation,
                       "source_type": "llm_from_records", "source_type_label": "LLM answer grounded on the FAQ record(s)",
                       "status": top.status, "provenance": None}
    prepared = answer_source != "llm" and answer_source != "cache"
    offer = ACTIONS_BY_CATEGORY.get(top.category) if gate_kind == "instruction" else None
    if offer and append_offer and support.settings.cfg.get("offer_actions", True):
        message = f"{message.rstrip()} {render(f'support_offer_{offer}', lang)[0]}"
    ctx = support.support_context(lookup, entities, lang) or {}
    ctx.update(faq_ids=[h.faq_id for h in hits], offer=offer)
    conv.support_context = ctx
    demo = any(h.demo_content for h in hits)
    data = {"support": {"grounded": True, "answer_source": answer_source, "faq_ids": [h.faq_id for h in hits],
                        "sources": sources_payload(hits), "demo_content": demo,
                        "demo_label": "Unverified demonstration content" if demo else None,
                        "kb_version": lookup.kb_version, "mode": lookup.mode, "translation": translation,
                        "offer": offer, "answer_language": answer_info.get("answer_language"),
                        "prepared_answer": prepared}}
    trace.support = {**(trace.support or {}), "outcome": "grounded_answer", "answer_source": answer_source,
                     "faq_ids_used": [h.faq_id for h in hits], "demo_content": demo, "translation": translation,
                     "grounding_notes": notes or [], "offer": offer,
                     "answer": {"kind": "prepared_answer" if prepared else "llm_generated",
                                "language": answer_info.get("answer_language"),
                                "provenance": answer_info.get("source_type_label") or answer_info.get("source_type"),
                                "source_type": answer_info.get("source_type"), "status": answer_info.get("status"),
                                "provenance_note": answer_info.get("provenance"),
                                "prepared_unavailable": answer_info.get("prepared_unavailable"),
                                "retrieval_confidence": top.score, "faq_id": top.faq_id}}
    trace.localization.update(template_key=None, deterministic_template=answer_source != "llm",
                              llm_generated_text=answer_source == "llm")
    return _finish(conv, trace, question, AgentResponse(ResponseType.SUPPORT_ANSWER, message, lang,
                                                        conv.conversation_id, data=data))


def escalation_response(support: SupportService, *, conv, trace, lang: str, question: str, reason: str,
                        names: list[str] | None = None, lookup: LookupResult | None = None, llm_used: bool = False,
                        language_detected: str | None = None) -> AgentResponse:
    esc = escalation.build(reason, lang, support.contact_details(), question)
    gap = None
    try:
        best = lookup.candidates[0] if lookup and lookup.candidates else None
        gap = support.gaps.record(question, language=language_detected or lang, reason=reason,
                                  top_score=best.score if best else None, names=names,
                                  category=best.category if best and best.score >= support.threshold * 0.6 else None,
                                  related=[c.faq_id for c in (lookup.candidates[:3] if lookup else [])
                                           if c.score >= support.threshold * 0.6])
    except OSError as exc:                          # the answer must not fail because the gap log is unavailable
        trace.errors.append({"kind": "knowledge_gap_log", "detail": type(exc).__name__})
    support.count("escalated_after_llm" if llm_used else "escalated_no_llm")
    # The topic of THIS question replaces the older one (a later "what documents do I need?" refers to it); an
    # escalation without a topic clears the context, so an earlier answer is never carried forward by mistake.
    res = Resolution(**lookup.resolution) if lookup is not None and lookup.resolution else None
    conv.support_context = context_from_question(lookup.original_query if lookup is not None else question, res)         if lookup is not None else None
    data = {"support": {"grounded": False, "escalation": {k: v for k, v in esc.items() if k != "message"},
                        "kb_version": (lookup.kb_version if lookup else support.kb.snapshot.version),
                        "mode": support.mode, "knowledge_gap": gap}}
    if esc["choices"]:
        data["choices"] = esc["choices"]
    trace.support = {**(trace.support or {}), "outcome": "escalated", "escalation_reason": reason,
                     "contact_verified": esc["contact_verified"], "ticket_created": False, "knowledge_gap": gap}
    trace.localization.update(template_key=f"support_escalate_{reason}", deterministic_template=True)
    return _finish(conv, trace, question, AgentResponse(ResponseType.SUPPORT_ESCALATION, esc["message"], lang,
                                                        conv.conversation_id, data=data))


def deterministic_answer(support: SupportService, *, conv, trace, lang: str, question: str, lookup: LookupResult,
                         gate_kind: str | None, entities: dict | None, answer_source: str,
                         notes: list[str] | None = None) -> AgentResponse:
    """The top eligible record's own text (no LLM): direct answers, cache misses without a provider, fallbacks."""
    top = lookup.hits[0]
    info = support.prepared_answer(top, lang)
    text, translation = info["text"], info["translation"]
    if translation == "original_untranslated":
        preface = render("support_untranslated_preface", lang)[0]
        text = f"{preface} {text}".strip()
    return answer_response(support, conv=conv, trace=trace, lang=lang, question=question, lookup=lookup, hits=[top],
                           message=text, answer_source=answer_source, gate_kind=gate_kind, entities=entities,
                           translation=translation, notes=notes, answer_info=info)


def finalize_llm(support: SupportService, *, final, lookups: list[LookupResult], conv, trace, lang: str,
                 question: str, gate_kind: str | None, entities: dict | None, names: list[str] | None,
                 clean_text) -> AgentResponse:
    """Turn the model's respond() into a checked SUPPORT_ANSWER, or a template SUPPORT_ESCALATION."""
    usable = [lk for lk in lookups if lk.decision == "answer" and lk.hits]
    lk = usable[-1] if usable else lookups[-1]
    trace.support = {**(trace.support or {}), "lookups": [lookup_trace(x) for x in lookups]}
    if lk.decision == "escalate" or not usable:
        return escalation_response(support, conv=conv, trace=trace, lang=lang, question=question, reason=lk.reason,
                                   names=names, lookup=lk, llm_used=True)
    if final.escalate:
        # The model judged that the retrieved records do not answer the question: escalate (never guess).
        return escalation_response(support, conv=conv, trace=trace, lang=lang, question=question,
                                   reason="low_retrieval_confidence", names=names, lookup=lk, llm_used=True)
    eligible = {h.faq_id: h for x in usable for h in x.hits}
    cited = [eligible[i] for i in (final.support_faq_ids or []) if i in eligible]
    notes = []
    if final.support_faq_ids and len(cited) < len(final.support_faq_ids):
        notes.append("model cited FAQ ids that were not retrieved this turn (ignored)")
    hits = cited or [lk.hits[0]]
    message = clean_text(final.message or "")
    evidence = " ".join([question, *(f"{h.question} {h.answer} {' '.join(t.get('answer', '') for t in h.translations.values())}"
                                     for h in eligible.values())])
    unverified = sorted(_nums(message) - _nums(evidence))
    problem = None
    if not message.strip():
        problem = "empty reply"
    elif UNSAFE_ASK.search(message):
        problem = "reply asked for a PIN, password or code"
    elif unverified:
        problem = f"reply contained numbers not in the retrieved records ({', '.join(unverified[:5])})"
    if problem:
        trace.disagreements.append({"type": "support_grounding", "detail": problem})
        support.count("answered_with_llm")
        return deterministic_answer(support, conv=conv, trace=trace, lang=lang, question=question, lookup=lk,
                                    gate_kind=gate_kind, entities=entities, answer_source="record_text_after_check",
                                    notes=[*notes, f"LLM reply replaced: {problem}"])
    translation = None
    if lang != "en" and any(h.language == "en" for h in hits):
        has_verified = any((h.translations.get(lang) or {}).get("status") == "approved" and h.prepared_ok(lang)
                           for h in hits)
        has_prepared = any(h.prepared_ok(lang) for h in hits)
        translation = ("verified_translation" if has_verified else "llm_from_prepared_answer" if has_prepared
                       else "llm_translation_unverified")
        if not has_prepared and any(h.answer.strip()[:60] in message for h in hits):
            # The reply is the English record itself (not translated): say so in the customer's language.
            translation = "original_untranslated"
            message = f"{render('support_untranslated_preface', lang)[0]} {message}".strip()
    support.count("answered_with_llm")
    return answer_response(support, conv=conv, trace=trace, lang=lang, question=question, lookup=lk, hits=hits,
                           message=message, answer_source="llm", gate_kind=gate_kind, entities=entities,
                           translation=translation, notes=notes)
