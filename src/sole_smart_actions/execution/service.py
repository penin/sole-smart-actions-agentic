"""Request handling: language routing -> classifier -> execution routing -> fast path, predictive navigation or agent.

Four modes (``EXECUTION_MODE`` or per request):

* ``PREDICTIVE_ONLY``       classifier + Assignment 1 style navigation; no LLM.
* ``LLM_ONLY``              the agent without classifier hints (the classifier is not run).
* ``HYBRID_ALWAYS_LLM``     classifier hints + the agent on every message (default).
* ``HYBRID_SELECTIVE_LLM``  classifier + a conservative deterministic fast path for simple read-only enquiries,
                            otherwise the agent (rules in ``config/execution_policy.yaml``).

All paths share the mock Sole services and the ``AgentResponse`` contract, and every request returns a trace.

Multilingual (English, iTaukei, mixed): one shared pipeline. Per message: rule-based language detection (with the
customer's contact names masked) -> classifier for that language (TF-IDF for English, Goldfish for iTaukei/mixed) ->
deterministic entities (amounts incl. iTaukei numerals, recipient, biller, dates, counts) -> the same agent, tools,
backend and confirmation flow. Response language: English for English, iTaukei for iTaukei and mixed; short or
ambiguous replies keep the conversation's language; a clear switch changes it (see multilingual.router).
"""

from __future__ import annotations

import re
import threading
import time
import uuid

import yaml

from ..agent.conversation import ConversationStore
from ..agent.locales import render
from ..agent.orchestrator import AgentOrchestrator
from ..agent.providers import LLMProvider, ProviderError, make_provider
from ..agent.response_models import SCREENS, AgentResponse, ResponseType
from ..agent.settings import MODES, Settings
from ..agent.tools import build_registry
from ..config import resolve
from ..mock_sole import CustomerContext, MockSoleBank, SoleError
from ..monitoring import Trace, load_pricing
from ..multilingual.entities import extract_entities

WORD = re.compile(r"[a-z']+")


def load_policy() -> dict:
    return yaml.safe_load(resolve("config/execution_policy.yaml").read_text(encoding="utf-8"))


class SoleAssistant:
    def __init__(self, settings: Settings | None = None, *, provider: LLMProvider | None = None,
                 bank: MockSoleBank | None = None, ml_router=None, policy: dict | None = None):
        self.settings = settings or Settings.from_env()
        self.policy = policy or load_policy()
        self.bank = bank or MockSoleBank()
        self.store = ConversationStore()
        self.registry = build_registry()
        self.pricing = load_pricing()
        self.provider_error: str | None = None
        if provider is None:
            try:
                provider = make_provider(self.settings)
            except ProviderError as exc:        # missing configuration: the app still runs; agent paths report it
                self.provider_error = exc.message
        self.provider = provider
        self._ml_router = ml_router
        self._lock = threading.Lock()
        self.orchestrator = AgentOrchestrator(provider, self.registry, self.bank,
                                              max_iterations=self.settings.max_iterations,
                                              max_llm_calls=self.settings.max_llm_calls_per_request,
                                              max_output_tokens=self.settings.max_output_tokens,
                                              pricing=self.pricing,
                                              max_recovery_attempts=self.settings.max_recovery_attempts,
                                              tool_choice=self.settings.tool_choice,
                                              template_languages=self.policy.get("deterministic_template_languages",
                                                                                 ["fj"])) if provider else None

    @property
    def ml_router(self):
        if self._ml_router is None:
            with self._lock:
                if self._ml_router is None:
                    from ..multilingual.router import MultilingualRouter
                    self._ml_router = MultilingualRouter()
        if self.orchestrator is not None and self.orchestrator.language_detector is None:
            self.orchestrator.language_detector = self._ml_router.detector
        return self._ml_router

    def describe(self) -> dict:
        return {"settings": self.settings.describe(), "provider": self.provider.describe() if self.provider else None,
                "provider_error": self.provider_error, "modes": list(MODES), "default_mode": self.settings.execution_mode,
                "business_date": self.bank.today.isoformat(), "customers": self.bank.customers()}

    def reset(self) -> None:
        self.bank.reset()
        self.store.reset()

    # ------------------------------------------------------------------ main entry point
    def handle(self, customer_id: str, text: str, *, conversation_id: str | None = None, mode: str | None = None,
               language: str = "auto", preferred_language: str | None = None, selection: dict | None = None,
               session_id: str = "session", input_meta: dict | None = None) -> dict:
        mode = (mode or self.settings.execution_mode).upper()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        ctx = CustomerContext(customer_id, session_id)
        self.bank.profile(ctx)                                # raises if the customer is unknown
        conv, is_new = self.store.get_or_create(customer_id, conversation_id, preferred_language)
        trace = Trace(request_id=f"REQ-{uuid.uuid4().hex[:10]}", original_input=text, mode=mode)
        trace.provider = self.provider.describe() if self.provider else {"error": self.provider_error}
        # Typed or voice: a voice command is the customer's reviewed text, processed exactly like typed text.
        trace.input = {"method": "typed", **(input_meta or {}), "submitted_text": text}
        if trace.input.get("method") == "voice" and trace.input.get("edited") is None and trace.input.get("raw_transcript"):
            trace.input["edited"] = trace.input["raw_transcript"].strip() != text.strip()
        pref = preferred_language or conv.preferred_language
        names = self._contact_names(customer_id)

        # 1-2. language routing and the advisory classifier (not run in LLM_ONLY)
        pred = None
        t0 = time.perf_counter()
        det = self.ml_router.detector.detect(text, names)
        trace.language_ms = det.latency_ms
        if mode == "LLM_ONLY":
            route, response_language, switch = self._llm_only_language(det, language, pref)
            trace.language = {"route": route, "input_language": det.input_language if language == "auto" else language,
                              "source": "manual" if language != "auto" else "automatic", "classifier_run": False}
        else:
            pred = self.ml_router.predict(text, language=language, preferred_language=pref, names=names).to_dict()
            if pred["routing_action"] == "CLARIFY_LANGUAGE" and mode != "PREDICTIVE_ONLY":
                default = self.policy.get("uncertain_language_default", "en")
                trace.notes.append(f"language uncertain at the start of a conversation; continuing in '{default}'")
                pred = self.ml_router.predict(text, language=default, names=names).to_dict()
                pred["input_language"], pred["input_language_source"] = "undetermined", "default_language"
            route = pred["language_route"]
            response_language = pred["response_language"] or self.policy.get("uncertain_language_default", "en")
            switch = {"detected": pred["language_switch_detected"], "applied": pred["language_switch_applied"]}
            trace.language = {"route": route, "input_language": pred["input_language"],
                              "source": pred["input_language_source"], "classifier_run": pred["model"] is not None}
            if pred["model"]:
                trace.classifier = {k: pred[k] for k in ("model", "model_name", "intent", "confidence",
                                                         "confidence_type", "top_predictions", "routing_action")}
                trace.classifier["latency_ms"] = pred["latency_breakdown"]
        trace.classifier_ms = (time.perf_counter() - t0) * 1000 - det.latency_ms
        trace.language.update({"detected_language": det.language, "certainty": det.certainty,
                               "evidence_count": det.evidence_count, "method": det.method, "evidence": det.reason,
                               "fijian_words": list(dict.fromkeys(det.fijian_markers_found + det.weak_fijian)),
                               "english_words": list(dict.fromkeys(det.english_markers_found + det.weak_english)),
                               "ignored_names_and_terms": list(dict.fromkeys(det.neutral)),
                               "previous_response_language": conv.preferred_language,
                               "switch": switch, "response_language": response_language,
                               "follow_up": self._is_follow_up(conv, text)})
        from ..multilingual.numbers import is_amount_only
        if pref and response_language != pref and conv.active() and is_amount_only(text):
            # "Lima na dola" / "Fifty" answering "how much?": an amount is not a language switch.
            trace.notes.append(f"amount-only reply in an active task: response language kept as '{pref}'")
            response_language = pref
            trace.language["switch"] = {"detected": True, "applied": False}
        conv.preferred_language = response_language            # follows clear switches; kept for short replies
        trace.language["response_language"] = response_language

        # 2b. deterministic entities (advisory; the backend validates everything)
        t1 = time.perf_counter()
        ents = extract_entities(text, today=self.bank.today,
                                pending_amount_question=conv.awaiting == "amount" or conv.intent == "TRANSFER_MONEY"
                                or bool(conv.contact_candidates or conv.selected_contact))
        trace.entities = {**ents.to_dict(), "latency_ms": round((time.perf_counter() - t1) * 1000, 3)}
        trace.localization["normalization_used"] = any(m["source"] != "digits" for m in ents.mentions
                                                       if m["kind"] in ("money", "bare", "count"))

        # 3. execution routing
        if mode == "PREDICTIVE_ONLY":
            trace.path, trace.routing_reason = "predictive", "mode PREDICTIVE_ONLY: classification + navigation, no LLM"
            response = self._predictive(pred, conv, ctx, response_language, trace)
        else:
            eligible, reason = (self._fast_path_check(pred, conv, text, route) if mode == "HYBRID_SELECTIVE_LLM"
                                else (False, f"mode {mode}: agent handles every message"))
            trace.fast_path = {"eligible": eligible, "reason": reason}
            if eligible:
                trace.path, trace.routing_reason = "fast_path", reason
                response = self._fast_path(pred, conv, ctx, response_language, trace)
            else:
                trace.path, trace.routing_reason = "agent", reason
                response = self._agent(conv, ctx, text, mode, pred, route, response_language, selection, trace,
                                       ents.for_agent())
        trace.final_response_type = response.type.value
        return {"response": response.to_dict(), "trace": trace.finish(), "conversation_id": conv.conversation_id,
                "conversation_state": conv.context()}

    # ------------------------------------------------------------------ paths
    def _contact_names(self, customer_id: str) -> list[str]:
        try:
            return [c["name"] for c in self.bank.data[customer_id]["contacts"]]
        except KeyError:
            return []

    @staticmethod
    def _is_follow_up(conv, text: str) -> bool:
        """A short reply inside an active task ("Yes", "Io", "50", "Jone Ratu"): read with the conversation state."""
        return conv.active() and len(WORD.findall(text.lower())) <= 3

    def _llm_only_language(self, det, language, pref):
        cfg = self.ml_router.cfg
        route = cfg["manual_languages"][language] if language != "auto" else det.route
        if route == "uncertain":
            route = {"en": "english", "fj": "fijian_present"}.get(pref or self.policy.get("uncertain_language_default", "en"))
            return route, pref or self.policy.get("uncertain_language_default", "en"), {"detected": False, "applied": False}
        lang = cfg["response_language"][route]
        detected = pref is not None and lang != pref
        applied = detected and (language != "auto" or det.evidence_count >= cfg["language_detection"].get("switch_min_evidence", 2))
        return route, (lang if (pref is None or applied) else pref), {"detected": detected, "applied": applied}

    def _agent(self, conv, ctx, text, mode, pred, route, lang, selection, trace, entities=None) -> AgentResponse:
        if self.orchestrator is None:
            trace.errors.append({"kind": "provider_configuration", "detail": self.provider_error})
            msg, _ = render("error_provider", lang)
            return AgentResponse(ResponseType.ERROR, msg, lang, conv.conversation_id)
        agent_lang = lang if lang in self.policy.get("agent_response_languages", ["en"]) else "en"
        if agent_lang != lang:
            trace.notes.append(f"language_fallback: agent replies in '{agent_lang}' until '{lang}' is reviewed")
        hint = None
        if mode != "LLM_ONLY" and pred and pred["model"]:
            hint = {"intent": pred["intent"], "confidence": round(pred["confidence"], 3),
                    "confidence_type": pred["confidence_type"], "routing_action": pred["routing_action"],
                    "alternatives": [{"intent": t["intent"], "confidence": round(t["confidence"], 3)}
                                     for t in pred["top_predictions"][1:]], "model": pred["model"]}
            if trace.language.get("follow_up"):
                hint["note"] = "short follow-up in an active task: read it with conversation_state, not on its own"
        language = {"route": route, "detected": trace.language.get("detected_language"),
                    "input_language": trace.language.get("input_language")}
        return self.orchestrator.run(conv, ctx, text, trace=trace, hint=hint, language=language,
                                     response_language=agent_lang, selection=selection, entities=entities)

    def _fast_path_check(self, pred, conv, text, route) -> tuple[bool, str]:
        fp = self.policy.get("fast_path", {})
        if not fp.get("enabled"):
            return False, "fast path disabled"
        if route not in fp.get("languages", []):
            return False, f"language route '{route}' not eligible"
        if fp.get("require_no_active_conversation") and conv.active():
            return False, "conversation has an active task (pending question, amount, contact or draft)"
        if not pred or not pred.get("model"):
            return False, "no classifier result"
        intent = pred["intent"]
        spec = (fp.get("intents") or {}).get(intent)
        if spec is None:
            return False, f"intent {intent} is not on the fast-path allowlist"
        if pred["routing_action"] != "ACCEPT_INTENT":
            return False, f"classifier gate did not accept ({pred['routing_action']})"
        if pred["confidence"] < fp.get("min_classifier_confidence", 1.0):
            return False, f"classifier confidence {pred['confidence']:.3f} below {fp['min_classifier_confidence']}"
        low = text.lower().strip()
        words = WORD.findall(low)
        if len(words) > fp.get("max_words", 8):
            return False, "too long for the fast path"
        for pattern in fp.get("reject_if_matches", []):
            if re.search(pattern, low):
                return False, f"may need entities, dates or several steps (matched /{pattern}/)"
        extra = [w for w in words if w not in set(spec.get("vocabulary", []))]
        if extra:
            return False, f"words outside the {intent} fast-path vocabulary: {', '.join(extra[:5])}"
        return True, f"simple {intent} enquiry: classifier accepted at {pred['confidence']:.3f}, no entities, no active task"

    def _fast_path(self, pred, conv, ctx, lang, trace) -> AgentResponse:
        spec = self.policy["fast_path"]["intents"][pred["intent"]]
        t = time.perf_counter()
        if spec["handler"] == "balance":
            data = self.bank.available_balance(ctx)
            trace.tool_calls.append({"tool": "service:available_balance", "ok": True, "arguments": {},
                                     "result": data, "latency_ms": round((time.perf_counter() - t) * 1000, 3),
                                     "deterministic": True})
            msg, fb = render("balance", lang, **data)
            resp = AgentResponse(ResponseType.SHOW_BALANCE, msg, lang, conv.conversation_id, data={"balance": data})
        else:
            data = self.bank.recent_transactions(ctx, max_results=spec.get("max_results", 10))
            trace.tool_calls.append({"tool": "service:recent_transactions", "ok": True,
                                     "arguments": {"max_results": spec.get("max_results", 10)},
                                     "result": {"returned": data["returned"]},
                                     "latency_ms": round((time.perf_counter() - t) * 1000, 3), "deterministic": True})
            msg, fb = render("transactions", lang, **data)
            resp = AgentResponse(ResponseType.SHOW_TRANSACTIONS, msg, lang, conv.conversation_id,
                                 data={"transactions": data})
        if fb:
            trace.notes.append(f"language_fallback: no '{lang}' template yet; English used")
        conv.add_history("user", trace.original_input)
        conv.add_history("assistant", msg)
        return resp

    def _predictive(self, pred, conv, ctx, lang, trace) -> AgentResponse:
        """Assignment 1 behaviour: open the screen for the accepted intent; no entity handling, no LLM."""
        if pred is None or pred["routing_action"] == "CLARIFY_LANGUAGE":
            msg, _ = render("clarify_language", lang)
            return AgentResponse(ResponseType.CLARIFICATION_REQUIRED, msg, lang, conv.conversation_id,
                                 data={"options": ["en", "fj"]})
        intent = pred["intent"]
        if pred["routing_action"] != "ACCEPT_INTENT":
            msg, _ = render("navigate_unclear", lang)
            return AgentResponse(ResponseType.CLARIFICATION_REQUIRED, msg, lang, conv.conversation_id,
                                 data={"menu_options": pred["menu_options"] or [t["intent"] for t in pred["top_predictions"]]})
        if intent == "CHECK_BALANCE":
            data = self.bank.available_balance(ctx)
            msg, _ = render("balance", lang, **data)
            return AgentResponse(ResponseType.SHOW_BALANCE, msg, lang, conv.conversation_id, data={"balance": data},
                                 screen="balance")
        if intent == "VIEW_TRANSACTIONS":
            data = self.bank.recent_transactions(ctx)
            msg, _ = render("transactions", lang, **data)
            return AgentResponse(ResponseType.SHOW_TRANSACTIONS, msg, lang, conv.conversation_id,
                                 data={"transactions": data}, screen="transactions")
        screen = SCREENS.get(intent, "help")
        msg, _ = render("navigate", lang, screen=screen.replace("_", " "))
        return AgentResponse(ResponseType.MESSAGE, msg, lang, conv.conversation_id, screen=screen,
                             ui_action="NAVIGATE_TO_SCREEN", data={"intent": intent})

    # ------------------------------------------------------------------ secure confirmation flow (no LLM involved)
    def confirm(self, customer_id: str, draft_id: str, version: int, session_id: str = "session") -> dict:
        return self.bank.confirm_draft(CustomerContext(customer_id, session_id), draft_id, version)

    def authorize(self, customer_id: str, draft_id: str, simulated_pin: str, conversation_id: str | None = None,
                  session_id: str = "session") -> dict:
        ctx = CustomerContext(customer_id, session_id)
        receipt = self.bank.authorize_and_execute(ctx, draft_id, simulated_pin)
        if conversation_id:
            conv, _ = self.store.get_or_create(customer_id, conversation_id)
            if conv.draft and conv.draft.get("draft_id") == draft_id:
                conv.clear_task()                 # task complete; later messages start fresh
        return receipt

    def cancel(self, customer_id: str, draft_id: str, conversation_id: str | None = None,
               session_id: str = "session") -> dict:
        d = self.bank.cancel_draft(CustomerContext(customer_id, session_id), draft_id)
        if conversation_id:
            conv, _ = self.store.get_or_create(customer_id, conversation_id)
            if conv.draft and conv.draft.get("draft_id") == draft_id:
                conv.clear_task()
        return d


__all__ = ["SoleAssistant", "SoleError"]
