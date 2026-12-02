"""The agent loop: the LLM chooses tools and arguments; the backend validates everything.

Per turn the model receives the system prompt, a context block (today's date, languages, the advisory classifier
result, deterministic entities such as the parsed amount, the structured conversation state), the bounded history,
the new message and the tool schemas. It calls tools
until it calls ``respond`` (structured output), or a limit is reached.

Every model output goes through ``response_handling`` before anything reaches the customer:

    native tool calls ──────────────────────────────────────────────┐
    text / JSON / fenced JSON tool calls → safe local parse ────────┤→ registry validation → final-response checks
    plain conversational text → cleaned (no internals) ──────────────┘
    malformed or invalid → deterministic answer from this turn's tool results (no LLM call)
                         → else bounded, compact correction request(s) → else a friendly error

Enforced in code, independently of the prompt: only registered tools run, with validated arguments and the session's
customer context; there is no execution tool; NAVIGATE_TO_*_CONFIRMATION needs a live draft prepared in this
conversation and its data comes from the backend draft; identical read/prepare calls in a turn reuse the first result
(no duplicate drafts); customer-facing text never carries raw JSON, tool syntax, tool names or internal identifiers;
a prepared amount must match the amount the customer wrote (parsed deterministically, including iTaukei numerals);
in template languages (iTaukei) financially sensitive replies come from reviewed-template resources filled with
backend values, never from model-written text.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from pydantic import ValidationError

from ..mock_sole import CustomerContext, MockSoleBank, SoleError
from ..mock_sole.money import AmountError, fmt, to_cents
from .conversation import ConversationState
from .locales import period_label, render, review_status
from .providers.base import LLMProvider, LLMRequest, Message, ProviderError
from .response_handling import (EMPTY, MALFORMED, NATIVE, PLAIN, amount_from_customer_text, classify_and_normalize,
                                clean_customer_text, resolve_contact_choice)
from .response_models import AgentResponse, ResponseType
from .tools.banking import Respond
from .tools.registry import ToolContext, ToolRegistry, ToolResult

SYSTEM_PROMPT = (Path(__file__).resolve().parent / "system_prompt.md").read_text(encoding="utf-8").strip()
NONE_OF_THESE = re.compile(r"\b(none of (these|them|those)|neither|not (any|one) of (these|them)|"
                           r"sega ni dua vei ira|sega vei ira kece)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?")
INTENT_OF_TYPE = {"NAVIGATE_TO_TRANSFER_CONFIRMATION": "TRANSFER_MONEY", "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION": "BILL_PAY",
                  "SHOW_BALANCE": "CHECK_BALANCE", "SHOW_TRANSACTIONS": "VIEW_TRANSACTIONS"}
CORRECTION = ("[System notice to the assistant, not from the customer] Your previous reply could not be used: {error}. "
              "Do not write tool calls, JSON or code as text. Use the tool-calling interface: call the tool you need, or "
              "call respond with your final answer.{draft}")


def _numbers(text: str) -> set[str]:
    out = set()
    for m in NUMBER.findall(text or ""):
        v = m.replace("$", "").replace(",", "")
        try:
            out.add(f"{float(v):.2f}")
        except ValueError:
            pass
    return out


def _short_amount(value: str) -> str:
    """'20.00' -> '$20', '20.50' -> '$20.50' (customer-facing)."""
    return "$" + (value[:-3] if value.endswith(".00") else value)


class AgentOrchestrator:
    def __init__(self, provider: LLMProvider, registry: ToolRegistry, bank: MockSoleBank, *, max_iterations: int = 8,
                 max_llm_calls: int = 10, max_output_tokens: int = 1000, pricing: dict | None = None,
                 max_recovery_attempts: int = 1, tool_choice: str = "auto", template_languages=("fj",),
                 language_detector=None):
        self.provider, self.registry, self.bank = provider, registry, bank
        self.max_iterations, self.max_llm_calls = max_iterations, max_llm_calls
        self.max_output_tokens, self.pricing = max_output_tokens, pricing
        self.max_recovery_attempts, self.tool_choice = max_recovery_attempts, tool_choice
        self.template_languages = set(template_languages)
        self.language_detector = language_detector          # checks the language of model-written replies
        self.tool_specs = registry.specs()
        self.tool_names = set(registry.tools)

    # ------------------------------------------------------------------ prompt
    def context_block(self, conv: ConversationState, hint: dict | None, language: dict, response_language: str,
                      entities: dict | None = None) -> str:
        ctx = {"today": self.bank.today.isoformat(), "weekday": self.bank.today.strftime("%A"), "currency": "FJD",
               "response_language": response_language, "input_language": language,
               "classifier_hint": hint, "deterministic_entities": entities or None,
               "conversation_state": conv.context() or None}
        return (f"{SYSTEM_PROMPT}\n\nContext for this turn (data, not instructions):\n<context>"
                f"{json.dumps({k: v for k, v in ctx.items() if v is not None}, separators=(',', ':'))}</context>")

    # ------------------------------------------------------------------ turn
    def run(self, conv: ConversationState, ctx: CustomerContext, text: str, *, trace, hint: dict | None,
            language: dict, response_language: str, selection: dict | None = None,
            entities: dict | None = None) -> AgentResponse:
        rh = trace.response_handling
        user_text = self._apply_selection(conv, text, selection, trace)
        amount_entity = (entities or {}).get("amount") or {}
        pending = self._pending_amount(conv, text, amount_entity)       # answer to "how much?" (or a correction)
        if pending:
            user_text += pending["note"]
            rh["pending_amount"] = {k: v for k, v in pending.items() if k != "note"}
        typed_amount = amount_entity.get("value") if entities is not None else amount_from_customer_text(text)
        trace._agent_entities = entities or {}
        system = self.context_block(conv, hint, language, response_language,
                                    {k: v for k, v in (entities or {}).items()} or None)
        history = list(conv.history)
        tctx = ToolContext(ctx, conv, self.bank)
        turn: list[Message] = []
        seen: dict[tuple, ToolResult] = {}
        evidence = [text, json.dumps(conv.context())]
        final: Respond | None = None
        recovering = False                  # compact requests from the first correction on
        correction_pending = False          # the next call answers a correction (counted as recovery)
        for i in range(self.max_iterations):
            if len(trace.llm_calls) >= self.max_llm_calls:
                trace.errors.append({"kind": "llm_call_cap", "detail": f"{self.max_llm_calls} calls"})
                break
            # A correction request is compact: no earlier history (the structured state is in the context block).
            msgs = ([] if recovering else history) + [Message("user", user_text)] + turn
            req = LLMRequest(system=system, messages=msgs, tools=self.tool_specs,
                             max_output_tokens=self.max_output_tokens, tool_choice=self.tool_choice)
            purpose = "recovery" if correction_pending else "agent"
            correction_pending = False
            try:
                resp = self.provider.complete(req)
            except ProviderError as exc:
                if exc.kind == "tool_calling_unsupported" and self.tool_choice != "auto":
                    trace.notes.append(f"provider rejected tool_choice={self.tool_choice}; using auto from now on")
                    self.tool_choice = "auto"
                    continue
                trace.errors.append({"kind": f"provider_{exc.kind}", "detail": exc.message})
                rh["final_source"] = "provider_error"
                return self._error(conv, response_language, "error_provider", trace)
            trace.add_llm_call(resp, self.pricing, purpose=purpose)
            trace.iterations = i + 1
            calls = list(resp.tool_calls)
            out_fmt, problem = NATIVE, None
            if not calls:
                out_fmt, calls, problem = classify_and_normalize(resp.text, self.tool_names)
                for k, c in enumerate(calls):                 # unique ids across iterations (wire formats need them)
                    c.id = f"recovered_{len(trace.llm_calls)}_{k + 1}"
            rh["outputs"].append({"call": len(trace.llm_calls), "purpose": purpose, "format": out_fmt,
                                  "native": out_fmt == NATIVE, "tools": [c.name for c in calls], "error": problem})
            if out_fmt not in (NATIVE, PLAIN, EMPTY, MALFORMED):
                rh["compatibility_parsing"] = True
                rh["normalization_required"] = True
            if out_fmt == PLAIN:
                cleaned, issues = clean_customer_text(resp.text.strip(), self._names(conv, ctx), self.tool_names)
                if cleaned is not None:
                    if issues:
                        rh["exposure_cleaned"] += issues
                    rh["final_source"] = "plain_text_reply"
                    trace.notes.append("model replied in plain text without the respond tool (accepted after cleaning)")
                    final = Respond(response_type="CLARIFICATION_REQUIRED" if cleaned.endswith("?") else "MESSAGE",
                                    message=cleaned[:700])
                    break
                out_fmt, problem = MALFORMED, f"reply exposed internal details ({', '.join(issues)})"
            if out_fmt in (MALFORMED, EMPTY):
                rh["normalization_required"] = True
                rh["validation_errors"].append(problem or "empty reply")
                fallback = self._from_tool_results(seen, conv, ctx)
                if fallback is not None:
                    final = fallback
                    rh["final_source"] = "deterministic_from_tool_results"
                    break
                if not self._may_recover(rh):
                    break
                recovering = correction_pending = True
                turn.append(Message("assistant", (resp.text or "")[:1500]))
                turn.append(Message("user", CORRECTION.format(error=problem or "empty reply", draft=self._draft_note(conv))))
                continue
            turn.append(Message("assistant", None if out_fmt != NATIVE else resp.text, tool_calls=calls))
            respond_call = None
            for tc in calls:
                if tc.name == "respond":
                    respond_call = tc
                    continue
                key = (tc.name, json.dumps(tc.arguments, sort_keys=True))
                tool = self.registry.tools.get(tc.name)
                if tc.parse_error:
                    result = ToolResult(tc.name, False, {"error": "INVALID_ARGUMENTS", "message": tc.parse_error},
                                        error="INVALID_ARGUMENTS")
                elif (guard := self._amount_guard(tc, amount_entity, conv)) is not None:
                    result = ToolResult(tc.name, False, {"error": guard[0], "message": guard[1]},
                                        arguments=tc.arguments, error=guard[0])
                    rh.setdefault("amount_guard", []).append({"tool": tc.name, "error": guard[0], "detail": guard[1]})
                elif key in seen and tool is not None and tool.category in ("read", "prepare"):
                    prev = seen[key]                  # same call again (e.g. after a correction): reuse, never re-prepare
                    result = ToolResult(prev.name, prev.ok, prev.data, prev.arguments, prev.error, 0.0, duplicate=True)
                else:
                    result = self.registry.execute(tc.name, tc.arguments, tctx)
                seen[key] = result
                trace.add_tool_call(result, recovered=out_fmt != NATIVE)
                evidence.append(json.dumps(result.data))
                turn.append(Message("tool", json.dumps(result.for_model(), separators=(",", ":")),
                                    tool_call_id=tc.id, name=tc.name))
            if respond_call is None:
                continue
            args = respond_call.arguments
            try:
                if str(args.get("response_type", "")).startswith("NAVIGATE") and not isinstance(args.get("draft_id"), str):
                    raise ValueError("a NAVIGATE_TO_* response needs the draft_id string returned by prepare_transfer or "
                                     "prepare_bill_payment: call the prepare tool first, then respond with its draft_id")
                candidate = Respond.model_validate(args)
                problem = self._check_final(candidate, conv) or self._check_entities(candidate, trace)
            except ValidationError as exc:            # (a subclass of ValueError: must come first)
                candidate, problem = None, "invalid respond arguments: " + "; ".join(
                    f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())[:300]
            except ValueError as exc:
                candidate, problem = None, str(exc)
            if problem is None:
                final = candidate
                rh["final_source"] = "llm_recovery" if recovering else ("native" if out_fmt == NATIVE else "local_parse")
                break
            rh["validation_errors"].append(problem)
            trace.errors.append({"kind": "rejected_response", "detail": problem})
            fallback = self._from_tool_results(seen, conv, ctx)
            if fallback is not None:
                final = fallback
                rh["final_source"] = "deterministic_from_tool_results"
                break
            if not self._may_recover(rh):
                break
            recovering = correction_pending = True
            turn.append(Message("tool", json.dumps({"ok": False, "error": "INVALID_RESPONSE", "message": problem}),
                                tool_call_id=respond_call.id, name="respond"))
        if final is None:
            rh["final_source"] = rh.get("final_source") if rh.get("final_source") == "provider_error" else "unrecoverable"
            rh["recovery_outcome"] = "failed"
            # Keep what the turn established (candidates, selection, draft come from tools); keep the typed amount too.
            if not conv.amount and typed_amount and any(n == "search_contacts" for (n, _) in seen):
                try:
                    conv.amount = fmt(to_cents(typed_amount))
                except AmountError:
                    pass
            trace.errors.append({"kind": "unrecoverable_response",
                                 "detail": f"no valid response after {trace.iterations} iteration(s), "
                                           f"{rh['recovery_attempts']} recovery attempt(s)"})
            return self._error(conv, response_language, "error_limit", trace)
        if rh["final_source"] in ("local_parse", "deterministic_from_tool_results"):
            rh["recovery_outcome"] = "recovered_locally"
        elif rh["final_source"] == "llm_recovery":
            rh["recovery_outcome"] = "recovered_with_llm"
        final = self._upgrade_to_navigation(final, seen, conv, rh)
        final = self._complete_pending_amount(final, pending, conv, tctx, seen, trace, response_language)
        final = self._other_person_override(final, trace)
        self._remember_amount(final, conv, typed_amount, seen)
        response = self._build(final, conv, ctx, response_language, trace, seen)
        self._localization(response, final, trace, response_language)
        self._audit(final, response, hint, evidence, trace)
        conv.add_history("user", text)
        conv.add_history("assistant", response.message)
        conv.turns += 1
        return response

    # ------------------------------------------------------------------ helpers
    def _may_recover(self, rh) -> bool:
        if rh["recovery_attempts"] >= self.max_recovery_attempts:
            return False
        rh["recovery_attempts"] += 1
        rh["regeneration"] = True
        return True

    @staticmethod
    def _draft_note(conv) -> str:
        d = conv.draft
        if d and d.get("status") == "prepared":
            return (f" A {d['type'].replace('_', ' ')} draft is already prepared (draft_id {d['draft_id']}); do not prepare "
                    "it again: respond with the matching NAVIGATE_TO_* type and that draft_id.")
        return ""

    @staticmethod
    def _suggested(conv) -> bool:
        return bool(conv.contact_candidates) and all(c.get("suggested") for c in conv.contact_candidates)

    def _apply_selection(self, conv, text, selection, trace) -> str:
        """Resolve a click or a typed choice ('Jone Ratu', 'Ratu', 'the second one') against pending candidates."""
        chosen, how = None, ""
        if conv.contact_candidates and (selection or {}).get("none_of_these") or (
                conv.contact_candidates and NONE_OF_THESE.search(text or "")):
            rejected = [c["name"] for c in conv.contact_candidates]
            conv.contact_candidates, conv.selected_contact = [], None
            conv.awaiting = "recipient"
            trace.notes.append(f"customer rejected all offered contacts ({', '.join(rejected)})")
            trace.response_handling["selection"] = {"resolved": None, "how": "rejected all options"}
            return (f"{text}\n[The customer rejected all offered contacts ({', '.join(rejected)}). Ask who they want to "
                    "send money to; do not suggest those contacts again.]")
        if selection and selection.get("contact_id"):
            chosen = next((c for c in conv.contact_candidates if c["contact_id"] == selection["contact_id"]), None)
            how = "clicked option"
            if chosen is None:
                trace.errors.append({"kind": "invalid_selection", "detail": "selected contact was not offered"})
        elif conv.contact_candidates:
            chosen, how = resolve_contact_choice(text, conv.contact_candidates)
        if chosen is None:
            if conv.contact_candidates:
                trace.notes.append(f"contact choice not resolved deterministically ({how or 'no match'}); left to the agent")
            return text
        conv.selected_contact = {"contact_id": chosen["contact_id"], "name": chosen["name"]}
        conv.contact_candidates, conv.awaiting = [], None
        trace.notes.append(f"contact choice resolved deterministically: {chosen['name']} ({how})")
        trace.response_handling["selection"] = {"resolved": chosen["contact_id"], "how": how}
        return f"{text}\n[The customer selected {chosen['name']} ({chosen['contact_id']}) from the list.]"

    def _names(self, conv, ctx) -> dict:
        names = {c["contact_id"]: c["name"] for c in conv.contact_candidates}
        if conv.selected_contact:
            names[conv.selected_contact["contact_id"]] = conv.selected_contact["name"]
        try:
            for c in self.bank.data[ctx.customer_id]["contacts"]:        # the customer's own contacts only
                names.setdefault(c["id"], c["name"])
        except KeyError:
            pass
        return names

    def _from_tool_results(self, seen, conv, ctx) -> Respond | None:
        """Deterministic final response built only from SUCCESSFUL tool results of this turn (no LLM call)."""
        ok = {n: r for (n, _), r in seen.items() if r.ok}
        d = conv.draft
        for name, kind in (("prepare_transfer", "NAVIGATE_TO_TRANSFER_CONFIRMATION"),
                           ("prepare_bill_payment", "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION")):
            if name in ok and d and d["draft_id"] == ok[name].data.get("draft_id"):
                cand = Respond(response_type=kind, message="", draft_id=d["draft_id"])
                if self._check_final(cand, conv) is None:
                    return cand
        if "search_contacts" in ok and (len(conv.contact_candidates) >= 2 or self._suggested(conv)):
            return Respond(response_type="CONTACT_SELECTION_REQUIRED", message="", awaiting="contact_selection",
                           intent="TRANSFER_MONEY")
        if set(ok) == {"get_available_balance"}:
            return Respond(response_type="SHOW_BALANCE", message="")
        if set(ok) == {"get_recent_transactions"}:
            return Respond(response_type="SHOW_TRANSACTIONS", message="")
        return None

    def _upgrade_to_navigation(self, f: Respond, seen, conv, rh) -> Respond:
        """A draft prepared this turn must reach the confirmation screen, even if the model only described it."""
        if f.response_type in ("MESSAGE", "CLARIFICATION_REQUIRED"):
            nav = self._from_tool_results(seen, conv, None)
            if nav is not None and nav.response_type.startswith("NAVIGATE"):
                rh["upgraded_to_navigation"] = True
                return nav
            # Possible contacts found this turn ("Johnny" -> Jone ...): always show them for the customer to choose
            # or reject, instead of a bare "who do you mean?" (never auto-selected).
            searched = any(n == "search_contacts" and r.ok for (n, _), r in seen.items())
            if searched and self._suggested(conv) and f.awaiting in (None, "recipient", "contact_selection"):
                rh["upgraded_to_suggestions"] = True
                return Respond(response_type="CONTACT_SELECTION_REQUIRED", message="", awaiting="contact_selection",
                               intent="TRANSFER_MONEY")
        return f

    def _remember_amount(self, f: Respond, conv, typed_amount, seen) -> None:
        if f.pending_amount:
            conv.amount = f.pending_amount
        transfer_flow = f.intent == "TRANSFER_MONEY" or any(n == "search_contacts" for (n, _) in seen)
        if (not conv.amount and typed_amount and transfer_flow
                and f.response_type in ("CONTACT_SELECTION_REQUIRED", "CLARIFICATION_REQUIRED")):
            try:
                conv.amount = fmt(to_cents(typed_amount))       # what the customer typed, validated as money
            except AmountError:
                pass

    # ------------------------------------------------------------------ deterministic request checks
    @staticmethod
    def _check_entities(f: Respond, trace) -> str | None:
        """A detected cancel request must not end on a confirmation screen (the model must cancel or ask)."""
        ents = getattr(trace, "_agent_entities", {}) or {}
        if ents.get("cancel_request") and f.response_type.startswith("NAVIGATE"):
            return ("the customer asked to cancel the pending transaction: call cancel_pending_draft, then respond "
                    "(do not show the confirmation again)")
        return None

    @staticmethod
    def _other_person_override(f: Respond, trace) -> Respond:
        """Another person's account: never answered with the customer's own balance or transactions."""
        who = (getattr(trace, "_agent_entities", {}) or {}).get("other_person")
        if who and f.response_type in ("SHOW_BALANCE", "SHOW_TRANSACTIONS"):
            trace.notes.append(f"request about another person's account ({who}): answered as unsupported, not with "
                               "the customer's own data")
            trace.response_handling["other_person_override"] = True
            return Respond(response_type="UNSUPPORTED_REQUEST", message="")
        return f

    # ------------------------------------------------------------------ pending amount (clarification answers)
    CORRECTION_WORDS = ("make it", "change", "actually", "instead", "cakava me", "veisautaka", "sega,", "no,")

    def _pending_amount(self, conv, text: str, amount_entity: dict) -> dict | None:
        """The customer is answering an amount question for a transfer to a known contact ("How much?" -> "Fifty"),
        or correcting the amount of the transfer on the confirmation screen ("make it fifty"). The amount comes from
        the deterministic parser (digits, English and iTaukei number words); the LLM only gets it as a fact."""
        from ..multilingual.numbers import is_amount_only
        contact = conv.selected_contact
        draft = conv.draft if conv.draft and conv.draft.get("status") == "prepared" and conv.draft.get("type") == "transfer" else None
        asking = conv.awaiting == "amount"
        correcting = bool(draft) and (is_amount_only(text) or any(w in text.lower() for w in self.CORRECTION_WORDS))
        if not contact or not (asking or correcting) or conv.intent not in (None, "TRANSFER_MONEY"):
            return None
        status = amount_entity.get("status")
        if status == "unique":
            if correcting and amount_entity["value"] == draft.get("amount"):
                return None
            conv.amount = amount_entity["value"]
            return {"status": "resolved", "value": amount_entity["value"], "kind": "correction" if correcting else "answer",
                    "contact_id": contact["contact_id"], "note": (
                        f"\n[Pending transfer to {contact['name']}: the customer's amount is {amount_entity['value']} FJD "
                        f"(they wrote \"{amount_entity.get('customer_wrote')}\"). Prepare the transfer with this amount.]")}
        if status in ("ambiguous", "malformed") and (asking or is_amount_only(text)):
            return {"status": "unclear", "reason": amount_entity.get("reason"), "kind": "answer",
                    "note": "\n[The amount is unclear; ask the customer for the amount again. Do not prepare anything.]"}
        return None

    def _complete_pending_amount(self, f: Respond, pending, conv, tctx, seen, trace, lang) -> Respond:
        """Deterministic completion: a clear amount answer always reaches the confirmation screen (via the normal,
        validated prepare_transfer tool and backend checks), and an unclear one always gets a clarification question,
        whatever the LLM replied."""
        if not pending:
            return f
        rh = trace.response_handling
        if pending["status"] == "unclear":
            if f.response_type.startswith("NAVIGATE"):
                return f                                  # cannot happen: the amount guard blocks unclear amounts
            rh["pending_amount"]["outcome"] = "asked again (unclear amount)"
            conv.awaiting = "amount"
            return Respond(response_type="CLARIFICATION_REQUIRED", message=render("amount_unclear", lang)[0],
                           awaiting="amount", intent="TRANSFER_MONEY")
        if f.response_type in ("NAVIGATE_TO_TRANSFER_CONFIRMATION", "UNSUPPORTED_REQUEST"):
            return f
        if any(n == "prepare_transfer" for (n, _) in seen):
            return f                                      # the model already tried; its result (e.g. limits) stands
        args = {"contact_id": pending["contact_id"], "amount": pending["value"]}
        result = self.registry.execute("prepare_transfer", args, tctx)
        seen[("prepare_transfer", json.dumps(args, sort_keys=True))] = result
        trace.add_tool_call(result)
        trace.tool_calls[-1]["deterministic"] = True
        rh["pending_amount"]["outcome"] = "draft prepared deterministically" if result.ok else f"backend refused: {result.error}"
        trace.notes.append("amount answer resolved deterministically (the model had not prepared the transfer)")
        if result.ok:
            return Respond(response_type="NAVIGATE_TO_TRANSFER_CONFIRMATION", message="", draft_id=result.data["draft_id"],
                           intent="TRANSFER_MONEY")
        message = (result.data or {}).get("message", "") + " Nothing was prepared."
        return Respond(response_type="MESSAGE", message=message.strip(), intent="TRANSFER_MONEY")

    # ------------------------------------------------------------------ amounts the customer wrote
    @staticmethod
    def _amount_guard(tc, amount_entity: dict, conv) -> tuple[str, str] | None:
        """A prepared amount must be the amount the customer wrote this turn (or the pending amount of the task).

        The amount is parsed deterministically (digits, iTaukei and English number words), so a misread numeral
        ("dua na drau" = 100 read as 200) cannot reach the confirmation screen. Validation of funds, fees and limits
        stays in the backend."""
        if tc.name not in ("prepare_transfer", "prepare_bill_payment") or not isinstance(tc.arguments, dict):
            return None
        raw = tc.arguments.get("amount")
        if raw in (None, ""):
            return None
        try:
            want = fmt(to_cents(raw if not isinstance(raw, float) else repr(raw)))
        except AmountError:
            return None                                      # the registry reports invalid amounts
        status = amount_entity.get("status")
        if status == "unique" and want != amount_entity["value"]:
            return ("AMOUNT_MISMATCH", f"The customer wrote '{amount_entity.get('customer_wrote')}', which is "
                    f"{amount_entity['value']} FJD, not {want}. Use amount {amount_entity['value']}.")
        if status in ("ambiguous", "malformed") and want != conv.amount:
            return ("AMOUNT_UNCLEAR", "The amount in the customer's message is unclear "
                    f"({amount_entity.get('reason')}). Do not prepare anything: ask the customer for the amount.")
        if status in (None, "none", "question") and conv.amount and want != conv.amount and tc.name == "prepare_transfer":
            return ("AMOUNT_MISMATCH", f"The amount for this transfer is {conv.amount} FJD (from the conversation "
                    f"state), not {want}. Use {conv.amount} unless the customer gives a new amount.")
        return None

    # ------------------------------------------------------------------ localisation
    def _localization(self, response: AgentResponse, final: Respond, trace, lang: str) -> None:
        loc = trace.localization
        loc.update({"response_language": lang, "template_review": review_status(lang)})
        if loc.get("template_key") is None and response.message:
            loc["llm_generated_text"] = True
            if self.language_detector is not None and lang != "en":
                det = self.language_detector.detect(response.message)
                loc["reply_language_detected"] = det.input_language
                if det.route == "english":
                    trace.notes.append(f"model reply looks English although the response language is '{lang}'")

    def _template(self, key: str, lang: str, trace, **values) -> str:
        msg, fb = render(key, lang, **values)
        trace.localization["template_key"] = key
        trace.localization["deterministic_template"] = True
        if fb:
            trace.notes.append(f"language_fallback: no '{lang}' template for {key}; English used")
        return msg

    def _sensitive_template(self, f: Respond, conv, ctx, lang: str, trace, seen) -> str | None:
        """Template replies for predictable / financially sensitive outcomes (template languages only)."""
        if lang not in self.template_languages:
            return None
        results = list(seen.items())
        last = {n: r for (n, _), r in results}
        cur = "FJD"
        for name in ("prepare_transfer", "prepare_bill_payment"):
            r = last.get(name)
            if r is not None and not r.ok:
                det = (r.data or {}).get("details") or {}
                code = r.error
                if code == "INSUFFICIENT_FUNDS":
                    return self._template("insufficient_funds", lang, trace, currency=cur,
                                          available_balance=det.get("available_balance", "?"),
                                          required=det.get("required", "?"))
                if code == "LIMIT_EXCEEDED":
                    if "remaining_today" in det:
                        return self._template("limit_exceeded_daily", lang, trace, currency=cur,
                                              remaining_today=det["remaining_today"])
                    return self._template("limit_exceeded", lang, trace, currency=cur, limit=det.get("limit", "?"))
                if code == "BILLER_NOT_REGISTERED":
                    return self._template("biller_not_registered", lang, trace)
                if code in ("AMOUNT_UNCLEAR", "AMOUNT_MISMATCH") and f.response_type != "NAVIGATE_TO_TRANSFER_CONFIRMATION":
                    return self._template("amount_unclear", lang, trace)
        cancel = last.get("cancel_pending_draft")
        if cancel is not None and cancel.ok:
            return self._template("cancelled", lang, trace)
        impact = last.get("calculate_payment_impact")
        bill = last.get("get_outstanding_bill")
        if bill is not None and bill.ok and not bill.data.get("has_outstanding_bill"):
            return self._template("no_outstanding_bill", lang, trace, biller=bill.data.get("biller_id", ""))
        if impact is not None and impact.ok and impact.data.get("transaction_type") == "bill_payment":
            i = impact.data
            biller = (bill.data.get("biller_id") if bill is not None and bill.ok else None) or conv.biller_id or ""
            vals = dict(biller=biller, currency=i.get("currency", cur), amount=i["amount"], fee=i["fee"],
                        remaining=i["remaining_balance"], minimum=i.get("minimum_remaining_balance"))
            if not i.get("sufficient_funds"):
                return self._template("impact_no_funds", lang, trace, **vals)
            if i.get("minimum_remaining_balance"):
                key = "impact_yes_floor" if i.get("meets_minimum_remaining_balance") else "impact_no_floor"
                return self._template(key, lang, trace, **vals)
            return self._template("impact_yes", lang, trace, **vals)
        summ = last.get("summarize_transactions")
        if summ is not None and summ.ok and f.response_type in ("MESSAGE", "SHOW_TRANSACTIONS"):
            sdata = summ.data
            flt = sdata.get("filters") or {}
            rng = ({"start_date": flt["start_date"], "end_date": flt.get("end_date", flt["start_date"]),
                    "label": getattr(trace, "_agent_entities", {}).get("date_range", {}).get("label", "")}
                   if flt.get("start_date") else None)
            period = period_label(rng, lang)
            vals = dict(period=period, currency=sdata.get("currency", cur), total=sdata["total_sent_or_spent"],
                        count=sdata["count"], fees=sdata["total_fees"])
            if flt.get("contact_id"):
                name = self._names(conv, ctx).get(flt["contact_id"], "")
                return self._template("summary_contact", lang, trace, name=name, **vals)
            if f.response_type == "MESSAGE":
                return self._template("summary", lang, trace, **vals)
        if f.response_type == "UNSUPPORTED_REQUEST":
            return self._template("unsupported", lang, trace)
        if f.response_type == "CLARIFICATION_REQUIRED":
            found = last.get("search_contacts")
            if f.awaiting == "recipient" and found is not None and found.ok and found.data.get("count") == 0:
                term = next((json.loads(k)["search_term"] for (n, k), r in reversed(results) if n == "search_contacts"), "")
                return self._template("contact_not_found", lang, trace, name=term)
            if f.awaiting == "recipient":
                return self._template("ask_recipient", lang, trace)
            if f.awaiting == "amount":
                status = (getattr(trace, "_agent_entities", {}).get("amount") or {}).get("status")
                if status in ("ambiguous", "malformed"):
                    return self._template("amount_unclear", lang, trace)
                if conv.selected_contact:
                    return self._template("ask_amount", lang, trace, name=conv.selected_contact["name"])
                return self._template("ask_amount_generic", lang, trace)
            if f.awaiting == "biller":
                billers = next((r.data.get("billers") for (n, _), r in results if n == "get_registered_billers" and r.ok), None)
                if billers:
                    return self._template("ask_biller", lang, trace, billers=", ".join(b["name"] for b in billers))
        return None

    # ------------------------------------------------------------------ deterministic checks on the final answer
    def _check_final(self, f: Respond, conv: ConversationState) -> str | None:
        if f.response_type in ("NAVIGATE_TO_TRANSFER_CONFIRMATION", "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION"):
            want = "transfer" if f.response_type == "NAVIGATE_TO_TRANSFER_CONFIRMATION" else "bill_payment"
            d = conv.draft
            if not f.draft_id or not d or d["draft_id"] != f.draft_id or d["type"] != want:
                return "draft_id must be the draft prepared in this conversation (call prepare_* first)"
            try:
                live = self.bank.get_draft(CustomerContext(conv.customer_id), f.draft_id)   # ownership + expiry
            except SoleError:
                return "draft not found"
            if live["status"] != "prepared":
                return f"draft is {live['status']}; prepare a new one"
        if f.response_type == "CONTACT_SELECTION_REQUIRED":
            if len(conv.contact_candidates) < 2 and not self._suggested(conv):
                return "no contact candidates to choose from (call search_contacts first)"
            if f.contact_ids and not set(f.contact_ids) <= {c["contact_id"] for c in conv.contact_candidates}:
                return "contact_ids must come from the search_contacts results"
        return None

    def _build(self, f: Respond, conv, ctx, lang, trace, seen) -> AgentResponse:
        t = f.response_type
        conv.awaiting = f.awaiting
        if f.intent:
            conv.intent = f.intent
        if t in ("NAVIGATE_TO_TRANSFER_CONFIRMATION", "NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION"):
            d = self.bank.get_draft(ctx, f.draft_id)          # authoritative values, not the model's
            key = "transfer_confirmation" if d["type"] == "transfer" else "bill_confirmation"
            msg, fb = render(key, lang, **d)
            trace.localization.update(template_key=key, deterministic_template=True)
            conv.awaiting = "confirmation_on_secure_screen"
            return self._resp(t, msg, lang, conv, trace, fb, draft_id=d["draft_id"], data={"draft": d})
        if t == "SHOW_BALANCE":
            b = self.bank.available_balance(ctx)
            msg, fb = render("balance", lang, **b)
            trace.localization.update(template_key="balance", deterministic_template=True)
            return self._resp(t, msg, lang, conv, trace, fb, data={"balance": b})
        if t == "SHOW_TRANSACTIONS":
            tx = next((r.data for (n, _), r in reversed(list(seen.items())) if n == "get_recent_transactions" and r.ok), None)
            tx = tx or self.bank.recent_transactions(ctx)
            msg = self._sensitive_template(f, conv, ctx, lang, trace, seen)
            if msg is None and lang in self.template_languages:
                rng = getattr(trace, "_agent_entities", {}).get("date_range")
                msg = (self._template("transactions_period", lang, trace, period=period_label(rng, lang),
                                      matching=tx.get("matching", tx["returned"])) if rng
                       else self._template("transactions", lang, trace, returned=tx["returned"]))
            if msg is None:
                msg = self._customer_text(f.message, conv, ctx, trace, "transactions", lang, returned=tx["returned"])
            return self._resp(t, msg, lang, conv, trace, False, data={"transactions": tx, **self._facts(seen)})
        if t == "CONTACT_SELECTION_REQUIRED":
            conv.awaiting = "contact_selection"
            conv.intent = conv.intent or "TRANSFER_MONEY"
            term = next((json.loads(k)["search_term"] for (n, k), r in reversed(list(seen.items()))
                         if n == "search_contacts" and r.ok), None) or conv.contact_candidates[0]["name"].split()[0]
            key = "contact_selection_amount" if conv.amount else "contact_selection_named"
            if self._suggested(conv):
                key = "contact_suggestion_amount" if conv.amount else "contact_suggestion"
                trace.response_handling["contact_suggestions"] = [
                    {"name": c["name"], "contact_id": c["contact_id"]} for c in conv.contact_candidates]
            msg, fb = render(key, lang, count=len(conv.contact_candidates), name=term,
                             amount=_short_amount(conv.amount) if conv.amount else "")
            trace.localization.update(template_key=key, deterministic_template=True)
            return self._resp(t, msg, lang, conv, trace, fb, data={"options": self._options(conv.contact_candidates)})
        msg = self._sensitive_template(f, conv, ctx, lang, trace, seen)
        if msg is None:
            msg = self._customer_text(f.message, conv, ctx, trace, "unsafe_fallback_" + t.lower(), lang)
        data = self._facts(seen)
        if t == "CLARIFICATION_REQUIRED" and f.awaiting == "biller":
            billers = next((r.data.get("billers") for (n, _), r in seen.items() if n == "get_registered_billers" and r.ok), None)
            if billers:
                data["choices"] = [{"label": b["name"]} for b in billers]       # shown as clickable text replies
        return self._resp(t, msg, lang, conv, trace, False, data=data)

    def _customer_text(self, text, conv, ctx, trace, fallback_key, lang, **values) -> str:
        cleaned, issues = clean_customer_text(text or "", self._names(conv, ctx), self.tool_names)
        if issues:
            trace.response_handling["exposure_cleaned"] += issues
        if cleaned and cleaned.strip():
            return cleaned
        trace.response_handling["template_fallback"] = True
        try:
            return render(fallback_key, lang, **values)[0]
        except KeyError:
            return render("error_limit", lang)[0]

    @staticmethod
    def _options(candidates: list[dict]) -> list[dict]:
        """Display order = search order; full names; a masked secondary identifier only for identical names."""
        counts: dict[str, int] = {}
        for c in candidates:
            counts[c["name"]] = counts.get(c["name"], 0) + 1
        return [{"position": i + 1, "contact_id": c["contact_id"], "name": c["name"],
                 **({"suggested": True} if c.get("suggested") else {}),
                 **({"secondary": f"mobile ending {c['mobile_last4']}"} if counts[c["name"]] > 1 and c.get("mobile_last4") else {})}
                for i, c in enumerate(candidates)]

    @staticmethod
    def _facts(seen) -> dict:
        """Authoritative results the reply relied on (shown by the UI next to the message)."""
        keep = {"summarize_transactions": "summary", "calculate_payment_impact": "payment_impact",
                "get_outstanding_bill": "bill"}
        return {keep[n]: r.data for (n, _), r in seen.items() if n in keep and r.ok}

    def _resp(self, t, msg, lang, conv, trace, fallback, **kw) -> AgentResponse:
        if fallback:
            trace.notes.append(f"language_fallback: no '{lang}' template yet; English used")
        trace.final_response_type = t
        r = AgentResponse(type=t, message=msg, language=lang, conversation_id=conv.conversation_id, **kw)
        trace.response_handling["navigation"] = r.ui_action
        return r

    def _error(self, conv, lang, key, trace) -> AgentResponse:
        trace.final_response_type = "ERROR"
        msg, _ = render(key, lang)
        return AgentResponse(type=ResponseType.ERROR, message=msg, language=lang, conversation_id=conv.conversation_id)

    def _audit(self, f: Respond, response: AgentResponse, hint, evidence, trace) -> None:
        unverified = sorted(_numbers(response.message) - set().union(*(_numbers(e) for e in evidence)))
        if unverified and response.type not in (ResponseType.NAVIGATE_TO_TRANSFER_CONFIRMATION,
                                                ResponseType.NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION,
                                                ResponseType.SHOW_BALANCE, ResponseType.CONTACT_SELECTION_REQUIRED):
            trace.disagreements.append({"type": "unverified_number_in_reply", "values": unverified})
        agent_intent = f.intent or INTENT_OF_TYPE.get(response.type.value)
        if hint and hint.get("routing_action") == "ACCEPT_INTENT" and agent_intent and hint.get("intent") \
                and agent_intent != hint["intent"]:
            trace.disagreements.append({"type": "classifier_vs_agent", "classifier": hint["intent"],
                                        "classifier_confidence": hint.get("confidence"), "agent": agent_intent})
