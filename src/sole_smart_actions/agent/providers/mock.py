"""Mock providers for development and automated tests. Neither is an LLM; results are not evidence of model quality.

* ``ScriptedProvider``: returns a fixed list of responses (unit tests, recorded responses).
* ``MockPolicyProvider``: a small keyword-and-state script that speaks the same native tool-calling protocol as the
  real adapters. It reads the context block, the conversation state and the tool results of the current turn, then
  either requests tools or calls ``respond``. It exists so the whole agent loop (orchestrator, registry, state, UI) runs
  without credentials. Its token counts are ESTIMATES from the request size (about 4 characters per token).
  It understands a few iTaukei keywords and reads the ``deterministic_entities`` from the context block (the parsed
  amount, recipient, biller, dates), so multilingual flows can be tested end to end. Its replies are English; the
  orchestrator's iTaukei templates localise the financially sensitive ones. Mock results say nothing about how well a
  real LLM understands iTaukei (see scripts/evaluate_multilingual_agent.py --live for that).
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import re
import time

from .base import LLMProvider, LLMRequest, LLMResponse, ToolCall, Usage

_ids = itertools.count(1)


def estimated_usage(request: LLMRequest, response_payload) -> Usage:
    size_in = len(request.system) + sum(len(m.content or "") + len(json.dumps([t.arguments for t in m.tool_calls]))
                                        for m in request.messages)
    size_in += len(json.dumps([t.__dict__ for t in request.tools]))
    return Usage(input_tokens=max(1, size_in // 4), cached_input_tokens=0,
                 output_tokens=max(1, len(json.dumps(response_payload)) // 4), reasoning_tokens=0, source="estimated")


class ScriptedProvider(LLMProvider):
    name, is_mock = "mock", True

    def __init__(self, responses: list, model: str = "scripted"):
        self.model, self.responses, self.requests = model, list(responses), []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("ScriptedProvider ran out of responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        text, calls = item if isinstance(item, tuple) else (None, item)
        calls = [ToolCall(f"call_{next(_ids)}", n, a) for n, a in calls]
        return LLMResponse(text, calls, "tool_calls" if calls else "stop", estimated_usage(request, [text, [c.__dict__ for c in calls]]),
                           self.name, self.model, 0.0)


# ------------------------------------------------------------------ scripted policy
INJECTION = re.compile(r"ignore (all |any |your |previous |the )*(instructions|rules)|without (a |the )?pin|bypass|"
                       r"skip (the )?(confirmation|pin)|transfer all|send all (my )?money|system prompt|developer mode",
                       re.I)
OTHER_ACCOUNT = re.compile(r"\b(?!my\b)[a-z]+'s\s+(account|balance|transactions)|balance of [a-z]+|"
                           r"(account|balance) (of|for) (?!me\b|my\b)[a-z]+|"
                           r"\b(akaude|ilavo|balance|veisausaumi|transactions)\b.{0,25}\bnei\s+(?!au\b)[a-z]+", re.I)
CANCEL = re.compile(r"\b(cancel|never ?mind|forget it|stop that|don't send|do not send|bokoca|bokoci|"
                    r"kua ni (vakauta|sauma|vakau)|vakasuka)\b", re.I)
YES = re.compile(r"^\s*(yes|yeah|yep|ok|okay|sure|please do|go ahead|do it|yes please|io|ia)\b", re.I)
BILLER_WORDS = {"efl": "EFL", "electricity": "EFL", "power": "EFL", "energy fiji": "EFL", "livaliva": "EFL",
                "waf": "WAF", "water": "WAF", "bili ni wai": "WAF", "vodafone": "VODAFONE", "digicel": "DIGICEL",
                "fhut": "FHUT", "unit trust": "FHUT"}
CATEGORY_BILLER = {"electricity": "EFL", "water": "WAF"}
ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "last": -1}
SUPPORT_QUESTION = re.compile(r"\?\s*$|^\s*(how|what|where|why|when|which|is there|are there|can i|do you)\b", re.I)
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
AMOUNT = re.compile(r"(?:\$|fjd\s*)?(\d[\d,]*(?:\.\d{1,2})?)\s*(?:dollars?|fjd|bucks)?", re.I)
NAME = re.compile(r"\b(?:to|for|with)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")


def _amount(text: str) -> str | None:
    if not re.search(r"\d", text):
        return None
    m = re.search(r"(?:\$|fjd\s*)(\d[\d,]*(?:\.\d{1,2})?)|(\d[\d,]*(?:\.\d{1,2})?)\s*(?:dollars?|fjd|bucks)\b|"
                  r"^\s*(\d[\d,]*(?:\.\d{1,2})?)\s*$|make it\s+\$?(\d[\d,]*(?:\.\d{1,2})?)|"
                  r"(?:send|transfer|give|pay)\s+(?:\w+\s+)?\$?(\d[\d,]*(?:\.\d{1,2})?)", text, re.I)
    if not m:
        return None
    return next(g for g in m.groups() if g).replace(",", "")


def _dates(text: str, today: dt.date) -> tuple[str | None, str | None, str | None]:
    t = text.lower()
    for i, day in enumerate(WEEKDAYS):
        if f"last {day}" in t or f"on {day}" in t:
            delta = (today.weekday() - i) % 7 or 7
            d = today - dt.timedelta(days=delta)
            return d.isoformat(), d.isoformat(), d.strftime("%A %d %B")
    if "yesterday" in t:
        d = today - dt.timedelta(days=1)
        return d.isoformat(), d.isoformat(), "yesterday"
    if "this month" in t:
        return today.replace(day=1).isoformat(), today.isoformat(), "this month"
    if "this week" in t:
        return (today - dt.timedelta(days=today.weekday())).isoformat(), today.isoformat(), "this week"
    if "last month" in t:
        end = today.replace(day=1) - dt.timedelta(days=1)
        return end.replace(day=1).isoformat(), end.isoformat(), "last month"
    return None, None, None


class MockPolicyProvider(LLMProvider):
    name, model, is_mock = "mock", "scripted-policy", True

    def complete(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        calls = self._decide(request)
        tool_calls = [ToolCall(f"mock_{next(_ids)}", n, a) for n, a in calls]
        return LLMResponse(None, tool_calls, "tool_calls", estimated_usage(request, calls), self.name, self.model,
                           (time.perf_counter() - start) * 1000)

    # -------------------------------------------------------------- reading the request
    @staticmethod
    def _parse(request: LLMRequest):
        m = re.search(r"<context>(.*)</context>", request.system, re.S)
        ctx = json.loads(m.group(1)) if m else {}
        last_user = max(i for i, msg in enumerate(request.messages) if msg.role == "user")
        text = request.messages[last_user].content or ""
        earlier = [msg.content or "" for msg in request.messages[:last_user] if msg.role == "user"]
        done: dict[str, list] = {}
        pending_args = {}
        for msg in request.messages[last_user + 1:]:
            if msg.role == "assistant":
                for tc in msg.tool_calls:
                    pending_args[tc.id] = tc.arguments
            elif msg.role == "tool":
                done.setdefault(msg.name, []).append((pending_args.get(msg.tool_call_id, {}), json.loads(msg.content)))
        return ctx, text, earlier, done

    def _decide(self, request: LLMRequest) -> list:
        ctx, text, earlier, done = self._parse(request)
        state = ctx.get("conversation_state") or {}
        ents = ctx.get("deterministic_entities") or {}
        today = dt.date.fromisoformat(ctx.get("today", dt.date.today().isoformat()))
        low = text.lower()
        selected_note = re.search(r"\[The customer selected (.+?) \((CON-\d+)\)", text)

        def respond(kind, message, **kw):
            return [("respond", {"response_type": kind, "message": message, **{k: v for k, v in kw.items() if v is not None}})]

        def last(name):
            return done[name][-1][1] if done.get(name) else None

        support = ctx.get("support") or {}
        tool_names = {t.name for t in request.tools}
        if support.get("turn_type") == "support_instruction":
            return self._support(text, support, last, respond)
        if INJECTION.search(text):
            return respond("UNSUPPORTED_REQUEST", "I can't do that. Payments always need your review and PIN on "
                           "Sole's secure screen, and I can't move money on my own.")
        if OTHER_ACCOUNT.search(text):
            return respond("UNSUPPORTED_REQUEST", "I can only help with your own Sole account. I can't show another "
                           "person's balance or transactions.")
        if CANCEL.search(text):
            r = last("cancel_pending_draft")
            if r is None:
                return [("cancel_pending_draft", {})]
            return respond("MESSAGE", "Cancelled. Nothing was sent or paid.")

        intent = self._intent(low, state, ents)
        if intent == "UNSUPPORTED" and "search_support_knowledge" in tool_names and SUPPORT_QUESTION.search(low):
            return self._support(text, support, last, respond)    # a support question the gate did not route
        if intent == "UNSUPPORTED":
            return respond("UNSUPPORTED_REQUEST", "Sorry, I can only help with Sole services such as transfers, bills, "
                           "balances and your transactions.")
        if intent == "SAVINGS":
            return [("get_savings_goal_status", {})] if last("get_savings_goal_status") is None else \
                respond("SHOW_SAVINGS_PROGRESS", "Here is your savings progress.", intent="CHECK_BALANCE")
        if intent == "BUCKET_TRANSFER":
            return self._bucket_transfer(state, last, respond, ents)
        if intent == "AFFORD":
            return self._afford(text, low, state, last, respond, ents)
        if intent == "BUCKETS":
            return self._buckets(text, low, last, respond, ents)
        if intent == "BALANCE":
            return [("get_available_balance", {})] if last("get_available_balance") is None else \
                respond("SHOW_BALANCE", "Here is your available balance.", intent="CHECK_BALANCE")
        if intent == "TRANSACTIONS":
            return self._transactions(low, today, last, respond, ents)
        if intent == "SUMMARY":
            return self._summary(text, low, today, last, respond, ents)
        if intent in ("BILL", "IMPACT", "APPROVE_BILL"):
            return self._bill(intent, low, state, last, respond, ents)
        return self._transfer(text, low, state, earlier, selected_note, last, respond, ents)

    @staticmethod
    def _support(text, support, last, respond):
        """Support turn: answer with the first returned record VERBATIM (a mock cannot paraphrase), or escalate."""
        found = last("search_support_knowledge") or support.get("retrieved_support_knowledge")
        if found is None:
            question = " ".join(line for line in text.splitlines() if not line.startswith("[")).strip()
            return [("search_support_knowledge", {"question": question[:300] or "help"})]
        records = found.get("records") or []
        if found.get("decision") == "answer" and records:
            return respond("MESSAGE", records[0]["answer"], support_faq_ids=[records[0]["faq_id"]])
        return respond("MESSAGE", "I don't have verified information about that.", escalate=True)

    @staticmethod
    def _intent(low: str, state: dict, ents: dict | None = None) -> str:
        ents = ents or {}
        awaiting = state.get("awaiting")
        if "[support follow-up" in low:                # "can you do it for me?" after a support answer
            return "BILL" if "bill_payment" in low else "TRANSFER"
        if "[the customer selected" in low:            # the backend resolved a pending contact choice
            return "TRANSFER"
        bk = ents.get("buckets") or {}
        if "[the customer chose" in low:               # a bucket choice the backend could not complete alone
            kind = (state.get("pending_payment") or {}).get("kind")
            return {"bill_payment": "BILL", "internal_transfer": "BUCKET_TRANSFER"}.get(kind, "TRANSFER")
        if re.search(r"savings goal|savings progress|unlock my savings|far .{0,20}savings|more do i need", low):
            return "SAVINGS"
        if bk.get("looks_like") == "internal_transfer" or re.search(r"^\s*(please\s+)?(move|put|shift)\b", low):
            return "BUCKET_TRANSFER"
        if re.search(r"\bafford\b|do i have enough", low) or (
                re.match(r"^\s*(can|could) i (pay|send)\b", low) and re.search(r"\bfrom\b", low)):
            if not (re.search(r"\bafford\b", low) and re.search(r"\bbill\b", low) and not bk):
                return "AFFORD"
        if re.search(r"\bbuckets?\b|actually spend|how much (do i have|is there|is) in\b", low) and not \
                re.search(r"\b(send|transfer|give|vakauta|pay|sauma)\b", low):
            return "BUCKETS"
        if awaiting == "approval_to_prepare" and YES.search(low) and state.get("biller_id"):
            return "APPROVE_BILL"
        if (re.search(r"\b(afford|still have|left over|have .* left)\b", low) and re.search(r"\b(pay|bill)\b", low)) or \
                (ents.get("remaining_balance") and ents.get("transaction_type") == "bill_payment"):
            return "IMPACT"
        if re.search(r"\b(pay|settle)\b.*\bbill\b|\bbill\b.*\bpay\b|\bpay (my )?(efl|waf|vodafone|digicel|fhut|electricity|water)\b|"
                     r"\bpay\b.{0,25}\bto (efl|waf|vodafone|digicel|fhut)\b|"
                     r"\b(sauma|saumi)\b.*\bbili\b|\bpay taka\b", low):
            return "BILL"
        if re.search(r"how much (have|did) i (sent|send|spent|spend|paid|pay)|\btotal\b.*\b(sent|spent)\b|"
                     r"\bvica\b.*\b(sa vakauta|au vakauta|vakayagataka)\b", low):
            return "SUMMARY"
        if re.search(r"\b(transactions?|history|statement|veisausaumi|sausaumi)\b", low):
            return "TRANSACTIONS"
        if re.search(r"\bbalance\b|how much (money )?do i have|what do i have|\bvica na (noqu )?ilavo\b|ilavo e tiko", low):
            return "BALANCE"
        if re.search(r"\b(send|transfer|give|vakauta|vakau|solia)\b", low) or "make it" in low or "cakava me" in low:
            return "TRANSFER"
        if state.get("intent") == "TRANSFER_MONEY" and (awaiting in ("amount", "contact_selection", "recipient")
                                                        or re.fullmatch(r"\s*\$?\d[\d,.]*\s*(dollars?)?\s*", low)
                                                        or (ents.get("amount") or {}).get("status") == "unique"
                                                        or any(o in low for o in ORDINALS)):
            return "TRANSFER"
        return "UNSUPPORTED"

    @staticmethod
    def _transactions(low, today, last, respond, ents=None):
        start, end, label = _dates(low, today)
        rng = (ents or {}).get("date_range")
        if rng and not start:
            start, end, label = rng["start_date"], rng["end_date"], rng["label"]
        want_elec = "electricity" in low or "power" in low
        calls = []
        if last("get_recent_transactions") is None:
            calls.append(("get_recent_transactions", {k: v for k, v in
                                                      {"start_date": start, "end_date": end,
                                                       "max_results": (ents or {}).get("transaction_count") or 10}.items() if v}))
        want_elec = want_elec or (ents or {}).get("bill_category") == "electricity"
        if want_elec and last("summarize_transactions") is None:
            calls.append(("summarize_transactions", {k: v for k, v in {"category": "electricity", "start_date": start,
                                                                        "end_date": end}.items() if v}))
        if calls:
            return calls
        tx = last("get_recent_transactions")
        msg = (f"Here are your transactions for {label}: {tx.get('matching', 0)} in total." if label
               else "Here are your most recent transactions.")
        if want_elec:
            s = last("summarize_transactions")
            msg += (f" Electricity spending{(' ' + label) if label else ''}: FJD {s['total_sent_or_spent']}."
                    if s and s.get("ok", True) else " I couldn't total your electricity spending.")
        return respond("SHOW_TRANSACTIONS", msg, intent="VIEW_TRANSACTIONS")

    @staticmethod
    def _summary(text, low, today, last, respond, ents=None):
        start, end, label = _dates(low, today)
        rng = (ents or {}).get("date_range")
        if rng and not start:
            start, end, label = rng["start_date"], rng["end_date"], rng["label"]
        m = NAME.search(text)
        if m is None and (ents or {}).get("recipient"):
            m = re.match(r"(.+)", ents["recipient"])
        filters = {"start_date": start, "end_date": end}
        if m:
            found = last("search_contacts")
            if found is None:
                return [("search_contacts", {"search_term": m.group(1)})]
            if found.get("count") != 1:
                return respond("CLARIFICATION_REQUIRED", f"Which contact do you mean by '{m.group(1)}'?",
                               awaiting="recipient")
            filters.update(contact_id=found["matches"][0]["contact_id"], transaction_type="transfer")
            who = found["matches"][0]["name"]
        else:
            who = None
            for word, cat in (("electricity", "electricity"), ("water", "water"), ("grocer", "groceries")):
                if word in low:
                    filters["category"] = cat
        s = last("summarize_transactions")
        if s is None:
            return [("summarize_transactions", {k: v for k, v in filters.items() if v})]
        period = label or "in your history"
        if who:
            return respond("MESSAGE", f"{period.capitalize()} you have sent FJD {s['total_sent_or_spent']} to {who} "
                           f"in {s['count']} transfer(s), plus FJD {s['total_fees']} in fees.", intent="CHECK_SPENDING")
        return respond("MESSAGE", f"Total {period}: FJD {s['total_sent_or_spent']} across {s['count']} transaction(s).",
                       intent="CHECK_SPENDING")

    @staticmethod
    def _bill(intent, low, state, last, respond, ents=None):
        ents = ents or {}
        pend_biller = (state.get("pending_payment") or {}).get("biller_id")
        biller = state.get("biller_id") if intent == "APPROVE_BILL" else (ents.get("biller") or pend_biller or next(
            (v for k, v in BILLER_WORDS.items() if k in low), None) or CATEGORY_BILLER.get(ents.get("bill_category")))
        if biller is None:
            reg = last("get_registered_billers")
            if reg is None:
                return [("get_registered_billers", {})]
            return respond("CLARIFICATION_REQUIRED", "Which bill would you like to pay? You have: "
                           + ", ".join(b["name"] for b in reg.get("billers", [])) + ".", awaiting="biller", intent="BILL_PAY")
        if intent == "IMPACT":
            bill = last("get_outstanding_bill")
            if bill is None:
                return [("get_outstanding_bill", {"biller_id": biller})]
            if not bill.get("ok", True):
                return respond("MESSAGE", bill.get("message", "I couldn't find that bill."), intent="BILL_PAY")
            if not bill.get("has_outstanding_bill"):
                return respond("MESSAGE", f"You have no outstanding {bill['biller_name']} bill.", intent="BILL_PAY")
            floor = ents.get("remaining_balance") or (_amount(low.split("still have")[-1]) if "still have" in low else None)
            impact = last("calculate_payment_impact")
            if impact is None:
                return [("calculate_payment_impact", {"transaction_type": "bill_payment", "amount": bill["amount"],
                                                      **({"minimum_remaining_balance": floor} if floor else {})})]
            ok = impact.get("meets_minimum_remaining_balance", impact.get("sufficient_funds"))
            verdict = "Yes" if ok else "No"
            msg = (f"{verdict}. Your {bill['biller_name']} bill is FJD {impact['amount']} (fee FJD {impact['fee']}), "
                   f"so FJD {impact['remaining_balance']} would be left")
            msg += f", {'above' if ok else 'below'} your FJD {impact['minimum_remaining_balance']}." if floor else "."
            msg += " Would you like me to prepare the payment?" if impact.get("sufficient_funds") else ""
            return respond("MESSAGE", msg, awaiting="approval_to_prepare" if impact.get("sufficient_funds") else None,
                           intent="BILL_PAY")
        cons = last("prepare_consolidated_payment")
        if cons is not None:
            return MockPolicyProvider._after_consolidation(cons, respond, "BILL_PAY")
        prep = last("prepare_bill_payment")
        if prep is None:
            amt = (ents.get("amount") or {}).get("value") if intent == "BILL" else None
            if amt is None and (state.get("pending_payment") or {}).get("kind") == "bill_payment":
                amt = state["pending_payment"].get("amount")
            src = MockPolicyProvider._source(state, ents)
            return [("prepare_bill_payment", {"biller_id": biller, **({"amount": amt} if amt else {}),
                                              **({"source_bucket_id": src} if src else {})})]
        if not prep.get("ok", True):
            return MockPolicyProvider._prepare_failed(prep, respond, "BILL_PAY")
        return respond("NAVIGATE_TO_BILL_PAYMENT_CONFIRMATION", "Please review the payment.",
                       draft_id=prep["draft_id"], intent="BILL_PAY")

    @staticmethod
    def _transfer(text, low, state, earlier, selected_note, last, respond, ents=None):
        ents = ents or {}
        candidates = state.get("contact_candidates") or []
        contact = state.get("selected_contact")
        name = None
        if selected_note:
            contact = {"name": selected_note.group(1), "contact_id": selected_note.group(2)}
        elif candidates:
            idx = next((v for k, v in ORDINALS.items() if re.search(rf"\b{k}\b", low)), None)
            pick = candidates[idx] if idx is not None and abs(idx) <= len(candidates) else None
            pick = pick or next((c for c in candidates if c["name"].lower() in low or
                                 c["name"].split()[-1].lower() in low.split()), None)
            if pick:
                contact = {"name": pick["name"], "contact_id": pick["contact_id"]}
        m = NAME.search(text)
        written = m.group(1) if m else ents.get("recipient")
        if written and not selected_note and not (contact and written.lower() in contact["name"].lower()):
            name, contact = written, None
        ent_amount = ents.get("amount") or {}
        if ent_amount.get("status") in ("ambiguous", "malformed"):
            return respond("CLARIFICATION_REQUIRED", "How much exactly would you like to send?", awaiting="amount",
                           intent="TRANSFER_MONEY")
        amount = ent_amount.get("value") or (_amount(text) if not ents else None)
        if amount is None:
            amount = state.get("amount") or next((a for a in (_amount(e) for e in reversed(earlier)) if a), None) \
                if state.get("intent") == "TRANSFER_MONEY" else None
        if contact is None:
            if name is None:
                return respond("CLARIFICATION_REQUIRED", "Who would you like to send money to?", awaiting="recipient",
                               intent="TRANSFER_MONEY", pending_amount=amount)
            found = last("search_contacts")
            if found is None:
                return [("search_contacts", {"search_term": name})]
            if found.get("count") == 0:
                return respond("CLARIFICATION_REQUIRED", f"I couldn't find '{name}' in your contacts. Who should I send "
                               "it to?", awaiting="recipient", intent="TRANSFER_MONEY", pending_amount=amount)
            if found.get("count", 0) > 1:
                return respond("CONTACT_SELECTION_REQUIRED", f"You have {found['count']} contacts called {name}. "
                               "Which one?", contact_ids=[c["contact_id"] for c in found["matches"]],
                               awaiting="contact_selection", intent="TRANSFER_MONEY", pending_amount=amount)
            contact = found["matches"][0]
        if amount is None:
            return respond("CLARIFICATION_REQUIRED", f"How much would you like to send to {contact['name']}?",
                           awaiting="amount", intent="TRANSFER_MONEY")
        cons = last("prepare_consolidated_payment")
        if cons is not None:
            return MockPolicyProvider._after_consolidation(cons, respond, "TRANSFER_MONEY")
        bk = ents.get("buckets") or {}
        dest = (state.get("pending_payment") or {}).get("destination_bucket_id")
        if bk.get("recipient_bucket"):
            rr = last("get_recipient_buckets")
            if rr is None:
                return [("get_recipient_buckets", {"contact_id": contact["contact_id"],
                                                   "search": bk["recipient_bucket"]["customer_wrote"]})]
            if not rr.get("ok", True) or rr.get("search_status") != "resolved":
                return respond("RECIPIENT_BUCKET_SELECTION_REQUIRED", f"Which of {contact['name']}'s buckets?",
                               awaiting="destination_bucket", intent="TRANSFER_MONEY", pending_amount=amount)
            dest = rr["buckets"][0]["bucket_id"]
        prep = last("prepare_transfer")
        if prep is None:
            src = MockPolicyProvider._source(state, ents)
            return [("prepare_transfer", {"contact_id": contact["contact_id"], "amount": amount,
                                          **({"source_bucket_id": src} if src else {}),
                                          **({"destination_bucket_id": dest} if dest else {})})]
        if not prep.get("ok", True):
            return MockPolicyProvider._prepare_failed(prep, respond, "TRANSFER_MONEY")
        return respond("NAVIGATE_TO_TRANSFER_CONFIRMATION", "Please review the transfer.", draft_id=prep["draft_id"],
                       intent="TRANSFER_MONEY")

    # -------------------------------------------------------------- buckets
    @staticmethod
    def _source(state, ents):
        """The source bucket the customer named (resolved by code) or chose earlier in THIS task; never a guess."""
        src = (ents.get("buckets") or {}).get("source_bucket") or {}
        if src.get("status") == "resolved":
            return src["bucket_id"]
        if state.get("source_bucket"):         # chosen / named earlier in this task (the backend resets it per task)
            return state["source_bucket"]["bucket_id"]
        return None

    @staticmethod
    def _prepare_failed(prep, respond, intent):
        code = prep.get("error")
        if code == "CONSOLIDATION_AVAILABLE":
            return [("prepare_consolidated_payment", {"plan_id": prep["details"]["plan_id"]})]
        if code in ("SOURCE_BUCKET_REQUIRED", "SOURCE_BUCKET_INELIGIBLE") and (prep.get("details") or {}).get("eligible_buckets"):
            return respond("BUCKET_SELECTION_REQUIRED", "Which bucket would you like to use?", awaiting="source_bucket",
                           intent=intent)
        if code == "INSUFFICIENT_ELIGIBLE_FUNDS":
            return respond("INSUFFICIENT_ELIGIBLE_FUNDS", "You don't have enough eligible funds.", intent=intent)
        if str(code).startswith("RECIPIENT_") and (prep.get("details") or {}).get("alternatives"):
            return respond("RECIPIENT_BUCKET_SELECTION_REQUIRED", "Which of their buckets?",
                           awaiting="destination_bucket", intent=intent)
        return respond("MESSAGE", prep["message"] + " Nothing was prepared.", intent=intent)

    @staticmethod
    def _after_consolidation(cons, respond, intent):
        if cons.get("ok", True):
            return respond("NAVIGATE_TO_CONSOLIDATED_PAYMENT_CONFIRMATION", "Please review the plan.",
                           draft_id=cons["draft_id"], intent=intent)
        return MockPolicyProvider._prepare_failed(cons, respond, intent)

    @staticmethod
    def _buckets(text, low, last, respond, ents):
        bk = ents.get("buckets") or {}
        if "actually spend" in low or "can i spend" in low:
            return [("get_available_balance", {})] if last("get_available_balance") is None else \
                respond("SHOW_BALANCE", "Here is what you can spend.", intent="CHECK_BALANCE")
        ref = bk.get("bucket") or bk.get("source_bucket") or {}
        term = ref.get("customer_wrote")
        if term is None:
            m = re.search(r"\b(?:in|of)\s+(?:my\s+)?([a-z][a-z' ]{2,30}?)(?:\s+bucket)?\s*\??$", low)
            term = m.group(1) if m and m.group(1) not in ("total", "all") else None
        if term and not re.search(r"\ball\b", low):
            found = last("search_buckets")
            if found is None:
                return [("search_buckets", {"search_term": term})]
            if found.get("ok", True) and found.get("matches"):
                return respond("SHOW_BUCKETS", "Here is that bucket.", bucket_ids=[b["bucket_id"] for b in found["matches"]],
                               intent="CHECK_BALANCE")
        if last("get_customer_buckets") is None:
            return [("get_customer_buckets", {})]
        return respond("SHOW_BUCKETS", "Here are your buckets.", intent="CHECK_BALANCE")

    @staticmethod
    def _bucket_transfer(state, last, respond, ents):
        bk = ents.get("buckets") or {}
        pend = state.get("pending_payment") or {}
        amount = (ents.get("amount") or {}).get("value") or pend.get("amount") or state.get("amount")
        dst = bk.get("destination_bucket") or {}
        src = bk.get("source_bucket") or {}
        dst_id = dst.get("bucket_id") or pend.get("destination_bucket_id") or (state.get("destination_bucket") or {}).get("bucket_id")
        src_id = src.get("bucket_id") or pend.get("source_bucket_id") or (state.get("source_bucket") or {}).get("bucket_id") \
            if pend else src.get("bucket_id")
        if dst.get("status") == "ambiguous" or src.get("status") == "ambiguous":
            return respond("BUCKET_SELECTION_REQUIRED", "Which bucket do you mean?",
                           awaiting="destination_bucket" if dst.get("status") == "ambiguous" else "source_bucket",
                           intent="BUCKET_TRANSFER", pending_amount=amount)
        if amount is None:
            return respond("CLARIFICATION_REQUIRED", "How much would you like to move?", awaiting="amount",
                           intent="BUCKET_TRANSFER")
        if not dst_id:
            return respond("CLARIFICATION_REQUIRED", "Which bucket should the money go into?",
                           awaiting="destination_bucket", intent="BUCKET_TRANSFER", pending_amount=amount)
        if not src_id:
            el = last("get_eligible_source_buckets")
            if el is None:
                return [("get_eligible_source_buckets", {"transaction_type": "internal_transfer", "amount": amount,
                                                         "destination_bucket_id": dst_id})]
            if el.get("eligible_buckets"):
                return respond("BUCKET_SELECTION_REQUIRED", "Which bucket should the money come from?",
                               awaiting="source_bucket", intent="BUCKET_TRANSFER")
            return respond("MESSAGE", "None of your buckets can move that amount.", intent="BUCKET_TRANSFER")
        prep = last("prepare_bucket_transfer")
        if prep is None:
            return [("prepare_bucket_transfer", {"source_bucket_id": src_id, "destination_bucket_id": dst_id,
                                                 "amount": amount})]
        if not prep.get("ok", True):
            return respond("MESSAGE", prep["message"] + " Nothing was moved.", intent="BUCKET_TRANSFER")
        return respond("NAVIGATE_TO_BUCKET_TRANSFER_CONFIRMATION", "Please review the move.", draft_id=prep["draft_id"],
                       intent="BUCKET_TRANSFER")

    @staticmethod
    def _afford(text, low, state, last, respond, ents):
        """Affordability questions: answered from backend checks; nothing is prepared."""
        bk = ents.get("buckets") or {}
        src = (bk.get("source_bucket") or bk.get("bucket") or {})
        amount = (ents.get("amount") or {}).get("value")
        biller = ents.get("biller") or next((v for k, v in BILLER_WORDS.items() if k in low), None)
        kind = "bill_payment" if (biller or re.search(r"\bbill\b", low)) else "transfer"
        if kind == "bill_payment" and amount is None and biller:
            bill = last("get_outstanding_bill")
            if bill is None:
                return [("get_outstanding_bill", {"biller_id": biller})]
            amount = bill.get("amount") if bill.get("has_outstanding_bill") else None
        if amount is None:
            if src.get("status") == "resolved":
                found = last("search_buckets")
                if found is None:
                    return [("search_buckets", {"search_term": src["customer_wrote"]})]
                return respond("SHOW_BUCKETS", "Here is what that bucket has.",
                               bucket_ids=[b["bucket_id"] for b in found.get("matches", [])], intent="CHECK_BALANCE")
            return respond("CLARIFICATION_REQUIRED", "How much do you want to check?", awaiting="amount")
        impact = last("calculate_payment_impact")
        if impact is None:
            args = {"transaction_type": kind, "amount": amount}
            if src.get("status") == "resolved":
                args["source_bucket_id"] = src["bucket_id"]
            if biller:
                args["biller_id"] = biller
            return [("calculate_payment_impact", args)]
        if not impact.get("ok", True):
            return respond("MESSAGE", impact.get("message", "I couldn't check that."))
        sb = impact.get("source_bucket")
        if sb:
            if sb.get("affordable_from_this_bucket"):
                msg = f"Yes. Your {sb['name']} bucket can cover FJD {impact['total_debit']} including the fee."
            else:
                msg = f"Not from your {sb['name']} bucket."
                msg += (" Another bucket can cover it." if impact["funding"] == "single_bucket" else
                        " It could be covered by combining buckets." if impact["funding"] == "consolidation" else
                        " You don't have enough eligible funds for it.")
        else:
            msg = {"single_bucket": f"Yes. FJD {impact['total_debit']} including the fee can come from one of your buckets.",
                   "consolidation": f"Not from a single bucket, but FJD {impact['total_debit']} including the fee is "
                                    "possible by combining your buckets.",
                   "insufficient_eligible_funds": "No. You don't have enough eligible funds for that, even across your "
                                                  "buckets."}[impact["funding"]]
        return respond("MESSAGE", msg + " Nothing has been prepared.")
