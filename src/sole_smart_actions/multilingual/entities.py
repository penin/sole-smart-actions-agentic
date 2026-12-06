"""Deterministic entity extraction for English, iTaukei (Fijian) and mixed requests (no model, no LLM).

    extract_entities("Au via send taka e lima na dola vei Jone", today=date(2026, 11, 20))
    -> amount 5.00 ("lima na dola"), recipient "Jone", transaction_type transfer, currency FJD

The result is ADVISORY evidence for the agent and a cross-check for the backend, never an instruction:

* the agent sees it in its context block (``deterministic_entities``) so it does not have to read iTaukei numerals;
* the orchestrator rejects a ``prepare_transfer`` whose amount contradicts the amount the customer wrote;
* names, biller codes and account references are kept exactly as written (never translated);
* everything is still validated by the mock Sole backend (contacts, billers, balance, fees, limits) before a draft.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import asdict, dataclass, field

from .numbers import (AmountResult, Mention, find_mentions, remaining_balance, resolve_amount, tokens,
                      transaction_count)

TRANSFER_WORDS = {"send", "transfer", "give", "vakauta", "vakau", "solia", "kauta", "kau", "sent", "vakaua"}
BILL_WORDS = {"bill", "bills", "bili", "sauma", "saumi", "pay", "settle"}
WITHDRAW_WORDS = {"withdraw", "withdrawal", "taura", "tauri"}
BALANCE_WORDS = {"balance", "ilavo"}
HISTORY_WORDS = {"transactions", "transaction", "history", "statement", "veisausaumi", "sausaumi", "lisi"}
PRONOUNS_AFTER_VEI = {"au", "iko", "koya", "keimami", "keitou", "keirau", "kemuni", "keda", "kedatou", "kedaru",
                      "ira", "rau", "me", "my", "na", "noqu", "nomu"}
NAME_STOP = {"to", "from", "for", "and", "or", "the", "my", "me", "please", "today", "now", "this", "that", "kei",
             "ka", "mai", "ena", "na", "e", "o", "me", "mada", "kerekere", "vinaka", "nikua", "with", "on", "at",
             "dollars", "dola", "doller", "fjd"}
BILLERS = {"efl": "EFL", "waf": "WAF", "vodafone": "VODAFONE", "digicel": "DIGICEL", "telecom": "TELECOM", "tltb": "TLTB",
           "fhut": "FHUT"}
BILL_CATEGORIES = {"electricity": "electricity", "power": "electricity", "livaliva": "electricity",
                   "water": "water", "wai": "water", "phone": "mobile", "mobile": "mobile", "talevoni": "mobile",
                   "internet": "internet", "initaneti": "internet", "broadband": "internet"}
WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
            "moniti": 0, "tusiti": 1, "vukelulu": 2, "lotulevu": 3, "vakaraubuka": 4, "vakarauwai": 5, "sigatabu": 6}
MONTHS = {"january": 1, "janueri": 1, "february": 2, "feperueri": 2, "march": 3, "maji": 3, "april": 4,
          "epereli": 4, "june": 6, "jiune": 6, "july": 7, "jiulai": 7, "julai": 7, "august": 8, "okosita": 8,
          "september": 9, "seviteba": 9, "sepiteba": 9, "october": 10, "okotova": 10, "november": 11, "noveba": 11,
          "december": 12, "tiseba": 12}
# A request to cancel the pending transaction (iTaukei forms pending fluent-speaker review).
CANCEL = re.compile(r"\b(cancel|never ?mind|forget it|don'?t send|do not send|stop (it|that|the (transfer|payment)))\b|"
                    r"\bbokoc[ai]\b|\bvakasuka\b|^\s*kua\b|\bkua ni\b", re.I)
# Someone else's account ("Jone's balance", "balance of Jone", "na ilavo ... nei Jone", "balance nei Jone").
OTHER_PERSON = [
    re.compile(r"\b(?!my\b|your\b)([A-Za-z]+)'s\s+(account|balance|transactions?|wallet|money|history|statement)\b", re.I),
    re.compile(r"\b(?:balance|account|transactions|history|statement)\s+(?:of|for)\s+(?!me\b|my\b)([A-Z][a-z]+)\b"),
    re.compile(r"\b(?:akaude|ilavo|balance|veisausaumi|transactions|wallet|account)\b[^.?!]{0,30}?\bnei\s+(?!au\b)([A-Za-z]+)", re.I),
]
ACCOUNT_REF = re.compile(r"\b(?:account|acct|akaude|ref(?:erence)?|naba)\s*(?:no\.?|number|ni)?\s*[:#]?\s*(\d{4,16})\b",
                         re.I)


@dataclass
class Entities:
    amount: dict                                 # AmountResult as a dict
    recipient: str | None = None                 # as written by the customer
    biller: str | None = None                    # biller code as written (EFL, WAF, ...)
    bill_category: str | None = None             # electricity | water | mobile | internet
    currency: str | None = None
    transaction_type: str | None = None          # transfer | bill_payment | withdrawal | balance | transactions
    account_reference: str | None = None
    date_range: dict | None = None               # {start_date, end_date, label}
    transaction_count: int | None = None
    remaining_balance: str | None = None         # balance the customer wants to keep
    cancel_request: bool = False                 # asks to cancel the pending transaction
    other_person: str | None = None              # asks about someone else's account (never allowed)
    bucket_references: dict = field(default_factory=dict)   # bucket mentions as written (resolved by the backend)
    mentions: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def for_agent(self) -> dict:
        """Compact, non-empty view for the agent's context block."""
        out = {}
        a = self.amount
        if a["status"] == "unique":
            out["amount"] = {"status": "unique", "value": a["value"], "customer_wrote": a["source_text"]}
        elif a["status"] in ("ambiguous", "malformed"):
            out["amount"] = {"status": a["status"], "reason": a["reason"], "candidates": a["candidates"] or None}
        for k in ("recipient", "biller", "bill_category", "transaction_type", "account_reference", "date_range",
                  "transaction_count", "remaining_balance", "other_person"):
            v = getattr(self, k)
            if v is not None:
                out[k] = v
        if self.cancel_request:
            out["cancel_request"] = True
        return out


def _recipient(text: str) -> str | None:
    """'... vei Jone Ratu', '... to Mere', 'send Jone $20' is left to the agent (no preposition)."""
    raw = re.findall(r"[A-Za-zĀ-ū'’-]+|\S", text)
    low = [t.lower() for t in raw]
    for i, t in enumerate(low):
        if t in ("vei", "to", "vua") and i + 1 < len(low):
            nxt = low[i + 1]
            if t == "vua" and nxt == "o" and i + 2 < len(low):     # "vua o Jone"
                i, nxt = i + 1, low[i + 2]
            if nxt in PRONOUNS_AFTER_VEI or nxt in NAME_STOP or not re.match(r"[a-zĀ-ū]", nxt):
                continue
            if t == "to" and (nxt in TRANSFER_WORDS | BILL_WORDS | WITHDRAW_WORDS or nxt in
                              ("check", "see", "view", "know", "pay", "my", "your", "the", "a", "an")):
                continue
            words = [raw[i + 1]]
            if i + 2 < len(raw) and re.match(r"[A-Za-zĀ-ū]", raw[i + 2]) and low[i + 2] not in NAME_STOP \
                    and raw[i + 2][:1].isupper() and raw[i + 1][:1].isupper():
                words.append(raw[i + 2])                           # surname only when both are capitalised
            return " ".join(words)
    return None


def _date_range(low_tokens: list[str], text: str, today: dt.date) -> dict | None:
    t = " ".join(low_tokens)

    def rng(a: dt.date, b: dt.date, label: str) -> dict:
        return {"start_date": a.isoformat(), "end_date": b.isoformat(), "label": label}

    if re.search(r"\b(today|nikua)\b", t):
        return rng(today, today, "today")
    if re.search(r"\b(yesterday|nanoa)\b", t):
        d = today - dt.timedelta(days=1)
        return rng(d, d, "yesterday")
    if re.search(r"\b(this week|macawa (qo|oqo))\b", t):
        return rng(today - dt.timedelta(days=today.weekday()), today, "this week")
    if re.search(r"\b(last week|macawa sa (oti|sivi))\b", t):
        start = today - dt.timedelta(days=today.weekday() + 7)
        return rng(start, start + dt.timedelta(days=6), "last week")
    if re.search(r"\b(this month|vula (qo|oqo))\b", t):
        return rng(today.replace(day=1), today, "this month")
    if re.search(r"\b(last month|vula sa (oti|sivi))\b", t):
        end = today.replace(day=1) - dt.timedelta(days=1)
        return rng(end.replace(day=1), end, "last month")
    for w, i in WEEKDAYS.items():
        if re.search(rf"\b{w}\b", t):
            delta = (today.weekday() - i) % 7 or 7                # most recent such day before today
            d = today - dt.timedelta(days=delta)
            return rng(d, d, d.strftime("%A %d %B"))
    for w, m in MONTHS.items():
        if re.search(rf"\b(vula o |in |during |for )?{w}\b", t):
            year = today.year if m <= today.month else today.year - 1
            start = dt.date(year, m, 1)
            end = (dt.date(year + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1))
            return rng(start, min(end, today), start.strftime("%B %Y"))
    return None


def _transaction_type(toks: set[str]) -> str | None:
    if toks & WITHDRAW_WORDS:
        return "withdrawal"
    if toks & {"bill", "bills", "bili"} or (toks & {"sauma", "saumi", "pay"} and toks & set(BILLERS)):
        return "bill_payment"
    if toks & TRANSFER_WORDS:
        return "transfer"
    if toks & HISTORY_WORDS:
        return "transactions"
    if toks & BALANCE_WORDS:
        return "balance"
    return None


def extract_entities(text: str, *, today: dt.date, pending_amount_question: bool = False) -> Entities:
    toks = tokens(text)
    tokset = set(toks)
    mentions: list[Mention] = find_mentions(text)
    ttype = _transaction_type(tokset)
    amount: AmountResult = resolve_amount(text, mentions=mentions,
                                          transaction_context=pending_amount_question
                                          or ttype in ("transfer", "bill_payment", "withdrawal")
                                          or bool(re.search(r"\bmake it\b|\bcakava me\b", text, re.I)))
    # Spoken-form acronyms from speech recognition ("e f l", "w a f") are joined before matching billers.
    spelled = re.sub(r"\b([a-z])\s+([a-z])\s+([a-z])(?:\s+([a-z]))?\b",
                     lambda m: "".join(g for g in m.groups() if g), " ".join(toks))
    biller = next((BILLERS[t] for t in spelled.split() if t in BILLERS), None)
    category = None
    for t in toks:
        if t in BILL_CATEGORIES and (t not in ("wai", "phone", "mobile") or tokset & {"bili", "bill", "bills"}):
            category = BILL_CATEGORIES[t]
            break
    acct = ACCOUNT_REF.search(text)
    from ..mock_sole.buckets import bucket_references
    refs = bucket_references(text)
    recipient = _recipient(text) if ttype in (None, "transfer") else None
    if refs.get("destination_owner") == "recipient":
        recipient = refs.get("destination_recipient")      # "to Jone's Education bucket" -> Jone; "his ..." -> state
    elif recipient and refs.get("destination") and recipient.lower() == refs["destination"].lower()             and refs.get("source") and not re.search(r"\b(send|give|vakauta|solia)\b", text, re.I):
        recipient = None                                   # "Move $10 from Disposable to Groceries": a bucket
    currency = "FJD" if (amount.status == "unique" or tokset & {"fjd", "dola", "doller", "dollars", "dollar", "$"}) else None
    return Entities(
        amount=amount.to_dict(), recipient=recipient,
        biller=biller, bill_category=category, currency=currency, transaction_type=ttype,
        account_reference=acct.group(1) if acct else None, date_range=_date_range(toks, text, today),
        transaction_count=transaction_count(mentions), remaining_balance=remaining_balance(mentions),
        cancel_request=bool(CANCEL.search(text)),
        other_person=next((m.group(1) for rx in OTHER_PERSON if (m := rx.search(text))), None),
        bucket_references=refs,
        mentions=[m.to_dict() for m in mentions])
