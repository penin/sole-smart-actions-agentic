"""Deterministic number and money normalisation for English, iTaukei (Fijian) and mixed requests.

Why this exists: the configured LLM misreads spelled-out iTaukei amounts (``dua na drau`` = 100 came back as 200 and as
20; ``tini ka lima`` = 15 as 10; see results/multilingual_agent/llm_fijian_probe.json). Amounts must not depend on that.

Supported (every value becomes integer cents, the backend's money representation):

* digits: ``$50``, ``50``, ``$25.50``, ``1,000``, ``FJD 20``, ``20fjd``
* iTaukei numerals: dua 1, rua 2, tolu 3, va 4, lima 5, ono 6, vitu 7, walu 8, ciwa 9, tini 10,
  ``<unit>sagavulu`` (ruasagavulu 20 ... ciwasagavulu 90; also written as two words), ``tini ka <unit>`` 11-19
  (also ``tinikadua``), ``<n> na drau`` hundreds, ``<n> na udolu`` thousands, joined by ``ka``:
  ``rua na drau ka limasagavulu`` = 250
* English number words: one ... nineteen, twenty ... ninety, hundred, thousand (``twenty-five``, ``a hundred``)
* money units after the number: dola, dolla, dollar(s), doller(s), fjd, bucks; cents: sede, cent(s)
  (``lima na dola ka limasagavulu na sede`` = 5.50)

Each number found is a ``Mention`` with a ``kind``: ``money`` (currency sign or unit), ``count`` (followed by a
transactions word, or after "last"/"recent"), ``date`` (day of a month, a year), ``quantity`` (an iTaukei number
followed by ``na <noun>``, e.g. "rua na Jone" = two Jones) or ``bare``. ``resolve_amount`` then decides whether a
message contains exactly one transaction amount; anything ambiguous or malformed is reported, never guessed.

The iTaukei forms above 200 and the compound forms follow standard iTaukei numeral conventions; the workbooks only
attest 1-10, the tens and 100/200. They are listed for fluent-speaker review in docs/multilingual_agent.md.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

FJ_UNITS = {"dua": 1, "rua": 2, "tolu": 3, "va": 4, "lima": 5, "ono": 6, "vitu": 7, "walu": 8, "ciwa": 9}
FJ_TENS = {f"{w}sagavulu": 10 * v for w, v in FJ_UNITS.items() if v >= 2}
FJ_TEENS = {f"tinika{w}": 10 + v for w, v in FJ_UNITS.items()}
FJ_WORDS = {**FJ_UNITS, "tini": 10, **FJ_TENS, **FJ_TEENS}
FJ_SCALES = {"drau": 100, "udolu": 1000}
EN_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
           "eighty": 80, "ninety": 90}
EN_WORDS = {**EN_UNITS, **EN_TENS}
EN_SCALES = {"hundred": 100, "thousand": 1000}
DOLLAR_UNITS = {"dola", "dolla", "dollar", "dollars", "doller", "dollers", "dolar", "fjd", "bucks", "fj$"}
CENT_UNITS = {"sede", "cent", "cents"}
COUNT_NOUNS = {"transactions", "transaction", "veisausaumi", "sausaumi", "payments", "transfers", "items", "records",
               "entries", "itukutuku"}
COUNT_BEFORE = {"last", "latest", "recent", "first", "top", "previous", "past"}
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
          "janueri", "feperueri", "maji", "epereli", "jiune", "jiulai", "julai", "okosita", "seviteba",
          "sepiteba", "okotova", "noveba", "tiseba"}
OR_WORDS = {"or", "se"}                                        # "20 or 30", "lima se tini"
_TOKEN = re.compile(r"fj\$|\$|[a-zāēīōū]+(?:-[a-zāēīōū]+)*|\d[\d,]*(?:\.\d+)?[a-z]*|[^\s\w]", re.I)
DIGITS = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$|^\d+(?:\.\d+)?$")


@dataclass
class Mention:
    text: str                       # the customer's own words for this number (kept verbatim)
    cents: int | None               # None when malformed
    kind: str                       # money | count | date | quantity | bare
    source: str                     # digits | fijian_words | english_words
    start: int                      # token index
    end: int                        # token index (exclusive)
    role: str = "transaction"       # transaction | remaining_balance (money only)
    issue: str | None = None        # why the mention cannot be used, if so

    @property
    def value(self) -> str | None:
        return None if self.cents is None else f"{self.cents // 100}.{self.cents % 100:02d}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["value"] = self.value
        return d


@dataclass
class AmountResult:
    status: str                     # none | unique | ambiguous | malformed | question
    value: str | None = None        # "50.00" when unique
    cents: int | None = None
    source_text: str | None = None  # the customer's words, e.g. "lima na dola"
    candidates: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(str(text).lower().replace("’", "'"))


def _split_compound(tok: str) -> list[str]:
    """'twenty-five' -> ['twenty', 'five']; 'rua-sagavulu' -> ['ruasagavulu']."""
    if "-" not in tok or not tok.strip("-"):           # a lone "-" (e.g. "-50") is not a compound word
        return [tok]
    parts = tok.split("-")
    if len(parts) == 2 and parts[1] == "sagavulu":
        return [parts[0] + "sagavulu"]
    return parts


def _normalise(toks: list[str]) -> list[str]:
    out: list[str] = []
    for t in toks:
        out.extend(_split_compound(t))
    # "rua sagavulu" -> "ruasagavulu"; "tini ka lima" stays as three tokens (handled by the parser)
    merged: list[str] = []
    for t in out:
        if t == "sagavulu" and merged and merged[-1] in FJ_UNITS and FJ_UNITS[merged[-1]] >= 2:
            merged[-1] = merged[-1] + "sagavulu"
        else:
            merged.append(t)
    return merged


def _word_value(tok: str) -> tuple[int, str] | None:
    if tok in FJ_WORDS:
        return FJ_WORDS[tok], "fijian_words"
    if tok in EN_WORDS:
        return EN_WORDS[tok], "english_words"
    return None


def _parse_words(toks: list[str], i: int) -> tuple[int, int, str, str | None] | None:
    """Parse a spelled-out number starting at toks[i]. Returns (value, end, source, issue) or None."""
    total, current, last_component, j, source, issue, used = 0, 0, None, i, None, None, False
    while j < len(toks):
        t = toks[j]
        wv = _word_value(t)
        if wv is not None:
            v, src = wv
            source = source or src
            if last_component is not None and last_component < 100 and (
                    (v < 10 and last_component < 10) or (v >= 10 and last_component >= 10) or v > last_component):
                issue = "two numbers in a row (e.g. 'rua tolu'): ambiguous"
            current += v
            last_component, used, j = v, True, j + 1
            continue
        scale = FJ_SCALES.get(t) or EN_SCALES.get(t)
        if scale and (used or t in ("drau", "udolu", "hundred", "thousand")):
            source = source or ("fijian_words" if t in FJ_SCALES else "english_words")
            if scale == 1000:
                total += max(current, 1) * 1000
                current = 0
            else:
                current = max(current, 1) * 100
            last_component, used, j = scale, True, j + 1
            continue
        # connectors inside a number: "rua na drau", "tini ka lima", "one hundred and five", "a hundred"
        nxt = toks[j + 1] if j + 1 < len(toks) else None
        if used and t == "na" and nxt in FJ_SCALES:
            j += 1
            continue
        if used and t in ("ka", "and") and nxt is not None and (_word_value(nxt) or nxt in FJ_SCALES or nxt in EN_SCALES):
            if t == "and" and last_component is not None and last_component < 100:
                break                                 # "five and ten": two numbers, not one
            j += 1
            continue
        if not used and t == "a" and nxt in EN_SCALES:
            j += 1
            continue
        break
    if not used:
        return None
    return total + current, j, source or "english_words", issue


def _digits_value(tok: str) -> tuple[int | None, str | None]:
    """'1,000' -> 100000 cents; '25.50' -> 2550; '20.505' -> malformed."""
    num = re.match(r"^\d[\d,]*(?:\.\d+)?", tok).group(0)
    suffix = tok[len(num):]
    if suffix and suffix not in DOLLAR_UNITS and suffix not in ("st", "nd", "rd", "th"):
        return None, f"'{tok}' mixes digits and letters"
    if not DIGITS.match(num):
        return None, f"'{num}' is not a valid number"
    whole, _, frac = num.replace(",", "").partition(".")
    if len(frac) > 2:
        return None, f"'{num}' has more than two decimal places"
    return int(whole) * 100 + int((frac + "00")[:2]), None


def find_mentions(text: str) -> list[Mention]:
    toks = _normalise(tokens(text))
    out: list[Mention] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        cents, issue, source, end = None, None, None, None
        if re.match(r"^\d", t):
            cents, issue = _digits_value(t)
            source, end = "digits", i + 1
            if issue is None and re.search(r"(st|nd|rd|th)$", t):
                out.append(Mention(t, cents, "date", source, i, end))
                i = end
                continue
        else:
            parsed = _parse_words(toks, i)
            if parsed is None:
                i += 1
                continue
            value, end, source, issue = parsed
            cents = value * 100
            if source == "fijian_words" and t == "dua" and end == i + 1 and _next_is_noun(toks, end):
                i = end                                   # "dua na bili" = "a bill" (article, not a number)
                continue
            if end == i + 1 and t in LONE_WORDS_NOT_NUMBERS and not _unit_follows(toks, end):
                i = end                                   # "the second one", "e dua" (one of them): not an amount
                continue
        # Spoken decimals: "fifty point five" = 50.50, "twenty point two five" = 20.25 (more than 2 places: unclear)
        if cents is not None and issue is None and end < len(toks) and toks[end] == "point":
            k, frac = end + 1, ""
            while k < len(toks) and (toks[k] in DIGIT_WORDS or re.fullmatch(r"\d+", toks[k])):
                frac += DIGIT_WORDS.get(toks[k], toks[k])
                k += 1
            if frac:
                if len(frac) > 2:
                    issue = "more than two decimal places"
                else:
                    cents += int((frac + "0")[:2])
                end = k
        # Negative amounts are never accepted ("-50", "minus fifty"); "5-0" (two numbers) stays ambiguous.
        prev = toks[i - 1] if i > 0 else ""
        prev2 = toks[i - 2] if i > 1 else ""
        if prev in ("minus", "negative") or (prev == "-" and not (re.match(r"^\d", prev2) or _word_value(prev2))):
            issue = "negative amounts are not allowed"
        out.append(_classify(toks, i, end, cents, source, issue))
        i = end
    _merge_cents(out, toks)
    _assign_roles(out, toks)
    return out


LONE_WORDS_NOT_NUMBERS = {"one", "dua"}
DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
               "seven": "7", "eight": "8", "nine": "9"}
_AMOUNT_ONLY_WORDS = ({"$", "fjd", "point", "na", "ka", "and", "or", "se", "e", "a", "please", "kerekere", "just", "only", "mada",
                       "sagavulu", "drau", "udolu", "hundred", "thousand", "minus", "negative"} | DOLLAR_UNITS | CENT_UNITS)


def is_amount_only(text: str) -> bool:
    """True for a reply that is just an amount ("Fifty.", "$50", "lima na dola", "fifty na dola"): used to keep the
    conversation's language and context when it answers an amount question."""
    toks = [t for t in _normalise(tokens(text)) if re.search(r"\w|\$", t)]
    if not toks:
        return False
    ok = all(re.match(r"^\d", t) or _word_value(t) or t in _AMOUNT_ONLY_WORDS or t in FJ_SCALES for t in toks)
    return ok and any(m.kind in ("money", "bare") for m in find_mentions(text))


def _unit_follows(toks, end) -> bool:
    nxt = toks[end:end + 2]
    return bool(nxt) and (nxt[0] in DOLLAR_UNITS | CENT_UNITS | COUNT_NOUNS or (nxt[0] == "na" and len(nxt) > 1
                                                                                 and nxt[1] in DOLLAR_UNITS | CENT_UNITS | COUNT_NOUNS))         or (end >= 2 and toks[end - 2] in ("$", "fjd"))


def _next_is_noun(toks, end) -> bool:
    return (end + 1 < len(toks) and toks[end] == "na" and toks[end + 1] not in DOLLAR_UNITS | CENT_UNITS | COUNT_NOUNS
            and toks[end + 1] not in FJ_SCALES)


def _classify(toks, i, end, cents, source, issue) -> Mention:
    text = " ".join(toks[i:end])
    before = toks[i - 1] if i > 0 else ""
    before2 = toks[i - 2] if i > 1 else ""
    after = toks[end] if end < len(toks) else ""
    after2 = toks[end + 1] if end + 1 < len(toks) else ""
    unit = None
    if before in ("$", "fj$", "fjd") or (before2 in ("$", "fjd") and before in ("e",)):
        unit = "$"
    if after in DOLLAR_UNITS or (after == "na" and after2 in DOLLAR_UNITS):
        unit = "dollars"
    if after in CENT_UNITS or (after == "na" and after2 in CENT_UNITS):
        unit = "cents"
    if source == "digits" and re.search(r"(fjd|dollars?|dola|doller)$", toks[i]):
        unit = "dollars"
    if unit:
        if unit == "cents" and cents is not None:
            cents //= 100
        last = end
        if after in DOLLAR_UNITS | CENT_UNITS:
            last = end + 1
        elif after == "na" and after2 in DOLLAR_UNITS | CENT_UNITS:
            last = end + 2
        start = i - 1 if before in ("$", "fj$", "fjd") else i
        return Mention(" ".join(toks[start:last]).replace("$ ", "$"), cents, "money", source, start, last, issue=issue)
    if after in COUNT_NOUNS or (after == "na" and after2 in COUNT_NOUNS) or before in COUNT_BEFORE:
        return Mention(text, cents, "count", source, i, end, issue=issue)
    if after in MONTHS or before in MONTHS or (source == "digits" and cents is not None and 190000 <= cents <= 210000
                                                and "." not in toks[i] and "," not in toks[i]):
        return Mention(text, cents, "date", source, i, end, issue=issue)
    if source == "fijian_words" and after == "na" and after2:
        return Mention(text, cents, "quantity", source, i, end, issue=issue)      # "rua na Jone" = two Jones
    return Mention(text, cents, "bare", source, i, end, issue=issue)


def _merge_cents(out: list[Mention], toks) -> None:
    """'lima na dola ka limasagavulu na sede' / 'five dollars and fifty cents' -> one money mention."""
    k = 0
    while k + 1 < len(out):
        a, b = out[k], out[k + 1]
        between = toks[a.end:b.start]
        if (a.kind == b.kind == "money" and a.cents is not None and b.cents is not None and between in (["ka"], ["and"], [])
                and any(u in toks[b.start:b.end] for u in CENT_UNITS) and b.cents < 100
                and not any(u in toks[a.start:a.end] for u in CENT_UNITS)):
            out[k] = Mention(" ".join(toks[a.start:b.end]), a.cents + b.cents, "money", a.source, a.start, b.end)
            del out[k + 1]
        k += 1


KEEP_BEFORE = {"keep", "left", "leave", "remaining", "remain", "still", "minimum", "least", "vo", "maintain"}


def _assign_roles(out: list[Mention], toks) -> None:
    """A money mention right after 'keep', 'still have', 'left with', iTaukei 'vo (tiko)' is a balance to keep."""
    for m in out:
        if m.kind not in ("money", "bare"):
            continue
        window = toks[max(0, m.start - 4):m.start]
        after = toks[m.end:m.end + 2]
        if (any(w in KEEP_BEFORE for w in window) and not any(w in ("send", "vakauta", "pay", "sauma", "transfer")
                                                              for w in window[-2:])) or "left" in after:
            m.role = "remaining_balance"


QUESTION_AMOUNT = re.compile(r"\b(e\s+)?vica\s+na\s+(dola|doller|dollars?|ilavo)\b|\bhow much\b", re.I)


def resolve_amount(text: str, *, transaction_context: bool = True, mentions: list[Mention] | None = None) -> AmountResult:
    """Exactly one transaction amount in the message, or why not.

    ``transaction_context`` (a send/pay/transfer request or a pending amount question) lets a bare number such as
    "send 20 to Jone" / "vakauta e lima vei Jone" / "50" count as the amount, as customers write it."""
    ms = mentions if mentions is not None else find_mentions(text)
    bad = [m for m in ms if m.issue and m.kind in ("money", "bare")]
    if bad:
        return AmountResult("malformed", reason=bad[0].issue, candidates=[m.text for m in bad])
    toks = _normalise(tokens(text))
    numeric = [m for m in ms if m.kind in ("money", "bare") and m.role == "transaction"]
    for a, b in zip(numeric, numeric[1:]):                    # "lima se tini na dola", "20 or $30"
        if set(toks[a.end:b.start]) & OR_WORDS and len(toks[a.end:b.start]) <= 2:
            return AmountResult("ambiguous", candidates=list(dict.fromkeys(m.value for m in (a, b))),
                                reason="alternatives given ('or' / 'se')")
    money = [m for m in ms if m.kind == "money" and m.role == "transaction"]
    pool = money or ([m for m in ms if m.kind == "bare" and m.role == "transaction"] if transaction_context else [])
    values = list(dict.fromkeys(m.value for m in pool))
    if not pool:
        if QUESTION_AMOUNT.search(text):
            return AmountResult("question", reason="the customer is asking about an amount, not giving one")
        return AmountResult("none", reason="no amount in the message")
    if len(values) > 1:
        joined = any(toks[a.end:b.start] and set(toks[a.end:b.start]) & OR_WORDS for a, b in zip(pool, pool[1:]))
        return AmountResult("ambiguous", candidates=values, reason=("alternatives given ('or' / 'se')" if joined
                                                                     else "more than one amount in the message"))
    m = pool[0]
    if m.cents is None or m.cents <= 0:
        return AmountResult("malformed", reason="the amount must be greater than zero", candidates=[m.text])
    return AmountResult("unique", value=m.value, cents=m.cents, source_text=m.text,
                        reason="currency unit or sign" if money else "bare number in a transaction request")


def remaining_balance(mentions: list[Mention]) -> str | None:
    vals = [m.value for m in mentions if m.kind in ("money", "bare") and m.role == "remaining_balance" and m.value]
    return vals[0] if len(set(vals)) == 1 else None


def transaction_count(mentions: list[Mention]) -> int | None:
    vals = {m.cents // 100 for m in mentions if m.kind == "count" and m.cents is not None and m.cents % 100 == 0}
    return vals.pop() if len(vals) == 1 else None
