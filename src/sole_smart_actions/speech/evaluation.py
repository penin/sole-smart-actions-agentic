"""Speech recognition evaluation: raw ASR accuracy, financially critical fields, and downstream recovery.

Raw ASR (what the model wrote) is scored separately from what the banking pipeline recovers afterwards: a recipient
transcribed as "Johnny" and then recovered through contact suggestions is still an ASR name error.

Per recording (manifest row with a reference transcript written in SPOKEN form, as the speaker said it):
* word / character error rate (lower-case, punctuation removed: the model outputs unpunctuated lower-case text);
* recipient name accuracy (each reference name word appears in the transcript);
* contact recovery: exact contact found / suggested (customer would pick it) / wrong contact suggested / not found;
* amount accuracy (deterministic money parser on reference vs transcript; a wrong amount is a CRITICAL error);
* biller accuracy, intent preservation (same classifier route and intent for reference and transcript);
* latency, audio duration, real-time factor.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata

from ..mock_sole import CustomerContext, MockSoleBank
from ..multilingual.entities import extract_entities


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    """Spoken form of 0-999999, as references are written ("one hundred", "twenty five")."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + number_words(n % 100))
    return number_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + number_words(n % 1000))


def _spoken_numbers(t: str) -> str:
    """'$50' -> 'fifty dollars', '20' -> 'twenty': Whisper writes digits, references are written as spoken."""
    def money(m):
        whole = int(m.group(1).replace(",", ""))
        return f" {number_words(whole)} dollars " if whole < 1_000_000 else m.group(0)
    t = re.sub(r"\$\s?(\d[\d,]*)(?:\.00)?(?!\d)(\s+dollars?)?", money, t)
    return re.sub(r"(?<![\w.])(\d{1,6})(?![\w.])", lambda m: f" {number_words(int(m.group(1)))} ", t)


def normalise(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", str(text)).lower().replace("’", "'")
    t = _spoken_numbers(t)
    t = re.sub(r"[^\w\s'$.]", " ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)                    # keep decimal points only
    return t.split()


def _edit(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    r, h = normalise(reference), normalise(hypothesis)
    return _edit(r, h) / max(1, len(r))


def cer(reference: str, hypothesis: str) -> float:
    r, h = " ".join(normalise(reference)), " ".join(normalise(hypothesis))
    return _edit(list(r), list(h)) / max(1, len(r))


def score_row(row: dict, transcript: str, *, bank: MockSoleBank | None = None, router=None,
              customer: str = "CUST-001", today: dt.date | None = None) -> dict:
    bank = bank or MockSoleBank()
    today = today or bank.today
    ref = row.get("reference_text", "")
    words = set(normalise(transcript))
    out = {"wer": round(wer(ref, transcript), 4), "cer": round(cer(ref, transcript), 4)}

    expected_recipient = (row.get("expected_recipient") or "").strip()
    if expected_recipient:
        name_words = [w for w in normalise(expected_recipient)]
        out["recipient_transcribed_correctly"] = all(w in words for w in name_words)
        ent = extract_entities(transcript, today=today)
        heard = ent.recipient or ""
        out["recipient_heard"] = heard or None
        ctx = CustomerContext(customer)
        exact = bank.search_contacts(ctx, heard) if heard else []
        suggestions = bank.suggest_contacts(ctx, heard) if heard and not exact else []
        target = expected_recipient.lower()

        def is_target(c):
            n = c["name"].lower()
            return n == target or n.startswith(target + " ") or target in n

        if exact and any(is_target(c) for c in exact):
            rec = "exact"
        elif suggestions and any(is_target(c) for c in suggestions):
            rec = "suggested"
        elif exact or suggestions:
            rec = "wrong_contact"
        else:
            rec = "not_found"
        out["contact_recovery"] = rec
        out["contact_suggestions"] = [c["name"] for c in (exact or suggestions)]
        out["incorrect_contact_suggestion"] = rec == "wrong_contact" or (
            rec == "suggested" and any(not is_target(c) for c in suggestions))

    expected_amount = (row.get("expected_amount") or "").strip()
    if expected_amount:
        a = extract_entities(transcript, today=today, pending_amount_question=True).amount
        got = a.get("value")
        out["amount_heard"] = got
        out["amount_correct"] = got is not None and float(got) == float(expected_amount)
        out["amount_critical_error"] = got is not None and not out["amount_correct"]     # a WRONG amount, not a missing one

    expected_biller = (row.get("expected_biller") or "").strip().upper()
    if expected_biller:
        e = extract_entities(transcript, today=today)
        out["biller_correct"] = (e.biller or "").upper() == expected_biller or expected_biller.lower() in words

    if router is not None and ref:
        try:
            pr, pt = router.predict(ref), router.predict(transcript)
            out["intent_reference"], out["intent_transcript"] = pr.intent, pt.intent
            out["language_reference"], out["language_transcript"] = pr.input_language, pt.input_language
            out["intent_preserved"] = pr.intent == pt.intent and pr.intent is not None
        except Exception as exc:                                  # e.g. Goldfish weights missing
            out["intent_error"] = type(exc).__name__
    return out


def summarise(rows: list[dict]) -> dict:
    def rate(key):
        xs = [r[key] for r in rows if key in r and r[key] is not None]
        return (sum(bool(x) for x in xs) / len(xs), len(xs)) if xs else (None, 0)

    def mean(key):
        xs = [r[key] for r in rows if r.get(key) is not None]
        return sum(xs) / len(xs) if xs else None

    out = {"recordings": len(rows), "wer_mean": mean("wer"), "cer_mean": mean("cer"), "latency_ms_mean": mean("latency_ms"),
           "audio_seconds_mean": mean("audio_duration_s"), "real_time_factor_mean": mean("real_time_factor")}
    for key in ("recipient_transcribed_correctly", "amount_correct", "amount_critical_error", "biller_correct",
                "intent_preserved", "incorrect_contact_suggestion"):
        out[key], out[key + "_n"] = rate(key)
    rec = [r["contact_recovery"] for r in rows if "contact_recovery" in r]
    if rec:
        out["contact_recovered_rate"] = sum(x in ("exact", "suggested") for x in rec) / len(rec)
        out["contact_recovery_counts"] = {k: rec.count(k) for k in ("exact", "suggested", "wrong_contact", "not_found")}
    return out
