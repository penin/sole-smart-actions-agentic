"""Localised customer-facing templates (English and iTaukei), kept apart from the financial logic.

Templates only ever receive values computed by the backend (amounts, fees, totals, names, references). The iTaukei
file is a DRAFT pending fluent-speaker review (``fj.json`` ``_status``); a missing iTaukei string falls back to English
and the fallback is reported. Keys starting with ``_`` are metadata, not templates.
"""

from __future__ import annotations

import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = ("en", "fj")


@lru_cache
def _load(lang: str) -> dict:
    path = HERE / f"{lang}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def render(key: str, lang: str | None, **values) -> tuple[str, bool]:
    """(text, fell_back_to_english)."""
    template = _load(lang or "en").get(key) if lang and lang != "en" else None
    fallback = template is None and bool(lang) and lang != "en"
    template = template or _load("en")[key]
    return template.format(**{k: v for k, v in values.items()}), fallback


def review_status(lang: str) -> str:
    """'reviewed' for English; the review marker of other languages (e.g. PENDING_FLUENT_SPEAKER_REVIEW)."""
    return "reviewed" if lang == "en" else str(_load(lang).get("_review", "unknown"))


def period_label(date_range: dict | None, lang: str) -> str:
    """Localised label for a date range produced by multilingual.entities ('this month', 'Tuesday 17 November', ...)."""
    if not date_range:
        return render("period_all", lang)[0]
    label = date_range.get("label", "")
    simple = {"today": "period_today", "yesterday": "period_yesterday", "this week": "period_this_week",
              "last week": "period_last_week", "this month": "period_this_month", "last month": "period_last_month"}
    if label in simple:
        return render(simple[label], lang)[0]
    t = render("weekdays", lang)[0].split(",")
    months = render("months", lang)[0].split(",")
    try:
        start = dt.date.fromisoformat(date_range["start_date"])
    except (KeyError, ValueError):
        return label
    if date_range.get("start_date") == date_range.get("end_date"):
        return render("period_day", lang, weekday=t[start.weekday()], day=start.day, month=months[start.month - 1])[0]
    return render("period_month", lang, month=months[start.month - 1], year=start.year)[0]
