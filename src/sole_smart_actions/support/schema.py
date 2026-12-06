"""FAQ knowledge-base schema (extends the supplied ``sole_faq.json`` schema without breaking it).

Supplied schema (version 1)::

    {"schema_version": 1, "prepared": "...", "sources": {id: {type|url|title|date|note}}, "entries": [
        {"id", "category", "question", "aliases", "answer", "language", "status", "version", "sources": [{id, section}],
         "review_note"}]}

Version 2 adds optional metadata per entry (all defaulted when reading version 1): keywords, created_at, updated_at,
last_reviewed_at, reviewed_by, effective_date, sensitive (explicit override), synthetic, translations, origin,
query_variants_fj_draft. ``translations.<lang>`` (e.g. ``fj``) carries a prepared question / answer / aliases with its
own status, provenance, source_type, sources and an audit-only ``source_answer``. English-only records are unchanged.
Statuses: ``draft`` (unverified), ``approved`` (customer-facing), ``blocked`` (never used: conflicting / unverified
sensitive content), ``retired`` (deactivated). Validation errors are collected, never raised one at a time, so the
admin page and the reload log can show all of them.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

STATUSES = ("draft", "approved", "blocked", "retired")
LANGUAGES = ("en", "fj", "mixed")
ID_PATTERN = re.compile(r"^FAQ-\d{3,6}$")
SCHEMA_VERSION = 2


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str = Field(..., min_length=1, max_length=40)
    section: str | None = Field(None, max_length=60)


TRANSLATION_STATUSES = ("draft", "approved", "blocked", "retired")
SOURCE_TYPES = ("official_source_transcription", "official_source_adapted", "ai_translation", "human_translation",
                "manual")
SOURCE_TYPE_LABELS = {
    "official_source_transcription": "official Sole source, transcribed",
    "official_source_adapted": "official Sole source, adapted",
    "ai_translation": "AI translation (needs native-speaker review)",
    "human_translation": "human translation",
    "manual": "written by staff",
}


class Translation(BaseModel):
    """A prepared answer in another language (e.g. iTaukei ``fj``), with its OWN approval status and provenance.

    * ``status`` is independent of the English record's status, but a blocked / retired record blocks every language.
    * ``source_type`` distinguishes official source transcriptions, adapted official content and AI translations. An
      official (possibly historical) source is never treated as current or approved by itself: approval is a status.
    * ``source_answer`` keeps the original source text for AUDITING ONLY: it is never indexed for retrieval and never
      returned to customers (``source_answer_usage`` documents this).
    """
    model_config = ConfigDict(extra="allow")          # forward compatible (e.g. question_origin)
    question: str = Field("", max_length=300)
    answer: str = Field(..., min_length=1, max_length=4000)
    aliases: list[str] = Field(default_factory=list)  # questions in this language, including mixed-language variants
    status: Literal["draft", "approved", "blocked", "retired"] = "draft"
    provenance: str | None = Field(None, max_length=400)
    source_type: Literal["official_source_transcription", "official_source_adapted", "ai_translation",
                         "human_translation", "manual"] | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    source_answer: str | None = Field(None, max_length=6000)        # audit only
    source_answer_usage: str | None = Field(None, max_length=120)
    related_website_page: int | None = None
    reviewed_by: str | None = Field(None, max_length=80)
    last_reviewed_at: str | None = None
    version: int = Field(1, ge=1)

    @field_validator("aliases")
    @classmethod
    def _aliases(cls, v: list[str]) -> list[str]:
        out, seen = [], set()
        for t in v:
            t = " ".join(str(t).split())
            if t and t.lower() not in seen:
                if len(t) > 200:
                    raise ValueError("alias longer than 200 characters")
                seen.add(t.lower())
                out.append(t)
        return out[:40]

    @field_validator("answer")
    @classmethod
    def _answer(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v

    def customer_view(self) -> dict:
        """Fields that may reach the answer path (never ``source_answer``)."""
        return {"question": self.question, "answer": self.answer, "status": self.status,
                "source_type": self.source_type, "provenance": self.provenance}


class FAQRecord(BaseModel):
    model_config = ConfigDict(extra="allow")       # unknown fields are kept (forward compatible), not dropped
    id: str
    category: str = Field(..., min_length=1, max_length=40)
    question: str = Field(..., min_length=3, max_length=300)
    aliases: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    answer: str = Field(..., min_length=1, max_length=4000)
    language: Literal["en", "fj", "mixed"] = "en"
    status: Literal["draft", "approved", "blocked", "retired"] = "draft"
    version: int = Field(1, ge=1)
    sources: list[SourceRef] = Field(default_factory=list)
    review_note: str = Field("", max_length=1000)
    created_at: str | None = None
    updated_at: str | None = None
    last_reviewed_at: str | None = None
    reviewed_by: str | None = Field(None, max_length=80)
    effective_date: str | None = None
    sensitive: bool | None = None                  # None = derived from category / content rules
    synthetic: bool = False                        # clearly labelled synthetic demonstration content
    translations: dict[str, Translation] = Field(default_factory=dict)
    origin: str | None = Field(None, max_length=60)  # manual | import | website:<id> | gap:<id>
    # Draft iTaukei / mixed-language ways customers may ask (search only; never shown as answers)
    query_variants_fj_draft: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not ID_PATTERN.match(v):
            raise ValueError("id must look like FAQ-001")
        return v

    @field_validator("aliases", "keywords", "query_variants_fj_draft")
    @classmethod
    def _terms(cls, v: list[str]) -> list[str]:
        out, seen = [], set()
        for t in v:
            t = " ".join(str(t).split())
            if not t:
                continue
            if len(t) > 200:
                raise ValueError("alias/keyword longer than 200 characters")
            if t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if len(out) > 40:
            raise ValueError("at most 40 aliases/keywords")
        return out

    @field_validator("question", "answer", "category")
    @classmethod
    def _text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v

    @field_validator("effective_date")
    @classmethod
    def _date(cls, v):
        if v in (None, ""):
            return None
        date.fromisoformat(v)
        return v


class KnowledgeBaseFile(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: int = Field(1, ge=1, le=SCHEMA_VERSION)
    prepared: str | None = None
    sources: dict[str, dict] = Field(default_factory=dict)
    entries: list[dict]


class ValidationReport(BaseModel):
    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    records: int = 0


def _fmt(exc: ValidationError, prefix: str) -> list[str]:
    return [f"{prefix}{'.'.join(str(p) for p in e['loc']) or 'record'}: {e['msg']}" for e in exc.errors()][:20]


def validate_document(doc) -> tuple[ValidationReport, dict | None, list[FAQRecord]]:
    """Validate a whole knowledge-base document. Returns (report, header, records); records only if valid."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(doc, dict):
        return ValidationReport(ok=False, errors=["the file must contain a JSON object with an 'entries' list"]), None, []
    try:
        head = KnowledgeBaseFile.model_validate(doc)
    except ValidationError as exc:
        return ValidationReport(ok=False, errors=_fmt(exc, "file.")), None, []
    records: list[FAQRecord] = []
    ids: set[str] = set()
    for i, raw in enumerate(head.entries):
        label = raw.get("id", f"#{i + 1}") if isinstance(raw, dict) else f"#{i + 1}"
        try:
            rec = FAQRecord.model_validate(raw)
        except ValidationError as exc:
            errors += _fmt(exc, f"{label}.")
            continue
        if rec.id in ids:
            errors.append(f"{rec.id}: duplicate id")
        ids.add(rec.id)
        for s in rec.sources:
            if s.id not in head.sources and not s.model_extra.get("url"):
                warnings.append(f"{rec.id}: source '{s.id}' is not defined in the top-level sources")
        if "�" in rec.answer or "�" in rec.question:
            warnings.append(f"{rec.id}: text contains a replacement character (damaged encoding)")
        records.append(rec)
    if not head.entries:
        warnings.append("the knowledge base has no entries")
    header = {"schema_version": head.schema_version, "prepared": head.prepared, "sources": head.sources,
              **{k: v for k, v in (head.model_extra or {}).items()}}
    ok = not errors
    return ValidationReport(ok=ok, errors=errors, warnings=warnings, records=len(records)), header, (records if ok else [])


def to_document(header: dict, records: list[FAQRecord]) -> dict:
    """Serialise (version 2). Field order follows the supplied file; empty optional fields are omitted."""
    out_entries = []
    for r in records:
        d = r.model_dump(exclude_none=True)
        for k in ("keywords", "translations", "query_variants_fj_draft"):
            if not d.get(k):
                d.pop(k, None)
        if not d.get("synthetic"):
            d.pop("synthetic", None)
        out_entries.append(d)
    return {"schema_version": SCHEMA_VERSION, "prepared": header.get("prepared"),
            "sources": header.get("sources", {}),
            **{k: v for k, v in header.items() if k not in ("schema_version", "prepared", "sources", "entries")},
            "entries": out_entries}


def next_id(records: list[FAQRecord]) -> str:
    n = max((int(r.id.split("-")[1]) for r in records), default=0) + 1
    return f"FAQ-{n:03d}"
