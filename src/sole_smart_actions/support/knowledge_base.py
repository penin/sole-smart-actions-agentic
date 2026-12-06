"""Knowledge-base management: loading, validation, hot reload, versioned edits, approval workflow, duplicates, conflicts.

The knowledge base is independent of the intent classifiers: adding or changing an FAQ never retrains or redeploys a
model. Every change goes through one path:

    lock file -> re-read the file on disk -> apply the change -> validate the WHOLE document -> keep the previous
    version of each changed record (history) -> atomic write -> reload -> rebuild the index -> atomic snapshot swap

Requests always read one immutable ``Snapshot`` (records + index + version). A rebuild prepares a new snapshot and
swaps the reference in one assignment, so a request in progress keeps using the snapshot it started with. If the
file on disk becomes invalid (hand edit, bad import, OneDrive conflict copy), the last valid snapshot stays in use
and the error is logged for the admin page.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from ..config import rel, resolve
from .retriever import IndexedDoc, Retriever, make_retriever, normalize_text
from .schema import (SOURCE_TYPE_LABELS, STATUSES, FAQRecord, Translation, ValidationReport, next_id, now_iso,
                     to_document, validate_document)
from .settings import SupportSettings
from .storage import append_jsonl, atomic_write_json, file_lock, read_json, read_jsonl

EDITABLE = ("category", "question", "aliases", "keywords", "answer", "language", "sources", "review_note",
            "effective_date", "sensitive", "translations", "synthetic", "query_variants_fj_draft")
CONTENT_FIELDS = ("category", "question", "aliases", "keywords", "answer", "language", "translations",
                  "query_variants_fj_draft")
TRANSLATION_CONTENT = ("question", "answer", "aliases")
# Record fields compared by the three-way merge import (metadata such as timestamps is never imported over local values)
MERGE_FIELDS = ("category", "question", "aliases", "keywords", "answer", "language", "sources", "review_note",
                "effective_date", "sensitive", "synthetic", "query_variants_fj_draft")
NUMBER = re.compile(r"(?:fjd|\$)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:fjd|days?|hours?|%|percent)|\b\d[\d,]*(?:\.\d+)?\b",
                    re.I)
NEGATION = re.compile(r"\b(not|cannot|can't|unavailable|no longer|never|isn't|aren't|doesn't|don't)\b", re.I)


class KnowledgeBaseError(Exception):
    def __init__(self, message: str, errors: list[str] | None = None, status: int = 400):
        super().__init__(message)
        self.message, self.errors, self.status = message, errors or [], status


@dataclass(frozen=True)
class Snapshot:
    header: dict
    records: tuple
    by_id: dict
    retriever: Retriever
    version: str
    revision: int
    path: str
    source_kind: str               # private | public_demo
    loaded_at: str
    index_built_at: str
    index_build_ms: float
    file_sig: tuple
    warnings: tuple = ()


def _numbers(text: str) -> set[str]:
    return {re.sub(r"\s+", "", m.lower()).replace(",", "") for m in NUMBER.findall(text or "")}


def indexed_text(r: FAQRecord) -> str:
    """What the retriever sees for a record (ONE document per FAQ id, so every language variant of a question finds
    the same record): English question (twice: the strongest signal), aliases, keywords, category and answer; for
    each translation its question (twice), aliases and prepared answer; draft iTaukei / mixed query variants.
    ``source_answer`` (original source text, audit only) is never indexed."""
    parts = [r.question, r.question, *r.aliases, *r.keywords, r.category.replace("_", " "), r.answer]
    for t in r.translations.values():
        parts += [t.question, t.question, *t.aliases, t.answer]
    parts += list(r.query_variants_fj_draft)
    return "\n".join(p for p in parts if p)


def indexed_views(r: FAQRecord) -> list[tuple[str, str]]:
    """Separate TF-IDF documents per language for one record (scored as the best view, deduplicated by FAQ id), so
    adding an iTaukei translation does not dilute the English match and vice versa:
    English view (question x2, aliases, keywords, category, answer); one view per translation (question x2, aliases,
    prepared answer, plus the draft iTaukei / mixed query variants). Returns (view language, text);
    ``source_answer`` is never indexed. English questions are matched against English views only."""
    views = [("en", "\n".join(p for p in [r.question, r.question, *r.aliases, *r.keywords,
                                          r.category.replace("_", " "), r.answer] if p))]
    for lang, t in r.translations.items():
        extra = list(r.query_variants_fj_draft) if lang == "fj" else []
        views.append((lang, "\n".join(p for p in [t.question, t.question, *t.aliases, *extra, t.answer] if p)))
    if r.query_variants_fj_draft and "fj" not in r.translations:
        views.append(("fj", "\n".join([*r.query_variants_fj_draft, r.category.replace("_", " ")])))
    return views


def record_questions(r: FAQRecord) -> dict[str, list[str]]:
    """Every way the record's question is phrased, by language (semantic index views, admin page)."""
    out = {"en": [r.question, *r.aliases]}
    for lang, t in r.translations.items():
        out.setdefault(lang, []).extend(x for x in [t.question, *t.aliases] if x)
    if r.query_variants_fj_draft:
        out.setdefault("variants", []).extend(r.query_variants_fj_draft)
    return out


class KnowledgeBaseService:
    def __init__(self, settings: SupportSettings | None = None):
        self.settings = settings or SupportSettings.load()
        self.cfg = self.settings.cfg
        self.runtime = resolve(self.settings.runtime_dir)
        self._lock = threading.RLock()
        self._snap: Snapshot | None = None
        self._last_check = 0.0
        self.last_error: dict | None = None
        self.listeners: list = []                     # callables(snapshot) run after a new version is live
        self._watcher: threading.Thread | None = None
        self._stop = threading.Event()
        self.reload(force=True)
        if self._snap is None:
            raise KnowledgeBaseError(f"no valid knowledge base could be loaded ({(self.last_error or {}).get('message')})",
                                     (self.last_error or {}).get("errors"))

    # ------------------------------------------------------------------ paths
    @property
    def private_path(self) -> Path:
        return resolve(self.settings.kb_path)

    def active_path(self) -> tuple[Path, str]:
        p = self.private_path
        if p.exists():
            return p, "private"
        return resolve(self.settings.fallback_path), "public_demo"

    # ------------------------------------------------------------------ loading
    @property
    def snapshot(self) -> Snapshot:
        self.check_for_changes()
        return self._snap

    def check_for_changes(self) -> bool:
        """Cheap stat (throttled). Reloads if the file changed on disk (edited by hand, another process, OneDrive)."""
        now = time.monotonic()
        if now - self._last_check < float(self.cfg["knowledge_base"].get("reload_check_seconds", 2)):
            return False
        self._last_check = now
        path, kind = self.active_path()
        sig = self._sig(path)
        if self._snap is not None and sig == self._snap.file_sig and rel(path) == self._snap.path:
            return False
        return self.reload().ok

    @staticmethod
    def _sig(path: Path) -> tuple:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            return (0, 0)

    def reload(self, force: bool = False) -> ValidationReport:
        with self._lock:
            path, kind = self.active_path()
            sig = self._sig(path)
            if not force and self._snap is not None and sig == self._snap.file_sig and rel(path) == self._snap.path:
                return ValidationReport(ok=True, records=len(self._snap.records))
            try:
                raw = path.read_text(encoding="utf-8")
                doc = json.loads(raw)
            except FileNotFoundError:
                return self._fail(f"knowledge base file not found: {rel(path)}", [])
            except (json.JSONDecodeError, UnicodeDecodeError, PermissionError) as exc:
                return self._fail(f"knowledge base file could not be read: {type(exc).__name__}: {exc}"[:300], [])
            report, header, records = validate_document(doc)
            if not report.ok:
                return self._fail("knowledge base file failed validation; the last valid version stays in use",
                                  report.errors)
            snap = self._build(header, records, path, kind, sig, report.warnings)
            old = self._snap
            self._snap = snap                                  # atomic swap: one reference assignment
            self.last_error = None
            if old is None or old.version != snap.version:
                self._event("index_rebuilt", {"version": snap.version, "records": len(records),
                                              "path": snap.path, "build_ms": round(snap.index_build_ms, 1)})
                for fn in list(self.listeners):
                    try:
                        fn(snap)
                    except Exception:                          # a listener must never break a reload
                        pass
            return report

    def _fail(self, message: str, errors: list[str]) -> ValidationReport:
        self.last_error = {"at": now_iso(), "message": message, "errors": errors[:20]}
        self._event("reload_failed", {"message": message, "errors": errors[:5]})
        return ValidationReport(ok=False, errors=[message, *errors])

    def _build(self, header, records, path, kind, sig, warnings) -> Snapshot:
        retr = make_retriever(self.cfg["retrieval"]["engine"], word_weight=self.cfg["retrieval"]["word_weight"])
        live = [r for r in records if r.status != "retired"]
        retr.build([IndexedDoc(r.id, text, view) for r in live for view, text in indexed_views(r)])
        canonical = json.dumps([r.model_dump() for r in records], sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
        revision = sum(r.version for r in records)
        return Snapshot(header=header, records=tuple(records), by_id={r.id: r for r in records}, retriever=retr,
                        version=f"r{revision}-{digest}", revision=revision, path=rel(path), source_kind=kind,
                        loaded_at=now_iso(), index_built_at=now_iso(), index_build_ms=retr.build_ms, file_sig=sig,
                        warnings=tuple(warnings))

    def start_watcher(self, interval: float | None = None) -> None:
        """Background check so external file changes are picked up even when nobody is asking questions."""
        if self._watcher is not None:
            return
        every = interval or float(self.cfg["knowledge_base"].get("reload_check_seconds", 2))

        def loop():
            while not self._stop.wait(every):
                try:
                    self._last_check = 0.0
                    self.check_for_changes()
                except Exception:
                    pass
        self._watcher = threading.Thread(target=loop, name="kb-watcher", daemon=True)
        self._watcher.start()

    def stop_watcher(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ policy
    def is_sensitive(self, r: FAQRecord) -> bool:
        if r.sensitive is not None:
            return r.sensitive
        pol = self.cfg["policy"]
        if r.category in pol.get("sensitive_categories", []):
            return True
        text = f"{r.question}\n{r.answer}"
        return any(re.search(p, text, re.I) for p in self._sensitive_patterns())

    def _sensitive_patterns(self) -> list[str]:
        return [r"\b(fees?|charges?|tariffs?)\b[^.]{0,60}(fjd|\$)\s?\d", r"(fjd|\$)\s?\d[^.]{0,60}\b(fees?|charges?)\b",
                r"\b(account|acct)\s*(no\.?|number|#)\s*[:\-]?\s*\d{4,}|\bbank (account )?details\s*:|\bbsb\b|\bswift\b|"
                r"\biban\b",
                r"\b(recover|recovery|identity information|pin delivery)\b"]

    def eligibility(self, r: FAQRecord, demo_mode: bool | None = None) -> tuple[bool, str]:
        demo = self.settings.academic_demo_mode if demo_mode is None else demo_mode
        if r.status == "blocked":
            return False, "blocked (never used in answers)"
        if r.status == "retired":
            return False, "retired (deactivated)"
        if r.status == "approved":
            return True, "approved"
        if not demo:
            return False, "draft: production mode uses approved records only"
        if self.is_sensitive(r):
            return False, "draft sensitive record (fees, bank details, account recovery or policy): needs approval"
        return True, "draft (academic demonstration mode: unverified)"

    def translation_eligibility(self, r: FAQRecord, lang: str, demo_mode: bool | None = None) -> tuple[bool, str]:
        """May the prepared ``lang`` answer be shown? The RECORD must be usable first: a blocked or retired record
        blocks every language (no bypass through another language). Then the translation's own status applies; an
        official (historical) source is not approval. Sensitive records need an approved translation."""
        ok, why = self.eligibility(r, demo_mode)
        if not ok:
            return False, f"record not usable: {why}"
        t = r.translations.get(lang)
        if t is None:
            return False, f"no prepared {lang} answer"
        demo = self.settings.academic_demo_mode if demo_mode is None else demo_mode
        if t.status == "blocked":
            return False, f"{lang} answer blocked (never used)"
        if t.status == "retired":
            return False, f"{lang} answer retired"
        if t.status == "approved":
            return True, f"{lang} answer approved"
        if not demo:
            return False, f"{lang} answer is a draft: production mode uses approved answers only"
        if self.is_sensitive(r):
            return False, f"{lang} draft of a sensitive record: needs approval"
        return True, f"{lang} answer draft (academic demonstration mode: unverified)"

    # ------------------------------------------------------------------ changes
    def _writable_path(self) -> Path:
        p = self.private_path
        if not p.exists():
            # Editing on a fresh clone: start a local (git-ignored) copy from the public demo knowledge base.
            src = resolve(self.settings.fallback_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with file_lock(p):
                if not p.exists():
                    atomic_write_json(p, read_json(src))
            self._event("private_copy_created", {"from": rel(src)})
        return p

    def _mutate(self, fn, actor: str, action: str, note: str = "") -> dict:
        path = self._writable_path()
        with file_lock(path, timeout=float(self.cfg["knowledge_base"].get("lock_timeout_seconds", 10))):
            doc = read_json(path)
            report, header, records = validate_document(doc)
            if not report.ok:
                raise KnowledgeBaseError("the knowledge base file on disk is invalid; fix or re-import it first",
                                         report.errors, 409)
            before = {r.id: r.model_dump() for r in records}
            try:
                new_records, result = fn(header, [r.model_copy(deep=True) for r in records])
            except ValidationError as exc:
                raise KnowledgeBaseError("the change was rejected by validation",
                                         [f"{'.'.join(str(p) for p in e['loc']) or 'record'}: {e['msg']}"
                                          for e in exc.errors()][:20], 422) from None
            new_doc = to_document(header, new_records)
            rep2, _, validated = validate_document(new_doc)
            if not rep2.ok:
                raise KnowledgeBaseError("the change was rejected by validation", rep2.errors, 422)
            ts = now_iso()
            changed = []
            for r in validated:
                prev = before.get(r.id)
                if prev != r.model_dump():
                    changed.append(r.id)
                    append_jsonl(self.runtime / "faq_history.jsonl", {
                        "ts": ts, "faq_id": r.id, "action": action, "actor": actor[:80], "note": note[:500],
                        "version_before": prev["version"] if prev else None, "version_after": r.version,
                        "status_after": r.status, "previous": prev})
            removed = set(before) - {r.id for r in validated}
            for rid in removed:
                append_jsonl(self.runtime / "faq_history.jsonl", {"ts": ts, "faq_id": rid, "action": action,
                                                                    "actor": actor[:80], "previous": before[rid]})
            atomic_write_json(path, new_doc)
        rep = self.reload(force=True)
        self._event("kb_changed", {"action": action, "records": changed[:20], "actor": actor[:80]})
        return {"ok": rep.ok, "changed": changed, "version": self._snap.version, **(result or {})}

    @staticmethod
    def _find(records, faq_id) -> FAQRecord:
        for r in records:
            if r.id == faq_id:
                return r
        raise KnowledgeBaseError(f"{faq_id} not found", status=404)

    def add(self, fields: dict, actor: str = "admin", origin: str = "manual") -> dict:
        def fn(header, records):
            data = {k: v for k, v in fields.items() if k in EDITABLE}
            ts = now_iso()
            rec = FAQRecord.model_validate({**data, "id": fields.get("id") or next_id(records), "status": "draft",
                                            "version": 1, "created_at": ts, "updated_at": ts,
                                            "origin": fields.get("origin") or origin})
            if any(r.id == rec.id for r in records):
                raise KnowledgeBaseError(f"{rec.id} already exists", status=409)
            self._register_sources(header, rec)
            checks = self.check_candidate(rec)
            return records + [rec], {"id": rec.id, "checks": checks}
        return self._mutate(fn, actor, "create")

    def update(self, faq_id: str, fields: dict, actor: str = "admin", note: str = "") -> dict:
        def fn(header, records):
            r = self._find(records, faq_id)
            data = {k: v for k, v in fields.items() if k in EDITABLE}
            merged = FAQRecord.model_validate({**r.model_dump(), **data})
            for lang, t in merged.translations.items():
                # a translation's status changes only through set_translation_status (review step), never by an edit
                prev_t = r.translations.get(lang)
                t.status = prev_t.status if prev_t is not None else "draft"
            content_changed = any(getattr(merged, k) != getattr(r, k) for k in CONTENT_FIELDS)
            if merged.model_dump() == r.model_dump():
                return records, {"id": faq_id, "unchanged": True}
            merged.version = r.version + 1
            merged.updated_at = now_iso()
            if content_changed and r.status == "approved":
                merged.status = "draft"            # changed content must be approved again
            self._renew_translation_reviews(r, merged)
            self._register_sources(header, merged)
            checks = self.check_candidate(merged, exclude=faq_id)
            return [merged if x.id == faq_id else x for x in records], {"id": faq_id, "checks": checks,
                                                                         "needs_reapproval": merged.status == "draft"
                                                                         and r.status == "approved"}
        return self._mutate(fn, actor, "edit", note)

    def set_status(self, faq_id: str, status: str, actor: str = "admin", note: str = "") -> dict:
        if status not in STATUSES:
            raise KnowledgeBaseError(f"status must be one of {STATUSES}", status=422)

        def fn(header, records):
            r = self._find(records, faq_id)
            if r.status == status:
                return records, {"id": faq_id, "unchanged": True}
            new = r.model_copy(deep=True)
            new.status, new.version, new.updated_at = status, r.version + 1, now_iso()
            if status == "approved":
                new.last_reviewed_at, new.reviewed_by = now_iso(), actor[:80]
            if note:
                new.review_note = (f"{r.review_note} | " if r.review_note else "") + f"[{status} by {actor[:40]}] {note}"
                new.review_note = new.review_note[-1000:]
            return [new if x.id == faq_id else x for x in records], {"id": faq_id, "status": status}
        action = {"approved": "approve", "retired": "deactivate", "blocked": "block", "draft": "reopen"}[status]
        return self._mutate(fn, actor, action, note)

    @staticmethod
    def _renew_translation_reviews(old: FAQRecord, new: FAQRecord) -> None:
        """An approved translation whose own text changed, or whose English answer changed (it may now be out of
        date), goes back to draft: approved content that changes needs a new review."""
        english_changed = old.answer != new.answer or old.question != new.question
        for lang, t in new.translations.items():
            prev = old.translations.get(lang)
            if t.status != "approved":
                continue
            changed = prev is None or any(getattr(t, k) != getattr(prev, k) for k in TRANSLATION_CONTENT)
            if changed or english_changed:
                t.status = "draft"
                t.version = (prev.version + 1) if prev is not None else t.version

    def update_translation(self, faq_id: str, lang: str, fields: dict, actor: str = "admin", note: str = "") -> dict:
        """Create or edit the prepared answer in ``lang``. Approval is a separate step (set_translation_status)."""
        allowed = ("question", "answer", "aliases", "provenance", "source_type", "sources", "related_website_page")

        def fn(header, records):
            r = self._find(records, faq_id)
            prev = r.translations.get(lang)
            data = {**(prev.model_dump() if prev else {"status": "draft"}),
                    **{k: v for k, v in fields.items() if k in allowed}}
            t = Translation.model_validate(data)
            if prev is not None and t.model_dump() == prev.model_dump():
                return records, {"id": faq_id, "lang": lang, "unchanged": True}
            changed = prev is None or any(getattr(t, k) != getattr(prev, k) for k in TRANSLATION_CONTENT)
            if changed:
                t.version = (prev.version + 1) if prev else 1
                if t.status == "approved":
                    t.status = "draft"              # changed approved text needs a new review
            new = r.model_copy(deep=True)
            new.translations = {**r.translations, lang: t}
            new.version, new.updated_at = r.version + 1, now_iso()
            return [new if x.id == faq_id else x for x in records], {
                "id": faq_id, "lang": lang, "status": t.status,
                "needs_reapproval": bool(prev and prev.status == "approved" and t.status == "draft")}
        return self._mutate(fn, actor, f"edit_translation_{lang}", note)

    def set_translation_status(self, faq_id: str, lang: str, status: str, actor: str = "admin", note: str = "") -> dict:
        if status not in STATUSES:
            raise KnowledgeBaseError(f"status must be one of {STATUSES}", status=422)

        def fn(header, records):
            r = self._find(records, faq_id)
            t = r.translations.get(lang)
            if t is None:
                raise KnowledgeBaseError(f"{faq_id} has no {lang} answer", status=404)
            if status == "approved" and r.status in ("blocked", "retired"):
                raise KnowledgeBaseError(f"{faq_id} is {r.status}: unblock / reactivate the record before approving "
                                         f"its {lang} answer", status=409)
            if t.status == status:
                return records, {"id": faq_id, "lang": lang, "unchanged": True}
            new = r.model_copy(deep=True)
            nt = new.translations[lang]
            nt.status = status
            if status == "approved":
                nt.last_reviewed_at, nt.reviewed_by = now_iso(), actor[:80]
            new.version, new.updated_at = r.version + 1, now_iso()
            if note:
                new.review_note = ((f"{r.review_note} | " if r.review_note else "")
                                   + f"[{lang} {status} by {actor[:40]}] {note}")[-1000:]
            return [new if x.id == faq_id else x for x in records], {"id": faq_id, "lang": lang, "status": status}
        return self._mutate(fn, actor, f"{lang}_{status}", note)

    def add_alias(self, faq_id: str, alias: str, actor: str = "admin") -> dict:
        r = self.snapshot.by_id.get(faq_id)
        if r is None:
            raise KnowledgeBaseError(f"{faq_id} not found", status=404)
        return self.update(faq_id, {"aliases": [*r.aliases, alias]}, actor, note="alias added from a knowledge gap")

    @staticmethod
    def _register_sources(header: dict, rec: FAQRecord) -> None:
        """New source references created in the editor ({id, url|title}) are added to the top-level sources."""
        for s in rec.sources:
            extra = s.model_extra or {}
            if s.id not in header.setdefault("sources", {}) and (extra.get("url") or extra.get("title")):
                header["sources"][s.id] = {k: v for k, v in extra.items() if k in ("url", "title", "type", "date", "note")}

    # ------------------------------------------------------------------ import / export
    def export(self) -> dict:
        s = self.snapshot
        return to_document(s.header, list(s.records))

    def import_document(self, doc, mode: str = "merge", actor: str = "admin") -> dict:
        """merge: add new ids, update existing ones (as new versions, status from the import is NOT trusted:
        imported records arrive as drafts unless unchanged); replace: the import becomes the knowledge base.
        A backup of the current file is written first."""
        report, header_in, incoming = validate_document(doc)
        if not report.ok:
            raise KnowledgeBaseError("import rejected: the JSON does not match the FAQ schema", report.errors, 422)
        path = self._writable_path()
        backup = self.runtime / "backups" / f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}.json"
        atomic_write_json(backup, read_json(path))

        def fn(header, records):
            by_id = {r.id: r for r in records}
            added, updated = [], []
            for src in header_in.get("sources", {}):
                header.setdefault("sources", {}).setdefault(src, header_in["sources"][src])
            out = list(records) if mode == "merge" else []
            for inc in incoming:
                cur = by_id.get(inc.id)
                if cur is not None and mode == "merge":
                    if inc.model_dump(exclude={"version", "updated_at"}) == cur.model_dump(exclude={"version", "updated_at"}):
                        continue
                    new = inc.model_copy(deep=True)
                    new.version, new.updated_at = cur.version + 1, now_iso()
                    if new.status == "approved" and any(getattr(new, k) != getattr(cur, k) for k in CONTENT_FIELDS):
                        new.status = "draft"
                    out = [new if x.id == inc.id else x for x in out]
                    updated.append(inc.id)
                else:
                    new = inc.model_copy(deep=True)
                    if mode == "merge" and new.status == "approved":
                        new.status = "draft"                 # imported approvals are not trusted
                    new.origin = new.origin or "import"
                    out.append(new)
                    added.append(inc.id)
            return out, {"added": added, "updated": updated, "mode": mode, "backup": rel(backup)}
        return self._mutate(fn, actor, f"import_{mode}")

    def merge_document(self, doc, base=None, actor: str = "admin", note: str = "") -> dict:
        """Field-level merge of an updated FAQ file into the current knowledge base, by FAQ id.

        * ``base`` (optional) is the document both versions started from. With it the merge is three-way: a field
          the incoming file did not change (incoming == base) keeps the current value, so local administrator edits
          (aliases, wording) survive; a field it changed takes the incoming value. Without a base, alias lists are
          united (never shrunk) and other changed fields take the incoming value.
        * New fields (e.g. ``translations.fj``) and new records are added.
        * An import never grants approval: imported ``approved`` becomes ``draft`` for new content, and existing
          approvals are kept only where the content did not change. ``blocked`` / ``retired`` in the import always
          apply (safety first).
        * A backup of the current file is written first; every changed record keeps its previous version in history.
        """
        report, header_in, incoming = validate_document(doc)
        if not report.ok:
            raise KnowledgeBaseError("import rejected: the JSON does not match the FAQ schema", report.errors, 422)
        base_by = {}
        if base is not None:
            rb, _, base_recs = validate_document(base)
            if not rb.ok:
                raise KnowledgeBaseError("the base document is invalid", rb.errors, 422)
            base_by = {r.id: r for r in base_recs}
        path = self._writable_path()
        backup = self.runtime / "backups" / f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}.json"
        atomic_write_json(backup, read_json(path))
        restrictive = ("blocked", "retired")

        def pick(field, cur_v, inc_v, base_v, have_base):
            if inc_v == cur_v:
                return cur_v, False
            if have_base and inc_v == base_v:
                return cur_v, False                      # unchanged upstream: keep the local (admin) value
            if field in ("aliases", "query_variants_fj_draft") and not have_base:
                merged = list(dict.fromkeys([*cur_v, *inc_v]))
                return merged, merged != cur_v
            return inc_v, True

        def merge_translation(cur_t, inc_t, base_t):
            if cur_t is None:
                t = inc_t.model_copy(deep=True)
                if t.status == "approved":
                    t.status = "draft"
                return t, True
            out = cur_t.model_copy(deep=True)
            changed_content, changed_any = False, False
            for k in Translation.model_fields:
                if k in ("status", "version", "reviewed_by", "last_reviewed_at"):
                    continue
                cv, iv = getattr(cur_t, k), getattr(inc_t, k)
                bv = getattr(base_t, k) if base_t is not None else None
                v, ch = pick(k, cv, iv, bv, base_t is not None)
                if ch:
                    setattr(out, k, v)
                    changed_any = True
                    changed_content |= k in TRANSLATION_CONTENT
            for k, v in (inc_t.model_extra or {}).items():
                if (cur_t.model_extra or {}).get(k) != v:
                    setattr(out, k, v)
                    changed_any = True
            if inc_t.status in restrictive and out.status != inc_t.status:
                out.status, changed_any = inc_t.status, True
            if changed_content:
                out.version = cur_t.version + 1
                if out.status == "approved":
                    out.status = "draft"
            return out, changed_any

        def fn(header, records):
            for k, v in header_in.get("sources", {}).items():
                header.setdefault("sources", {})[k] = v           # source metadata (not answer content)
            by_id = {r.id: r for r in records}
            out = list(records)
            added, updated, unchanged, renewed = [], [], [], []
            for inc in incoming:
                cur = by_id.get(inc.id)
                if cur is None:
                    new = inc.model_copy(deep=True)
                    if new.status == "approved":
                        new.status = "draft"                     # imported approvals are not trusted
                    for t in new.translations.values():
                        if t.status == "approved":
                            t.status = "draft"
                    new.origin = new.origin or "import"
                    new.created_at = new.created_at or now_iso()
                    out.append(new)
                    added.append(inc.id)
                    continue
                b = base_by.get(inc.id)
                new = cur.model_copy(deep=True)
                content_changed = changed = False
                for f in MERGE_FIELDS:
                    v, ch = pick(f, getattr(cur, f), getattr(inc, f), getattr(b, f) if b else None, b is not None)
                    if ch:
                        setattr(new, f, v)
                        changed = True
                        content_changed |= f in CONTENT_FIELDS
                trs = dict(new.translations)
                for lang, it in inc.translations.items():
                    bt = b.translations.get(lang) if b else None
                    t, ch = merge_translation(cur.translations.get(lang), it, bt)
                    if ch:
                        trs[lang] = t
                        changed = True
                new.translations = trs
                if inc.status in restrictive and new.status != inc.status:
                    new.status, changed = inc.status, True
                if not changed:
                    unchanged.append(inc.id)
                    continue
                if content_changed and new.status == "approved":
                    new.status = "draft"
                    renewed.append(inc.id)
                self._renew_translation_reviews(cur, new)
                new.version, new.updated_at = cur.version + 1, now_iso()
                out = [new if x.id == inc.id else x for x in out]
                updated.append(inc.id)
            return out, {"added": added, "updated": updated, "unchanged": unchanged, "needs_review_again": renewed,
                         "backup": rel(backup), "three_way": base is not None}
        return self._mutate(fn, actor, "import_merge_fields", note)

    # ------------------------------------------------------------------ quality checks
    def check_candidate(self, rec: FAQRecord, exclude: str | None = None) -> dict:
        """Possible duplicates and conflicts of a new / edited record against the current knowledge base."""
        snap = self._snap
        dups, conflicts = [], []
        q = rec.question
        nq = normalize_text(q)
        for hit in snap.retriever.search(" ".join([q, *rec.aliases]), k=6):
            other = snap.by_id.get(hit.doc_id)
            if other is None or other.id in (rec.id, exclude) or other.status == "retired":
                continue
            if normalize_text(other.question) == nq or hit.score >= 0.75:
                dups.append({"id": other.id, "question": other.question, "similarity": hit.score})
            elif hit.score >= 0.40:
                c = self._conflict(rec, other)
                if c:
                    conflicts.append({"id": other.id, "question": other.question, "similarity": hit.score, "reason": c})
        return {"possible_duplicates": dups, "possible_conflicts": conflicts}

    @staticmethod
    def _conflict(a: FAQRecord, b: FAQRecord) -> str | None:
        na, nb = _numbers(a.answer), _numbers(b.answer)
        if na and nb and na != nb:
            return f"different numbers in the answers ({', '.join(sorted(na))[:60]} vs {', '.join(sorted(nb))[:60]})"
        if bool(NEGATION.search(a.answer)) != bool(NEGATION.search(b.answer)) and a.category == b.category:
            return "one answer is negative (not / cannot / unavailable) and the other is not"
        return None

    def duplicates(self) -> list[dict]:
        snap = self.snapshot
        seen, out = set(), []
        for r in snap.records:
            if r.status == "retired":
                continue
            for d in self.check_candidate(r, exclude=r.id)["possible_duplicates"]:
                key = tuple(sorted((r.id, d["id"])))
                if key not in seen:
                    seen.add(key)
                    out.append({"ids": list(key), "similarity": d["similarity"]})
        return out

    def conflicts(self) -> list[dict]:
        snap = self.snapshot
        seen, out = set(), []
        for r in snap.records:
            if r.status == "retired":
                continue
            for c in self.check_candidate(r, exclude=r.id)["possible_conflicts"]:
                key = tuple(sorted((r.id, c["id"])))
                if key not in seen:
                    seen.add(key)
                    out.append({"ids": list(key), "similarity": c["similarity"], "reason": c["reason"]})
            if r.status == "blocked" and re.search(r"conflict", r.review_note, re.I):
                out.append({"ids": [r.id], "similarity": None, "reason": "blocked: " + r.review_note[:160]})
        return out

    # ------------------------------------------------------------------ views
    def history(self, faq_id: str | None = None) -> list[dict]:
        items = read_jsonl(self.runtime / "faq_history.jsonl")
        return [i for i in items if faq_id is None or i.get("faq_id") == faq_id][::-1]

    def record_view(self, r: FAQRecord) -> dict:
        ok, why = self.eligibility(r)
        srcs = []
        for s in r.sources:
            meta = self._snap.header.get("sources", {}).get(s.id, {})
            srcs.append({"id": s.id, "section": s.section, **{k: meta.get(k) for k in ("url", "title", "type", "date", "note")
                                                              if meta.get(k)}, **(s.model_extra or {})})
        trs = {}
        for lang, t in r.translations.items():
            tok, twhy = self.translation_eligibility(r, lang)
            tsrcs = []
            for ts in t.sources:
                meta = self._snap.header.get("sources", {}).get(ts.id, {})
                tsrcs.append({"id": ts.id, "section": ts.section,
                              **{k: meta.get(k) for k in ("url", "title", "type", "note") if meta.get(k)},
                              **(ts.model_extra or {})})
            trs[lang] = {**t.model_dump(), "sources": tsrcs, "eligible": tok, "eligibility": twhy,
                         "source_type_label": SOURCE_TYPE_LABELS.get(t.source_type or "", t.source_type)}
        return {**r.model_dump(), "sources": srcs, "translations": trs, "sensitive_effective": self.is_sensitive(r),
                "eligible": ok, "eligibility": why}

    def stats(self) -> dict:
        s = self.snapshot
        by = {k: 0 for k in STATUSES}
        for r in s.records:
            by[r.status] = by.get(r.status, 0) + 1
        try:
            modified = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(resolve(s.path).stat().st_mtime))
        except OSError:
            modified = None
        return {"total": len(s.records), "approved": by["approved"], "draft": by["draft"], "blocked": by["blocked"],
                "retired": by["retired"], "categories": len({r.category for r in s.records}),
                "languages": sorted({r.language for r in s.records} | {l for r in s.records for l in r.translations}),
                "eligible_now": sum(1 for r in s.records if self.eligibility(r)[0]),
                "translations": {lang: {
                    "total": sum(1 for r in s.records if lang in r.translations),
                    **{st: sum(1 for r in s.records if (r.translations.get(lang) and r.translations[lang].status == st))
                       for st in STATUSES},
                    "eligible_now": sum(1 for r in s.records if self.translation_eligibility(r, lang)[0]),
                    "by_source_type": {k: sum(1 for r in s.records if r.translations.get(lang)
                                              and r.translations[lang].source_type == k)
                                       for k in SOURCE_TYPE_LABELS}}
                    for lang in sorted({l for r in s.records for l in r.translations})},
                "sensitive": sum(1 for r in s.records if self.is_sensitive(r)),
                "version": s.version, "path": s.path, "source_kind": s.source_kind, "last_kb_update": modified,
                "last_index_rebuild": s.index_built_at, "index_build_ms": round(s.index_build_ms, 2),
                "retriever": s.retriever.describe(), "warnings": list(s.warnings), "last_reload_error": self.last_error}

    def _event(self, event: str, detail: dict) -> None:
        try:
            append_jsonl(self.runtime / "support_events.jsonl", {"ts": now_iso(), "event": event, **detail})
        except OSError:
            pass
