"""Knowledge-base administration API (customer support RAG): FAQs, approval, import / export, index, retrieval tests,
website monitoring review queue and knowledge gaps.

Access control (there is no staff identity provider in this prototype):

* the admin API exists only when ``SUPPORT_ADMIN_ENABLED`` is true; by default that is only when
  ``APP_ENV=development`` (the local demo). With ``APP_ENV=production`` it is disabled unless explicitly enabled;
* requests must come from the local machine (loopback), never from the network;
* if ``SUPPORT_ADMIN_TOKEN`` is set, the ``X-Admin-Token`` header must match (constant-time comparison);
* customer sessions (``X-Session``) grant nothing here, and customer endpoints expose no admin data.

A real deployment would use Sole's staff authentication and role-based authorisation instead (see docs).
"""

from __future__ import annotations

import secrets
import threading
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field

from sole_smart_actions.support import KnowledgeBaseError
from sole_smart_actions.support.website import WebsiteMonitor, approve_review_item

router = APIRouter(prefix="/api/support/admin")
LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient"}
_website_lock = threading.Lock()
_website_job: dict = {"running": False, "last": None}


def _support(request: Request):
    a = request.app.state.assistant
    if getattr(a, "support", None) is None:
        raise HTTPException(503, f"Customer support knowledge base unavailable: {getattr(a, 'support_error', None)}")
    return a.support


def require_admin(request: Request, x_admin_token: str | None = Header(None)):
    sup = _support(request)
    s = sup.settings
    if not s.admin_enabled:
        raise HTTPException(404, "Not found")               # do not advertise the admin API when it is disabled
    client = request.client.host if request.client else ""
    if s.cfg["admin"].get("require_loopback", True) and client not in LOOPBACK:
        raise HTTPException(403, "Knowledge-base administration is only available from the local machine.")
    if s.admin_token and not secrets.compare_digest((x_admin_token or "").encode(), s.admin_token.encode()):
        raise HTTPException(401, "Admin token required.")
    return sup


def _actor(x_admin_user: str | None) -> str:
    return (x_admin_user or "admin (local)").strip()[:60] or "admin (local)"


def _kb_call(fn):
    try:
        return fn()
    except KnowledgeBaseError as exc:
        raise HTTPException(exc.status, {"message": exc.message, "errors": exc.errors})
    except KeyError as exc:
        raise HTTPException(404, f"{exc.args[0] if exc.args else 'item'} not found")
    except ValueError as exc:
        raise HTTPException(422, str(exc))


class SourceIn(BaseModel):
    id: str = Field(..., min_length=1, max_length=40)
    section: str | None = Field(None, max_length=60)
    url: str | None = Field(None, max_length=300)
    title: str | None = Field(None, max_length=200)


class FaqIn(BaseModel):
    model_config = {"extra": "forbid"}
    question: str | None = Field(None, max_length=300)
    answer: str | None = Field(None, max_length=4000)
    category: str | None = Field(None, max_length=40)
    language: Literal["en", "fj", "mixed"] | None = None
    aliases: list[str] | None = None
    keywords: list[str] | None = None
    sources: list[SourceIn] | None = None
    review_note: str | None = Field(None, max_length=1000)
    effective_date: str | None = None
    sensitive: bool | None = None
    translations: dict | None = None
    query_variants_fj_draft: list[str] | None = None
    note: str | None = Field(None, max_length=300)

    def fields(self) -> dict:
        d = self.model_dump(exclude_none=True, exclude={"note"})
        if "sources" in d:
            d["sources"] = [{k: v for k, v in s.items() if v is not None} for s in d["sources"]]
        return d


class StatusIn(BaseModel):
    status: Literal["draft", "approved", "blocked", "retired"]
    note: str = Field("", max_length=300)


class TranslationIn(BaseModel):
    model_config = {"extra": "forbid"}
    question: str | None = Field(None, max_length=300)
    answer: str | None = Field(None, max_length=4000)
    aliases: list[str] | None = None
    provenance: str | None = Field(None, max_length=400)
    source_type: Literal["official_source_transcription", "official_source_adapted", "ai_translation",
                         "human_translation", "manual"] | None = None
    note: str | None = Field(None, max_length=300)


class AliasIn(BaseModel):
    alias: str = Field(..., min_length=2, max_length=200)


class ImportIn(BaseModel):
    document: dict
    mode: Literal["merge", "replace"] = "merge"
    base: dict | None = None            # optional: the document both versions started from (three-way merge)


RetrievalMode = Literal["tfidf", "semantic", "hybrid"]


class RetrievalTest(BaseModel):
    question: str = Field(..., min_length=1, max_length=300)
    language: Literal["en", "fj", "mixed"] | None = None
    threshold: float | None = Field(None, ge=0, le=3)       # hybrid relevance is a calibrated score (1.0 = at threshold)
    top_k: int | None = Field(None, ge=1, le=5)
    retrieval_mode: RetrievalMode | None = None             # try another mode without changing the assistant


class RuntimeSettings(BaseModel):
    threshold: float | None = Field(None, ge=0, le=3)
    top_k: int | None = Field(None, ge=1, le=5)
    retrieval_mode: RetrievalMode | None = None             # None = configured default (config/support.yaml)


class WebsiteCheck(BaseModel):
    simulation: Literal["v1", "v2"] | None = None


class ReviewDecision(BaseModel):
    edits: FaqIn | None = None
    update_faq_id: str | None = Field(None, max_length=12)
    publish: bool = True
    note: str = Field("", max_length=300)


class GapConvert(BaseModel):
    question: str = Field(..., min_length=3, max_length=300)
    answer: str = Field(..., min_length=1, max_length=4000)
    category: str = Field(..., min_length=1, max_length=40)
    language: Literal["en", "fj", "mixed"] = "en"
    aliases: list[str] = Field(default_factory=list)
    sources: list[SourceIn] = Field(default_factory=list)
    approve: bool = False
    note: str = Field("", max_length=300)


class GapAlias(BaseModel):
    faq_id: str = Field(..., max_length=12)
    alias: str = Field(..., min_length=2, max_length=200)


class GapStatus(BaseModel):
    status: Literal["open", "resolved", "dismissed"]
    note: str = Field("", max_length=300)


# ------------------------------------------------------------------ overview
@router.get("/status")
def status(sup=Depends(require_admin)):
    kb = sup.kb
    mon = WebsiteMonitor(kb)
    return {"stats": kb.stats(), "gaps": sup.gaps.summary(), "website": {**mon.status(), "running": _website_job["running"]},
            "support": sup.describe(), "quality": {"possible_duplicates": len(kb.duplicates()),
                                                   "possible_conflicts": len(kb.conflicts())},
            "access": {"loopback_only": sup.settings.cfg["admin"].get("require_loopback", True),
                       "token_required": bool(sup.settings.admin_token), "app_env": sup.settings.app_env}}


@router.get("/faqs")
def list_faqs(q: str | None = None, category: str | None = None, language: str | None = None,
              status: str | None = None, sup=Depends(require_admin)):
    kb = sup.kb
    snap = kb.snapshot
    records = list(snap.records)
    if q and q.strip():
        ql = q.lower().strip()
        ranked = {s.doc_id: s.score for s in snap.retriever.search(q, k=len(records))}
        def text(r):
            trs = " ".join(f"{t.question} {t.answer} {' '.join(t.aliases)}" for t in r.translations.values())
            return f"{r.id} {r.question} {r.answer} {' '.join(r.aliases)} {trs} {' '.join(r.query_variants_fj_draft)}"
        records = [r for r in records if ql in text(r).lower()
                   or ranked.get(r.id, 0) >= 0.15]
        records.sort(key=lambda r: -ranked.get(r.id, 0))
    out = [kb.record_view(r) for r in records if (not category or r.category == category)
           and (not language or r.language == language or language in r.translations)
           and (not status or r.status == status)]
    return {"items": out, "count": len(out), "categories": sorted({r.category for r in snap.records}),
            "version": snap.version}


@router.get("/faqs/{faq_id}")
def get_faq(faq_id: str, sup=Depends(require_admin)):
    r = sup.kb.snapshot.by_id.get(faq_id)
    if r is None:
        raise HTTPException(404, f"{faq_id} not found")
    return {"record": sup.kb.record_view(r), "history": sup.kb.history(faq_id)[:50],
            "checks": sup.kb.check_candidate(r, exclude=faq_id)}


@router.post("/faqs")
def create_faq(body: FaqIn, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    f = body.fields()
    missing = [k for k in ("question", "answer", "category") if not f.get(k)]
    if missing:
        raise HTTPException(422, f"missing: {', '.join(missing)}")
    return _kb_call(lambda: sup.kb.add(f, _actor(x_admin_user)))


@router.put("/faqs/{faq_id}")
def edit_faq(faq_id: str, body: FaqIn, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    return _kb_call(lambda: sup.kb.update(faq_id, body.fields(), _actor(x_admin_user), note=body.note or ""))


@router.post("/faqs/{faq_id}/status")
def set_status(faq_id: str, body: StatusIn, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    return _kb_call(lambda: sup.kb.set_status(faq_id, body.status, _actor(x_admin_user), body.note))


@router.put("/faqs/{faq_id}/translations/{lang}")
def edit_translation(faq_id: str, lang: Literal["fj"], body: TranslationIn, sup=Depends(require_admin),
                     x_admin_user: str | None = Header(None)):
    """Create or edit the prepared answer in another language. Changed approved text goes back to draft."""
    fields = body.model_dump(exclude_none=True, exclude={"note"})
    return _kb_call(lambda: sup.kb.update_translation(faq_id, lang, fields, _actor(x_admin_user), body.note or ""))


@router.post("/faqs/{faq_id}/translations/{lang}/status")
def set_translation_status(faq_id: str, lang: Literal["fj"], body: StatusIn, sup=Depends(require_admin),
                           x_admin_user: str | None = Header(None)):
    """Independent approval of a language version (a blocked / retired record cannot have an approved translation)."""
    return _kb_call(lambda: sup.kb.set_translation_status(faq_id, lang, body.status, _actor(x_admin_user), body.note))


@router.post("/faqs/{faq_id}/aliases")
def add_alias(faq_id: str, body: AliasIn, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    return _kb_call(lambda: sup.kb.add_alias(faq_id, body.alias, _actor(x_admin_user)))


@router.get("/history")
def history(sup=Depends(require_admin)):
    return {"items": sup.kb.history()[:200]}


@router.get("/export")
def export(sup=Depends(require_admin)):
    return sup.kb.export()


@router.post("/import")
def import_faqs(body: ImportIn, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    if body.mode == "merge":
        # field-level merge by FAQ id: local edits kept (three-way with a base), imports never approve, blocked kept
        return _kb_call(lambda: sup.kb.merge_document(body.document, base=body.base, actor=_actor(x_admin_user)))
    return _kb_call(lambda: sup.kb.import_document(body.document, body.mode, _actor(x_admin_user)))


@router.post("/rebuild")
def rebuild(sup=Depends(require_admin)):
    report = sup.kb.reload(force=True)
    sup.cache.clear()
    return {"ok": report.ok, "errors": report.errors, "warnings": report.warnings, "stats": sup.kb.stats()}


@router.get("/quality")
def quality(sup=Depends(require_admin)):
    return {"possible_duplicates": sup.kb.duplicates(), "possible_conflicts": sup.kb.conflicts()}


@router.post("/test-retrieval")
def test_retrieval(body: RetrievalTest, sup=Depends(require_admin)):
    """Try a question against the live index (optionally with another threshold / k); nothing is recorded."""
    saved = (sup.runtime_threshold, sup.runtime_top_k, sup.runtime_mode)
    try:
        if body.retrieval_mode is not None and body.retrieval_mode != sup.retrieval_mode:
            sup.runtime_mode, sup.runtime_threshold = body.retrieval_mode, None   # another scale: its own threshold
        if body.threshold is not None:
            sup.runtime_threshold = body.threshold
        res = sup.lookup(body.question, language=body.language, top_k=body.top_k, allow_llm_translation=False,
                         diagnostics=True)
    finally:
        sup.runtime_threshold, sup.runtime_top_k, sup.runtime_mode = saved
    from sole_smart_actions.support.responder import lookup_trace
    return {**lookup_trace(res), "hits_full": [{**h.brief(), "answer": h.answer, "sources": h.sources} for h in res.hits],
            "score_note": SCORE_NOTES.get(res.retrieval_mode, "")}


SCORE_NOTES = {
    "tfidf": "Cosine similarity of TF-IDF vectors (vocabulary overlap), not a probability of correctness.",
    "semantic": "Cosine similarity of sentence embeddings (meaning), not a probability of correctness.",
    "hybrid": "Calibrated relevance: mean of (TF-IDF score / its threshold) and (semantic score / its threshold); "
              "ranking by reciprocal rank fusion. 1.0 means 'at both thresholds'. Not a probability.",
}


@router.post("/settings")
def runtime_settings(body: RuntimeSettings, sup=Depends(require_admin)):
    """Development only: change the retrieval mode / threshold / number of results used by the assistant until
    restart. A mode switch loads the embedding model in the background (TF-IDF answers until it is ready)."""
    if sup.settings.production:
        raise HTTPException(403, "Runtime retrieval settings can only be changed in development mode.")
    if body.retrieval_mode is not None and body.retrieval_mode not in sup.available_modes():
        raise HTTPException(422, f"Retrieval mode '{body.retrieval_mode}' is not available (sentence-transformers "
                                 "is not installed).")
    sup.set_retrieval_mode(body.retrieval_mode)
    sup.runtime_threshold, sup.runtime_top_k = body.threshold, body.top_k
    sup.cache.clear()
    if sup.retrieval_mode != "tfidf" and not sup._embedding_model().loaded:
        import threading
        threading.Thread(target=sup.warm_up, name="support-embeddings-warm-up", daemon=True).start()
    return sup.describe()


# ------------------------------------------------------------------ website monitoring
@router.post("/website/check")
def website_check(body: WebsiteCheck, request: Request, sup=Depends(require_admin)):
    if body.simulation:
        mon = WebsiteMonitor(sup.kb, simulation=body.simulation)
        return {"started": False, "result": mon.run("simulation")}
    with _website_lock:
        if _website_job["running"]:
            return {"started": False, "running": True}
        _website_job["running"] = True

    def job():
        try:
            _website_job["last"] = WebsiteMonitor(sup.kb, provider=None).run("manual")
        except Exception as exc:                          # noqa: BLE001 - report, never crash the server
            _website_job["last"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
        finally:
            _website_job["running"] = False
    threading.Thread(target=job, name="website-check", daemon=True).start()
    return {"started": True}


@router.get("/website/status")
def website_status(sup=Depends(require_admin)):
    return {**WebsiteMonitor(sup.kb).status(), "running": _website_job["running"], "last_manual": _website_job["last"],
            "simulation": WebsiteMonitor(sup.kb, simulation="v1").status()}


@router.get("/website/review")
def review_list(status: str | None = None, sup=Depends(require_admin)):
    return {"items": WebsiteMonitor(sup.kb).queue.list(status)}


@router.post("/website/review/{item_id}/approve")
def review_approve(item_id: str, body: ReviewDecision, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    edits = body.edits.fields() if body.edits else {}
    if body.update_faq_id:
        edits["update_faq_id"] = body.update_faq_id
    q = WebsiteMonitor(sup.kb).queue
    return _kb_call(lambda: approve_review_item(sup.kb, q, item_id, _actor(x_admin_user), edits, body.publish, body.note))


@router.post("/website/review/{item_id}/reject")
def review_reject(item_id: str, body: GapStatus | None = None, sup=Depends(require_admin),
                  x_admin_user: str | None = Header(None)):
    from sole_smart_actions.support.schema import now_iso
    q = WebsiteMonitor(sup.kb).queue
    return _kb_call(lambda: q.update(item_id, status="rejected", decided_by=_actor(x_admin_user), decided_at=now_iso(),
                                     decision_note=(body.note if body else "")[:300]))


# ------------------------------------------------------------------ knowledge gaps
@router.get("/gaps")
def gaps(status: str | None = "open", language: str | None = None, category: str | None = None,
         sort: Literal["frequency", "recent"] = "frequency", sup=Depends(require_admin)):
    items = sup.gaps.list(status or None, language, category, sort)
    snap = sup.kb.snapshot
    for g in items:
        g["related_faqs"] = [{"id": i, "question": snap.by_id[i].question, "status": snap.by_id[i].status}
                             for i in g.get("related_faq_ids", []) if i in snap.by_id]
    return {"items": items, "summary": sup.gaps.summary()}


@router.post("/gaps/{gap_id}/convert")
def gap_convert(gap_id: str, body: GapConvert, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    """Create a DRAFT FAQ from a knowledge gap (optionally approve it at once). Staff write the answer."""
    gap = sup.gaps.get(gap_id)
    if gap is None:
        raise HTTPException(404, f"{gap_id} not found")
    actor = _actor(x_admin_user)
    fields = {**body.model_dump(exclude={"approve", "note", "sources"}),
              "sources": [{k: v for k, v in s.model_dump().items() if v is not None} for s in body.sources],
              "origin": f"gap:{gap_id}", "review_note": f"Created from knowledge gap {gap_id}. {body.note}".strip()}
    res = _kb_call(lambda: sup.kb.add(fields, actor))
    if body.approve:
        _kb_call(lambda: sup.kb.set_status(res["id"], "approved", actor, note=f"approved from {gap_id}"))
    sup.gaps.set_status(gap_id, "resolved", actor, note=f"FAQ {res['id']} created", faq_id=res["id"])
    return {**res, "approved": body.approve, "version": sup.kb.snapshot.version}


@router.post("/gaps/{gap_id}/alias")
def gap_alias(gap_id: str, body: GapAlias, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    actor = _actor(x_admin_user)
    res = _kb_call(lambda: sup.kb.add_alias(body.faq_id, body.alias, actor))
    sup.gaps.set_status(gap_id, "resolved", actor, note=f"alias added to {body.faq_id}", faq_id=body.faq_id)
    return res


@router.post("/gaps/{gap_id}/status")
def gap_status(gap_id: str, body: GapStatus, sup=Depends(require_admin), x_admin_user: str | None = Header(None)):
    return _kb_call(lambda: sup.gaps.set_status(gap_id, body.status, _actor(x_admin_user), body.note))
