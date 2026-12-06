"""Sole Smart Actions demo API.

* Assignment 1: four English intent classifiers (Bag of Words, TF-IDF, Custom Transformer, DistilBERT).
* Assignment 2: multilingual routing (``/api/route``): English -> TF-IDF, Fijian / mixed -> Goldfish Fijian.

    python demo/backend/main.py            # http://127.0.0.1:8000 (serves the built frontend if present)

Trained models are read-only; neural models load lazily on first use. Threshold changes are per-request only
and never written back. Request text is not logged or stored. The demo classifies and simulates navigation
only: it never executes a transaction and never asks for a PIN.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import paths  # noqa: E402
from decision import apply_threshold  # noqa: E402
from model_service import ModelRegistry, ModelUnavailableError, build_registry  # noqa: E402
from schemas import (CompareEntry, CompareRequest, Decision, DecideRequest, ModelSummary,  # noqa: E402
                     PredictRequest, PredictResponse, RankedProbability, RouteCompareRequest, RouteRequest)
from workflow import build_workflow  # noqa: E402


def build_asr(client=None, settings=None):
    """Voice input: settings from .env, the faster-whisper service client and the request guard. Nothing speech-related
    is installed or loaded here: the model lives in the separate ASR service, so the app starts (and typed commands
    work) without it."""
    from types import SimpleNamespace

    from sole_smart_actions.speech import AsrGuard, AsrSettings, WhisperClient
    settings = settings or AsrSettings.from_env()
    return SimpleNamespace(settings=settings, client=client or WhisperClient(settings),
                           guard=AsrGuard(max_concurrent=settings.max_concurrent, max_queue=settings.max_queue,
                                          rate_per_minute=settings.rate_per_minute))


def create_app(registry: ModelRegistry | None = None, router=None, assistant=None, asr=None,
               integration_settings=None) -> FastAPI:
    from sole_smart_actions.integration.config import IntegrationSettings
    settings = integration_settings or IntegrationSettings.from_env()   # fails closed on unsafe configuration

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = registry or build_registry()
        if router is not None:
            app.state.router = router
        else:  # cheap: models load on first use
            from sole_smart_actions.multilingual.router import MultilingualRouter
            app.state.router = MultilingualRouter()
        if assistant is not None:
            app.state.assistant = assistant
        else:  # Assignment 2 agent: provider from .env / environment (mock if nothing is configured)
            from sole_smart_actions.execution import SoleAssistant
            app.state.assistant = SoleAssistant(ml_router=app.state.router)
        app.state.asr = asr or build_asr()
        from api_v1 import build_integration
        app.state.integration = build_integration(app.state.assistant, app.state.asr, settings)
        if os.environ.get("SMART_ACTIONS_PRELOAD_MODELS", "false").lower() in ("1", "true", "yes"):
            # load the classifiers once at startup (in the background) instead of on the first request
            import threading

            def _warm():
                for text, lang in (("check my balance", "en"), ("vakaraitaka na noqu ilavo", "fj")):
                    try:
                        app.state.router.predict(text, language=lang)
                    except Exception:            # noqa: BLE001 - readiness reports model problems
                        pass
            threading.Thread(target=_warm, name="model-preload", daemon=True).start()
        sup = getattr(app.state.assistant, "support", None)
        if sup is not None:                     # pick up FAQ file changes even when nobody is asking questions
            sup.kb.start_watcher()
            if sup.retrieval_mode != "tfidf" and (sup.settings.cfg.get("embeddings") or {}).get("warm_up_on_start", True):
                # load the embedding model and build the semantic index in the background (TF-IDF answers meanwhile)
                import threading
                threading.Thread(target=sup.warm_up, name="support-embeddings-warm-up", daemon=True).start()
        yield
        if sup is not None:
            sup.kb.stop_watcher()

    app = FastAPI(title="Sole Smart Actions API", version="2.1.0", lifespan=lifespan,
                  description="Versioned integration API for the Sole application under /api/v1 (see "
                              "docs/integration/SOLE_SMART_ACTIONS_API.md); demo endpoints under /api/*.",
                  docs_url="/docs" if settings.docs_enabled else None,
                  redoc_url=None, openapi_url="/openapi.json" if settings.docs_enabled else None)
    app.state.integration_settings = settings
    import logging
    api_log = logging.getLogger("sole_smart_actions.api")          # one structured JSON line per /api/v1 request
    if not api_log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        api_log.addHandler(h)
        api_log.setLevel(logging.INFO)
    # Browser access only for explicitly listed development origins; Sole should call this service server-to-server.
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_methods=["GET", "POST", "PUT", "DELETE"],
                       allow_headers=["Authorization", "Content-Type", "X-Session", "X-Correlation-ID",
                                      "X-Capture-Info", "X-Admin-Token"])
    from api_v1 import install_error_handlers, router as v1_router, v1_unexpected_error, v1_validation_error
    app.include_router(v1_router)
    install_error_handlers(app)
    from agent_api import router as agent_router
    app.include_router(agent_router)
    from asr_api import router as asr_router
    app.include_router(asr_router)
    from support_api import router as support_router
    app.include_router(support_router)

    def get_model(request: Request, model_id: str | None):
        try:
            model = request.app.state.registry.get(model_id)
        except KeyError:
            raise HTTPException(404, f"Unknown model '{model_id}'")
        if not model.available:
            reason = getattr(model, "load_error", None) or f"{model.name} is not available yet"
            raise HTTPException(503, reason)
        return model

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/api/v1/"):
            return v1_validation_error(request, exc)
        # Return field + message only; never echo the submitted text back into logs or errors.
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": "Invalid request", "errors": errors})

    @app.exception_handler(ModelUnavailableError)
    async def unavailable_handler(request: Request, exc: ModelUnavailableError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected_handler(request: Request, exc: Exception):
        if request.url.path.startswith("/api/v1/"):
            return v1_unexpected_error(request, exc)
        return JSONResponse(status_code=500, content={"detail": f"Unexpected server error ({type(exc).__name__})"})

    @app.get("/api/health")
    def health(request: Request):
        reg = request.app.state.registry
        default = reg.get(None)
        return {"status": "ok" if default.available else "degraded", "model_loaded": default.available,
                "model_id": default.id, "error": getattr(default, "load_error", None)}

    @app.get("/api/models", response_model=list[ModelSummary])
    def models(request: Request):
        return request.app.state.registry.summaries()

    @app.get("/api/model-info")
    def model_info(request: Request, model_id: str | None = None):
        return get_model(request, model_id).info()

    def run_prediction(model, text: str, threshold: float | None) -> PredictResponse:
        default = model.default_threshold
        threshold = default if threshold is None else threshold
        raw = model.predict(text)
        decision = apply_threshold(raw.probabilities, threshold, raw.class_order)
        ranked = [{"intent": k, "probability": v}
                  for k, v in sorted(raw.probabilities.items(), key=lambda kv: kv[1], reverse=True)]
        return PredictResponse(
            **decision, model_id=model.id, model_name=model.name, input=text,
            class_order=raw.class_order, probabilities=raw.probabilities,
            ranked=[RankedProbability(**r) for r in ranked],
            default_threshold=default, recognized_tokens=raw.explanation["recognized_tokens"],
            unknown_tokens=raw.explanation["unknown_tokens"], explanation=raw.explanation,
            inference_ms=raw.inference_ms, workflow=build_workflow(text, decision, ranked),
        )

    @app.post("/api/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request):
        return run_prediction(get_model(request, body.model_id), body.text, body.threshold)

    @app.post("/api/compare", response_model=list[CompareEntry])
    def compare(body: CompareRequest, request: Request):
        """The same command through every primary model (each with its own default threshold unless one is given)."""
        reg = request.app.state.registry
        models = [reg.get(m) for m in body.model_ids] if body.model_ids else reg.primary()
        out = []
        for m in models:
            try:
                if not m.available:
                    raise ModelUnavailableError(m.load_error or f"{m.name} is not available")
                out.append(CompareEntry(model_id=m.id, model_name=m.name, ok=True,
                                        prediction=run_prediction(m, body.text, body.threshold)))
            except ModelUnavailableError as exc:
                out.append(CompareEntry(model_id=m.id, model_name=m.name, ok=False, error=str(exc)))
        return out

    @app.get("/api/comparison")
    def comparison():
        """Model comparison dashboard data, read from results/comparison/model_comparison.json (generated)."""
        path = paths.COMPARISON_DIR / "model_comparison.json"
        if not path.exists():
            raise HTTPException(404, "No comparison yet: run python -m scripts.evaluate --model all && python -m scripts.compare")
        import json
        data = json.loads(path.read_text(encoding="utf-8"))
        data["source"] = "results/comparison/model_comparison.json"
        return data

    @app.post("/api/decide", response_model=Decision)
    def decide(body: DecideRequest, request: Request):
        """Re-apply threshold + fallback rules to existing probabilities. No inference is run."""
        model = get_model(request, body.model_id)
        try:
            return apply_threshold(body.probabilities, body.threshold, model.class_order)
        except ValueError as exc:
            raise HTTPException(422, str(exc))

    # ------------------------------------------------------------ Assignment 2: multilingual routing
    def run_route(fn):
        try:
            return fn()
        except FileNotFoundError as exc:          # model files missing (e.g. Goldfish weights not placed yet)
            raise HTTPException(503, str(exc))
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\""))
        except ValueError as exc:
            raise HTTPException(422, str(exc))

    @app.get("/api/multilingual/config")
    def multilingual_config(request: Request):
        """Models, defaults and language options for the multilingual view, plus the generated evaluation summary."""
        r = request.app.state.router
        import json
        summary_path = paths.RESULTS_DIR / "multilingual" / "evaluation_summary.json"
        evaluation = None
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            evaluation = {k: s.get(k) for k in ("generated_utc", "goldfish_reproduction", "documented_demo_check",
                                                "language_routing", "end_to_end", "english_model_comparison",
                                                "latency", "goldfish_on_check_spending")}
            evaluation["source"] = "results/multilingual/evaluation_summary.json"
        return {"models": r.describe_models(), "english_default": r.english_default,
                "fijian_default": r.fijian_default, "languages": ["auto", "en", "fj", "mixed"],
                "response_languages": {"english": "en", "fijian_present": "fj"},
                "language_detection": {"method": r.detector.method, "version": r.detector.version,
                                       "uncertain_policy": r.cfg["language_detection"].get("uncertain_policy")},
                "evaluation": evaluation}

    @app.post("/api/route")
    def route(body: RouteRequest, request: Request):
        """One command through language routing and the selected classifier (unified prediction interface)."""
        r = request.app.state.router
        return run_route(lambda: r.predict(
            body.text, language=body.language, model=body.model, preferred_language=body.preferred_language,
            english_threshold=body.english_threshold, open_threshold=body.open_threshold,
            menu_threshold=body.menu_threshold).to_dict())

    @app.post("/api/route/compare")
    def route_compare(body: RouteCompareRequest, request: Request):
        """The same command through every benchmark model, each with its own gate and confidence type."""
        r = request.app.state.router
        return run_route(lambda: r.compare(
            body.text, language=body.language, preferred_language=body.preferred_language, models=body.models,
            english_threshold=body.english_threshold, open_threshold=body.open_threshold,
            menu_threshold=body.menu_threshold))

    # Presentation mode: serve the built frontend from the same process.
    if paths.FRONTEND_DIST.exists():
        app.mount("/assets", StaticFiles(directory=paths.FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            candidate = (paths.FRONTEND_DIST / full_path).resolve()
            if full_path and candidate.is_file() and paths.FRONTEND_DIST.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(paths.FRONTEND_DIST / "index.html")

    return app


app = create_app()

if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Sole Smart Actions API (demo + /api/v1)")
    parser.add_argument("--host", default=os.environ.get("SMART_ACTIONS_HOST", "127.0.0.1"))   # localhost by default
    parser.add_argument("--port", type=int, default=int(os.environ.get("SMART_ACTIONS_PORT", "8000")))
    args = parser.parse_args()
    # uvicorn handles SIGINT / SIGTERM gracefully: in-flight requests finish, then the lifespan shutdown runs.
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=20)
