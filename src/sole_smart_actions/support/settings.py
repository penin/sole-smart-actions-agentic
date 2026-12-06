"""Support (RAG) settings: ``config/support.yaml`` with environment overrides (``.env`` is read by the agent settings).

Environment variables (all optional):

    APP_ENV                       development (default) | production
    SUPPORT_ACADEMIC_DEMO_MODE    true -> eligible DRAFT records may be used, labelled as unverified demo content
    SUPPORT_KB_PATH               knowledge-base file (relative to the project root)
    SUPPORT_RUNTIME_DIR           history / gaps / review queue / snapshots folder (tests use a temporary one)
    SUPPORT_RETRIEVAL_THRESHOLD   e.g. 0.20 (TF-IDF mode threshold)
    SUPPORT_RETRIEVAL_MODE        tfidf | semantic | hybrid
    SUPPORT_EMBEDDING_MODEL       sentence-transformers model name (default all-MiniLM-L6-v2)
    SUPPORT_TOP_K                 e.g. 3
    SUPPORT_DIRECT_ANSWERS        true | false
    SUPPORT_QUERY_TRANSLATION     true | false (LLM translation of weak iTaukei / mixed queries)
    SUPPORT_ADMIN_ENABLED         true | false (default: true only when APP_ENV=development)
    SUPPORT_ADMIN_TOKEN           optional shared secret for the admin API (never returned or logged)
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import yaml

from ..config import resolve


MODES = ("tfidf", "semantic", "hybrid")


def _bool(v: str | None, default: bool) -> bool:
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _float(v: str | None, default: float) -> float:
    try:
        return float(v) if v not in (None, "") else default
    except ValueError:
        return default


@dataclass
class SupportSettings:
    cfg: dict
    app_env: str = "development"
    academic_demo_mode: bool = False
    kb_path: str = "knowledge_base/sole_faq.json"
    fallback_path: str = "knowledge_base/demo/sole_faq_public_demo.json"
    runtime_dir: str = "knowledge_base/runtime"
    threshold: float = 0.20
    top_k: int = 3
    retrieval_mode: str = "tfidf"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    direct_answers: bool = True
    query_translation: bool = True
    admin_enabled: bool = True
    admin_token: str | None = field(default=None, repr=False)

    @classmethod
    def load(cls, overrides: dict | None = None, env: dict | None = None) -> "SupportSettings":
        cfg = yaml.safe_load(resolve("config/support.yaml").read_text(encoding="utf-8"))
        for k, v in (overrides or {}).items():          # tests: {"retrieval": {"threshold": 0.3}}
            if isinstance(v, dict):
                cfg.setdefault(k, {}).update(v)
            else:
                cfg[k] = v
        e = (env if env is not None else os.environ).get
        app_env = (e("APP_ENV") or "development").strip().lower()
        kb = cfg["knowledge_base"]
        s = cls(cfg=copy.deepcopy(cfg), app_env=app_env,
                academic_demo_mode=_bool(e("SUPPORT_ACADEMIC_DEMO_MODE"), bool(cfg["policy"].get("academic_demo_mode"))),
                kb_path=(e("SUPPORT_KB_PATH") or kb["path"]).strip(), fallback_path=kb["fallback_path"],
                runtime_dir=(e("SUPPORT_RUNTIME_DIR") or kb["runtime_dir"]).strip(),
                threshold=_float(e("SUPPORT_RETRIEVAL_THRESHOLD"), cfg["retrieval"]["threshold"]),
                top_k=int(_float(e("SUPPORT_TOP_K"), cfg["retrieval"]["top_k"])),
                retrieval_mode=(e("SUPPORT_RETRIEVAL_MODE") or cfg["retrieval"].get("mode") or "tfidf").strip().lower(),
                embedding_model=(e("SUPPORT_EMBEDDING_MODEL") or (cfg.get("embeddings") or {}).get("model")
                                 or "sentence-transformers/all-MiniLM-L6-v2").strip(),
                direct_answers=_bool(e("SUPPORT_DIRECT_ANSWERS"), cfg["direct_answer"]["enabled"]),
                query_translation=_bool(e("SUPPORT_QUERY_TRANSLATION"), cfg["query_normalization"]["llm_translation"]),
                admin_enabled=_bool(e("SUPPORT_ADMIN_ENABLED"), app_env == "development"),
                admin_token=(e("SUPPORT_ADMIN_TOKEN") or None))
        s.top_k = max(1, min(s.top_k, int(cfg["retrieval"].get("max_top_k", 5))))
        if s.retrieval_mode not in MODES:
            s.retrieval_mode = "tfidf"
        s.cfg["retrieval"].setdefault("modes", {}).setdefault("tfidf", {})["threshold"] = s.threshold
        return s

    def mode_params(self, mode: str) -> dict:
        """Decision parameters for a retrieval mode (scores are on a different scale per mode)."""
        r = self.cfg["retrieval"]
        d = self.cfg["direct_answer"]
        base = {"threshold": self.threshold, "direct_min_score": d["min_score"], "direct_min_margin": d["min_margin"],
                "close_margin": 0.08, "withheld_margin": 0.05}
        return {**base, **((r.get("modes") or {}).get(mode) or {})}

    @property
    def production(self) -> bool:
        return self.app_env == "production"

    def describe(self) -> dict:
        """Safe to show in the admin page (no token value)."""
        return {"app_env": self.app_env, "academic_demo_mode": self.academic_demo_mode, "threshold": self.threshold,
                "top_k": self.top_k, "direct_answers": self.direct_answers, "query_translation": self.query_translation,
                "admin_enabled": self.admin_enabled, "admin_token_required": bool(self.admin_token),
                "retrieval_engine": self.cfg["retrieval"]["engine"], "retrieval_mode": self.retrieval_mode,
                "embedding_model": self.embedding_model, "word_weight": self.cfg["retrieval"]["word_weight"],
                "direct_answer": self.cfg["direct_answer"], "cache": self.cfg["cache"]}
