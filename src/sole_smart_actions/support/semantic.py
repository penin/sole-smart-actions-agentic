"""Semantic (embedding) and hybrid FAQ retrieval, local and free (sentence-transformers; no paid API, no vector DB).

* ``EmbeddingModel``: one shared, lazily loaded sentence-transformers model per name (default
  ``sentence-transformers/all-MiniLM-L6-v2``, configurable in ``config/support.yaml``). Load time and the process
  memory increase are measured and reported. Models that need instruction prefixes (e5: "query: " / "passage: ")
  are configured there too.
* ``EmbeddingCache``: FAQ text embeddings are stored locally (``<runtime>/embeddings/<model>.npz``, git-ignored) and
  loaded into memory; only texts that are new or changed are embedded when the knowledge base changes.
* ``SemanticRetriever``: every record is indexed as several views (question, each alias, keywords, question + the
  start of the answer, reviewed translations); a record's score is the best cosine similarity over its views.
* ``HybridRetriever``: TF-IDF and semantic rankings are fused with Reciprocal Rank Fusion (rank-based, so the two
  incompatible score scales are never added directly). Relevance rejection uses a CALIBRATED score: each retriever's
  similarity is divided by that retriever's own tuned threshold (1.0 = "at its threshold"), and the hybrid relevance
  is the mean of the two. The hybrid threshold is tuned separately on the validation set.

Cosine similarities are not probabilities. Multilingual models are configurable for later evaluation; nothing here
assumes that any model handles iTaukei (Fijian) well without testing.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .retriever import ScoredDoc


def rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:                       # psutil is optional
        return None


class EmbeddingUnavailable(RuntimeError):
    pass


class EmbeddingModel:
    _instances: dict = {}
    _class_lock = threading.Lock()

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.cfg = cfg
        self.model = None
        self.error: str | None = None
        self.load_ms: float | None = None
        self.memory_mb: float | None = None
        self.dimension: int | None = None
        self._lock = threading.Lock()
        prefixes = (cfg.get("prefixes") or {}).get(name) or {}
        self.query_prefix = prefixes.get("query", "")
        self.passage_prefix = prefixes.get("passage", "")

    @classmethod
    def get(cls, name: str, cfg: dict) -> "EmbeddingModel":
        with cls._class_lock:
            if name not in cls._instances:
                cls._instances[name] = cls(name, cfg)
            return cls._instances[name]

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> "EmbeddingModel":
        if self.model is not None:
            return self
        with self._lock:
            if self.model is not None:
                return self
            if self.error:
                raise EmbeddingUnavailable(self.error)
            before, t0 = rss_mb(), time.perf_counter()
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                self.error = "sentence-transformers is not installed (pip install sentence-transformers)"
                raise EmbeddingUnavailable(self.error)
            device = self.cfg.get("device", "cpu")
            try:
                # already downloaded: no network access at all
                model = SentenceTransformer(self.name, device=device, local_files_only=True)
            except Exception:
                if not self.cfg.get("allow_download", True):
                    self.error = f"embedding model {self.name} is not available locally and downloads are disabled"
                    raise EmbeddingUnavailable(self.error)
                try:
                    try:                      # the operating system's trust store (antivirus / proxy roots)
                        import truststore
                        truststore.inject_into_ssl()
                    except ImportError:
                        pass
                    model = SentenceTransformer(self.name, device=device)
                except Exception as exc:      # offline, unknown model, ...
                    self.error = f"embedding model {self.name} could not be loaded: {type(exc).__name__}: {exc}"[:300]
                    raise EmbeddingUnavailable(self.error)
            self.load_ms = round((time.perf_counter() - t0) * 1000, 1)
            after = rss_mb()
            self.memory_mb = round(after - before, 1) if before is not None and after is not None else None
            dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
            self.dimension = int(dim() or 0) or None
            self.model = model
        return self

    def encode_query(self, text: str) -> np.ndarray:
        """One query embedding, with a small in-memory LRU (variants of one question are often identical)."""
        from collections import OrderedDict
        if not hasattr(self, "_qcache"):
            self._qcache = OrderedDict()
        hit = self._qcache.get(text)
        if hit is not None:
            self._qcache.move_to_end(text)
            return hit
        v = self.encode([text], "query")[0]
        self._qcache[text] = v
        while len(self._qcache) > 512:
            self._qcache.popitem(last=False)
        return v

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        self.load()
        prefix = self.query_prefix if kind == "query" else self.passage_prefix
        with self._lock:                     # the model is shared between request threads
            vecs = self.model.encode([prefix + t for t in texts], batch_size=32, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def describe(self) -> dict:
        return {"name": self.name, "loaded": self.loaded, "load_ms": self.load_ms, "memory_mb": self.memory_mb,
                "dimension": self.dimension, "error": self.error, "query_prefix": self.query_prefix or None}


class EmbeddingCache:
    """text-hash -> vector, persisted per model (only new or changed texts are embedded)."""

    def __init__(self, directory: Path, model_name: str):
        slug = model_name.replace("/", "__").replace(":", "_")
        self.path = Path(directory) / f"{slug}.npz"
        self.vectors: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        try:
            with np.load(self.path) as z:
                self.vectors = {k: z[k] for k in z.files}
        except (FileNotFoundError, OSError, ValueError):
            self.vectors = {}

    @staticmethod
    def key(text: str) -> str:
        return "h" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]

    def embed(self, model: EmbeddingModel, texts: list[str]) -> tuple[np.ndarray, int]:
        keys = [self.key(t) for t in texts]
        with self._lock:
            missing = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in self.vectors))
        if missing:
            vecs = model.encode(missing, "passage")
            with self._lock:
                for t, v in zip(missing, vecs):
                    self.vectors[self.key(t)] = v
                self._save()
        with self._lock:
            return np.stack([self.vectors[k] for k in keys]) if keys else np.zeros((0, model.dimension or 1)), \
                len(missing)

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.stem + ".tmp.npz")
            np.savez(tmp, **self.vectors)
            for _ in range(5):                 # OneDrive may hold the file briefly
                try:
                    tmp.replace(self.path)
                    break
                except PermissionError:
                    time.sleep(0.1)
        except OSError:
            pass                               # the in-memory index still works


@dataclass(frozen=True)
class RecordViews:
    doc_id: str
    views: tuple                               # texts embedded for this record
    tags: tuple = ()                           # language of each text ("en" / "fj"); default "en"


class SemanticRetriever:
    name = "semantic_embeddings"

    def __init__(self, model: EmbeddingModel, cache: EmbeddingCache):
        self.model, self.cache = model, cache
        self.ids: list[str] = []
        self.view_doc: np.ndarray = np.zeros(0, dtype=np.int32)
        self.matrix: np.ndarray | None = None
        self.build_ms = 0.0
        self.views = 0
        self.newly_embedded = 0

    def build(self, records: list[RecordViews]) -> None:
        start = time.perf_counter()
        self.ids = [r.doc_id for r in records]
        texts, owner, tags = [], [], []
        for i, r in enumerate(records):
            for j, v in enumerate(r.views):
                if v and v.strip():
                    texts.append(v.strip())
                    owner.append(i)
                    tags.append(r.tags[j] if j < len(r.tags) else "en")
        self.view_doc = np.asarray(owner, dtype=np.int32)
        self.view_tags = np.asarray(tags)
        if texts:
            self.matrix, self.newly_embedded = self.cache.embed(self.model, texts)
        else:
            self.matrix, self.newly_embedded = None, 0
        self.views = len(texts)
        self.build_ms = (time.perf_counter() - start) * 1000

    def search(self, query: str, k: int | None = None, views: set | None = None) -> list[ScoredDoc]:
        if self.matrix is None or not self.ids or not (query or "").strip():
            return []
        q = self.model.encode_query(query.strip())
        sims = self.matrix @ q
        if views:
            sims = np.where(np.isin(self.view_tags, list(views)), sims, -1.0)
        best = np.full(len(self.ids), -1.0, dtype=np.float32)
        np.maximum.at(best, self.view_doc, sims)
        order = np.argsort(-best, kind="stable")
        if k is not None:
            order = order[:k]
        return [ScoredDoc(self.ids[i], round(float(best[i]), 4), 0.0, 0.0, semantic_score=round(float(best[i]), 4))
                for i in order]

    def describe(self) -> dict:
        return {"engine": self.name, "model": self.model.name, "documents": len(self.ids), "views": self.views,
                "build_ms": round(self.build_ms, 1), "newly_embedded_texts": self.newly_embedded,
                "embedding_cache": str(self.cache.path.name), "dimension": self.model.dimension,
                "score_meaning": "best cosine similarity between the question and any view of the record "
                                 "(meaning, not vocabulary); not a probability"}


class HybridRetriever:
    name = "hybrid_rrf"

    def __init__(self, tfidf, semantic: SemanticRetriever, *, tfidf_threshold: float, semantic_threshold: float,
                 rrf_k: int = 60, relevance: str = "mean"):
        self.tfidf, self.semantic = tfidf, semantic
        self.t_thr, self.s_thr = float(tfidf_threshold), float(semantic_threshold)
        self.rrf_k = int(rrf_k)
        # "mean": both retrievers' calibrated scores; "tfidf": the semantic model ranks but does not decide relevance
        # (used for languages the embedding model has not been shown to handle, e.g. iTaukei)
        self.relevance = relevance

    def search(self, query: str, k: int | None = None, views: set | None = None) -> list[ScoredDoc]:
        t = self.tfidf.search(query, views=views)
        s = self.semantic.search(query, views=views)
        t_rank = {d.doc_id: i for i, d in enumerate(t, 1)}
        s_rank = {d.doc_id: i for i, d in enumerate(s, 1)}
        t_by, s_by = {d.doc_id: d for d in t}, {d.doc_id: d for d in s}
        n = max(len(t), len(s)) + 1
        out = []
        for doc in set(t_by) | set(s_by):
            rt, rs = t_rank.get(doc, n), s_rank.get(doc, n)
            rrf = 1.0 / (self.rrf_k + rt) + 1.0 / (self.rrf_k + rs)
            ts = t_by[doc].score if doc in t_by else 0.0
            ss = s_by[doc].semantic_score if doc in s_by else 0.0
            calibrated = (ts / self.t_thr if self.relevance == "tfidf"
                          else 0.5 * (ts / self.t_thr) + 0.5 * (max(ss, 0.0) / self.s_thr))
            out.append(ScoredDoc(doc, round(calibrated, 4), t_by[doc].word_score if doc in t_by else 0.0,
                                 t_by[doc].char_score if doc in t_by else 0.0, tfidf_score=ts, semantic_score=ss,
                                 rrf=round(rrf, 6), tfidf_rank=rt, semantic_rank=rs))
        out.sort(key=lambda d: (-d.rrf, -d.score))
        return out[:k] if k is not None else out

    def describe(self) -> dict:
        return {"engine": self.name, "fusion": f"reciprocal rank fusion (k={self.rrf_k})",
                "relevance": "mean of (TF-IDF score / TF-IDF threshold) and (semantic score / semantic threshold)",
                "tfidf_threshold": self.t_thr, "semantic_threshold": self.s_thr}
