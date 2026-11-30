"""The Assignment 1 English classifiers (TF-IDF by default) behind the multilingual interface, unchanged.

Each model keeps its own Assignment 1 behaviour:

* probabilities: the model's ``predict_proba`` (raw softmax / logistic-regression probabilities; **not**
  temperature-calibrated), columns in its own 9-intent order (includes CHECK_SPENDING);
* gate: the existing single-threshold rule ``sole_intent.rejection.apply_rejection`` (max probability < threshold
  -> UNKNOWN_INTENT -> ask to rephrase or offer Help & Support; equal to the threshold is accepted);
* default threshold: ``results/<model>/experiment_metadata.json`` (95% validation coverage; 0.404 for TF-IDF).

Ricardo's temperature and three-tier thresholds are never applied here.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from ..config import resolve
from ..utils import load_json
from .goldfish import ACCEPT_INTENT, ASK_TO_REPHRASE

DISPLAY = {"bow": "Bag of Words + Logistic Regression", "tfidf": "TF-IDF + Logistic Regression",
           "transformer": "Custom Transformer", "distilbert": "Fine-tuned DistilBERT"}


def single_threshold_gate(proba_row: np.ndarray, class_order: list[str], threshold: float) -> dict:
    """Assignment 1 decision rule for one command (``sole_intent.rejection``), in the unified vocabulary."""
    from sole_intent.rejection import UNKNOWN_INTENT, apply_rejection
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    p = np.asarray(proba_row, dtype=np.float64)[None, :]
    final = str(apply_rejection(p, list(class_order), float(threshold))[0])
    top = class_order[int(p[0].argmax())]
    confidence = float(p.max())
    if final == UNKNOWN_INTENT:
        return {"action": ASK_TO_REPHRASE, "intent": top, "final_intent": UNKNOWN_INTENT, "threshold": float(threshold),
                "confidence": confidence, "menu_options": [],
                "reason": f"confidence {confidence:.3f} < threshold {threshold:.3f}: UNKNOWN_INTENT "
                          "(ask to rephrase or offer Help & Support)"}
    return {"action": ACCEPT_INTENT, "intent": top, "final_intent": top, "threshold": float(threshold),
            "confidence": confidence, "menu_options": [],
            "reason": f"confidence {confidence:.3f} >= threshold {threshold:.3f}"}


class EnglishIntentClassifier:
    """One Assignment 1 model (``tfidf``, ``bow``, ``transformer`` or ``distilbert``), loaded once on first use."""

    def __init__(self, model_name: str = "tfidf"):
        if model_name not in DISPLAY:
            raise ValueError(f"unknown English model '{model_name}'")
        self.id = model_name
        self.name = DISPLAY[model_name]
        self.artifacts_dir = resolve(f"artifacts/{model_name}")
        self.results_dir = resolve(f"results/{model_name}")
        self.model = None
        self.load_seconds: float | None = None
        self._lock = threading.Lock()
        meta_path = self.results_dir / "experiment_metadata.json"
        self.meta = load_json(meta_path) if meta_path.exists() else None

    @property
    def available(self) -> bool:
        return (self.artifacts_dir / "model_card.json").exists() and self.meta is not None

    @property
    def unavailable_reason(self) -> str | None:
        return None if self.available else (f"{self.name} is not trained/evaluated: run python -m scripts.train "
                                             f"--model {self.id} && python -m scripts.evaluate --model {self.id}")

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def default_threshold(self) -> float:
        return float(self.meta["threshold_calibration"]["threshold"])

    @property
    def class_order(self) -> list[str]:
        return list(self.meta["class_order"])

    def load(self) -> "EnglishIntentClassifier":
        if self.model is None:
            with self._lock:
                if self.model is None:
                    if not self.available:
                        raise FileNotFoundError(self.unavailable_reason)
                    from ..training import load_trained
                    start = time.perf_counter()
                    model, _ = load_trained(self.id, self.artifacts_dir)
                    self.load_seconds = time.perf_counter() - start
                    self.model = model
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.load().model.predict_proba(list(texts))

    def gate(self, proba_row: np.ndarray, threshold: float | None = None) -> dict:
        return single_threshold_gate(proba_row, self.class_order,
                                     self.default_threshold if threshold is None else threshold)

    def describe(self) -> dict:
        m = self.meta or {}
        return {"id": self.id, "name": self.name, "original_author": m.get("original_author"),
                "classes": self.class_order if self.meta else [], "n_classes": len(m.get("class_order") or []),
                "default_threshold": self.default_threshold if self.meta else None,
                "threshold_source": f"results/{self.id}/experiment_metadata.json (95% validation coverage)",
                "available": self.available, "unavailable_reason": self.unavailable_reason, "loaded": self.loaded,
                "load_seconds": self.load_seconds, "confidence_type": "uncalibrated (model probability)",
                "gate": "single threshold: accept / UNKNOWN_INTENT (Assignment 1 rule)",
                "trained_on": "train split of English Dataset V5 (9 intents) - Assignment 1 primary protocol"}
