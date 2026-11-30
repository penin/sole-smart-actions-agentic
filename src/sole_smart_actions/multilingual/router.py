"""Language routing + the unified prediction interface (Assignment 2 foundation for the agent).

    router = MultilingualRouter()                      # nothing heavy is loaded yet
    result = router.predict("Au via send taka $50 vei Jone")
    result.to_dict()                                   # JSON-ready; see UnifiedPrediction

Routing (``config/multilingual.yaml``):

    command -> language (manual selection > automatic detection > customer's preferred language > ask)
            -> english        -> TF-IDF + LR (Assignment 1, own threshold)            -> response "en"
            -> fijian_present -> Goldfish Fijian (temperature + three-tier gate)      -> response "fj"
            -> uncertain      -> no model; routing_action CLARIFY_LANGUAGE            -> response None

* A manual **model** override (benchmarking) changes the classifier, never the language or response language.
* Each classifier keeps its own gate and its own kind of confidence (``confidence_type``); confidences from
  different models are never compared to pick a model.
* ``preferred_language`` (e.g. the conversation's language) resolves uncertain input and keeps the response language
  for short or ambiguous replies ("Yes", "Io", "50 dollars", "Jone Ratu"). A reply with at least
  ``switch_min_evidence`` language-evidence words in the other language is a clear switch: the response language
  follows it (``language_switch_applied``). Mixed input always gets an iTaukei response.
* The classifier's output is evidence for the agent, not an instruction; nothing here executes anything.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..config import resolve
from . import GOLDFISH_ID, load_multilingual_config
from .english import DISPLAY as ENGLISH_DISPLAY
from .english import EnglishIntentClassifier
from .goldfish import GoldfishFijianClassifier
from .language import ENGLISH, FIJIAN_PRESENT, UNCERTAIN, RuleBasedLanguageDetector

CLARIFY_LANGUAGE = "CLARIFY_LANGUAGE"
INPUT_LANGUAGES = ("auto", "en", "fj", "mixed")
RESPONSE_LANGUAGES = ("en", "fj")
TOP_K = 3


@dataclass
class TopPrediction:
    intent: str
    confidence: float


@dataclass
class UnifiedPrediction:
    """One routed prediction. Field meanings are documented in docs/multilingual_integration.md."""

    original_input: str
    input_language: str                    # en | fj | mixed | undetermined (manual or automatic)
    input_language_source: str             # manual | automatic | preferred_language
    language_route: str                    # english | fijian_present | uncertain
    language_confidence: float | None      # None: the rule-based detector has no probability
    language_detection: dict               # method, matched words, reason
    model: str | None                      # tfidf | goldfish_fijian | bow | transformer | distilbert | None
    model_name: str | None
    model_selection: str                   # default_for_language | manual_override | none
    intent: str | None                     # top intent (None if no model ran or the model abstained)
    confidence: float | None
    confidence_type: str | None            # calibrated | uncalibrated
    uncalibrated_confidence: float | None  # raw softmax max (Goldfish); equals confidence for uncalibrated models
    top_predictions: list[TopPrediction]
    routing_action: str                    # ACCEPT_INTENT | SHOW_MENU | ASK_TO_REPHRASE_OR_HELP | CLARIFY_LANGUAGE
    menu_options: list[str]
    gate: dict                             # type, thresholds, reason (model-specific)
    response_language: str | None          # en | fj | None (unknown until the customer answers)
    language_switch_detected: bool         # the message's language differs from the preferred language
    language_switch_applied: bool          # ... and it was clear enough to change the response language
    supported_intents: list[str]
    probabilities: dict[str, float]        # the model's own classes (calibrated for Goldfish)
    uncalibrated_probabilities: dict[str, float]
    latency_ms: float                      # total, as measured inside predict()
    latency_breakdown: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultilingualRouter:
    def __init__(self, cfg: dict | None = None, *, goldfish: GoldfishFijianClassifier | None = None,
                 english_models: dict[str, EnglishIntentClassifier] | None = None):
        self.cfg = cfg or load_multilingual_config()
        self.detector = RuleBasedLanguageDetector.from_config(self.cfg)
        g = self.cfg["goldfish"]
        self.goldfish = goldfish or GoldfishFijianClassifier(resolve(g["artifacts"]), g.get("device", "auto"),
                                                            g.get("dtype", "float32"), g.get("batch_size", 64))
        self.english_default = self.cfg["models"]["english_default"]
        self.fijian_default = self.cfg["models"]["fijian_default"]
        self.benchmark = list(self.cfg["models"]["benchmark"])
        self._english = dict(english_models or {})
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ models
    def english_model(self, name: str) -> EnglishIntentClassifier:
        with self._lock:
            if name not in self._english:
                self._english[name] = EnglishIntentClassifier(name)
            return self._english[name]

    def classifier(self, model_id: str):
        if model_id == GOLDFISH_ID:
            return self.goldfish
        if model_id in ENGLISH_DISPLAY:
            return self.english_model(model_id)
        raise KeyError(f"unknown model '{model_id}'")

    def describe_models(self) -> list[dict]:
        out = []
        for m in self.benchmark:
            d = self.classifier(m).describe()
            d["default_for"] = ("english" if m == self.english_default else
                                "fijian_present" if m == self.fijian_default else None)
            out.append(d)
        return out

    # ------------------------------------------------------------------ language
    def resolve_language(self, text: str, language: str = "auto", preferred_language: str | None = None, names=()):
        if language not in INPUT_LANGUAGES:
            raise ValueError(f"language must be one of {INPUT_LANGUAGES}")
        if preferred_language is not None and preferred_language not in RESPONSE_LANGUAGES:
            raise ValueError(f"preferred_language must be one of {RESPONSE_LANGUAGES} or None")
        detection = self.detector.detect(text, names)
        if language != "auto":
            route = self.cfg["manual_languages"][language]
            return detection, route, language, "manual"
        if detection.route == UNCERTAIN and preferred_language is not None:
            # The preference chooses the route; the input language itself stays undetermined (not claimed).
            route = ENGLISH if preferred_language == "en" else FIJIAN_PRESENT
            return detection, route, detection.input_language, "preferred_language"
        return detection, detection.route, detection.input_language, "automatic"

    # ------------------------------------------------------------------ prediction
    def predict(self, text: str, *, language: str = "auto", model: str | None = None,
                preferred_language: str | None = None, english_threshold: float | None = None,
                open_threshold: float | None = None, menu_threshold: float | None = None,
                names=()) -> UnifiedPrediction:
        start = time.perf_counter()
        text = str(text)
        detection, route, input_language, source = self.resolve_language(text, language, preferred_language, names)
        switch = bool(preferred_language is not None and detection.route != UNCERTAIN
                      and self.cfg["response_language"][detection.route] != preferred_language)
        min_evidence = int(self.cfg["language_detection"].get("switch_min_evidence", 2))
        applied = switch and (source == "manual" or detection.evidence_count >= min_evidence)
        if preferred_language is None or applied or (source == "manual"):
            response_language = self.cfg["response_language"].get(route)
        else:
            response_language = preferred_language
        notes = []
        if switch and applied:
            notes.append(f"Clear language switch ({detection.evidence_count} evidence words): the response language "
                         f"changes from '{preferred_language}' to '{response_language}'.")
        elif switch:
            notes.append(f"The reply looks {detection.input_language} but has only {detection.evidence_count} "
                         f"evidence word(s): the conversation language '{preferred_language}' is kept.")

        if model is None and route == UNCERTAIN:
            return UnifiedPrediction(
                original_input=text, input_language=input_language, input_language_source=source,
                language_route=route, language_confidence=None, language_detection=detection.to_dict(),
                model=None, model_name=None, model_selection="none", intent=None, confidence=None,
                confidence_type=None, uncalibrated_confidence=None, top_predictions=[],
                routing_action=CLARIFY_LANGUAGE, menu_options=["en", "fj"],
                gate={"type": "language", "reason": detection.reason}, response_language=None,
                language_switch_detected=False, language_switch_applied=False, supported_intents=[], probabilities={},
                uncalibrated_probabilities={}, latency_ms=(time.perf_counter() - start) * 1000,
                latency_breakdown={"language_detection_ms": detection.latency_ms, "inference_ms": 0.0},
                notes=notes + ["Not enough evidence to choose a language: ask the customer (English or iTaukei) "
                               "or use the conversation's language. No classifier was run."])

        if model is not None:
            if model not in self.benchmark:
                raise KeyError(f"unknown model '{model}' (choose from {self.benchmark})")
            model_id, selection = model, "manual_override"
            if route == UNCERTAIN:
                notes.append("Language uncertain; the manually selected model was run anyway (benchmarking).")
        else:
            model_id = self.english_default if route == ENGLISH else self.fijian_default
            selection = "default_for_language"
        if route == ENGLISH and model_id == GOLDFISH_ID:
            notes.append("Benchmarking: Goldfish on an English command (TF-IDF is the default for English).")
        if route == FIJIAN_PRESENT and model_id != GOLDFISH_ID:
            notes.append("Benchmarking: an English-only Assignment 1 model on a Fijian/mixed command "
                         "(it was never trained on iTaukei).")

        clf = self.classifier(model_id)
        if not clf.available:
            raise FileNotFoundError(clf.unavailable_reason)
        load_ms = 0.0
        if not clf.loaded:
            t = time.perf_counter()
            clf.load()
            load_ms = (time.perf_counter() - t) * 1000
            notes.append(f"{clf.name} was loaded for this request ({load_ms:.0f} ms); later requests reuse it.")

        t = time.perf_counter()
        if model_id == GOLDFISH_ID:
            out = clf.infer([text])
            raw, calibrated = out.raw[0], out.calibrated[0]
            inference_ms = (time.perf_counter() - t) * 1000
            gate = clf.gate(calibrated, open_threshold, menu_threshold)
            gate["type"] = "three_tier"
            gate["temperature"] = clf.temperature
            probs, conf_type = calibrated, "calibrated"
        else:
            raw = clf.predict_proba([text])[0]
            inference_ms = (time.perf_counter() - t) * 1000
            gate = clf.gate(raw, english_threshold)
            gate["type"] = "single_threshold"
            probs, conf_type = raw, "uncalibrated"
        classes = clf.class_order
        order = np.argsort(-probs)[:TOP_K]
        missing = [c for c in ("CHECK_SPENDING",) if c not in classes]
        if missing:
            notes.append(f"{clf.name} does not support: {', '.join(missing)} (trained on 8 intents).")
        abstained = gate.get("abstained", False)
        return UnifiedPrediction(
            original_input=text, input_language=input_language, input_language_source=source,
            language_route=route, language_confidence=None, language_detection=detection.to_dict(),
            model=model_id, model_name=clf.name, model_selection=selection,
            intent=None if abstained else classes[int(np.argmax(probs))],
            confidence=float(probs.max()), confidence_type=conf_type, uncalibrated_confidence=float(raw.max()),
            top_predictions=[TopPrediction(classes[k], float(probs[k])) for k in order],
            routing_action=gate["action"], menu_options=list(gate.get("menu_options", [])),
            gate={k: v for k, v in gate.items() if k not in ("menu_options", "intent", "confidence", "action")},
            response_language=response_language, language_switch_detected=switch, language_switch_applied=applied,
            supported_intents=list(classes),
            probabilities={c: float(p) for c, p in zip(classes, probs)},
            uncalibrated_probabilities={c: float(p) for c, p in zip(classes, raw)},
            latency_ms=(time.perf_counter() - start) * 1000,
            latency_breakdown={"language_detection_ms": detection.latency_ms, "model_load_ms": load_ms,
                               "inference_ms": inference_ms},
            notes=notes)

    def compare(self, text: str, *, language: str = "auto", preferred_language: str | None = None,
                models: list[str] | None = None, **thresholds) -> list[dict]:
        """The same command through several classifiers, each with its own gate (benchmarking only)."""
        out = []
        for m in models or self.benchmark:
            clf = self.classifier(m)
            if not clf.available:
                out.append({"model": m, "ok": False, "error": clf.unavailable_reason})
                continue
            out.append({"model": m, "ok": True, "prediction": self.predict(
                text, language=language, model=m, preferred_language=preferred_language, **thresholds).to_dict()})
        return out
