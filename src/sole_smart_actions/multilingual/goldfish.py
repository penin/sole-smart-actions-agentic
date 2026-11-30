"""Ricardo's fine-tuned Goldfish Fijian classifier (notebook v6), for inference only.

Reproduces the notebook exactly (``research/multilingual_v6``, Sections 8, 12 and 14):

* model and tokenizer: ``AutoModelForSequenceClassification`` / ``AutoTokenizer`` from ``artifacts/goldfish_fijian``
  (GPT-2 architecture, 124.8M parameters, saved in float16). The saved tokenizer adds ``[CLS]`` at the start and
  ``[SEP]`` at the end by itself, as in training; commands are truncated at ``routing.json: max_tokens`` (40).
* probabilities: softmax of the logits, then the notebook's ``apply_temperature``:
  ``softmax(log(clip(p, 1e-12, 1)) / T)`` with ``T = routing.json: temperature``. The predicted intent never changes.
* abstention: as the notebook's ``predict_labels``, no intent is chosen when every intent has the same
  probability (``np.isclose(max, min)``) -> "not understood".
* three-tier gate (``route()``): calibrated confidence >= open threshold -> open the intent;
  >= menu threshold -> menu with the top ``menu_size`` intents + "something else"; otherwise "not understood".
  Thresholds are read from ``routing.json`` (0.988 / 0.36 / 3) and can be overridden per call for experiments.

The model is loaded once (thread-safe, lazily). The artifact files are never modified: half-precision weights are
upcast to float32 in memory by default (CPU-safe, and numerically the notebook's evaluation precision);
float16 inference is available on CUDA.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ABSTAIN = -2
ACCEPT_INTENT, SHOW_MENU, ASK_TO_REPHRASE = "ACCEPT_INTENT", "SHOW_MENU", "ASK_TO_REPHRASE_OR_HELP"
SOMETHING_ELSE = "SOMETHING_ELSE"
WEIGHTS = "model.safetensors"


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Notebook v6, Section 12.1 (verbatim): rescale probabilities by a temperature."""
    logits = np.log(np.clip(proba, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(logits)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def predict_labels(proba: np.ndarray) -> np.ndarray:
    """Notebook v6, Section 4 (verbatim): predicted intent; ABSTAIN when every intent has the same probability."""
    pred = proba.argmax(axis=1)
    return np.where(np.isclose(proba.max(axis=1), proba.min(axis=1)), ABSTAIN, pred)


def three_tier_gate(calibrated: np.ndarray, class_order: list[str], open_threshold: float, menu_threshold: float,
                    menu_size: int) -> dict:
    """Notebook v6, Section 14 ``route()`` for one command (1-D calibrated probabilities)."""
    if not 0.0 <= menu_threshold <= open_threshold <= 1.0:
        raise ValueError("thresholds must satisfy 0 <= menu_threshold <= open_threshold <= 1")
    p = np.asarray(calibrated, dtype=np.float64)[None, :]
    pred, confidence = int(predict_labels(p)[0]), float(p.max())
    base = {"open_threshold": float(open_threshold), "menu_threshold": float(menu_threshold),
            "menu_size": int(menu_size), "confidence": confidence, "abstained": pred == ABSTAIN}
    if pred == ABSTAIN:
        return {**base, "action": ASK_TO_REPHRASE, "intent": None, "menu_options": [],
                "reason": "every intent has the same probability: no intent chosen (notebook ABSTAIN)"}
    intent = class_order[pred]
    if confidence >= open_threshold:
        return {**base, "action": ACCEPT_INTENT, "intent": intent, "menu_options": [],
                "reason": f"calibrated confidence {confidence:.3f} >= open threshold {open_threshold:.3f}"}
    if confidence >= menu_threshold:
        options = [class_order[k] for k in np.argsort(-p[0])[:menu_size]] + [SOMETHING_ELSE]
        return {**base, "action": SHOW_MENU, "intent": intent, "menu_options": options,
                "reason": f"menu threshold {menu_threshold:.2f} <= confidence {confidence:.3f} < open threshold "
                          f"{open_threshold:.3f}"}
    return {**base, "action": ASK_TO_REPHRASE, "intent": intent, "menu_options": [],
            "reason": f"calibrated confidence {confidence:.3f} < menu threshold {menu_threshold:.2f}: not understood"}


@dataclass
class GoldfishOutput:
    class_order: list[str]
    raw: np.ndarray          # (n, 8) softmax probabilities, uncalibrated
    calibrated: np.ndarray   # (n, 8) after temperature scaling
    inference_ms: float      # total for the batch (tokenize + forward + softmax)


class GoldfishFijianClassifier:
    """Load once, then ``predict_proba(texts)`` (calibrated) or ``predict(text)`` (one command, with the gate)."""

    id = "goldfish_fijian"
    name = "Fine-tuned Goldfish Fijian"
    original_author = "Ricardo (ricardomanjarresr), notebook v6"

    def __init__(self, model_dir: str | Path, device: str = "auto", dtype: str = "float32", batch_size: int = 64):
        self.model_dir = Path(model_dir)
        self.routing = json.loads((self.model_dir / "routing.json").read_text(encoding="utf-8"))
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        id2label = self.config["id2label"]
        self.class_order = [id2label[str(i)] for i in range(len(id2label))]
        if self.class_order != list(self.routing["classes"]):
            raise ValueError(f"config.json labels {self.class_order} != routing.json classes {self.routing['classes']}")
        self.temperature = float(self.routing["temperature"])
        self.open_threshold = float(self.routing["open_threshold"])
        self.menu_threshold = float(self.routing["menu_threshold"])
        self.menu_size = int(self.routing["menu_size"])
        self.max_tokens = int(self.routing["max_tokens"])
        self.money_moving = list(self.routing.get("money_moving", []))
        self.requested_device, self.requested_dtype, self.batch_size = device, dtype, int(batch_size)
        self.model = self.tokenizer = None
        self.device = self.dtype = None
        self.load_seconds: float | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ availability and loading
    @property
    def weights_path(self) -> Path:
        return self.model_dir / WEIGHTS

    @property
    def available(self) -> bool:
        return self.weights_path.exists()

    @property
    def unavailable_reason(self) -> str | None:
        if self.available:
            return None
        return (f"Goldfish weights not found: {self.model_dir.as_posix()}/{WEIGHTS}. The 250 MB file is not stored in "
                "Git; see artifacts/goldfish_fijian/README.md for where to get it and how to verify it.")

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> "GoldfishFijianClassifier":
        if self.model is not None:
            return self
        with self._lock:
            if self.model is not None:
                return self
            if not self.available:
                raise FileNotFoundError(self.unavailable_reason)
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            device = self.requested_device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = {"float32": torch.float32, "float16": torch.float16}[self.requested_dtype]
            if dtype == torch.float16 and device == "cpu":
                raise ValueError("float16 inference is only supported on CUDA here; use dtype=float32 on CPU")
            start = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_dir, dtype=dtype).to(device).eval()
            if model.config.pad_token_id != tokenizer.pad_token_id:
                raise ValueError(f"pad token mismatch: model {model.config.pad_token_id} vs tokenizer {tokenizer.pad_token_id}")
            self.tokenizer, self.device, self.dtype = tokenizer, device, self.requested_dtype
            self.model = model
            self.load_seconds = time.perf_counter() - start
        return self

    def n_parameters(self) -> int | None:
        return int(sum(p.numel() for p in self.model.parameters())) if self.model is not None else None

    # ------------------------------------------------------------------ inference
    def infer(self, texts: list[str]) -> GoldfishOutput:
        import torch
        self.load()
        texts = [str(t) for t in texts]
        start = time.perf_counter()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                # Right padding + GPT-2's last-non-pad-token pooling = the same result as one command at a time.
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_tokens,
                                     return_tensors="pt").to(self.device)
                logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
                out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        raw = np.vstack(out) if out else np.zeros((0, len(self.class_order)))
        elapsed = (time.perf_counter() - start) * 1000
        calibrated = apply_temperature(raw, self.temperature) if len(raw) else raw
        return GoldfishOutput(self.class_order, raw.astype(np.float64), calibrated.astype(np.float64), elapsed)

    def predict_proba(self, texts) -> np.ndarray:
        """Calibrated probabilities, columns in ``class_order`` (the model's own 8 intents)."""
        return self.infer(list(texts)).calibrated

    def gate(self, calibrated_row: np.ndarray, open_threshold: float | None = None,
             menu_threshold: float | None = None) -> dict:
        return three_tier_gate(calibrated_row, self.class_order,
                               self.open_threshold if open_threshold is None else open_threshold,
                               self.menu_threshold if menu_threshold is None else menu_threshold, self.menu_size)

    def describe(self) -> dict:
        return {"id": self.id, "name": self.name, "original_author": self.original_author,
                "architecture": self.config.get("architectures", ["?"])[0], "pretrained": self.routing.get("pretrained"),
                "classes": self.class_order, "n_classes": len(self.class_order), "temperature": self.temperature,
                "open_threshold": self.open_threshold, "menu_threshold": self.menu_threshold,
                "menu_size": self.menu_size, "max_tokens": self.max_tokens, "money_moving": self.money_moving,
                "languages": self.routing.get("languages"), "available": self.available,
                "unavailable_reason": self.unavailable_reason, "loaded": self.loaded, "device": self.device,
                "inference_dtype": self.dtype, "stored_dtype": self.config.get("dtype"),
                "n_parameters": self.n_parameters(), "load_seconds": self.load_seconds,
                "confidence_type": "calibrated (temperature scaling)",
                "gate": "three-tier: open / menu / not understood (routing.json)",
                "trained_on": "train + validation of English V5, Fijian V1 and Mixed V1 (8 intents; CHECK_SPENDING "
                              "excluded) - notebook v6 refit"}
