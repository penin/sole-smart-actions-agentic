"""Goldfish Fijian integration: loading, calibration, gate, documented outputs, CPU/GPU, artifacts untouched."""

import hashlib
import json

import numpy as np
import pytest

from sole_smart_actions.config import resolve
from sole_smart_actions.multilingual.goldfish import (ABSTAIN, ACCEPT_INTENT, ASK_TO_REPHRASE, SHOW_MENU,
                                                      SOMETHING_ELSE, GoldfishFijianClassifier, apply_temperature,
                                                      predict_labels, three_tier_gate)

MODEL_DIR = resolve("artifacts/goldfish_fijian")
ROUTING = json.loads((MODEL_DIR / "routing.json").read_text(encoding="utf-8"))
HAVE_WEIGHTS = (MODEL_DIR / "model.safetensors").exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="Goldfish weights not placed (see artifacts/goldfish_fijian/README.md)")
CLASSES = ROUTING["classes"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def gf():
    hashes = {p.name: sha(p) for p in MODEL_DIR.iterdir() if p.is_file()}
    model = GoldfishFijianClassifier(MODEL_DIR).load()
    yield model
    assert {p.name: sha(p) for p in MODEL_DIR.iterdir() if p.is_file()} == hashes, "artifact files were modified"


# ------------------------------------------------------------------ pure functions (no weights needed)
def test_settings_come_from_routing_json_not_code():
    m = GoldfishFijianClassifier(MODEL_DIR)
    assert (m.temperature, m.open_threshold, m.menu_threshold, m.menu_size, m.max_tokens) == (
        ROUTING["temperature"], ROUTING["open_threshold"], ROUTING["menu_threshold"], ROUTING["menu_size"],
        ROUTING["max_tokens"])
    assert m.class_order == CLASSES and len(CLASSES) == 8 and "CHECK_SPENDING" not in CLASSES


def test_temperature_matches_notebook_formula_and_keeps_the_intent():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(8) * 0.3, size=50)
    t = ROUTING["temperature"]
    expected = np.exp(np.log(np.clip(p, 1e-12, 1)) / t)
    expected /= expected.sum(1, keepdims=True)
    out = apply_temperature(p, t)
    assert np.allclose(out, expected) and (out.argmax(1) == p.argmax(1)).all()
    assert (out.max(1) <= p.max(1) + 1e-12).all()          # T > 1 softens confidences


def test_abstain_when_all_probabilities_equal():
    assert predict_labels(np.full((1, 8), 1 / 8))[0] == ABSTAIN
    g = three_tier_gate(np.full(8, 1 / 8), CLASSES, 0.0, 0.0, 3)
    assert g["action"] == ASK_TO_REPHRASE and g["intent"] is None and g["abstained"]


def _probs(top, p):
    v = np.full(8, (1 - p) / 7)
    v[CLASSES.index(top)] = p
    return v


def test_three_tier_gate_outcomes_and_boundaries():
    o, m = ROUTING["open_threshold"], ROUTING["menu_threshold"]
    assert three_tier_gate(_probs("BILL_PAY", o), CLASSES, o, m, 3)["action"] == ACCEPT_INTENT     # equal -> open
    menu = three_tier_gate(_probs("BILL_PAY", 0.6), CLASSES, o, m, 3)
    assert menu["action"] == SHOW_MENU and menu["menu_options"][0] == "BILL_PAY"
    assert len(menu["menu_options"]) == 4 and menu["menu_options"][-1] == SOMETHING_ELSE
    assert three_tier_gate(_probs("BILL_PAY", m), CLASSES, o, m, 3)["action"] == SHOW_MENU           # equal -> menu
    low = three_tier_gate(_probs("BILL_PAY", 0.3), CLASSES, o, m, 3)
    assert low["action"] == ASK_TO_REPHRASE and low["intent"] == "BILL_PAY"
    with pytest.raises(ValueError):
        three_tier_gate(_probs("BILL_PAY", 0.5), CLASSES, 0.3, 0.6, 3)                               # menu > open


def test_missing_weights_give_an_actionable_message(tmp_path):
    for name in ("config.json", "routing.json"):
        (tmp_path / name).write_bytes((MODEL_DIR / name).read_bytes())
    m = GoldfishFijianClassifier(tmp_path)
    assert not m.available and "artifacts/goldfish_fijian/README.md" in m.unavailable_reason
    with pytest.raises(FileNotFoundError):
        m.load()


# ------------------------------------------------------------------ with the real model
DOCUMENTED = [  # research/multilingual_v6/demo/README.md, "Output of the run"
    ("Send 20 to my mum", "TRANSFER_MONEY", 0.998, ACCEPT_INTENT),
    ("transfer didn't go through", "VIEW_TRANSACTIONS", 0.685, SHOW_MENU),
    ("how much do I have", "CHECK_BALANCE", 0.998, ACCEPT_INTENT),
    ("show what I withdrew last week", "VIEW_TRANSACTIONS", 0.497, SHOW_MENU),
    ("pay fiji water", "BILL_PAY", 0.963, SHOW_MENU),
    ("book me a taxi", "BILL_PAY", 0.651, SHOW_MENU),
    ("Me saumi na bili ni livaliva e va na dola", "BILL_PAY", 0.999, ACCEPT_INTENT),
    ("Au via download taka na movie ena vula qo", "VIEW_TRANSACTIONS", 0.485, SHOW_MENU),
]


@needs_weights
@pytest.mark.parametrize("text,intent,confidence,action", DOCUMENTED)
def test_reproduces_documented_demo_outputs(gf, text, intent, confidence, action):
    p = gf.predict_proba([text])[0]
    g = gf.gate(p)
    assert gf.class_order[int(p.argmax())] == intent and g["action"] == action
    assert abs(p.max() - confidence) < 0.0015            # documented to 0.1%; fp16 weights move it by < 0.001


@needs_weights
def test_tokenizer_adds_cls_and_sep_and_pad_matches_model(gf):
    ids = gf.tokenizer(["Send 20 to my mum"])["input_ids"][0]
    tokens = gf.tokenizer.convert_ids_to_tokens(ids)
    assert tokens[0] == "[CLS]" and tokens[-1] == "[SEP]"
    assert gf.model.config.pad_token_id == gf.tokenizer.pad_token_id


@needs_weights
def test_batched_equals_one_at_a_time(gf):
    texts = [d[0] for d in DOCUMENTED]
    batch = gf.predict_proba(texts)
    single = np.vstack([gf.predict_proba([t]) for t in texts])
    assert np.allclose(batch, single, atol=1e-5)


@needs_weights
def test_calibrated_probabilities_are_valid_and_raw_are_kept(gf):
    out = gf.infer(["Au via vakauta na ilavo vei Jone", "Balance", "x" * 500, ""])
    assert out.calibrated.shape == out.raw.shape == (4, 8)
    assert np.allclose(out.calibrated.sum(1), 1) and np.allclose(out.raw.sum(1), 1)
    assert np.allclose(out.calibrated, apply_temperature(out.raw, gf.temperature))


@needs_weights
def test_cpu_inference_matches_default_device(gf):
    cpu = GoldfishFijianClassifier(MODEL_DIR, device="cpu").load()
    texts = [d[0] for d in DOCUMENTED]
    assert cpu.device == "cpu"
    assert np.allclose(cpu.predict_proba(texts), gf.predict_proba(texts), atol=1e-4)


@needs_weights
def test_float16_only_on_cuda():
    import torch
    if torch.cuda.is_available():
        half = GoldfishFijianClassifier(MODEL_DIR, device="cuda", dtype="float16").load()
        assert half.dtype == "float16"
    with pytest.raises(ValueError, match="CUDA"):
        GoldfishFijianClassifier(MODEL_DIR, device="cpu", dtype="float16").load()


@needs_weights
def test_model_loads_once(gf):
    first = gf.model
    gf.load()
    assert gf.model is first and gf.load_seconds is not None
