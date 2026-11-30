"""Assignment 2 multilingual endpoints (/api/route, /api/route/compare, /api/multilingual/config)."""

import hashlib
import json

import pytest

import paths

GOLDFISH_DIR = paths.ARTIFACTS_DIR / "goldfish_fijian"
HAVE_WEIGHTS = (GOLDFISH_DIR / "model.safetensors").exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="Goldfish weights not placed")


def test_config_lists_defaults_models_and_languages(client):
    c = client.get("/api/multilingual/config").json()
    assert c["english_default"] == "tfidf" and c["fijian_default"] == "goldfish_fijian"
    assert c["languages"] == ["auto", "en", "fj", "mixed"]
    models = {m["id"]: m for m in c["models"]}
    assert models["tfidf"]["default_for"] == "english" and models["goldfish_fijian"]["default_for"] == "fijian_present"
    gf = models["goldfish_fijian"]
    assert (gf["open_threshold"], gf["menu_threshold"], gf["menu_size"]) == (0.988, 0.36, 3)
    assert models["tfidf"]["default_threshold"] == pytest.approx(0.404, abs=1e-3)
    if (paths.RESULTS_DIR / "multilingual" / "evaluation_summary.json").exists():
        assert c["evaluation"]["source"] == "results/multilingual/evaluation_summary.json"


def test_english_command_uses_tfidf(client):
    r = client.post("/api/route", json={"text": "Send $50 to Jone"}).json()
    assert r["model"] == "tfidf" and r["language_route"] == "english" and r["response_language"] == "en"
    assert r["confidence_type"] == "uncalibrated" and r["routing_action"] == "ACCEPT_INTENT"


def test_uncertain_language_returns_clarify_without_a_model(client):
    r = client.post("/api/route", json={"text": "Balance"}).json()
    assert r["routing_action"] == "CLARIFY_LANGUAGE" and r["model"] is None and r["response_language"] is None


@pytest.mark.parametrize("body", [{"text": "   "}, {"text": "Send", "language": "fr"}, {"text": "Send", "preferred_language": "mixed"},
                                  {"text": "Send", "open_threshold": 1.5}, {"text": "x" * 2001}])
def test_invalid_requests_are_rejected_without_echoing_text(client, body):
    res = client.post("/api/route", json=body)
    assert res.status_code == 422
    assert "x" * 50 not in res.text


def test_unknown_model_is_404(client):
    assert client.post("/api/route", json={"text": "Send $5", "model": "gpt"}).status_code == 404


def test_inconsistent_goldfish_thresholds_are_422(client):
    res = client.post("/api/route", json={"text": "Au via vakauta na ilavo vei Jone", "open_threshold": 0.3,
                                          "menu_threshold": 0.6})
    assert res.status_code in (422, 503)   # 503 only if the weights are not placed


@needs_weights
def test_fijian_and_mixed_commands_use_goldfish(client):
    for text in ["Au via vakauta na ilavo vei Jone", "Au via send taka $50 vei Jone"]:
        r = client.post("/api/route", json={"text": text}).json()
        assert r["model"] == "goldfish_fijian" and r["language_route"] == "fijian_present"
        assert r["confidence_type"] == "calibrated" and r["response_language"] == "fj"
        assert r["gate"]["type"] == "three_tier" and r["gate"]["open_threshold"] == 0.988


@needs_weights
def test_manual_language_and_model_override(client):
    r = client.post("/api/route", json={"text": "Balance", "language": "fj"}).json()
    assert r["model"] == "goldfish_fijian" and r["input_language_source"] == "manual"
    r = client.post("/api/route", json={"text": "Send $50 to Jone", "model": "goldfish_fijian"}).json()
    assert r["model_selection"] == "manual_override" and r["response_language"] == "en"


@needs_weights
def test_compare_returns_every_benchmark_model(client):
    out = client.post("/api/route/compare", json={"text": "Au via send taka $50 vei Jone",
                                                  "models": ["tfidf", "goldfish_fijian"]}).json()
    assert [o["model"] for o in out] == ["tfidf", "goldfish_fijian"] and all(o["ok"] for o in out)


def test_assignment1_endpoints_are_unchanged(client):
    assert [m["id"] for m in client.get("/api/models").json()] == ["bow", "tfidf", "transformer", "distilbert"]
    p = client.post("/api/predict", json={"text": "Send $50 to Jone", "model_id": "tfidf"}).json()
    assert p["model_id"] == "tfidf" and "workflow" in p


@needs_weights
def test_gate_fixture_for_the_frontend_is_current():
    from generate_gate_cases import FIXTURE, build_cases
    on_disk = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(build_cases()))
    assert len(on_disk["cases"]) == len(fresh["cases"])
    for a, b in zip(on_disk["cases"], fresh["cases"]):
        assert a["name"] == b["name"] and a["expected"] == b["expected"], a["name"]


def test_goldfish_artifacts_are_never_modified(client):
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in GOLDFISH_DIR.iterdir() if p.is_file()}
    client.post("/api/route", json={"text": "Au via vakauta na ilavo vei Jone"})
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in GOLDFISH_DIR.iterdir() if p.is_file()}
    assert before == after
