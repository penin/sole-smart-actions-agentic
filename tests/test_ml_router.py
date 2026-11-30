"""Unified prediction interface and language routing (English -> TF-IDF, Fijian present -> Goldfish)."""

import dataclasses

import pytest

from sole_smart_actions.config import resolve
from sole_smart_actions.multilingual.data import v6_splits
from sole_smart_actions.multilingual.router import CLARIFY_LANGUAGE, MultilingualRouter, UnifiedPrediction

HAVE_WEIGHTS = (resolve("artifacts/goldfish_fijian") / "model.safetensors").exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="Goldfish weights not placed")
REQUIRED = {"original_input", "input_language", "language_route", "language_confidence", "model", "intent",
            "confidence", "confidence_type", "top_predictions", "routing_action", "response_language", "latency_ms"}


@pytest.fixture(scope="module")
def router():
    return MultilingualRouter()


def test_interface_has_every_required_field():
    names = {f.name for f in dataclasses.fields(UnifiedPrediction)}
    assert REQUIRED <= names


def test_defaults_come_from_config(router):
    assert router.english_default == "tfidf" and router.fijian_default == "goldfish_fijian"


def test_english_routes_to_tfidf_with_its_own_threshold(router):
    r = router.predict("Send $50 to Jone").to_dict()
    assert r["language_route"] == "english" and r["model"] == "tfidf" and r["model_selection"] == "default_for_language"
    assert r["confidence_type"] == "uncalibrated" and r["response_language"] == "en"
    assert r["gate"]["type"] == "single_threshold"
    assert r["gate"]["threshold"] == pytest.approx(router.english_model("tfidf").default_threshold)
    assert "open_threshold" not in r["gate"] and "temperature" not in r["gate"]   # Ricardo's settings not applied
    assert len(r["top_predictions"]) == 3 and r["intent"] == "TRANSFER_MONEY"
    assert set(r) >= REQUIRED


def test_english_threshold_override_changes_only_the_english_gate(router):
    r = router.predict("Send $50 to Jone", english_threshold=1.0, open_threshold=0.0, menu_threshold=0.0)
    assert r.routing_action == "ASK_TO_REPHRASE_OR_HELP" and r.gate["threshold"] == 1.0


def test_uncertain_language_asks_instead_of_guessing(router):
    for text in ["Balance", "Jone Ratu", "50", "$100", "EFL"]:
        r = router.predict(text)
        assert r.language_route == "uncertain" and r.routing_action == CLARIFY_LANGUAGE
        assert r.model is None and r.intent is None and r.response_language is None


def test_unknown_options_are_rejected(router):
    with pytest.raises(ValueError):
        router.predict("Send $50", language="fr")
    with pytest.raises(ValueError):
        router.predict("Send $50", preferred_language="mixed")
    with pytest.raises(KeyError):
        router.predict("Send $50", model="gpt")


@needs_weights
def test_fijian_and_mixed_route_to_goldfish_with_calibrated_confidence(router):
    for text, lang in [("Au via vakauta na ilavo vei Jone", "fj"), ("Au via send taka $50 vei Jone", "mixed")]:
        r = router.predict(text).to_dict()
        assert r["language_route"] == "fijian_present" and r["input_language"] == lang
        assert r["model"] == "goldfish_fijian" and r["confidence_type"] == "calibrated"
        assert r["response_language"] == "fj" and r["gate"]["type"] == "three_tier"
        assert r["uncalibrated_confidence"] >= r["confidence"]      # temperature > 1 softens


@needs_weights
def test_manual_language_overrides_detection_and_sets_response_language(router):
    r = router.predict("Send $50 to Jone", language="fj")
    assert r.input_language == "fj" and r.input_language_source == "manual"
    assert r.model == "goldfish_fijian" and r.response_language == "fj"
    m = router.predict("Send $50 to Jone", language="mixed")
    assert m.input_language == "mixed" and m.response_language == "fj"
    e = router.predict("Au via vakauta na ilavo vei Jone", language="en")
    assert e.model == "tfidf" and e.response_language == "en"


@needs_weights
def test_preferred_language_keeps_a_fijian_conversation_in_fijian(router):
    r = router.predict("50 dollars", preferred_language="fj")
    assert r.input_language == "undetermined" and r.input_language_source == "preferred_language"
    assert r.model == "goldfish_fijian" and r.response_language == "fj"
    yes = router.predict("Yes", preferred_language="fj")          # one evidence word: not a clear switch
    assert yes.language_switch_detected and not yes.language_switch_applied and yes.response_language == "fj"
    switch = router.predict("Send $50 to Jone please", preferred_language="fj")   # clear English: switch
    assert switch.model == "tfidf" and switch.response_language == "en"
    assert switch.language_switch_detected and switch.language_switch_applied
    io = router.predict("Io", preferred_language="en")
    assert io.response_language == "en" and not io.language_switch_applied


@needs_weights
def test_model_override_is_for_benchmarking_and_keeps_the_language(router):
    r = router.predict("Send $50 to Jone", model="goldfish_fijian")
    assert r.model_selection == "manual_override" and r.response_language == "en"
    assert r.confidence_type == "calibrated"


@needs_weights
def test_all_three_goldfish_gate_outcomes_reachable(router):
    acc = router.predict("Me saumi na bili ni livaliva e va na dola")
    menu = router.predict("Au via download taka na movie ena vula qo")
    low = router.predict("Au via download taka na movie ena vula qo", menu_threshold=0.9, open_threshold=0.95)
    assert (acc.routing_action, menu.routing_action, low.routing_action) == (
        "ACCEPT_INTENT", "SHOW_MENU", "ASK_TO_REPHRASE_OR_HELP")
    assert menu.menu_options[-1] == "SOMETHING_ELSE" and len(menu.menu_options) == 4


@needs_weights
def test_check_spending_gap_is_reported(router):
    r = router.predict("Au via vakauta na ilavo vei Jone")
    assert "CHECK_SPENDING" not in r.supported_intents
    assert any("CHECK_SPENDING" in n for n in r.notes)
    assert "CHECK_SPENDING" in router.predict("Send $50 to Jone").supported_intents


@needs_weights
def test_compare_runs_each_model_with_its_own_gate(router):
    out = router.compare("Au via send taka $50 vei Jone", models=["tfidf", "goldfish_fijian"])
    by = {o["model"]: o["prediction"] for o in out}
    assert by["tfidf"]["gate"]["type"] == "single_threshold" and by["tfidf"]["confidence_type"] == "uncalibrated"
    assert by["goldfish_fijian"]["gate"]["type"] == "three_tier"


def test_v6_splits_reproduce_the_notebook_counts():
    s = v6_splits()
    counts = s.groupby(["subset", "language"]).size().unstack()
    assert (counts.loc["train"] == 1920).all() and (counts.loc["validation"] == 240).all()
    assert (counts.loc["test"] == 240).all()
    assert (counts.loc["unknown_tune"] == 150).all() and (counts.loc["unknown_holdout"] == 150).all()
    assert "CHECK_SPENDING" not in set(s["intent"])
