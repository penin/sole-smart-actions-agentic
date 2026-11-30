"""Rule-based language detection for model routing (no trained model)."""

import pytest

from sole_smart_actions.multilingual import load_multilingual_config
from sole_smart_actions.multilingual.data import load_all_languages
from sole_smart_actions.multilingual.language import (ENGLISH, FIJIAN_PRESENT, UNCERTAIN, RuleBasedLanguageDetector,
                                                      tokenize)

DET = RuleBasedLanguageDetector.from_config(load_multilingual_config())


@pytest.mark.parametrize("text", ["Send $50 to Jone", "how much do I have", "Check balance", "Wallet balance",
                                  "Bill payment", "transfer didn't go through", "Report fraud"])
def test_english_commands_route_to_english(text):
    d = DET.detect(text)
    assert d.route == ENGLISH and d.input_language == "en" and d.confidence is None


@pytest.mark.parametrize("text,lang", [("Au via vakauta na ilavo vei Jone", "fj"),
                                       ("Me saumi na bili ni livaliva e va na dola", "fj"),
                                       ("E vica na ilavo e tiko ena noqu akaude?", "fj"),
                                       ("Au via send taka $50 vei Jone", "mixed"),
                                       ("Vukei au meu raica na payment history ena vula o December", "mixed"),
                                       ("Au via check taka na noqu balance.", "mixed"),
                                       ("Show taka vei au na noqu last five transactions.", "mixed"),
                                       ("Bula, send $5 to Jone", "mixed")])
def test_fijian_and_mixed_commands_route_to_fijian_present_and_are_told_apart(text, lang):
    d = DET.detect(text)
    assert d.route == FIJIAN_PRESENT and d.input_language == lang and d.language == lang
    assert d.fijian_markers_found and d.confidence is None


@pytest.mark.parametrize("text", ["Send 50 to Tomasi Vakatora", "Send money to Mere Tawake", "Pay Sera Vakalala $20",
                                  "send 20 to sera vakalala", "How much have I sent to Jone Ratu this month?",
                                  "Show my transactions for Vakarauwai"])
def test_fijian_names_in_english_sentences_are_not_fijian_evidence(text):
    d = DET.detect(text)
    assert d.input_language == "en", d.reason


def test_contact_names_passed_at_run_time_are_neutral():
    assert DET.detect("lomaloma vatukoula").input_language == "fj"        # two unknown iTaukei-shaped words
    assert DET.detect("lomaloma vatukoula", names=["Lomaloma Vatukoula"]).input_language == "undetermined"


@pytest.mark.parametrize("text,lang", [("au via vakau ilavo vei jone", "fj"), ("kerekere send 20 dollars vei mere", "mixed"),
                                       ("Bula, au via check taka noqu balance pls", "mixed"), ("Io", "fj"), ("Vinaka", "fj"),
                                       ("Yes", "en"), ("Actually make it $20", "en"), ("noqu balance", "mixed")])
def test_informal_spelling_short_replies_and_code_switching(text, lang):
    assert DET.detect(text).input_language == lang


def test_certainty_reflects_the_amount_of_evidence_not_a_probability():
    assert DET.detect("Io").certainty == "low"
    assert DET.detect("Io, vakauta").certainty == "medium"
    assert DET.detect("Au via vakauta e $50 vei Jone").certainty == "high"


@pytest.mark.parametrize("text", ["Balance", "Jone Ratu", "50", "$100", "EFL", "EFL bill", "50 dollars", "", "!!!"])
def test_ambiguous_inputs_are_uncertain_not_guessed(text):
    d = DET.detect(text)
    assert d.route == UNCERTAIN and d.input_language == "undetermined"


def test_hyphenated_english_is_not_the_fijian_particle_e():
    assert tokenize("My e-wallet balance") == ["my", "e-wallet", "balance"]
    assert DET.detect("My e-wallet balance").route == ENGLISH


def test_word_lists_are_disjoint_strings_and_reject_yaml_booleans():
    assert not DET.fijian & (DET.english | DET.english_domain)
    with pytest.raises(ValueError, match="must be strings"):
        RuleBasedLanguageDetector(["na"], [True])
    with pytest.raises(ValueError, match="both Fijian and English"):
        RuleBasedLanguageDetector(["na"], ["na"])


def test_three_way_language_on_the_held_out_splits():
    """Validation, test and the evaluation-only rows were not used to build the word lists (train split only)."""
    df = load_all_languages()
    df = df[df["split"] != "train"]
    gold = df["language"].map({"English": "en", "Fijian": "fj", "Mixed": "mixed"})
    pred = [DET.detect(t).input_language for t in df["text"]]
    assert (gold.values == pred).mean() >= 0.99


def test_no_command_in_the_three_workbooks_is_routed_to_the_wrong_model():
    """Across all 9,000 synthetic commands: zero cross-routing; uncertain only for a small share of English."""
    df = load_all_languages()
    routes = [DET.detect(t).route for t in df["text"]]
    df = df.assign(route=routes)
    assert not ((df["language"] == "English") & (df["route"] == FIJIAN_PRESENT)).any()
    assert not ((df["language"] != "English") & (df["route"] != FIJIAN_PRESENT)).any()
    english = df[df["language"] == "English"]
    assert (english["route"] == UNCERTAIN).mean() < 0.02
