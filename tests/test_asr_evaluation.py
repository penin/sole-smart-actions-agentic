"""Scoring of speech recognition results (no audio, no model): WER/CER, names, amounts, recovery, critical errors."""

import csv

import pytest

from sole_smart_actions.config import resolve
from sole_smart_actions.speech.evaluation import cer, score_row, summarise, wer


def test_word_and_character_error_rates():
    assert wer("send fifty dollars to jone", "send fifty dollars to jone") == 0
    assert wer("send fifty dollars to jone", "send fifty dollars to johnny") == pytest.approx(0.2)
    assert wer("Send fifty dollars, to Jone.", "send fifty dollars to jone") == 0          # punctuation / case ignored
    assert cer("jone", "johnny") > 0


def test_a_misheard_name_is_an_asr_error_even_when_recovered_by_suggestions():
    row = {"reference_text": "send fifty dollars to mere", "expected_recipient": "Mere", "expected_amount": "50.00"}
    s = score_row(row, "send fifty dollars to mary")
    assert s["recipient_transcribed_correctly"] is False and s["contact_recovery"] == "suggested"
    assert s["amount_correct"] is True and s["amount_critical_error"] is False


def test_a_wrong_amount_is_a_critical_error_but_a_missing_one_is_not():
    row = {"reference_text": "send fifteen dollars to mere", "expected_recipient": "Mere", "expected_amount": "15.00"}
    wrong = score_row(row, "send fifty dollars to mere")
    assert wrong["amount_correct"] is False and wrong["amount_critical_error"] is True
    missing = score_row(row, "send to mere")
    assert missing["amount_correct"] is False and missing["amount_critical_error"] is False


def test_itaukei_amounts_billers_and_wrong_contacts():
    s = score_row({"reference_text": "au via vakauta e lima na dola vei jone", "expected_recipient": "Jone",
                   "expected_amount": "5.00"}, "au via vakauta e lima na dola vei jone")
    assert s["amount_correct"] and s["recipient_transcribed_correctly"] and s["contact_recovery"] == "exact"
    b = score_row({"reference_text": "pay my efl bill", "expected_biller": "EFL"}, "pay my e f l bill")
    assert b["biller_correct"] is True                                     # spoken-form "e f l" is joined to EFL
    w = score_row({"reference_text": "send ten dollars to peni", "expected_recipient": "Peni"}, "send ten dollars to sera")
    assert w["contact_recovery"] == "wrong_contact" and w["incorrect_contact_suggestion"] is True


def test_summary_rates():
    rows = [{"wer": 0.0, "amount_correct": True, "amount_critical_error": False, "contact_recovery": "exact"},
            {"wer": 0.5, "amount_correct": False, "amount_critical_error": True, "contact_recovery": "not_found"}]
    s = summarise(rows)
    assert s["wer_mean"] == 0.25 and s["amount_correct"] == 0.5 and s["amount_critical_error"] == 0.5
    assert s["contact_recovered_rate"] == 0.5


def test_manifests_have_the_documented_columns_and_no_audio_in_git():
    cols = ["id", "audio_file", "category", "language", "reference_text", "expected_recipient", "expected_amount",
            "expected_biller", "expected_response_type", "speaker", "consent", "asr_lang", "notes"]
    for name in ("manifest.csv", "synthetic_manifest.csv"):
        with resolve(f"evaluation/asr/{name}").open(encoding="utf-8") as fh:
            assert next(csv.reader(fh)) == cols
    gitignore = resolve(".gitignore").read_text(encoding="utf-8")
    assert "evaluation/asr/audio/" in gitignore and "*.wav" in gitignore
