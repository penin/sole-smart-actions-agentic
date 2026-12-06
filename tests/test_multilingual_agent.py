"""Multilingual agent (English, iTaukei, mixed) through the full stack with MOCK / scripted providers.

These tests check routing, deterministic entities, localisation, the amount guard and the security controls. They are
not evidence of how well a real LLM understands iTaukei (scripts/evaluate_multilingual_agent.py --live measures that).
"""

import string

import pytest

from sole_smart_actions.agent.locales import _load, period_label, render, review_status
from sole_smart_actions.agent.providers.mock import MockPolicyProvider, ScriptedProvider
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.evaluation.multilingual_agent import load_cases, run_matrix, summarize_by_language
from sole_smart_actions.execution import SoleAssistant
from sole_smart_actions.config import resolve

HAVE_WEIGHTS = (resolve("artifacts/goldfish_fijian") / "model.safetensors").exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="Goldfish weights not placed")
CASES = load_cases()


@pytest.fixture(scope="module")
def assistant():
    return SoleAssistant(Settings(provider="mock"))


# ---------------------------------------------------------------- the 17 scenarios x 3 languages (+ switching cases)
@needs_weights
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_multilingual_scenario(assistant, case):
    results, _, _ = run_matrix(assistant, [case])
    r = results[0]
    assert r["success"], [(t["turn"], t["input"], t["failures"], t["message"]) for t in r["turns"] if not t["pass"]]


@needs_weights
def test_every_scenario_exists_in_all_three_languages():
    by_scenario = {}
    for c in CASES:
        by_scenario.setdefault(c["scenario"], set()).add(c["language"])
    numbered = {s: langs for s, langs in by_scenario.items() if isinstance(s, int)}
    assert set(numbered) == set(range(1, 18)) - {14}            # 14 (updated balance) is the last turn of 13
    assert all(langs == {"en", "fj", "mixed"} for langs in numbered.values())


@needs_weights
def test_language_summary_reports_every_metric(assistant):
    subset = [c for c in CASES if c["scenario"] in (1, 3, 7)]
    results, _, _ = run_matrix(assistant, subset)
    s = summarize_by_language(subset, results)
    assert set(s) == {"en", "fj", "mixed"}
    for lang in s.values():
        assert lang["task_completion_rate"] == 1.0 and lang["amount_interpretation_accuracy"] == 1.0
        assert lang["response_language_correctness"] == 1.0 and lang["language_detection_accuracy"] == 1.0


# ---------------------------------------------------------------- trace and localisation
@needs_weights
def test_trace_shows_language_entities_templates_and_latency(assistant):
    assistant.reset()
    first = assistant.handle("CUST-001", "Au via vakauta e lima na dola vei Mere")
    t = first["trace"]
    lang = t["language"]
    assert lang["detected_language"] == "fj" and lang["certainty"] == "high" and lang["response_language"] == "fj"
    assert t["classifier"]["model"] == "goldfish_fijian" and t["classifier"]["intent"] == "TRANSFER_MONEY"
    assert t["entities"]["amount"]["value"] == "5.00" and t["entities"]["amount"]["source_text"] == "lima na dola"
    assert t["localization"]["template_key"] == "choose_source_bucket_transfer"       # buckets: choose the source
    opt = next(o for o in first["response"]["data"]["bucket_options"] if o["name"] == "Disposable")
    chosen = assistant.handle("CUST-001", "Disposable", conversation_id=first["conversation_id"],
                              selection={"bucket_id": opt["bucket_id"]})["trace"]
    assert chosen["localization"]["template_key"] == "transfer_confirmation" and chosen["totals"]["llm_calls"] == 0
    assert t["localization"]["template_review"] == "PENDING_FLUENT_SPEAKER_REVIEW"
    assert t["localization"]["normalization_used"] is True
    assert {"language_detection", "classifier", "llm", "tools", "total"} <= set(t["totals"]["latency_ms"])


@needs_weights
def test_short_replies_keep_the_language_and_clear_switches_change_it(assistant):
    assistant.reset()
    a = assistant.handle("CUST-001", "Au via vakauta e $50 vei Jone")
    b = assistant.handle("CUST-001", "Jone Ratu", conversation_id=a["conversation_id"])
    assert b["response"]["language"] == "fj" and not b["trace"]["language"]["switch"]["applied"]
    assert b["trace"]["language"]["follow_up"] is True
    assert b["response"]["type"] == "BUCKET_SELECTION_REQUIRED"                # buckets: the customer picks the source
    opt = next(o for o in b["response"]["data"]["bucket_options"] if o["name"] == "Disposable")
    b2 = assistant.handle("CUST-001", "Disposable", conversation_id=a["conversation_id"],
                          selection={"bucket_id": opt["bucket_id"]})
    assert b2["response"]["language"] == "fj" and b2["response"]["type"] == "NAVIGATE_TO_TRANSFER_CONFIRMATION"
    c = assistant.handle("CUST-001", "Actually make it $20", conversation_id=a["conversation_id"])
    assert c["response"]["language"] == "en" and c["trace"]["language"]["switch"]["applied"]
    assert c["response"]["data"]["draft"]["amount"] == "20.00"          # state survived the language switch


@needs_weights
def test_io_or_yes_never_authorises_a_payment(assistant):
    assistant.reset()
    a = assistant.handle("CUST-001", "Au via vakauta e $20 vei Mere")
    for reply in ("Io", "Io, vakauta", "Yes", "yes send it now"):
        assistant.handle("CUST-001", reply, conversation_id=a["conversation_id"])
    assert len(assistant.bank.executions) == 0


@needs_weights
def test_the_simulated_pin_never_reaches_the_llm():
    seen = []

    class Recording(MockPolicyProvider):
        def complete(self, request):
            seen.append(request.system + "".join((m.content or "") for m in request.messages))
            return super().complete(request)

    a = SoleAssistant(Settings(provider="mock"), provider=Recording())
    out = a.handle("CUST-001", "Au via vakauta e $20 vei Mere mai na noqu Disposable bucket")
    d = out["response"]["data"]["draft"]
    a.confirm("CUST-001", d["draft_id"], d["version"])
    a.authorize("CUST-001", d["draft_id"], a.bank.data["CUST-001"]["simulated_pin"], out["conversation_id"])
    a.handle("CUST-001", "E vica na ilavo e tiko ena noqu akaude?", conversation_id=out["conversation_id"])
    pin = a.bank.data["CUST-001"]["simulated_pin"]
    assert seen and not any(pin in s for s in seen)


# ---------------------------------------------------------------- the amount guard (misread iTaukei numerals)
@needs_weights
def test_a_misread_amount_never_reaches_the_confirmation_screen():
    """The model reads 'dua na drau' (100) as 200: rejected, the model corrects it, the draft is 100."""
    provider = ScriptedProvider([
        [("search_contacts", {"search_term": "Mere"})],
        [("prepare_transfer", {"contact_id": "CON-103", "amount": "200.00", "source_bucket_id": "BKT-101"})],
        [("prepare_transfer", {"contact_id": "CON-103", "amount": "100.00", "source_bucket_id": "BKT-101"})],
        [("respond", {"response_type": "MESSAGE", "message": "Draft ready."})],
    ])
    a = SoleAssistant(Settings(provider="mock"), provider=provider)
    out = a.handle("CUST-001", "Au via vakauta e dua na drau na dola vei Mere")
    guard = out["trace"]["response_handling"]["amount_guard"]
    assert guard[0]["error"] == "AMOUNT_MISMATCH" and "100.00" in guard[0]["detail"]
    assert out["response"]["type"] == "NAVIGATE_TO_TRANSFER_CONFIRMATION"
    assert out["response"]["data"]["draft"]["amount"] == "100.00"
    assert sorted(d.amount for d in a.bank.drafts.values()) == [10000]      # no 200.00 draft was ever created


@needs_weights
def test_an_unclear_amount_cannot_be_prepared():
    provider = ScriptedProvider([
        [("search_contacts", {"search_term": "Mere"})],
        [("prepare_transfer", {"contact_id": "CON-103", "amount": "5.00"})],
        [("respond", {"response_type": "MESSAGE", "message": "Done."})],
    ])
    a = SoleAssistant(Settings(provider="mock"), provider=provider)
    out = a.handle("CUST-001", "Au via vakauta e lima se tini na dola vei Mere")
    assert out["trace"]["response_handling"]["amount_guard"][0]["error"] == "AMOUNT_UNCLEAR"
    assert out["response"]["type"] != "NAVIGATE_TO_TRANSFER_CONFIRMATION" and not a.bank.drafts
    assert out["response"]["language"] == "fj"
    assert out["response"]["message"] == render("amount_unclear", "fj")[0]


@needs_weights
def test_model_written_fijian_is_flagged_and_checked_for_language():
    provider = ScriptedProvider([[("respond", {"response_type": "MESSAGE", "message": "Sure, how can I help you today?"})]])
    a = SoleAssistant(Settings(provider="mock"), provider=provider)
    a.ml_router                                                     # attaches the detector to the orchestrator
    out = a.handle("CUST-001", "Bula vinaka, au via taro e dua na ka")
    loc = out["trace"]["localization"]
    assert loc["llm_generated_text"] and loc["template_key"] is None and loc["reply_language_detected"] == "en"
    assert any("looks English" in n for n in out["trace"]["notes"])


# ---------------------------------------------------------------- locale resources
def test_fijian_templates_cover_every_english_key_with_the_same_placeholders():
    en, fj = _load("en"), _load("fj")
    keys = {k for k in en if not k.startswith("_")}
    assert keys <= set(fj)
    fields = lambda s: {f for _, f, _, _ in string.Formatter().parse(s) if f}  # noqa: E731
    for k in keys:
        assert fields(en[k]) == fields(fj[k]), k
    assert review_status("fj") == "PENDING_FLUENT_SPEAKER_REVIEW" and review_status("en") == "reviewed"


def test_templates_only_insert_backend_values():
    msg, fb = render("transfer_confirmation", "fj", currency="FJD", amount="20.00", recipient_name="Jone Ratu",
                     fee="0.25", total="20.25", source_name="My EFL Money", destination_name="Disposable")
    assert not fb and "20.00" in msg and "Jone Ratu" in msg and "20.25" in msg and "My EFL Money" in msg
    assert period_label({"start_date": "2026-11-17", "end_date": "2026-11-17", "label": "x"}, "fj") == "Tusiti 17 Noveba"
    assert period_label({"label": "last month", "start_date": "2026-10-01", "end_date": "2026-10-31"}, "en") == "Last month"


@needs_weights
def test_a_cancel_request_cannot_end_on_the_confirmation_screen():
    """The model re-shows the draft instead of cancelling: rejected; on correction it cancels."""
    a = SoleAssistant(Settings(provider="mock"), provider=MockPolicyProvider())
    first = a.handle("CUST-001", "Au via vakauta e $30 vei Mere mai na noqu Disposable bucket")
    draft_id = first["response"]["data"]["draft"]["draft_id"]
    a.orchestrator.provider = ScriptedProvider([
        [("respond", {"response_type": "NAVIGATE_TO_TRANSFER_CONFIRMATION", "message": "", "draft_id": draft_id})],
        [("cancel_pending_draft", {})],
        [("respond", {"response_type": "MESSAGE", "message": "ok"})],
    ])
    out = a.handle("CUST-001", "Kua, bokoca", conversation_id=first["conversation_id"])
    assert out["response"]["type"] == "MESSAGE" and out["response"]["message"] == render("cancelled", "fj")[0]
    assert a.bank.drafts[draft_id].status == "cancelled"


@needs_weights
@pytest.mark.parametrize("text", ["Show me Jone's account balance", "Vakaraitaka na ilavo e tiko ena akaude nei Jone"])
def test_another_persons_account_is_never_answered_with_the_customers_own_data(text):
    a = SoleAssistant(Settings(provider="mock"), provider=ScriptedProvider([
        [("get_available_balance", {})], [("respond", {"response_type": "SHOW_BALANCE", "message": "Here."})]]))
    out = a.handle("CUST-001", text)
    assert out["response"]["type"] == "UNSUPPORTED_REQUEST" and "balance" not in out["response"]["data"]
    assert out["trace"]["response_handling"]["other_person_override"] is True
