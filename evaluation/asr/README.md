# Speech recognition evaluation recordings

Two manifests:

* `manifest.csv`: **real, consented recordings** from team members and fluent speakers. Empty until we record.
* `synthetic_manifest.csv`: 16 smoke-test recordings made with the Windows offline text-to-speech voice (en-US)
  by `scripts\asr\make_synthetic_audio.ps1`. They check that the pipeline works end to end. They say **nothing** about
  accents, iTaukei pronunciation or real speakers (the iTaukei rows are an English voice reading iTaukei text).

Audio files are **never committed** (`evaluation/asr/audio/` is git-ignored). Share real recordings through the
team's private drive and place them under `evaluation/asr/audio/<your-initials>/`.

## Contributing a recording

1. Consent: only record yourself or someone who has agreed in writing that the recording may be used for this
   university project's speech recognition testing, kept privately, and deleted at the end of the course. Record the
   consent in the `consent` column (e.g. `yes-2026-12-01-form`).
2. Content: synthetic banking commands only. Use the demo contacts (Jone Waqainabete, Jone Ratu, Mere Tawake, Sera
   Vakalala, Peni Rabuka) and billers (EFL, WAF, Vodafone, Digicel). **Never say a real PIN, password, account number
   or anyone's real details.**
3. Record a short clip (< 20 s) in any common format (`.wav`, `.webm`, `.m4a`, `.ogg`). A phone voice-memo app or
   the Sole demo itself is fine. Natural speed, normal room.
4. Add a row to `manifest.csv`:

| Column | Meaning |
|---|---|
| `id` | unique, e.g. `bn-fj-07` |
| `audio_file` | path relative to this folder, e.g. `audio/bn/bn-fj-07.m4a` |
| `category` | one of the categories below |
| `language` | `en`, `fj` or `mixed` (what the speaker intended) |
| `reference_text` | **exactly what was said, in spoken form**, lower-case, no punctuation: "send fifty dollars to jone" (not "$50") |
| `expected_recipient` | contact name as saved, if a transfer: `Jone`, `Mere Tawake` |
| `expected_amount` | amount in FJD with 2 decimals if any: `50.00` |
| `expected_biller` | `EFL`, `WAF`, ... if a bill |
| `expected_response_type` | optional: what the agent should do with the correct text, e.g. `CONTACT_SELECTION_REQUIRED` |
| `speaker` | pseudonymous id (`spk01`), never a real name |
| `consent` | consent reference |
| `asr_lang` | suggested Whisper language mode: `en`, or `auto` (experimental: iTaukei / mixed; Whisper has no Fijian code) |
| `notes` | accent, background noise, device |

Categories (keep them separate; they are never averaged together):

* English: `en_standard`, `en_fijian_accent`, `en_fijian_names`, `en_local_terms`
* iTaukei: `fj_standard`, `fj_informal`, `fj_amounts`, `fj_names`
* Mixed: `mixed_fj_with_en_terms`, `mixed_en_with_fj_words`, `mixed_amounts`, `mixed_conversational`

Suggested scripts to read (please also say things naturally in your own words):

* English: "Check my balance." "Send fifty dollars to Jone." "Transfer twenty dollars to Mere." "Send thirty dollars
  to Jone Waqainabete." "Show my recent transactions." "Pay my EFL bill." "Can I afford to send one hundred dollars to
  Peni?"
* iTaukei: "Au via kila na noqu vo ni ilavo." "Au via vakauta e lima na dola vei Jone." "Vakauta tolusagavulu na dola
  vei Jone kerekere." "Au via vakauta e ruasagavulu na dola vei Mere." "Au via sauma na noqu bili ni EFL."
* Mixed: "Au via check taka na noqu balance." "Au via send taka e twenty dollars vei Mere." "Kerekere transfer taka
  e fifty dollars vei Jone." "Au via pay taka na noqu EFL bill."

(The iTaukei and mixed sentences still need review by a fluent speaker for naturalness.)

## Running

```powershell
# the ASR service must be running (docs/asr_service.md)
python -m scripts.evaluate_asr                                   # real recordings
python -m scripts.evaluate_asr --manifest evaluation/asr/synthetic_manifest.csv --label synthetic_tts --e2e
```

Results: `results/asr/<label>/report.md`, `summary.json`, `rows.csv`. A **wrong amount** (e.g. "fifteen" heard as
"fifty") is reported separately as a critical error; a missing amount is not counted as a wrong one.
