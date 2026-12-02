# Voice input

> Replaces the earlier browser speech recognition prototype (Web Speech API), which has been **removed**. Speech is
> now recognised only by Sole's self-hosted Whisper service (faster-whisper, `large-v3-turbo`): see
> [asr_service.md](asr_service.md). (Meta Omnilingual ASR was tried and removed; its results are kept there.)

## 1. Customer experience

1. Tap the microphone beside the command box (the browser asks for microphone permission the first time).
2. Speak. The button turns red with a stop icon; a timer shows elapsed / maximum time, with **Cancel**. Recording stops
   automatically at the maximum (20 s by default).
3. Tap stop. "Transcribing your recording…" with a spinner; the microphone cannot start a second upload meanwhile.
4. The text appears in the command box. If the customer had already typed something, they choose **Replace my text**,
   **Add to my text** or **Discard recording**: typed text is never silently overwritten.
5. The customer edits if needed and presses **Send**. **Nothing is submitted automatically.** The command then goes
   through exactly the same pipeline as typed text.

Customer-facing errors (English / iTaukei drafts): browser cannot record, insecure connection, microphone blocked, no
microphone, microphone busy, recording interrupted (microphone lost, app in background, screen locked, page left), no
speech heard, voice input unavailable (service down or loading), transcription too slow, busy / rate limited, recording
rejected. Typing keeps working in every case.

## 2. Safety

* Voice is an input method only. Drafts still need the confirmation card (recipient, amount, fee, total) and the
  simulated PIN; there is no voice authorisation, no voice PIN and no automatic execution.
* The PIN dialog has no microphone, and opening it cancels any recording.
* Digits spoken together with "PIN", "password", "passcode", "OTP" or "security code" are replaced with •••• and the
  customer is warned.
* Amounts and names are never corrected silently: the deterministic amount parser and amount guard apply to voice text
  as to typed text; unclear amounts lead to a question.
* **Contact names**: speech recognisers turn iTaukei names into English look-alikes (Jone → "Johnny", Mere → "Mary").
  When a name matches no contact exactly, the assistant shows **possible matches** from the signed-in customer's own
  contacts (iTaukei-aware spelling and sound rules) and the customer must choose one or press **None of these**, even
  when there is a single suggestion. Stored contacts are never changed. This helps typed input too.

## 3. Diagnostics

The technical panel's Input row shows typed or voice; for voice: provider, model, device, language mode, "detected
language: not provided by the model", "confidence: unavailable", raw transcript, whether the customer edited it, audio
duration and format, and the timings (capture, upload / network, preprocessing, ASR inference, transcription total,
real-time factor). Intent classification, LLM and tool times stay in the existing rows. Self-hosted inference is
labelled as having no per-request API charge but real compute cost.

## 4. Language support

* Default: **English** recognition (`language="en"`), with the signed-in customer's synthetic contact names as a
  short context prompt (guarded against the model repeating the prompt; see asr_service.md §6).
* A compact **English / Auto-detect (experimental)** selector appears because the service offers both modes.
  Auto-detect uses Whisper's own language identification. Whisper has **no Fijian language**: iTaukei and mixed speech
  may come out as English sound-alikes; this is labelled experimental and no Fijian code is ever sent. The model
  transcribes what it hears; it never translates.
* After submission, the existing language detection and routing apply (English → TF-IDF; iTaukei and mixed →
  Goldfish) and the reply-language policy is unchanged. Typed iTaukei and mixed commands are fully supported.

## 5. Testing status

* Automated (mocked capture and mocked ASR, not accuracy): see `demo/frontend/src/__tests__/VoiceInput.test.tsx`,
  `demo/backend/tests/test_asr_api.py`, `tests/test_asr_service.py`, `tests/test_contact_matching.py`,
  `tests/test_asr_evaluation.py`.
* Real end to end (2026-12-01): Edge 158 and Chrome 158 on Windows recorded WebM/Opus, the backend forwarded it to
  the Whisper service on the GPU (native Windows), the transcript filled the textbox and was only sent after pressing Send.
* Not tested: Firefox, Safari (macOS, iPhone, iPad), Android Chrome, Samsung Internet, installed PWA.
* Accuracy: only a synthetic English machine voice so far (asr_service.md §9). Real speakers, iTaukei, mixed speech
  and English with a Fijian accent are **not yet evaluated**.
