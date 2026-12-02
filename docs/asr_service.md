# Self-hosted speech recognition: faster-whisper

Status (2026-12-02): **Whisper `large-v3-turbo` via faster-whisper is the only speech recognition engine**, running
natively on Windows on the GPU. It is verified end to end (browser → backend → ASR service → textbox → manual Send).
Real-speaker accuracy for English with a Fijian accent, iTaukei and mixed speech is **not yet measured** (§8).

The previous engine, Meta Omnilingual ASR, was removed from the application on 2026-12-02 (§10 keeps its results).

## 1. Architecture

```
Browser (MediaRecorder: WebM/Opus, MP4/AAC, Ogg/Opus)          Sole backend (main app, .venv)            ASR service (separate, .venv-asr)
getUserMedia ── audio bytes ──▶ POST /api/asr/transcribe ──▶ session, type/size limits, rate limit, ──▶ POST /transcribe (127.0.0.1:8001)
                                                              concurrency + duplicate guard, the         PyAV decode → 16 kHz mono → checks
                                                              customer's contact names as context       faster-whisper (model loaded once)
editable textbox ◀── text only ─────────────────────────────  text + timings + model diagnostics ◀──── text, segments, timings
customer edits, presses Send ──▶ POST /api/agent/message ──▶ unchanged pipeline: language detection → TF-IDF / Goldfish → agent
                                                              → drafts → confirmation card → simulated PIN
```

* **Optional by design.** The main application has no speech-recognition dependencies (`requirements.txt`,
  `pyproject.toml`); it starts, passes its tests and handles typed English, iTaukei and mixed commands with the ASR
  service absent. The microphone then says voice input is unavailable. Verified in a clean environment (§8).
* No browser speech recognition (`SpeechRecognition` / `webkitSpeechRecognition`) anywhere; no commercial API; no
  OpenAI key. Audio never goes to Parley or any other provider.
* The ASR service listens on 127.0.0.1 only and requires the shared `ASR_SERVICE_TOKEN`; the browser cannot call it.
* Audio is decoded in memory; nothing is stored (except the opt-in debug capture for consented test speech).

| Code | Role |
|---|---|
| `asr_service/app.py` | FastAPI service: `/health`, `/ready`, `/transcribe`; bounded concurrency, timeouts, token |
| `asr_service/engine.py` | `WhisperEngine` (faster-whisper), prompt-echo guard, `FakeEngine` for tests |
| `asr_service/audio.py` | PyAV decoding (bundled FFmpeg libraries), validation (empty, corrupt, too short/long, silent, quiet) |
| `asr_service/debug_capture.py` | opt-in saving of uploads + model input for diagnosis (`ASR_DEBUG_SAVE_DIR`) |
| `asr_service/requirements.txt` | the service's own dependencies |
| `scripts/asr/setup_asr_service.ps1`, `start_asr_service.ps1` | one-time setup and start on Windows |
| `src/sole_smart_actions/speech/` | backend client (`WhisperClient`), settings, guard, evaluation scoring |
| `demo/backend/asr_api.py` | `/api/asr/status`, `/api/asr/transcribe`; builds the contact-name prompt |
| `demo/frontend/src/lib/recorder.ts`, `useVoiceInput.ts`, `components/VoiceInput.tsx` | recording, states, upload |
| `src/sole_smart_actions/mock_sole/contact_matching.py` | iTaukei-aware contact suggestions (engine-independent) |
| `scripts/evaluate_asr.py`, `evaluation/asr/` | evaluation with recordings and reference transcripts |

## 2. Official references and verified facts (2026-12-02)

* https://github.com/SYSTRAN/faster-whisper (CTranslate2 implementation of Whisper; MIT licence)
* https://github.com/openai/whisper (model; code and weights MIT licence)
* Installed and verified: Python 3.13.15, faster-whisper 1.2.1, CTranslate2 4.9.1 (Windows wheel), PyAV 15.1.0,
  nvidia-cublas-cu12 12.9.2.10, nvidia-cudnn-cu12 9.28.1.4, NVIDIA driver 566.26 (no driver change, no system CUDA).
* `large-v3-turbo` (alias `turbo`) is an official faster-whisper model id that downloads the public Hugging Face
  repository `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (no account or token). Other ids in this version: tiny,
  base, small, medium (+ `.en`), large-v1/v2/v3, distil-large-v2/v3/v3.5, distil-medium.en, distil-small.en.
* Compute types reported by CTranslate2 on this GPU: float16, bfloat16, float32, int8, int8_float16, int8_bfloat16,
  int8_float32; on CPU: float32, int16, int8, int8_float32.
* PyAV 16+ removed an argument faster-whisper 1.2.1 passes (`metadata_errors`), so `av<16` is pinned.
* Whisper has **no Fijian language code**. The service accepts only `en` (default) and `auto` (Whisper's language
  detection, offered as experimental). No language code is ever invented.
* `initial_prompt` biases spelling (used for contact names); faster-whisper also offers `hotwords` (tested, §7).
  `condition_on_previous_text=False`: nothing carries over between recordings or customers.
* Model scores returned (avg log-probability, no-speech probability, language probability) are **not calibrated
  confidence** and are labelled that way in the technical panel.

## 3. Model choice

`large-v3-turbo` in float16 on the GPU: 0% word error on the LibriSpeech reference clips, about 0.2 s per spoken
command, under 2 GB of GPU memory (12 GB available). `large-v3` was **not** downloaded: the turbo model met the
accuracy bar on real English speech, and its remaining errors are proper names, which a larger English-centric model
does not fix (contact prompting and contact matching do). Smaller models (`small`, `medium`) or CPU `int8` are
configuration-only alternatives for machines without a GPU (not measured here).

## 4. Setup (Windows, no WSL2, no Docker, no administrator rights)

```powershell
# once: create .venv-asr and install asr_service\requirements.txt (~1 GB incl. CUDA runtime wheels)
powershell -ExecutionPolicy Bypass -File scripts\asr\setup_asr_service.ps1
# every time, in its own window (the first start downloads the model, 1.6 GB, to %USERPROFILE%\.cache\huggingface\hub)
powershell -ExecutionPolicy Bypass -File scripts\asr\start_asr_service.ps1
# the main app, as before (its own .venv; no speech packages)
python demo\backend\main.py --port 8000          # http://127.0.0.1:8000/?view=agent
```

Set `ASR_SERVICE_TOKEN` in `.env` (any long random string) before starting both. CPU-only machines: the same setup
works (`ASR_DEVICE=cpu`, `ASR_COMPUTE_TYPE=int8`); the NVIDIA wheels are then unused. Microphone capture needs a secure
context: `http://127.0.0.1` / `localhost` in development, HTTPS elsewhere.

## 5. Configuration (`.env`)

| Setting | Default | Meaning |
|---|---|---|
| `ASR_ENABLED` | `true` | `false` turns voice input off server-side |
| `ASR_PROVIDER` | `faster_whisper` | the only provider |
| `ASR_MODEL` | `large-v3-turbo` | any faster-whisper model id |
| `ASR_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `ASR_COMPUTE_TYPE` | `auto` | float16 on GPU, int8 on CPU; or an explicit type from §2 |
| `ASR_BEAM_SIZE` | `5` | beam search width |
| `ASR_VAD_ENABLED` | `true` | Silero voice-activity filter (threshold 0.4, min speech 120 ms, padding 300 ms): noise-only recordings return "no speech" instead of an invented sentence |
| `ASR_LANGUAGE_MODE` | `english` | `english` or `auto` (experimental) |
| `ASR_PROMPT_MODE` | `contacts` | `contacts` = the signed-in customer's synthetic contact names; `off` |
| `ASR_SERVICE_URL` / `ASR_SERVICE_TOKEN` | `http://127.0.0.1:8001` / — | backend → service |
| `ASR_MAX_AUDIO_SECONDS` / `ASR_MAX_UPLOAD_MB` / `ASR_TIMEOUT_SECONDS` | `20` / `10` / `60` | limits (the recorder stops automatically) |
| `ASR_MAX_CONCURRENT_REQUESTS` / `ASR_MAX_QUEUE` / `ASR_RATE_LIMIT_PER_MINUTE` | `1` / `2` / `10` | resource protection |
| `ASR_MODEL_CACHE_DIR` | HF cache | optional model download folder |
| `ASR_DEBUG_SAVE_DIR` | (off) | opt-in diagnostics with consented test speech only |

## 6. Safety of contextual prompting

The prompt is `Contacts: <the signed-in customer's own contact names>.`: no amounts, no billers (a prompt containing
billers made Whisper insert "WAF" into speech that did not contain it), no other customers. One observed failure is
guarded in code: Whisper sometimes **repeats the prompt instead of transcribing** (an iTaukei clip came back as the
list of contact names). A prompted transcript is discarded and the audio re-transcribed without the prompt when it
names more than one contact from the prompt, mostly repeats the prompt, or shows repetition (compression ratio > 2.2
or a repeated phrase). The response reports `prompt_rejected` with the reason. Downstream, names are still only
suggestions the customer must pick (contact matching), amounts are parsed deterministically, and nothing is sent
without the confirmation card and the simulated PIN.

## 7. Results (measured on this machine)

Hardware: RTX 4080 Laptop (12 GB), i9-14900HX, 32 GB RAM, Windows 11 Home.

| Measurement | Result |
|---|---|
| Model download | 1.6 GB (Hugging Face cache) |
| Load time (cached) | 2.2-2.5 s |
| GPU memory (float16) | 1.75 GB with the model loaded, 1.9 GB peak while transcribing |
| Latency | ~0.2 s per 2-7 s clip standalone (real-time factor ≈ 0.04-0.10); 0.35-0.5 s inside the service with VAD and prompt |
| LibriSpeech test-clean, 12 clips, 3 speakers (official transcripts) | **0% WER** (after removing case and punctuation) |
| Same clips through the real browser path (Edge 158, Chrome 158, WebM/Opus) | **0% WER**, 12/12 |

Synthetic smoke set (16 clips, Windows English text-to-speech voice: checks the pipeline, **not** accents or iTaukei),
`results/asr/synthetic_tts_whisper_large-v3-turbo_*`:

| Category | No prompt | Contact-name prompt (guarded) |
|---|---|---|
| English with Fijian names (4): WER / names right / contact recovered | 25% / 0% / 75% | **5% / 75% / 100%** |
| English standard (2) and EFL bill (1) | 0% | 0% |
| Wrong amounts (all categories) | 0 | 0 |
| iTaukei read by an English voice (5) | 93% WER | 88% WER (meaningless as accuracy) |

* Names without a prompt: "Jone" → "Joan", "Mere" → "Mir", "Peni" → "Pini", "Waqainabete" → "Wachina bet". With the
  prompt: Mere, Peni and "Jone Waqainabete" correct; a lone "Jone" still → "Joan" (contact suggestions then offer both
  Jones).
* Prompting comparison (standalone, same clips): no prompt 1/6 names; general vocabulary 1/6 (and inserted "WAF");
  contact names 5/6; `hotwords` 4/6. No names were inserted into the LibriSpeech control clips by any variant.
* The one real recording available (consented, the developer's own, 2.5 s) is very quiet (speech ≈ -42 dBFS) and
  the voice-activity filter finds no speech in it; Whisper without the filter writes "Check the time back." with
  low model scores; Meta wrote "شa". The spoken words are unknown, so it is not scored.

## 8. Verification status

| Check | Status |
|---|---|
| Standalone GPU inference on Windows | verified |
| Service + backend + frontend (Edge, Chrome on Windows) | verified; transcript only sent after pressing Send |
| Core app without any speech packages, in a fresh venv from `requirements.txt` | see the completion report (run 2026-12-02) |
| Automated tests | 617 project + 373 backend + 313 frontend pass (mocked ASR) |
| English with a Fijian accent, real speakers | **not measured** (needs consented recordings: `evaluation/asr/README.md`) |
| iTaukei and mixed speech, real speakers | **not measured**; Whisper has no Fijian language, expect poor results |
| Firefox, Safari, iOS, Android, Samsung Internet, installed PWA | not tested |
| CPU / int8 latency, `large-v3` comparison | not measured |

## 9. Future Azure deployment (not deployed; no cost incurred)

Package `asr_service/` as a Linux container (CUDA base image for GPU or slim image for CPU int8), bake or mount the
model (1.6 GB), keep it private (internal ingress, token or managed identity), never log audio or transcripts, keep the
per-session limits in the banking backend. One model instance handles one request at a time
(`ASR_MAX_CONCURRENT_REQUESTS=1`); scale with instances. Self-hosting removes per-request API charges, not compute
cost: a GPU instance costs money while idle.

## 10. Historical: Meta Omnilingual ASR (removed 2026-12-02)

Kept for the academic comparison; nothing of it remains in the application (no fairseq2, no WSL2 requirement). WSL2,
its Ubuntu environment and ~11 GB of downloaded Meta checkpoints are still on the development machine and can be
removed separately.

* Integration was verified correct: identical output between Meta's own pipeline and ours on 28 clips, and 0% WER
  through the browser path on LibriSpeech (`results/asr/diagnostics_2026-12-01/`).
* LibriSpeech WER: CTC 300M v2 1.4%, CTC 1B v2 1.5%, LLM 300M v2 0.9% (Whisper large-v3-turbo: 0%).
* Synthetic set, CTC 300M v2 (`results/asr/synthetic_tts_ctc300m_v2/`): overall WER 64%, English-with-names 38%,
  "pay my EFL bill" → "pema i fl bill", names 0% (Whisper without prompt: English-with-names 25%, EFL correct).
* The developer's real recordings produced unusable text ("شa"; "ifi o" for "Send 50 dollars"), which motivated
  the switch.
