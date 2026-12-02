import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AgentView } from "../components/AgentView";
import { ApiError } from "../lib/api";
import { AudioRecorder, detectRecording, mapCaptureError, micConstraints, redactCredentials, type RecordingSupport } from "../lib/recorder";
import type { Transcription } from "../types";

// Mocked capture and mocked ASR responses: these test the UI flow, NOT speech recognition accuracy.
class FakeRecorder {
  static last: FakeRecorder | null = null;
  static nextStartError: unknown = null;
  cancelled = false;
  stopped = false;
  interrupt: (() => void) | null = null;
  blob = new Blob(["fake-audio"], { type: "audio/webm" });
  constructor() {
    FakeRecorder.last = this;
  }
  async start(onInterrupt: () => void) {
    if (FakeRecorder.nextStartError) {
      const e = FakeRecorder.nextStartError;
      FakeRecorder.nextStartError = null;
      throw e;
    }
    this.interrupt = onInterrupt;
  }
  get active() {
    return !this.stopped && !this.cancelled;
  }
  async stop() {
    this.stopped = true;
    return { blob: this.blob, mimeType: "audio/webm;codecs=opus", durationMs: 2300 };
  }
  cancel() {
    this.cancelled = true;
  }
}

const SUPPORT: RecordingSupport = { supported: true, reason: null, mimeType: "audio/webm;codecs=opus" };
const result = (text: string, extra: Partial<Transcription> = {}): Transcription => ({
  text, empty: !text, provider: "faster_whisper", model: "large-v3-turbo", device: "cuda", compute_type: "float16",
  language: { requested: "en", detected: null, probability: null }, prompt_used: true, confidence: null,
  diagnostics: { avg_logprob: -0.21, max_no_speech_prob: 0.01, segments: [] },
  audio: { duration_s: 2.3, source_format: "webm/matroska", decoder: "ffmpeg", sample_rate: 16000, channels: 1, declared_type: "audio/webm" },
  timings_ms: { receive: 2, preprocess: 30, queue: 0, inference: 120, total: 160 }, backend_timings_ms: { receive: 3, service_round_trip: 170 },
  real_time_factor: 0.05, ...extra,
});
type TranscribeFn = (a: Blob, m: string, l: string | null) => Promise<Transcription>;

let messages: Record<string, unknown>[] = [];
let asrStatus: Record<string, unknown>;
const json = (status: number, body: unknown) =>
  Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));
const draft = { draft_id: "DRF-1", type: "transfer", status: "prepared", version: 1, recipient_type: "contact", recipient_id: "CON-103",
  recipient_name: "Mere Tawake", amount: "5.00", fee: "0.25", total: "5.25", currency: "FJD", expires_in_seconds: 600 };

beforeEach(() => {
  messages = [];
  FakeRecorder.last = null;
  FakeRecorder.nextStartError = null;
  asrStatus = { enabled: true, ready: true, provider: "faster_whisper", model: "large-v3-turbo", max_audio_seconds: 20, max_upload_mb: 10,
    timeout_seconds: 60, language_mode: "en", prompt_mode: "contacts", accepted_types: [],
    service: { reachable: true, ready: true, compute_type: "float16", language_modes: ["en"] } };
  vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const body = init?.body && typeof init.body === "string" ? JSON.parse(init.body) : null;
    if (url === "/api/agent/config")
      return json(200, { settings: {}, provider: { provider: "mock", model: "scripted-policy", mock: true }, provider_error: null,
        modes: ["HYBRID_ALWAYS_LLM"], default_mode: "HYBRID_ALWAYS_LLM", business_date: "2026-11-20",
        customers: [{ customer_id: "CUST-001", name: "Litia Naivalu", simulated_demo_pin: "2468" }] });
    if (url === "/api/agent/session") return json(200, { session_token: "tok", customer_id: "CUST-001", name: "Litia" });
    if (url === "/api/asr/status") return json(200, asrStatus);
    if (url === "/api/agent/message") {
      messages.push(body);
      if (String(body.text).includes("Johnny"))
        return json(200, { conversation_id: "CONV-1", conversation_state: {}, trace: null, response: { type: "CONTACT_SELECTION_REQUIRED",
          message: 'I couldn\'t find "Johnny" in your contacts. Did you mean one of these?', language: "en", conversation_id: "CONV-1", draft_id: null,
          data: { options: [{ contact_id: "CON-102", name: "Jone Ratu", suggested: true }, { contact_id: "CON-101", name: "Jone Waqainabete", suggested: true }] },
          ui_action: "SHOW_CONTACT_PICKER", screen: null } });
      return json(200, { conversation_id: "CONV-1", conversation_state: { draft }, trace: null,
        response: { type: "NAVIGATE_TO_TRANSFER_CONFIRMATION", message: "Please review the transfer.", language: "en",
          conversation_id: "CONV-1", draft_id: "DRF-1", data: { draft }, ui_action: "OPEN_TRANSFER_CONFIRMATION", screen: null } });
    }
    if (url.endsWith("/confirm")) return json(200, { ...draft, status: "confirmed" });
    return json(404, { detail: "not found" });
  });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function ready(transcriber?: ReturnType<typeof vi.fn<TranscribeFn>>, support: RecordingSupport = SUPPORT) {
  const t = transcriber ?? vi.fn<TranscribeFn>(() => Promise.resolve(result("send fifty dollars to mere")));
  const view = render(<AgentView voiceHooks={{ transcriber: t, recordingSupport: support, recorderFactory: () => new FakeRecorder() as unknown as AudioRecorder }} />);
  await waitFor(() => expect(screen.getByTestId("provider-badge")).toHaveTextContent("mock"));
  await waitFor(() => expect(screen.getByTestId("mic-button")).not.toBeDisabled());
  await waitFor(() => expect(screen.getByTestId("mic-button")).toHaveAttribute("data-state", support.supported ? "idle" : "unavailable"));
  return { view, transcriber: t };
}
const box = () => screen.getByLabelText("Message to the assistant");
const mic = () => screen.getByTestId("mic-button");

describe("voice input: recording with the browser, transcription by Sole's ASR service", () => {
  it("shows the microphone between the textbox and Send", async () => {
    await ready();
    const form = box().closest("form")!;
    expect(within(form).getAllByRole("button").map((b) => b.getAttribute("aria-label") ?? b.textContent)).toEqual(["Record a voice command", "Send"]);
  });

  it("record → timer + stop/cancel → processing → transcript in the editable textbox; never auto-submitted", async () => {
    const user = userEvent.setup();
    const { transcriber } = await ready();
    await user.click(mic());
    expect(mic()).toHaveAttribute("data-state", "recording");
    expect(mic()).toHaveAttribute("aria-label", "Stop recording");
    expect(screen.getByTestId("voice-timer")).toHaveTextContent("/ 0:20");
    expect(screen.getByTestId("voice-cancel")).toBeInTheDocument();
    await user.click(mic());
    await waitFor(() => expect(box()).toHaveValue("send fifty dollars to mere"));
    expect(transcriber).toHaveBeenCalledTimes(1);
    expect(transcriber.mock.calls[0][1]).toBe("audio/webm;codecs=opus");
    expect(transcriber.mock.calls[0][2]).toBe("en"); // English is the default recognition language
    expect(mic()).toHaveAttribute("data-state", "complete");
    expect(screen.getByTestId("voice-status")).toHaveTextContent("press Send");
    expect(messages).toHaveLength(0);
    await user.clear(box());
    await user.type(box(), "Send $50 to Mere");
    expect(messages).toHaveLength(0);
    await user.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(messages).toHaveLength(1));
    expect(messages[0]).toMatchObject({ text: "Send $50 to Mere", input_meta: { method: "voice", raw_transcript: "send fifty dollars to mere",
      edited: true, asr_model: "large-v3-turbo", asr_provider: "faster_whisper", compute_type: "float16", prompt_used: true,
      language_mode: "English", avg_logprob: -0.21 } });
    const timings = (messages[0].input_meta as { timings_ms: Record<string, number> }).timings_ms;
    expect(Object.keys(timings)).toEqual(["capture", "upload_and_network", "preprocess", "queue", "inference", "asr_service_total", "transcription_total"]);
  });

  it("a typed command after a voice command is sent as typed", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(mic());
    await user.click(mic());
    await waitFor(() => expect(box()).toHaveValue("send fifty dollars to mere"));
    await user.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(messages).toHaveLength(1));
    expect(messages[0]).toMatchObject({ input_meta: { method: "voice", edited: false } });
    await user.type(box(), "What's my balance?{Enter}");
    await waitFor(() => expect(messages).toHaveLength(2));
    expect(messages[1].input_meta).toBeNull();
  });

  it("cancel discards the recording: nothing is uploaded and the microphone is released", async () => {
    const user = userEvent.setup();
    const { transcriber } = await ready();
    await user.click(mic());
    await user.click(screen.getByTestId("voice-cancel"));
    expect(FakeRecorder.last!.cancelled).toBe(true);
    expect(transcriber).not.toHaveBeenCalled();
    expect(mic()).toHaveAttribute("data-state", "idle");
  });

  it("stops automatically at the configured maximum duration", async () => {
    asrStatus.max_audio_seconds = 0.3;
    const user = userEvent.setup();
    const { transcriber } = await ready();
    await user.click(mic());
    await waitFor(() => expect(transcriber).toHaveBeenCalledTimes(1), { timeout: 2000 });
    expect(FakeRecorder.last!.stopped).toBe(true);
  });

  it("never silently overwrites typed text: replace, add or discard", async () => {
    const user = userEvent.setup();
    await ready();
    for (const [choice, expected] of [["Add to my text", "Pay my bill send fifty dollars to mere"], ["Replace my text", "send fifty dollars to mere"], ["Discard recording", "Pay my bill"]] as const) {
      await user.clear(box());
      await user.type(box(), "Pay my bill");
      await user.click(mic());
      await user.click(mic());
      const group = await screen.findByTestId("voice-choice");
      expect(box()).toHaveValue("Pay my bill");
      await user.click(within(group).getByRole("button", { name: choice }));
      expect(box()).toHaveValue(expected);
    }
    expect(messages).toHaveLength(0);
  });

  it.each([
    ["NotAllowedError", "Microphone access was blocked"],
    ["NotFoundError", "No microphone was found"],
    ["NotReadableError", "couldn't be used"],
  ])("explains microphone error %s and keeps typing available", async (name, text) => {
    const user = userEvent.setup();
    await ready();
    FakeRecorder.nextStartError = new DOMException("x", name);
    await user.click(mic());
    expect(await screen.findByRole("alert")).toHaveTextContent(text);
    await user.type(box(), "Send $50 to Mere{Enter}");
    await waitFor(() => expect(messages).toHaveLength(1));
  });

  it.each([
    [503, "ASR_UNAVAILABLE", "isn't available right now"],
    [504, "ASR_TIMEOUT", "took too long"],
    [422, "NO_SPEECH", "No speech was heard"],
    [422, "CORRUPTED_AUDIO", "couldn't be processed"],
    [429, "RATE_LIMITED", "busy"],
  ])("explains ASR error %s %s", async (status, code, text) => {
    const user = userEvent.setup();
    await ready(vi.fn<TranscribeFn>(() => Promise.reject(new ApiError("x", status, code))));
    await user.click(mic());
    await user.click(mic());
    expect(await screen.findByRole("alert")).toHaveTextContent(text);
    expect(box()).toHaveValue("");
  });

  it("an empty transcription is reported as no speech", async () => {
    const user = userEvent.setup();
    await ready(vi.fn<TranscribeFn>(() => Promise.resolve(result(""))));
    await user.click(mic());
    await user.click(mic());
    expect(await screen.findByRole("alert")).toHaveTextContent("No speech was heard");
  });

  it("when the ASR service is not ready, the microphone explains and never records", async () => {
    asrStatus = { ...asrStatus, ready: false, service: { reachable: false, ready: false } };
    const user = userEvent.setup();
    const { transcriber } = await ready();
    await user.click(mic());
    expect(await screen.findByRole("alert")).toHaveTextContent("isn't available right now");
    expect(FakeRecorder.last).toBeNull();
    expect(transcriber).not.toHaveBeenCalled();
  });

  it.each([
    ["not-supported", "isn't available in this browser"],
    ["insecure-context", "needs a secure (https) connection"],
  ] as const)("unsupported recording (%s) is explained and typing still works", async (reason, text) => {
    const user = userEvent.setup();
    await ready(undefined, { supported: false, reason, mimeType: "" });
    await user.click(mic());
    expect(await screen.findByRole("alert")).toHaveTextContent(text);
    await user.type(box(), "Send $50 to Mere{Enter}");
    await waitFor(() => expect(messages).toHaveLength(1));
  });

  it("an interrupted recording (microphone lost) is reported", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(mic());
    act(() => FakeRecorder.last!.interrupt?.());
    expect(await screen.findByRole("alert")).toHaveTextContent("interrupted");
  });

  it("hiding the page (background, screen lock) and leaving the view release the microphone", async () => {
    const user = userEvent.setup();
    const { view } = await ready();
    await user.click(mic());
    const first = FakeRecorder.last!;
    Object.defineProperty(document, "visibilityState", { value: "hidden", configurable: true });
    act(() => void document.dispatchEvent(new Event("visibilitychange")));
    expect(first.cancelled).toBe(true);
    Object.defineProperty(document, "visibilityState", { value: "visible", configurable: true });
    await user.click(mic());
    const second = FakeRecorder.last!;
    view.unmount();
    expect(second.cancelled).toBe(true);
  });

  it("the PIN dialog stops recording and has no microphone", async () => {
    const user = userEvent.setup();
    await ready();
    await user.type(box(), "Send $5 to Mere{Enter}");
    const card = await screen.findByTestId("confirmation-card");
    await user.click(mic());
    const rec = FakeRecorder.last!;
    await user.click(within(card).getByRole("button", { name: "Confirm Transfer" }));
    const dialog = await screen.findByRole("dialog");
    await waitFor(() => expect(rec.cancelled).toBe(true));
    expect(mic()).toBeDisabled();
    expect(within(dialog).queryByTestId("mic-button")).toBeNull();
  });

  it("removes digits spoken with a PIN and warns", async () => {
    const user = userEvent.setup();
    await ready(vi.fn<TranscribeFn>(() => Promise.resolve(result("my pin is 2468 send twenty to mere"))));
    await user.click(mic());
    await user.click(mic());
    await waitFor(() => expect(box()).toHaveValue("my pin is •••• send twenty to mere"));
    expect(screen.getByTestId("voice-redacted")).toHaveTextContent("Never say your PIN");
  });

  it("offers English and an experimental auto-detect mode only when the service supports both; never a Fijian code", async () => {
    const user = userEvent.setup();
    await ready();
    expect(screen.queryByLabelText("Speech language")).toBeNull();
    cleanup();
    asrStatus = { ...asrStatus, service: { reachable: true, ready: true, compute_type: "float16", language_modes: ["en", "auto"] } };
    const { transcriber } = await ready();
    const select = await screen.findByLabelText("Speech language");
    expect(within(select).getAllByRole("option").map((o) => o.textContent)).toEqual(["English", "Auto-detect (experimental)"]);
    expect(select).toHaveValue("en");
    await user.selectOptions(select, "auto");
    await user.click(mic());
    await user.click(mic());
    await waitFor(() => expect(transcriber).toHaveBeenCalled());
    expect(transcriber.mock.calls[0][2]).toBe("auto");
    expect(document.body.textContent).not.toMatch(/fij_Latn|Vosa Vakaviti/);
  });

  it("suggested contacts can be rejected with None of these", async () => {
    const user = userEvent.setup();
    await ready();
    await user.type(box(), "Send $50 to Johnny{Enter}");
    const none = await screen.findByTestId("none-of-these");
    await user.click(none);
    await waitFor(() => expect(messages).toHaveLength(2));
    expect(messages[1]).toMatchObject({ text: "None of these", none_of_these: true, selected_contact_id: null });
  });

  it("never touches browser speech recognition", async () => {
    const touched: string[] = [];
    for (const name of ["SpeechRecognition", "webkitSpeechRecognition"])
      Object.defineProperty(window, name, { configurable: true, get: () => (touched.push(name), undefined) });
    const user = userEvent.setup();
    await ready();
    await user.click(mic());
    await user.click(mic());
    await waitFor(() => expect(box()).toHaveValue("send fifty dollars to mere"));
    expect(touched).toEqual([]);
    for (const name of ["SpeechRecognition", "webkitSpeechRecognition"]) delete (window as unknown as Record<string, unknown>)[name];
  });
});

describe("recorder feature detection and capture", () => {
  it("chooses a supported container with MediaRecorder.isTypeSupported", () => {
    const Rec = Object.assign(function () {}, { isTypeSupported: (t: string) => t === "audio/mp4" });
    vi.stubGlobal("MediaRecorder", Rec);
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: vi.fn() } });
    expect(detectRecording()).toEqual({ supported: true, reason: null, mimeType: "audio/mp4" });
  });

  it("reports missing MediaRecorder / getUserMedia and insecure contexts", () => {
    vi.stubGlobal("navigator", { mediaDevices: undefined });
    expect(detectRecording()).toMatchObject({ supported: false, reason: "not-supported" });
    vi.stubGlobal("isSecureContext", false);
    expect(detectRecording()).toMatchObject({ supported: false, reason: "insecure-context" });
  });

  it("maps getUserMedia errors", () => {
    expect(["NotAllowedError", "SecurityError", "NotFoundError", "OverconstrainedError", "NotReadableError", "AbortError"]
      .map((n) => mapCaptureError(new DOMException("x", n)))).toEqual(["permission-denied", "permission-denied", "no-microphone", "no-microphone",
      "capture-failed", "capture-failed"]);
  });

  it("records chunks into one blob and always stops the microphone tracks", async () => {
    const stopTrack = vi.fn();
    const stream = { getTracks: () => [{ stop: stopTrack, addEventListener: vi.fn() }] };
    class FakeMR {
      state = "inactive";
      mimeType = "audio/webm;codecs=opus";
      ondataavailable: ((e: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null;
      start() {
        this.state = "recording";
        this.ondataavailable?.({ data: new Blob(["a"]) });
        this.ondataavailable?.({ data: new Blob(["b"]) });
      }
      stop() {
        this.state = "inactive";
        this.onstop?.();
      }
    }
    vi.stubGlobal("MediaRecorder", FakeMR);
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: vi.fn(() => Promise.resolve(stream)) } });
    const r = new AudioRecorder({ supported: true, reason: null, mimeType: "audio/webm;codecs=opus" });
    await r.start(() => undefined);
    const out = await r.stop();
    expect(out.blob.size).toBe(2);
    expect(out.mimeType).toBe("audio/webm;codecs=opus");
    expect(stopTrack).toHaveBeenCalledTimes(1);
    const r2 = new AudioRecorder({ supported: true, reason: null, mimeType: "" });
    await r2.start(() => undefined);
    r2.cancel();
    expect(stopTrack).toHaveBeenCalledTimes(2);
  });

  it("mic=raw turns the browser's audio processing off (diagnostics); the default keeps it on", () => {
    expect(micConstraints("?view=agent")).toEqual({ channelCount: 1, echoCancellation: true, noiseSuppression: true });
    expect(micConstraints("?view=agent&mic=raw")).toEqual({ channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false });
  });

  it("redacts credentials but leaves ordinary amounts alone", () => {
    expect(redactCredentials("Send $50 to Mere").redacted).toBe(false);
    expect(redactCredentials("my password is 1234 5678").text).toBe("my password is ••••");
  });
});
