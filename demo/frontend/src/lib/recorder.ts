// Microphone capture for voice input: standard getUserMedia + MediaRecorder only.
// No browser speech recognition is used anywhere: the recorded audio is uploaded to the Sole backend, which forwards it
// to the self-hosted faster-whisper speech recognition service. Browsers record different containers, so the MIME type is chosen
// by feature detection (MediaRecorder.isTypeSupported) and sent with the upload; the server checks the actual bytes.

export type CaptureErrorCode =
  | "not-supported" // no mediaDevices / getUserMedia / MediaRecorder
  | "insecure-context" // microphone needs HTTPS (or localhost)
  | "permission-denied"
  | "no-microphone"
  | "capture-failed" // device busy / hardware error / recorder error
  | "interrupted"; // microphone lost, page hidden, screen locked, navigation

// Preference order: Opus in WebM (Chrome, Edge, Firefox, Android), MP4/AAC (Safari, iOS), Opus in Ogg (Firefox).
export const PREFERRED_TYPES = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus", "audio/webm", "audio/mp4;codecs=mp4a.40.2", "audio/wav"];

export interface RecordingSupport {
  supported: boolean;
  reason: CaptureErrorCode | null;
  mimeType: string; // "" = let the browser choose its default
}

type MR = typeof MediaRecorder;

export function detectRecording(): RecordingSupport {
  if (typeof window === "undefined") return { supported: false, reason: "not-supported", mimeType: "" };
  if (window.isSecureContext === false) return { supported: false, reason: "insecure-context", mimeType: "" };
  const md = typeof navigator !== "undefined" ? navigator.mediaDevices : undefined;
  const Rec = (window as unknown as { MediaRecorder?: MR }).MediaRecorder;
  if (!md || typeof md.getUserMedia !== "function" || !Rec) return { supported: false, reason: "not-supported", mimeType: "" };
  let mimeType = "";
  if (typeof Rec.isTypeSupported === "function") mimeType = PREFERRED_TYPES.find((t) => Rec.isTypeSupported(t)) ?? "";
  return { supported: true, reason: null, mimeType };
}

export function mapCaptureError(err: unknown): CaptureErrorCode {
  const name = (err as { name?: string } | null)?.name ?? "";
  if (name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError") return "permission-denied";
  if (name === "NotFoundError" || name === "OverconstrainedError" || name === "DevicesNotFoundError") return "no-microphone";
  return "capture-failed";
}

/**
 * Microphone processing. Default: the browser's echo cancellation and noise suppression (good in noisy rooms).
 * Diagnostics: add `mic=raw` to the page URL (e.g. /?view=agent&mic=raw) to record with echo cancellation, noise
 * suppression and automatic gain control all OFF, to compare recognition on the same phrase.
 */
export function micConstraints(search: string = typeof window !== "undefined" ? window.location.search : ""): MediaTrackConstraints {
  const raw = new URLSearchParams(search).get("mic") === "raw";
  return raw
    ? { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false }
    : { channelCount: 1, echoCancellation: true, noiseSuppression: true };
}

export interface Recording {
  blob: Blob;
  mimeType: string;
  durationMs: number;
  settings?: Record<string, unknown>; // the microphone track's actual settings (diagnostics only)
}

/** One recording. Always releases the microphone (tracks stopped) on stop, cancel or interruption. */
export class AudioRecorder {
  private stream: MediaStream | null = null;
  private rec: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private started = 0;
  private trackSettings: Record<string, unknown> = {};
  private onInterrupt: (() => void) | null = null;

  constructor(private support: RecordingSupport) {}

  async start(onInterrupt: () => void): Promise<void> {
    this.onInterrupt = onInterrupt;
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: micConstraints() });
    const Rec = (window as unknown as { MediaRecorder: MR }).MediaRecorder;
    try {
      this.rec = this.support.mimeType ? new Rec(this.stream, { mimeType: this.support.mimeType }) : new Rec(this.stream);
    } catch {
      this.rec = new Rec(this.stream); // browser default container
    }
    this.chunks = [];
    this.rec.ondataavailable = (e: BlobEvent) => {
      if (e.data && e.data.size > 0) this.chunks.push(e.data);
    };
    for (const t of this.stream.getTracks()) t.addEventListener("ended", () => this.interrupt());
    const track = this.stream.getAudioTracks?.()[0];
    const st = (track?.getSettings?.() ?? {}) as Record<string, unknown>;
    this.trackSettings = Object.fromEntries(
      ["sampleRate", "channelCount", "echoCancellation", "noiseSuppression", "autoGainControl", "latency"].filter((k) => k in st).map((k) => [k, st[k]]),
    );
    this.started = performance.now();
    this.rec.start(250);
  }

  private interrupt() {
    const cb = this.onInterrupt;
    this.cancel();
    cb?.();
  }

  get active(): boolean {
    return this.rec !== null && this.rec.state !== "inactive";
  }

  stop(): Promise<Recording> {
    const rec = this.rec;
    if (!rec) return Promise.reject(new Error("not recording"));
    const durationMs = performance.now() - this.started;
    return new Promise((resolve) => {
      rec.onstop = () => {
        const mimeType = rec.mimeType || this.support.mimeType || "application/octet-stream";
        const blob = new Blob(this.chunks, { type: mimeType });
        const settings = { ...this.trackSettings, recorderMimeType: mimeType };
        this.release();
        resolve({ blob, mimeType, durationMs, settings });
      };
      try {
        rec.stop();
      } catch {
        this.release();
        resolve({ blob: new Blob([]), mimeType: "", durationMs });
      }
    });
  }

  /** Discard: nothing is uploaded, the microphone is released. */
  cancel(): void {
    this.onInterrupt = null;
    if (this.rec) {
      this.rec.ondataavailable = null;
      this.rec.onstop = null;
      try {
        if (this.rec.state !== "inactive") this.rec.stop();
      } catch {
        /* already stopped */
      }
    }
    this.release();
  }

  private release() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.rec = null;
    this.chunks = [];
  }
}

// Never put an authorisation credential into the chat: "my PIN is 2468" -> digits removed, customer warned.
const CREDENTIAL = /\b(pin|password|passcode|pass code|otp|one[- ]time code|security code)\b/i;
export function redactCredentials(text: string): { text: string; redacted: boolean } {
  if (!CREDENTIAL.test(text)) return { text, redacted: false };
  const cleaned = text.replace(/\d[\d\s-]{2,}\d|\d{3,}/g, "••••");
  return { text: cleaned, redacted: cleaned !== text };
}
