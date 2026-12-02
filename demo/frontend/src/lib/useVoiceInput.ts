import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "./api";
import { AudioRecorder, detectRecording, mapCaptureError, redactCredentials, type CaptureErrorCode, type Recording, type RecordingSupport } from "./recorder";
import type { Transcription, VoiceMeta } from "../types";

export type VoiceState = "idle" | "recording" | "processing" | "complete" | "error";
export type VoiceErrorCode =
  | CaptureErrorCode
  | "no-speech"
  | "asr-unavailable"
  | "asr-timeout"
  | "asr-busy"
  | "audio-rejected"
  | "unknown";

export type Transcriber = (audio: Blob, mimeType: string, lang: string | null, captureInfo?: Record<string, unknown>) => Promise<Transcription>;

export interface VoiceResult {
  text: string;
  meta: VoiceMeta;
  redacted: boolean;
}

function asrError(e: unknown): VoiceErrorCode {
  if (e instanceof ApiError) {
    if (e.code === "ASR_TIMEOUT" || e.status === 504) return "asr-timeout";
    if (e.code === "ASR_BUSY" || e.code === "RATE_LIMITED" || e.code === "DUPLICATE_REQUEST" || e.status === 429) return "asr-busy";
    if (e.code === "NO_SPEECH" || e.code === "AUDIO_TOO_SHORT") return "no-speech";
    if (e.status === 413 || e.status === 415 || e.status === 422) return "audio-rejected";
    if (e.status === 503 || e.status === 502 || e.status === 0) return "asr-unavailable";
  }
  return "unknown";
}

/**
 * Record → upload → transcript. The transcript is handed to `onResult`; nothing is submitted here.
 * The microphone is released when recording stops or is cancelled, when `disabled` becomes true (PIN dialog), when
 * the page is hidden (mobile background, screen lock), when the microphone is lost, and on unmount.
 */
export function useVoiceInput({
  transcribe,
  onResult,
  maxSeconds,
  lang = null,
  disabled = false,
  support: supportOverride,
  recorderFactory,
}: {
  transcribe: Transcriber;
  onResult: (r: VoiceResult) => void;
  maxSeconds: number;
  lang?: string | null;
  disabled?: boolean;
  support?: RecordingSupport;
  recorderFactory?: (s: RecordingSupport) => AudioRecorder;
}) {
  const [support] = useState<RecordingSupport>(() => supportOverride ?? detectRecording());
  const [state, setState] = useState<VoiceState>("idle");
  const [error, setError] = useState<VoiceErrorCode | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const rec = useRef<AudioRecorder | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const startedAt = useRef(0);
  const busy = useRef(false);
  const onResultRef = useRef(onResult);
  onResultRef.current = onResult;
  const stopRef = useRef<() => void>(() => undefined);

  const clearTimer = () => {
    if (timer.current) clearInterval(timer.current);
    timer.current = null;
  };

  const cancel = useCallback((next: VoiceState = "idle", code: VoiceErrorCode | null = null) => {
    clearTimer();
    rec.current?.cancel();
    rec.current = null;
    setState(next);
    setError(code);
  }, []);

  const finish = useCallback(
    async (recording: Recording) => {
      setState("processing");
      if (!recording.blob.size) {
        setState("error");
        setError("no-speech");
        return;
      }
      busy.current = true;
      const t0 = performance.now();
      try {
        const r = await transcribe(recording.blob, recording.mimeType, lang, recording.settings);
        const clientMs = performance.now() - t0;
        if (r.empty || !r.text.trim()) {
          setState("error");
          setError("no-speech");
          return;
        }
        const { text, redacted } = redactCredentials(r.text.trim());
        const server = r.backend_timings_ms?.service_round_trip ?? r.timings_ms.total ?? 0;
        onResultRef.current({
          text,
          redacted,
          meta: {
            method: "voice",
            asr_provider: r.provider,
            asr_model: r.model,
            asr_device: r.device,
            language_mode: r.language.requested === "auto" ? "auto-detect (experimental)" : "English",
            compute_type: r.compute_type,
            detected_language: r.language.detected,
            language_probability: r.language.probability,
            avg_logprob: r.diagnostics?.avg_logprob ?? null,
            no_speech_prob: r.diagnostics?.max_no_speech_prob ?? null,
            prompt_used: !!r.prompt_used,
            quiet_audio: !!r.audio.quiet,
            raw_transcript: text,
            audio_duration_s: r.audio.duration_s,
            audio_format: r.audio.declared_type || recording.mimeType,
            timings_ms: {
              capture: Math.round(recording.durationMs),
              upload_and_network: Math.max(0, Math.round(clientMs - server)),
              preprocess: r.timings_ms.preprocess ?? 0,
              queue: r.timings_ms.queue ?? 0,
              inference: r.timings_ms.inference ?? 0,
              asr_service_total: r.timings_ms.total ?? 0,
              transcription_total: Math.round(clientMs),
            },
            real_time_factor: r.real_time_factor,
          },
        });
        setState("complete");
        setError(null);
      } catch (e) {
        setState("error");
        setError(asrError(e));
      } finally {
        busy.current = false;
      }
    },
    [transcribe, lang],
  );

  const start = useCallback(async () => {
    if (busy.current || rec.current) return; // no duplicate recordings or uploads
    if (!support.supported) {
      setState("error");
      setError(support.reason ?? "not-supported");
      return;
    }
    const r = recorderFactory ? recorderFactory(support) : new AudioRecorder(support);
    rec.current = r;
    setError(null);
    setElapsed(0);
    setState("recording");
    try {
      await r.start(() => {
        clearTimer();
        rec.current = null;
        setState("error");
        setError("interrupted");
      });
    } catch (e) {
      r.cancel();
      rec.current = null;
      setState("error");
      setError(mapCaptureError(e));
      return;
    }
    startedAt.current = performance.now();
    timer.current = setInterval(() => {
      const s = (performance.now() - startedAt.current) / 1000;
      setElapsed(s);
      if (s >= maxSeconds) stopRef.current(); // automatic stop at the configured maximum
    }, 200);
  }, [support, maxSeconds, recorderFactory]);

  const stop = useCallback(() => {
    const r = rec.current;
    if (!r) return;
    clearTimer();
    rec.current = null;
    setState("processing");
    void r.stop().then(finish);
  }, [finish]);
  stopRef.current = stop;

  // Release the microphone: PIN dialog (disabled), page hidden / screen locked, unmount.
  useEffect(() => {
    if (disabled && rec.current) cancel();
  }, [disabled, cancel]);
  useEffect(() => {
    const onHide = () => {
      if (document.visibilityState === "hidden" && rec.current) cancel("error", "interrupted");
    };
    document.addEventListener("visibilitychange", onHide);
    window.addEventListener("pagehide", onHide);
    return () => {
      document.removeEventListener("visibilitychange", onHide);
      window.removeEventListener("pagehide", onHide);
      clearTimer();
      rec.current?.cancel();
      rec.current = null;
    };
  }, [cancel]);

  const reset = useCallback(() => {
    if (!busy.current) cancel();
  }, [cancel]);

  const fail = useCallback((code: VoiceErrorCode) => {
    setState("error");
    setError(code);
  }, []);

  return { state, error, elapsed, support, start, stop, cancel: () => cancel(), reset, fail, maxSeconds };
}
