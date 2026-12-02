import type { UiLang } from "../lib/i18n";
import { UI } from "../lib/i18n";
import type { VoiceErrorCode, VoiceState } from "../lib/useVoiceInput";

type Strings = (typeof UI)["en"];
const ERROR_KEY: Record<VoiceErrorCode, keyof Strings> = {
  "not-supported": "voiceErr_notSupported",
  "insecure-context": "voiceErr_insecure",
  "permission-denied": "voiceErr_permission",
  "no-microphone": "voiceErr_noMic",
  "capture-failed": "voiceErr_capture",
  interrupted: "voiceErr_interrupted",
  "no-speech": "voiceErr_noSpeech",
  "asr-unavailable": "voiceErr_unavailable",
  "asr-timeout": "voiceErr_timeout",
  "asr-busy": "voiceErr_busy",
  "audio-rejected": "voiceErr_rejected",
  unknown: "voiceErr_unknown",
};

function MicIcon() {
  return (
    <svg aria-hidden viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="3" width="6" height="11" rx="3" />
      <path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
    </svg>
  );
}

function StopIcon() {
  return (
    <svg aria-hidden viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor">
      <rect x="6" y="6" width="12" height="12" rx="2" />
    </svg>
  );
}

function Spinner() {
  return <span aria-hidden className="h-4 w-4 animate-spin rounded-full border-2 border-slate-300 border-t-navy-900" />;
}

export function MicButton({
  state,
  available,
  disabled,
  lang,
  onStart,
  onStop,
}: {
  state: VoiceState;
  available: boolean;
  disabled: boolean;
  lang: UiLang;
  onStart: () => void;
  onStop: () => void;
}) {
  const t = UI[lang];
  const recording = state === "recording";
  const processing = state === "processing";
  const style = recording
    ? "border-red-600 bg-red-600 text-white ring-4 ring-red-200"
    : processing
      ? "border-slate-300 bg-slate-50 text-navy-900"
      : state === "error" || !available
        ? "border-amber-500 bg-white text-amber-700"
        : "border-slate-300 bg-white text-navy-900 hover:bg-slate-50";
  return (
    <button
      type="button"
      onClick={recording ? onStop : onStart}
      disabled={disabled || processing}
      aria-pressed={recording}
      aria-busy={processing}
      aria-label={recording ? t.micStop : t.micStart}
      title={recording ? t.micStop : t.micStart}
      data-testid="mic-button"
      data-state={available ? state : "unavailable"}
      className={`grid h-[42px] w-[42px] shrink-0 place-items-center rounded-xl border transition disabled:opacity-60 ${style}`}
    >
      {recording ? <StopIcon /> : processing ? <Spinner /> : <MicIcon />}
    </button>
  );
}

const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export function VoiceStatus({
  state,
  error,
  elapsed,
  maxSeconds,
  redacted,
  pendingChoice,
  lang,
  languages,
  speechLang,
  onSpeechLang,
  onCancel,
  onChoice,
}: {
  state: VoiceState;
  error: VoiceErrorCode | null;
  elapsed: number;
  maxSeconds: number;
  redacted: boolean;
  pendingChoice: boolean;
  lang: UiLang;
  languages: { code: string; label: string }[]; // empty = the service offers one language mode only: no selector
  speechLang: string;
  onSpeechLang: (code: string) => void;
  onCancel: () => void;
  onChoice: (c: "replace" | "append" | "discard") => void;
}) {
  const t = UI[lang];
  return (
    <div className="mt-2 flex flex-col gap-1 text-[11px]" data-testid="voice-status-row">
      {state === "recording" && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg bg-red-50 px-2 py-1 text-red-800" role="status" aria-live="polite">
          <span aria-hidden className="h-2 w-2 animate-pulse rounded-full bg-red-600" />
          <span className="font-semibold tabular-nums" data-testid="voice-timer">
            {fmt(elapsed)} / {fmt(maxSeconds)}
          </span>
          <span>{t.voiceRecording}</span>
          <span className="text-red-700/80">{t.voiceAutoStop.replace("{max}", String(maxSeconds))}</span>
          <button type="button" onClick={onCancel} className="ml-auto rounded border border-red-300 bg-white px-2 py-0.5 font-medium text-red-800" data-testid="voice-cancel">
            {t.voiceCancel}
          </button>
        </div>
      )}
      {state === "processing" && (
        <span role="status" aria-live="polite" className="flex items-center gap-1.5 text-slate-600" data-testid="voice-status">
          <Spinner /> {t.voiceProcessing}
        </span>
      )}
      {state === "complete" && !pendingChoice && (
        <span role="status" aria-live="polite" className="text-slate-600" data-testid="voice-status">
          {t.voiceComplete}
        </span>
      )}
      {pendingChoice && (
        <div role="group" aria-label={t.voiceReplaceQuestion} className="flex flex-wrap items-center gap-1.5 rounded-lg bg-slate-50 px-2 py-1 text-slate-700" data-testid="voice-choice">
          <span>{t.voiceReplaceQuestion}</span>
          <button type="button" onClick={() => onChoice("replace")} className="rounded border border-slate-300 bg-white px-2 py-0.5">
            {t.voiceReplace}
          </button>
          <button type="button" onClick={() => onChoice("append")} className="rounded border border-slate-300 bg-white px-2 py-0.5">
            {t.voiceAppend}
          </button>
          <button type="button" onClick={() => onChoice("discard")} className="rounded border border-slate-300 bg-white px-2 py-0.5">
            {t.voiceDiscard}
          </button>
        </div>
      )}
      {state === "error" && error && (
        <span role="alert" className="text-amber-800" data-testid="voice-status">
          {t[ERROR_KEY[error]]}
        </span>
      )}
      {redacted && (
        <span role="alert" className="text-red-700" data-testid="voice-redacted">
          {t.voicePinWarning}
        </span>
      )}
      <div className="flex flex-wrap items-center gap-x-3 text-slate-400">
        {languages.length > 0 && (
          <label className="flex items-center gap-1 text-slate-500">
            {t.voiceLanguage}
            <select value={speechLang} onChange={(e) => onSpeechLang(e.target.value)} disabled={state === "recording" || state === "processing"} className="rounded border border-slate-300 bg-white px-1 py-0.5 text-[11px] text-slate-700">
              {languages.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.label}
                </option>
              ))}
            </select>
          </label>
        )}
        {(state === "recording" || state === "processing") && <span>{t.voicePrivacy}</span>}
      </div>
    </div>
  );
}
