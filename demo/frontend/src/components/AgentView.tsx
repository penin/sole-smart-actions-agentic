import { useCallback, useEffect, useRef, useState } from "react";
import samples from "../data/agentSamples.json";
import { api, ApiError } from "../lib/api";
import { localiseError, UI, uiLang, type UiLang } from "../lib/i18n";
import type { AudioRecorder, RecordingSupport } from "../lib/recorder";
import { useVoiceInput, type Transcriber, type VoiceResult } from "../lib/useVoiceInput";
import type { AgentConfig, AgentMode, AgentResponse, AgentTrace, AgentTurnResult, AsrStatus, Bucket, BudgetOp, Draft, Receipt, VoiceMeta } from "../types";
import { BucketList, BucketPicker, DraftBucketDetails, fmtMoney, ReceiptBuckets, SavingsProgress } from "./Buckets";
import { BudgetPlanCard, SetupConfirmationCard, SetupReceipt } from "./Budget";
import { RetrievalModeSelector } from "./RetrievalModeSelector";
import { TechnicalPanel } from "./TechnicalPanel";
import { MicButton, VoiceStatus } from "./VoiceInput";

const MODE_LABEL: Record<AgentMode, string> = {
  PREDICTIVE_ONLY: "Predictive only (no LLM)",
  LLM_ONLY: "LLM only (no classifier hints)",
  HYBRID_ALWAYS_LLM: "Hybrid: classifier + LLM always",
  HYBRID_SELECTIVE_LLM: "Hybrid: selective LLM (fast path)",
};

type SampleGroup = { id: string; label: string; review: string; kind?: string; commands: { id: string; topic: string; text: string }[] };
export const AGENT_SAMPLE_GROUPS: SampleGroup[] = samples.groups;
export const AGENT_SAMPLES = AGENT_SAMPLE_GROUPS[0].commands;

const NONE_OF_THESE = "__none_of_these__";

type Entry =
  | { kind: "user"; text: string }
  | { kind: "assistant"; result: AgentTurnResult }
  | { kind: "receipt"; receipt: Receipt; lang: UiLang }
  | { kind: "notice"; text: string };

function Money({ v, c = "FJD" }: { v: string; c?: string }) {
  return (
    <span className="tabular-nums">
      {c} {Number(v).toLocaleString("en-FJ", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
    </span>
  );
}

function ConfirmationCard({
  draft,
  live,
  lang,
  onConfirm,
  onCancel,
}: {
  draft: Draft;
  live: boolean;
  lang: UiLang;
  onConfirm: (d: Draft) => void;
  onCancel: (d: Draft) => void;
}) {
  const t = UI[lang];
  const transfer = draft.type === "transfer";
  const internal = draft.type === "internal_transfer";
  const composite = !!draft.composite;
  // Customer-facing: names and amounts only (no draft, contact or bill identifiers); account number masked.
  const masked = draft.account_ref ? `${t.accountEnding} ${draft.account_ref.slice(-4)}` : null;
  const title = composite ? t.confirmConsolidation : internal ? t.confirmMove : transfer ? t.confirmTransfer : t.confirmBill;
  const button = composite
    ? transfer
      ? t.confirmConsolidationTransfer
      : t.confirmConsolidationPayment
    : internal
      ? t.confirmMoveButton
      : transfer
        ? t.confirmTransferButton
        : t.confirmPaymentButton;
  return (
    <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 shadow-sm" data-testid="confirmation-card" data-composite={composite ? "true" : "false"} lang={lang === "fj" ? "fj" : "en"}>
      <h3 className="text-base font-semibold text-navy-900">{title}</h3>
      {composite && draft.movements && (
        <DraftBucketDetails draft={{ ...draft, source_bucket: undefined, destination_bucket: undefined, resulting_balances: undefined, fee_savings: undefined, composite: true }} lang={lang} section="movements" />
      )}
      {!internal && <p className="mt-2 text-xs text-slate-500">{transfer ? t.sendingTo : t.paying}</p>}
      {!internal && (
        <p className="text-base font-semibold text-navy-900" data-testid="confirm-recipient">
          {draft.recipient_name}
        </p>
      )}
      {masked && <p className="text-[11px] text-slate-500">{masked}</p>}
      <DraftBucketDetails draft={draft} lang={lang} section="parties" />
      <dl className="mt-3 space-y-1 text-sm">
        <div className="flex justify-between gap-3">
          <dt className="text-slate-500">{transfer || internal ? t.transferAmount : t.paymentAmount}</dt>
          <dd data-testid="confirm-amount">
            <Money v={draft.amount} c={draft.currency} />
          </dd>
        </div>
        <div className="flex justify-between gap-3">
          <dt className="text-slate-500">{t.fee}</dt>
          <dd data-testid="confirm-fee">
            <Money v={draft.fee} c={draft.currency} />
          </dd>
        </div>
        <div className="flex justify-between gap-3 border-t border-slate-100 pt-1 font-semibold">
          <dt>{t.total}</dt>
          <dd data-testid="confirm-total">
            <Money v={draft.total} c={draft.currency} />
          </dd>
        </div>
      </dl>
      {composite && <DraftBucketDetails draft={draft} lang={lang} section="summary" />}
      {composite && <p className="mt-2 text-[11px] text-slate-600">{t.oneConfirmation}</p>}
      {live ? (
        <div className="mt-3 flex gap-2">
          <button type="button" onClick={() => onConfirm(draft)} className="flex-1 rounded-lg bg-navy-900 px-3 py-2 text-sm font-semibold text-white" data-testid="confirm-button">
            {button}
          </button>
          <button type="button" onClick={() => onCancel(draft)} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-semibold text-slate-700">
            {t.cancel}
          </button>
        </div>
      ) : (
        <p className="mt-2 text-[11px] text-slate-500">{t.inactive}</p>
      )}
      <p className="mt-2 text-[11px] text-slate-500">{t.nothingSent}</p>
    </div>
  );
}

// Last line of defence: the backend already validates and cleans every message; this never shows machine output.
const MACHINE_TEXT = /[{[]\s*"|response_type|\b[a-z]+_[a-z_]+\s*\(|\b(CON|DRF|BILL|CUST|CONV)-[A-Z0-9-]+\b|Traceback \(most recent/;
const MACHINE_FALLBACK: Record<UiLang, string> = {
  en: "Sorry, I couldn't complete that request. Please try again.",
  fj: "Vosota, e sega ni rawa niu vakacavara na nomu kerekere. Kerekere tovolea tale.",
};
export function customerText(message: string, lang: UiLang = "en"): string {
  return MACHINE_TEXT.test(message) ? MACHINE_FALLBACK[lang] : message;
}

function PinDialog({ demoPin, lang, onSubmit, onClose, error }: { demoPin: string; lang: UiLang; onSubmit: (pin: string) => void; onClose: () => void; error: string | null }) {
  const [pin, setPin] = useState("");
  const t = UI[lang];
  return (
    <div role="dialog" aria-modal="true" aria-labelledby="pin-title" className="fixed inset-0 z-50 grid place-items-center bg-navy-900/60 p-4">
      <form
        className="w-full max-w-xs rounded-2xl bg-white p-5 shadow-xl"
        onSubmit={(e) => {
          e.preventDefault();
          onSubmit(pin);
        }}
      >
        <h2 id="pin-title" className="text-base font-semibold text-navy-900">
          {t.pinTitle}
        </h2>
        <p className="mt-1 text-xs text-amber-800">
          {t.pinNote} <span className="font-mono font-semibold">{demoPin}</span>
        </p>
        <label htmlFor="sim-pin" className="mt-3 block text-xs font-medium text-slate-600">
          {t.pinLabel}
        </label>
        <input
          id="sim-pin"
          inputMode="numeric"
          autoComplete="off"
          maxLength={4}
          value={pin}
          onChange={(e) => setPin(e.target.value.replace(/\D/g, ""))}
          className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-center font-mono text-lg tracking-[0.5em]"
        />
        {error && (
          <p role="alert" className="mt-2 text-xs text-red-700">
            {error}
          </p>
        )}
        <div className="mt-4 flex gap-2">
          <button type="submit" disabled={pin.length !== 4} className="flex-1 rounded-lg bg-navy-900 px-3 py-2 text-sm font-semibold text-white disabled:opacity-50">
            {t.authorise}
          </button>
          <button type="button" onClick={onClose} className="rounded-lg border border-slate-300 px-3 py-2 text-sm">
            {t.close}
          </button>
        </div>
      </form>
    </div>
  );
}

function AssistantBubble({
  r,
  liveDraftId,
  livePlan,
  onPick,
  onPickBucket,
  onChoose,
  onConfirm,
  onCancel,
  onBudgetOp,
}: {
  r: AgentResponse;
  liveDraftId: string | null;
  livePlan: { plan_id: string; version: number } | null;
  onBudgetOp: (op: BudgetOp, label: string) => void;
  onPick: (id: string, name: string) => void;
  onPickBucket: (b: Bucket, recipient: boolean) => void;
  onChoose: (label: string) => void;
  onConfirm: (d: Draft) => void;
  onCancel: (d: Draft) => void;
}) {
  const lang = uiLang(r.language);
  const t = UI[lang];
  const tone =
    r.type === "ERROR"
      ? "bg-red-50 text-red-900"
      : r.type === "UNSUPPORTED_REQUEST" || r.type === "SUPPORT_ESCALATION"
        ? "bg-amber-50 text-amber-900"
        : r.type === "SUPPORT_ANSWER"
          ? "bg-teal-50 text-navy-900 ring-1 ring-teal-600/15"
          : "bg-slate-100 text-navy-900";
  const sup = r.data.support;
  return (
    <div className="max-w-[85%] self-start" data-testid="assistant-message" data-type={r.type} data-language={r.language}>
      <div className={`whitespace-pre-line rounded-2xl rounded-tl-sm px-4 py-2.5 text-sm ${tone}`} data-testid="assistant-text" lang={lang}>
        {customerText(r.message, lang)}
      </div>
      {sup?.sources && sup.sources.length > 0 && (
        <div className="mt-1 text-[11px] text-slate-600" data-testid="support-sources">
          <span className="font-semibold">{t.supportSources}:</span>{" "}
          {sup.sources.map((s, i) => (
            <span key={s.faq_id}>
              {i > 0 && " · "}
              {s.question}
              {s.sources
                .filter((x) => x.url || x.title)
                .slice(0, 2)
                .map((x) =>
                  x.url ? (
                    <a key={x.url} href={x.url} target="_blank" rel="noopener noreferrer" className="ml-1 text-teal-700 underline">
                      {x.title || "source"}
                    </a>
                  ) : (
                    <span key={x.title} className="ml-1 text-slate-500">
                      ({x.title})
                    </span>
                  ),
                )}
              {s.synthetic && <span className="ml-1 text-amber-700">[{t.supportSynthetic}]</span>}
            </span>
          ))}
          {sup.translation === "llm_translation_unverified" && <span className="block text-amber-700">{t.supportTranslated}</span>}
          {sup.translation === "original_untranslated" && <span className="block text-amber-700">{t.supportUntranslated}</span>}
        </div>
      )}
      {r.type === "SUPPORT_ESCALATION" && (
        <p className="mt-1 text-[11px] text-slate-600" data-testid="support-escalation">
          {t.supportHandedOver}
        </p>
      )}
      {r.data.options && r.type === "CONTACT_SELECTION_REQUIRED" && (
        <ol className="mt-2 flex flex-col gap-1.5" aria-label={t.chooseContact}>
          {r.data.options.map((o, i) => (
            <li key={o.contact_id}>
              <button type="button" onClick={() => onPick(o.contact_id, o.name)} className="w-full rounded-xl border border-teal-600 bg-white px-3 py-2 text-left text-sm text-teal-900 hover:bg-teal-50">
                <span aria-hidden className="mr-2 font-semibold text-teal-700">{o.position ?? i + 1}.</span>
                {o.name}
                {o.secondary && <span className="ml-1 text-xs text-slate-500">({o.secondary})</span>}
              </button>
            </li>
          ))}
          {r.data.options.some((o) => o.suggested) && (
            <li>
              <button type="button" onClick={() => onPick(NONE_OF_THESE, t.noneOfThese)} className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-left text-sm text-slate-700 hover:bg-slate-50" data-testid="none-of-these">
                {t.noneOfThese}
              </button>
            </li>
          )}
        </ol>
      )}
      {r.data.choices && (
        <div className="mt-2 flex flex-wrap gap-2" aria-label={t.chooseOption}>
          {r.data.choices.map((c) => (
            <button key={c.label} type="button" onClick={() => onChoose(c.label)} className="rounded-full border border-teal-600 bg-white px-3 py-1 text-sm text-teal-800 hover:bg-teal-50">
              {c.label}
            </button>
          ))}
        </div>
      )}
      {r.data.bucket_options && r.type === "BUCKET_SELECTION_REQUIRED" && (
        <BucketPicker options={r.data.bucket_options} ineligible={r.data.bucket_selection?.ineligible ?? []} lang={lang} onPick={(b) => onPickBucket(b, false)} />
      )}
      {r.data.recipient_bucket_options && r.type === "RECIPIENT_BUCKET_SELECTION_REQUIRED" && (
        <BucketPicker options={r.data.recipient_bucket_options} lang={lang} recipient onPick={(b) => onPickBucket(b, true)} />
      )}
      {r.data.buckets && <BucketList buckets={r.data.buckets} totals={r.data.bucket_totals} lang={lang} />}
      {r.data.savings && <SavingsProgress rows={r.data.savings.savings_buckets} lang={lang} />}
      {r.data.funding && (
        <dl className="mt-2 grid grid-cols-3 gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs" data-testid="insufficient-funds">
          <div>
            <dt className="text-slate-600">{t.needed}</dt>
            <dd className="font-semibold tabular-nums">{fmtMoney(r.data.funding.required)}</dd>
          </div>
          <div>
            <dt className="text-slate-600">{t.eligibleFunds}</dt>
            <dd className="font-semibold tabular-nums">{fmtMoney(r.data.funding.eligible)}</dd>
          </div>
          <div>
            <dt className="text-slate-600">{t.shortfall}</dt>
            <dd className="font-semibold tabular-nums">{fmtMoney(r.data.funding.shortfall)}</dd>
          </div>
        </dl>
      )}
      {r.data.budget && r.type === "BUDGET_PLAN_PREVIEW" && (
        <BudgetPlanCard
          key={`${r.data.budget.plan_id}-${r.data.budget.version}`}
          plan={r.data.budget}
          live={!!livePlan && livePlan.plan_id === r.data.budget.plan_id && livePlan.version === r.data.budget.version}
          lang={lang}
          problem={r.data.budget_problem}
          onOp={(op, label) => r.data.budget && onBudgetOp({ ...op, plan_id: r.data.budget.plan_id, version: r.data.budget.version }, label)}
        />
      )}
      {r.data.similar_buckets && r.data.similar_buckets.length > 0 && <BucketList buckets={r.data.similar_buckets} lang={lang} />}
      {r.data.draft && r.type.startsWith("NAVIGATE_TO_") && r.data.draft.type === "bucket_setup" && (
        <SetupConfirmationCard draft={r.data.draft} live={r.data.draft.draft_id === liveDraftId} lang={lang} onConfirm={onConfirm} onCancel={onCancel} />
      )}
      {r.data.draft && r.type.startsWith("NAVIGATE_TO_") && r.data.draft.type !== "bucket_setup" && (
        <ConfirmationCard draft={r.data.draft} live={r.data.draft.draft_id === liveDraftId} lang={lang} onConfirm={onConfirm} onCancel={onCancel} />
      )}
      {r.data.balance && (
        <div className="mt-2 rounded-xl border border-teal-200 bg-teal-50 px-4 py-3" data-testid="balance-card">
          <p className="eyebrow">{t.availableBalance}</p>
          <p className="text-2xl font-semibold text-navy-900">
            <Money v={r.data.balance.available_balance} c={r.data.balance.currency} />
          </p>
          <p className="text-[11px] text-slate-500">
            {t.wallet} {r.data.balance.wallet_balance} · {t.holds} {r.data.balance.pending_holds} · {t.asOf} {r.data.balance.as_of}
          </p>
          {r.data.balance.unrestricted_funds !== undefined && (
            <p className="mt-1 text-[11px] text-slate-700" data-testid="balance-breakdown">
              {t.unrestricted} {r.data.balance.unrestricted_funds} · {t.lockedSavings} {r.data.balance.locked_savings} · {t.investments} {r.data.balance.restricted_investments}
            </p>
          )}
        </div>
      )}
      {r.data.transactions && (
        <ul className="mt-2 divide-y divide-slate-100 rounded-xl border border-slate-200 bg-white text-xs" data-testid="transaction-list">
          {r.data.transactions.transactions.map((t) => (
            <li key={t.transaction_id} className="flex justify-between gap-3 px-3 py-1.5">
              <span className="min-w-0 truncate">
                <span className="text-slate-500">{t.date}</span> {t.description}
              </span>
              <span className={`shrink-0 tabular-nums ${t.direction === "credit" ? "text-teal-700" : "text-navy-900"}`}>
                {t.direction === "credit" ? "+" : "−"}
                {t.amount}
              </span>
            </li>
          ))}
        </ul>
      )}
      {r.screen && <p className="mt-1 text-[11px] text-slate-500">Navigation: {r.screen} screen (Assignment 1 behaviour)</p>}
    </div>
  );
}

// Test seams for voice input (the defaults use the real microphone and the Sole backend).
export interface VoiceTestHooks {
  transcriber?: Transcriber;
  recordingSupport?: RecordingSupport;
  recorderFactory?: (s: RecordingSupport) => AudioRecorder;
}

export function AgentView({ voiceHooks = {} }: { voiceHooks?: VoiceTestHooks } = {}) {
  const [config, setConfig] = useState<AgentConfig | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [customer, setCustomer] = useState("CUST-001");
  const [token, setToken] = useState<string | null>(null);
  const [mode, setMode] = useState<AgentMode>("HYBRID_ALWAYS_LLM");
  const [entries, setEntries] = useState<Entry[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [liveDraftId, setLiveDraftId] = useState<string | null>(null);
  const [livePlan, setLivePlan] = useState<{ plan_id: string; version: number } | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [showTech, setShowTech] = useState(true);
  const [trace, setTrace] = useState<AgentTrace | null>(null);
  const [pinFor, setPinFor] = useState<Draft | null>(null);
  const [pinError, setPinError] = useState<string | null>(null);
  const [lang, setLang] = useState<UiLang>("en"); // conversation language: follows the latest assistant reply
  const [sampleGroup, setSampleGroup] = useState(AGENT_SAMPLE_GROUPS[0].id);
  // ---------------------------------------------------------------- voice input (self-hosted faster-whisper speech recognition)
  // The recording is transcribed by Sole's own ASR service; the text only fills the textbox (editable). Nothing is
  // submitted automatically, and recording stops while the PIN dialog is open.
  const [asr, setAsr] = useState<AsrStatus | null>(null);
  const [speechLang, setSpeechLang] = useState("en");
  const [voiceMeta, setVoiceMeta] = useState<VoiceMeta | null>(null);
  const [pending, setPending] = useState<VoiceResult | null>(null);
  const [redacted, setRedacted] = useState(false);
  const inputRef = useRef(input);
  inputRef.current = input;
  const tokenRef = useRef(token);
  tokenRef.current = token;
  const transcriber: Transcriber = useCallback(
    (audio, mime, l, capture) => {
      if (voiceHooks.transcriber) return voiceHooks.transcriber(audio, mime, l, capture);
      if (!tokenRef.current) return Promise.reject(new ApiError("Not signed in", 401));
      return api.asrTranscribe(tokenRef.current, audio, mime, l, capture);
    },
    [voiceHooks.transcriber],
  );
  const onVoiceResult = useCallback((r: VoiceResult) => {
    setRedacted(r.redacted);
    if (inputRef.current.trim()) {
      setPending(r); // never silently overwrite what the customer typed: ask first
    } else {
      setInput(r.text);
      setVoiceMeta(r.meta);
    }
  }, []);
  const voice = useVoiceInput({
    transcribe: transcriber,
    onResult: onVoiceResult,
    maxSeconds: asr?.max_audio_seconds ?? 20,
    lang: speechLang || null,
    disabled: pinFor !== null,
    support: voiceHooks.recordingSupport,
    recorderFactory: voiceHooks.recorderFactory,
  });
  const voiceAvailable = voice.support.supported && !!asr?.enabled;
  // Whisper language modes offered by the service: "en" (default) and "auto" (detection; experimental for iTaukei and
  // mixed speech, which Whisper does not officially support). No Fijian language code exists, so none is offered.
  const languageModes = asr?.service?.language_modes ?? [];
  const resetVoice = voice.reset;
  useEffect(() => {
    resetVoice(); // switching customer stops any recording
    setPending(null);
    setVoiceMeta(null);
  }, [customer, resetVoice]);
  useEffect(() => {
    api
      .asrStatus()
      .then(setAsr)
      .catch(() => setAsr(null));
  }, []);
  const startVoice = async () => {
    setRedacted(false);
    setPending(null);
    let st = asr;
    if (!st?.ready) {
      try {
        st = await api.asrStatus(); // the ASR service may have finished loading since the page opened
        setAsr(st);
      } catch {
        st = null;
      }
    }
    if (voice.support.supported && (!st || !st.enabled || !st.ready)) return voice.fail("asr-unavailable");
    void voice.start();
  };
  const choosePending = (c: "replace" | "append" | "discard") => {
    if (pending && c !== "discard") {
      setInput(c === "replace" ? pending.text : `${inputRef.current.trimEnd()} ${pending.text}`);
      setVoiceMeta(pending.meta);
    }
    setPending(null);
  };
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api
      .agentConfig()
      .then((c) => {
        setConfig(c);
        setMode(c.default_mode);
      })
      .catch((e: unknown) => setError(e instanceof ApiError ? e.message : "Agent unavailable"));
  }, []);

  useEffect(() => {
    setToken(null);
    api
      .agentSignIn(customer)
      .then((s) => setToken(s.session_token))
      .catch((e: unknown) => setError(e instanceof ApiError ? e.message : "Sign-in failed"));
    setEntries([]);
    setConversationId(null);
    setLiveDraftId(null);
    setLivePlan(null);
    setTrace(null);
    setLang("en");
  }, [customer]);

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ block: "nearest" });
  }, [entries]);

  const send = useCallback(
    async (text: string, selected?: { id: string; name: string; kind?: "contact" | "bucket" | "recipient_bucket" | "budget_op"; op?: BudgetOp }) => {
      if (!token || !text.trim()) return;
      voice.reset(); // a recording in progress is discarded; only the submitted text is used
      const meta = selected ? null : voiceMeta;
      setVoiceMeta(null);
      setPending(null);
      setBusy(true);
      setError(null);
      setEntries((e) => [...e, { kind: "user", text }]);
      setInput("");
      try {
        const r = await api.agentMessage(token, {
          text,
          conversation_id: conversationId,
          mode,
          selected_contact_id: selected && (selected.kind ?? "contact") === "contact" && selected.id !== NONE_OF_THESE ? selected.id : null,
          selected_bucket_id: selected?.kind === "bucket" ? selected.id : null,
          selected_recipient_bucket_id: selected?.kind === "recipient_bucket" ? selected.id : null,
          budget_op: selected?.kind === "budget_op" ? selected.op ?? null : null,
          none_of_these: selected?.id === NONE_OF_THESE || undefined,
          input_meta: meta ? { ...meta, edited: (meta.raw_transcript ?? "").trim() !== text.trim() } : null,
        });
        setConversationId(r.conversation_id);
        setTrace(r.trace);
        setLang(uiLang(r.response.language));
        const d = r.response.data.draft;
        if (d) setLiveDraftId(d.draft_id);
        else if (r.conversation_state && !("draft" in r.conversation_state)) setLiveDraftId(null);
        const b = r.response.data.budget;
        if (b) setLivePlan({ plan_id: b.plan_id, version: b.version });
        else if (r.conversation_state && !("budget_plan" in r.conversation_state)) setLivePlan(null);
        setEntries((e) => [...e, { kind: "assistant", result: r }]);
      } catch (e) {
        setError(e instanceof ApiError ? e.message : "The assistant did not answer");
      } finally {
        setBusy(false);
      }
    },
    [token, conversationId, mode, voice.reset, voiceMeta],
  );

  const confirm = async (d: Draft) => {
    if (!token) return;
    try {
      await api.agentConfirm(token, d.draft_id, d.version, d.plan_hash);
      if (d.type === "bucket_setup" && d.requires_pin === false) {
        // empty bucket creation: no money moves, confirmation only (prototype policy, enforced by the backend)
        const receipt = await api.agentExecute(token, d.draft_id, conversationId);
        setLiveDraftId(null);
        setEntries((e) => [...e, { kind: "receipt", receipt, lang }]);
        return;
      }
      setPinError(null);
      setPinFor(d);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not confirm");
    }
  };

  const authorize = async (pin: string) => {
    if (!token || !pinFor) return;
    try {
      const receipt = await api.agentAuthorize(token, pinFor.draft_id, pin, conversationId);
      setPinFor(null);
      setLiveDraftId(null);
      setEntries((e) => [...e, { kind: "receipt", receipt, lang }]);
    } catch (e) {
      setPinError(e instanceof ApiError ? localiseError(lang, e.code, e.message) : "Authorisation failed");
    }
  };

  const cancel = async (d: Draft) => {
    if (!token) return;
    try {
      await api.agentCancel(token, d.draft_id, conversationId);
      setLiveDraftId(null);
      setEntries((e) => [...e, { kind: "notice", text: UI[lang].cancelled }]);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not cancel");
    }
  };

  const reset = async () => {
    await api.agentReset();
    setEntries([]);
    setConversationId(null);
    setLiveDraftId(null);
    setLivePlan(null);
    setTrace(null);
    setLang("en");
    if (config) {
      const s = await api.agentSignIn(customer);
      setToken(s.session_token);
    }
  };

  const demoPin = config?.customers.find((c) => c.customer_id === customer)?.simulated_demo_pin ?? "";
  const provider = config?.provider;

  return (
    <div className={`flex flex-col gap-6 ${showTech ? "lg:grid lg:grid-cols-12 lg:items-start" : ""}`}>
      <div className={`flex min-w-0 flex-col gap-4 ${showTech ? "lg:col-span-7" : ""}`}>
        <section className="card p-4 sm:p-5" aria-label="Agent controls">
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="agent-customer" className="eyebrow">
                Signed-in customer (simulated)
              </label>
              <select id="agent-customer" value={customer} onChange={(e) => setCustomer(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm">
                {(config?.customers ?? [{ customer_id: "CUST-001", name: "Litia Naivalu", simulated_demo_pin: "" }]).map((c) => (
                  <option key={c.customer_id} value={c.customer_id}>
                    {c.name} ({c.customer_id})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="agent-mode" className="eyebrow">
                Execution mode
              </label>
              <select id="agent-mode" value={mode} onChange={(e) => setMode(e.target.value as AgentMode)} className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm">
                {(config?.modes ?? (Object.keys(MODE_LABEL) as AgentMode[])).map((m) => (
                  <option key={m} value={m}>
                    {MODE_LABEL[m]}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
            <span className={`rounded-full px-2.5 py-1 font-medium ring-1 ${provider?.mock ? "bg-amber-50 text-amber-800 ring-amber-600/30" : "bg-teal-50 text-teal-800 ring-teal-600/25"}`} data-testid="provider-badge">
              {config?.provider_error
                ? `LLM provider not configured: ${config.provider_error}`
                : provider
                  ? `${provider.provider} / ${provider.model}${provider.mock ? " (mock: scripted, not an LLM)" : ""}`
                  : "provider loading…"}
            </span>
            <span className="text-slate-500">Mock Sole backend · synthetic data · today {config?.business_date}</span>
            <span className="flex-1" />
            <button type="button" onClick={() => { setEntries([]); setConversationId(null); setLiveDraftId(null); setLivePlan(null); setTrace(null); setLang("en"); }} className="rounded-lg border border-slate-300 px-2.5 py-1 font-medium">
              New conversation
            </button>
            <button type="button" onClick={() => void reset()} className="rounded-lg border border-slate-300 px-2.5 py-1 font-medium">
              Reset demo data
            </button>
            <button type="button" aria-pressed={showTech} onClick={() => setShowTech((s) => !s)} className="rounded-lg border border-slate-300 px-2.5 py-1 font-medium">
              {showTech ? "Hide" : "Show"} technical panel
            </button>
          </div>
        </section>

        <section aria-labelledby="chat-title" className="card flex flex-col p-4 sm:p-5">
          <h2 id="chat-title" className="card-title text-lg">
            Sole Assistant
          </h2>
          <div className="mt-3 flex min-h-[16rem] flex-col gap-3 overflow-y-auto" aria-live="polite" data-testid="chat-log">
            {entries.length === 0 && (
              <p className="text-sm text-slate-500">Ask about your buckets, balance, transactions or bills, send money to a saved contact, move money between buckets, or ask how something in Sole works.</p>
            )}
            {entries.map((e, i) =>
              e.kind === "user" ? (
                <div key={i} className="max-w-[80%] self-end rounded-2xl rounded-tr-sm bg-navy-900 px-4 py-2.5 text-sm text-white" data-testid="user-message">
                  {e.text}
                </div>
              ) : e.kind === "assistant" ? (
                <div key={i} className="flex flex-col" onClick={() => setTrace(e.result.trace)}>
                  <AssistantBubble
                    r={e.result.response}
                    liveDraftId={liveDraftId}
                    onPick={(id, name) => void send(name, { id, name })}
                    onPickBucket={(b, recipient) => void send(b.name, { id: b.bucket_id, name: b.name, kind: recipient ? "recipient_bucket" : "bucket" })}
                    onChoose={(label) => void send(label)}
                    onConfirm={(d) => void confirm(d)}
                    onCancel={(d) => void cancel(d)}
                    livePlan={livePlan}
                    onBudgetOp={(op, label) => void send(label, { id: op.plan_id, name: label, kind: "budget_op", op })}
                  />
                </div>
              ) : e.kind === "receipt" ? (
                <div key={i} className="max-w-[85%] self-start rounded-xl border border-teal-300 bg-teal-50 p-4 text-sm" data-testid="receipt" lang={e.lang}>
                  <p className="eyebrow">
                    {UI[e.lang].receipt}
                    {e.receipt.duplicate_request ? ` · ${UI[e.lang].duplicate}` : ""}
                  </p>
                  {e.receipt.type === "bucket_setup" ? (
                    <SetupReceipt receipt={e.receipt} lang={e.lang} />
                  ) : (
                    <>
                      {/* heading: the amount the recipient receives; the fee and the total debit are shown separately */}
                      <p className="mt-1 font-semibold text-navy-900" data-testid="receipt-heading">
                        <Money v={e.receipt.amount} c={e.receipt.currency} />{" "}
                        {e.receipt.type === "transfer" ? UI[e.lang].sentTo : e.receipt.type === "internal_transfer" ? UI[e.lang].movedTo : UI[e.lang].paidTo}{" "}
                        {e.receipt.recipient_name}
                      </p>
                      <p className="text-xs text-slate-600" data-testid="receipt-fee-line">
                        {UI[e.lang].fee} {fmtMoney(e.receipt.fee, e.receipt.currency)} · {UI[e.lang].totalDebitLabel} {fmtMoney(e.receipt.total, e.receipt.currency)} · {e.receipt.receipt_id} · {UI[e.lang].newBalance}{" "}
                        {e.receipt.new_available_balance}
                      </p>
                      {e.receipt.composite && e.receipt.total_wallet_deduction && (
                        <p className="text-xs text-slate-600">
                          {UI[e.lang].walletDeduction}: {e.receipt.total_wallet_deduction}
                        </p>
                      )}
                      <ReceiptBuckets receipt={e.receipt} lang={e.lang} />
                    </>
                  )}
                </div>
              ) : (
                <p key={i} className="self-center text-xs text-slate-500">
                  {e.text}
                </p>
              ),
            )}
            {busy && <p className="self-start text-xs text-slate-500">Thinking…</p>}
            <div ref={endRef} />
          </div>
          {error && (
            <p role="alert" className="mt-3 rounded-lg bg-red-50 p-2 text-sm text-red-800">
              {error}
            </p>
          )}
          <form
            className="mt-3 flex gap-2"
            onSubmit={(ev) => {
              ev.preventDefault();
              void send(input);
            }}
          >
            <label htmlFor="agent-input" className="sr-only">
              Message to the assistant
            </label>
            <input id="agent-input" value={input} maxLength={500} onChange={(e) => setInput(e.target.value)} placeholder="e.g. Send $50 to Mere" className="min-w-0 flex-1 rounded-xl border border-slate-300 px-4 py-2.5 text-sm" />
            <MicButton state={voice.state} available={voiceAvailable} disabled={busy || !token || pinFor !== null} lang={lang} onStart={() => void startVoice()} onStop={voice.stop} />
            <button type="submit" disabled={busy || !token || !input.trim()} className="rounded-xl bg-navy-900 px-5 py-2.5 text-sm font-semibold text-white disabled:opacity-60">
              Send
            </button>
          </form>
          <VoiceStatus
            state={voice.state}
            error={voice.error}
            elapsed={voice.elapsed}
            maxSeconds={voice.maxSeconds}
            redacted={redacted}
            pendingChoice={pending !== null}
            lang={lang}
            languages={
              languageModes.length > 1
                ? languageModes.map((c) => ({ code: c, label: c === "auto" ? UI[lang].voiceLangAuto : c === "en" ? UI[lang].voiceLangEnglish : c }))
                : []
            }
            speechLang={speechLang}
            onSpeechLang={setSpeechLang}
            onCancel={voice.cancel}
            onChoice={choosePending}
          />
          <div className="mt-3 flex flex-wrap gap-1.5" role="tablist" aria-label="Sample command languages">
            {AGENT_SAMPLE_GROUPS.map((g) => (
              <button
                key={g.id}
                type="button"
                role="tab"
                aria-selected={sampleGroup === g.id}
                onClick={() => setSampleGroup(g.id)}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium ${
                  sampleGroup === g.id
                    ? g.kind === "support"
                      ? "bg-teal-700 text-white"
                      : "bg-navy-900 text-white"
                    : g.kind === "support"
                      ? "border border-teal-600 text-teal-800"
                      : "border border-slate-300 text-slate-700"
                }`}
              >
                {g.label}
              </button>
            ))}
          </div>
          {(() => {
            const g = AGENT_SAMPLE_GROUPS.find((x) => x.id === sampleGroup) ?? AGENT_SAMPLE_GROUPS[0];
            return (
              <>
                {g.kind === "support" && (
                  <p className="mt-2 text-[11px] text-teal-800" data-testid="support-samples-note">
                    Customer support questions: answered from Sole's FAQ knowledge base with sources. Asking how to do something never moves money.
                  </p>
                )}
                <div className="mt-2 flex flex-wrap gap-1.5" aria-label={g.kind === "support" ? "Sample support questions" : "Sample commands"} role="tabpanel">
                  {g.commands.map((s) => (
                    <button
                      key={`${g.id}-${s.id}`}
                      type="button"
                      title={s.topic}
                      disabled={busy || !token}
                      onClick={() => void send(s.text)}
                      className={`rounded-full px-3 py-1 text-xs disabled:opacity-60 ${
                        g.kind === "support" ? "border border-teal-600/40 bg-white text-teal-900 hover:bg-teal-50" : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                      }`}
                    >
                      <span className="font-semibold text-slate-500">{s.id}</span> {s.text}
                    </button>
                  ))}
                </div>
                {g.review === "pending" && <p className="mt-1 text-[11px] text-amber-700">iTaukei wording pending fluent-speaker review.</p>}
              </>
            );
          })()}
          <p className="mt-2 text-[11px] text-slate-500">
            Prototype: synthetic data and a mock Sole backend. Payments need the confirmation screen and a simulated PIN; the assistant can only prepare drafts.
          </p>
        </section>
      </div>
      {showTech && config?.debug_visible !== false && (
        <aside className="min-w-0 lg:sticky lg:top-6 lg:col-span-5">
          {config?.support?.available && config.support.admin_enabled && config.support.retrieval_mode && (
            <RetrievalModeSelector initial={config.support.retrieval_mode} available={config.support.available_retrieval_modes ?? ["tfidf"]} />
          )}
          <TechnicalPanel trace={trace} />
        </aside>
      )}
      {pinFor && <PinDialog demoPin={demoPin} lang={lang} error={pinError} onSubmit={(p) => void authorize(p)} onClose={() => setPinFor(null)} />}
    </div>
  );
}
