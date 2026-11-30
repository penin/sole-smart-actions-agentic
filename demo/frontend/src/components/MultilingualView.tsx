import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import samples from "../data/multilingualSamples.json";
import { api, ApiError } from "../lib/api";
import { intentLabel, pct, thresholdPct } from "../lib/format";
import { regate, SOMETHING_ELSE, type GateResult, type Thresholds } from "../lib/gate";
import type {
  InputLanguage,
  MultilingualConfig,
  MultilingualModel,
  RouteCompareEntry,
  RoutingAction,
  UnifiedPrediction,
} from "../types";
import { CommandInput } from "./CommandInput";

interface SampleCmd {
  text: string;
  source: string;
}
interface SampleCat {
  id: string;
  label: string;
  language: string | null;
  commands: SampleCmd[];
}
const CATEGORIES = samples.categories as SampleCat[];

const LANGUAGE_OPTIONS: { id: InputLanguage; label: string }[] = [
  { id: "auto", label: "Auto-detect" },
  { id: "en", label: "English" },
  { id: "fj", label: "Fijian" },
  { id: "mixed", label: "Mixed" },
];
const RESPONSE_LABEL: Record<string, string> = { en: "English", fj: "Fijian (iTaukei)" };
const INPUT_LABEL: Record<string, string> = {
  en: "English",
  fj: "Fijian",
  mixed: "Mixed Fijian-English",
  undetermined: "Undetermined",
};
const ROUTE_LABEL: Record<string, string> = { english: "English only", fijian_present: "Fijian present", uncertain: "Uncertain" };

const ACTION_STYLE: Record<RoutingAction, { label: string; cls: string }> = {
  ACCEPT_INTENT: { label: "✓ Open the workflow", cls: "bg-teal-50 text-teal-800 ring-teal-600/25" },
  SHOW_MENU: { label: "☰ Show a menu: top 3 + something else", cls: "bg-sky-50 text-sky-800 ring-sky-600/25" },
  ASK_TO_REPHRASE_OR_HELP: { label: "? Not understood: ask to rephrase or offer help", cls: "bg-amber-50 text-amber-800 ring-amber-600/30" },
  CLARIFY_LANGUAGE: { label: "🌐 Language unclear: ask English or iTaukei", cls: "bg-violet-50 text-violet-800 ring-violet-600/25" },
};

function ActionBadge({ action }: { action: RoutingAction }) {
  const s = ACTION_STYLE[action];
  return (
    <span data-testid="routing-action" className={`inline-flex rounded-full px-2.5 py-1 text-xs font-semibold ring-1 ${s.cls}`}>
      {s.label}
    </span>
  );
}

function Slider({ id, label, value, onChange, hint }: { id: string; label: string; value: number; onChange: (v: number) => void; hint?: string }) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <label htmlFor={id} className="font-medium text-slate-700">
          {label}
        </label>
        <output htmlFor={id} className="font-semibold tabular-nums text-navy-900">
          {thresholdPct(value)}
        </output>
      </div>
      <input id={id} type="range" min={0} max={1} step={0.001} value={value} onChange={(e) => onChange(Number(e.target.value))} className="mt-1 w-full accent-teal-700" />
      {hint && <p className="text-[11px] text-slate-500">{hint}</p>}
    </div>
  );
}

function Stat({ label, children, testid }: { label: string; children: React.ReactNode; testid?: string }) {
  return (
    <div className="min-w-0">
      <p className="eyebrow">{label}</p>
      <div className="mt-0.5 text-sm text-navy-900" data-testid={testid}>
        {children}
      </div>
    </div>
  );
}

function ResultCard({ r, gate, onChooseLanguage }: { r: UnifiedPrediction; gate: GateResult; onChooseLanguage: (l: InputLanguage) => void }) {
  const calibrated = r.confidence_type === "calibrated";
  return (
    <section aria-labelledby="ml-result-title" className="card p-5 sm:p-6" data-testid="ml-result">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 id="ml-result-title" className="card-title text-lg">
            Routing Result
          </h2>
          <p className="mt-0.5 truncate text-xs text-slate-500">“{r.original_input}”</p>
        </div>
        <ActionBadge action={gate.action} />
      </div>

      <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Input language" testid="input-language">
          <span className="font-semibold">{INPUT_LABEL[r.input_language] ?? r.input_language}</span>
          <span className="block text-[11px] text-slate-500">
            {r.input_language_source === "manual" ? "selected manually" : r.input_language_source === "preferred_language" ? "from the preferred language" : "detected automatically"}
          </span>
        </Stat>
        <Stat label="Language route" testid="language-route">
          <span className="font-semibold">{ROUTE_LABEL[r.language_route]}</span>
          <span className="block text-[11px] text-slate-500">detection confidence: n/a (rule-based)</span>
        </Stat>
        <Stat label="Classifier" testid="classifier">
          <span className="font-semibold">{r.model_name ?? "None (no model run)"}</span>
          <span className="block text-[11px] text-slate-500">
            {r.model_selection === "default_for_language" ? "default for this language" : r.model_selection === "manual_override" ? "manual override (benchmarking)" : "waiting for the language"}
          </span>
        </Stat>
        <Stat label="Response language" testid="response-language">
          <span className="font-semibold">{r.response_language ? RESPONSE_LABEL[r.response_language] : "Ask the customer"}</span>
          <span className="block text-[11px] text-slate-500">{r.language_switch_applied ? "clear language switch: follows the new language" : r.language_switch_detected ? "short reply: kept from the preferred language" : "metadata only (no reply generated yet)"}</span>
        </Stat>
      </div>

      <p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600" data-testid="language-evidence">
        <span className="font-semibold">Language evidence:</span> {r.language_detection.reason}
      </p>

      {r.routing_action === "CLARIFY_LANGUAGE" ? (
        <div className="mt-4 rounded-xl border border-violet-200 bg-violet-50/60 p-4">
          <p className="text-sm text-violet-900">
            Not enough words to tell the language, and no conversation language is known. No classifier was run. In the app,
            the customer would be asked which language to use:
          </p>
          <div className="mt-3 flex flex-wrap gap-2">
            <button type="button" className="rounded-lg bg-navy-900 px-3 py-1.5 text-sm font-semibold text-white" onClick={() => onChooseLanguage("en")}>
              English
            </button>
            <button type="button" className="rounded-lg bg-navy-900 px-3 py-1.5 text-sm font-semibold text-white" onClick={() => onChooseLanguage("fj")}>
              iTaukei (Fijian)
            </button>
          </div>
        </div>
      ) : (
        <div className="mt-4 grid gap-5 md:grid-cols-2">
          <div>
            <p className="eyebrow">Predicted intent</p>
            <p className="font-mono text-base font-semibold break-all text-navy-900" data-testid="ml-intent">
              {gate.intent ?? "— (no intent chosen)"}
            </p>
            <p className="mt-1 text-3xl font-semibold tabular-nums text-navy-900" data-testid="ml-confidence">
              {pct(r.confidence)}
            </p>
            <p className="text-xs text-slate-500" data-testid="confidence-type">
              {calibrated ? (
                <>
                  calibrated confidence (temperature {r.gate.temperature?.toFixed(2)}) · uncalibrated {pct(r.uncalibrated_confidence)}
                </>
              ) : (
                <>uncalibrated model probability (Assignment 1 model)</>
              )}
            </p>
            <p className="mt-3 text-xs text-slate-600">
              <span className="font-semibold">Gate:</span>{" "}
              {r.gate.type === "three_tier" ? "three-tier (open / menu / not understood)" : "single threshold (accept / UNKNOWN_INTENT)"}
            </p>
            {gate.action === "SHOW_MENU" && (
              <ul className="mt-2 flex flex-wrap gap-1.5" aria-label="Menu offered to the customer" data-testid="menu-options">
                {gate.menu_options.map((o) => (
                  <li key={o} className="rounded-full bg-sky-50 px-2.5 py-1 text-xs font-medium text-sky-900 ring-1 ring-sky-600/20">
                    {o === SOMETHING_ELSE ? "Something else" : intentLabel(o)}
                  </li>
                ))}
              </ul>
            )}
          </div>
          <div>
            <p className="eyebrow">Top 3 intents</p>
            <ul className="mt-1 space-y-1.5" data-testid="top-predictions">
              {r.top_predictions.map((t) => (
                <li key={t.intent} className="text-xs">
                  <div className="flex justify-between gap-2">
                    <span className="truncate text-slate-700">{intentLabel(t.intent)}</span>
                    <span className="tabular-nums text-slate-500">{pct(t.confidence)}</span>
                  </div>
                  <div className="mt-0.5 h-1.5 rounded-full bg-slate-100">
                    <div className="h-1.5 rounded-full bg-teal-600" style={{ width: `${Math.max(1, t.confidence * 100)}%` }} />
                  </div>
                </li>
              ))}
            </ul>
            <p className="mt-3 text-[11px] text-slate-500">
              {r.supported_intents.length} intents supported by this model
              {!r.supported_intents.includes("CHECK_SPENDING") && " (no CHECK_SPENDING)"}.
            </p>
          </div>
        </div>
      )}

      <p className="mt-4 text-xs text-slate-500" data-testid="latency">
        Latency {r.latency_ms.toFixed(1)} ms · language detection {(r.latency_breakdown.language_detection_ms ?? 0).toFixed(3)} ms · inference{" "}
        {(r.latency_breakdown.inference_ms ?? 0).toFixed(1)} ms
        {r.latency_breakdown.model_load_ms ? ` · model loaded for this request in ${(r.latency_breakdown.model_load_ms / 1000).toFixed(1)} s` : ""}
      </p>
      {r.notes.length > 0 && (
        <ul className="mt-2 list-disc space-y-0.5 pl-5 text-xs text-slate-600">
          {r.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
      <details className="mt-3 text-xs">
        <summary className="cursor-pointer font-medium text-slate-600">Unified prediction (JSON passed to the future agent)</summary>
        <pre className="mt-2 max-h-80 overflow-auto rounded-lg bg-slate-900 p-3 text-[11px] text-slate-100">{JSON.stringify(r, null, 2)}</pre>
      </details>
    </section>
  );
}

function CompareTable({ entries, thresholds }: { entries: RouteCompareEntry[]; thresholds: Thresholds }) {
  return (
    <div className="mt-4 overflow-x-auto">
      <table className="w-full min-w-[40rem] text-left text-xs">
        <caption className="sr-only">Benchmark models on this command</caption>
        <thead className="border-b border-slate-200 text-slate-500">
          <tr>
            <th className="py-2 pr-3 font-semibold">Model</th>
            <th className="py-2 pr-3 font-semibold">Intent</th>
            <th className="py-2 pr-3 font-semibold">Confidence</th>
            <th className="py-2 pr-3 font-semibold">Own gate</th>
            <th className="py-2 pr-3 font-semibold">Latency</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 tabular-nums text-navy-900">
          {entries.map((e) =>
            e.ok && e.prediction ? (
              <tr key={e.model} data-testid={`ml-compare-${e.model}`}>
                <td className="py-2 pr-3 font-medium">{e.prediction.model_name}</td>
                <td className="py-2 pr-3 font-mono">{regate(e.prediction, thresholds).intent ?? "—"}</td>
                <td className="py-2 pr-3">
                  {pct(e.prediction.confidence)} <span className="text-slate-400">({e.prediction.confidence_type})</span>
                </td>
                <td className="py-2 pr-3">{ACTION_STYLE[regate(e.prediction, thresholds).action].label}</td>
                <td className="py-2 pr-3">{(e.prediction.latency_breakdown.inference_ms ?? 0).toFixed(1)} ms</td>
              </tr>
            ) : (
              <tr key={e.model}>
                <td className="py-2 pr-3 font-medium">{e.model}</td>
                <td colSpan={4} className="py-2 pr-3 text-amber-800">
                  Not available: {e.error}
                </td>
              </tr>
            ),
          )}
        </tbody>
      </table>
      <p className="mt-2 text-[11px] text-slate-500">
        Each model uses its own gate. Calibrated (Goldfish) and uncalibrated (Assignment 1) confidences are not on the same
        scale, so they are never compared to choose a model. The Assignment 1 models were trained on English only.
      </p>
    </div>
  );
}

function num(v: unknown): number | null {
  return typeof v === "number" ? v : null;
}

function EvaluationPanel({ evaluation }: { evaluation: Record<string, unknown> | null }) {
  if (!evaluation) {
    return (
      <section className="card p-5 text-xs text-slate-600">
        <h2 className="card-title text-base">Multilingual Evaluation</h2>
        <p className="mt-2">No results yet. Run <code>python -m scripts.evaluate_multilingual</code>.</p>
      </section>
    );
  }
  const rows = ((evaluation.goldfish_reproduction as { rows?: { metric: string; reported: number; reproduced: number }[] })?.rows ?? []).filter((r) =>
    r.metric.startsWith("Test accuracy"),
  );
  const routing = (evaluation.language_routing as { held_out_splits?: { n: number; misrouted: number; uncertain: number } })?.held_out_splits;
  const e2e = ((evaluation.end_to_end as Record<string, unknown>[]) ?? []).filter((r) => r.language_mode === "automatic");
  return (
    <section aria-labelledby="ml-eval-title" className="card p-5 text-xs text-slate-700" data-testid="ml-evaluation">
      <h2 id="ml-eval-title" className="card-title text-base">
        Multilingual Evaluation
      </h2>
      <p className="mt-0.5 text-[11px] text-slate-500">
        From {String(evaluation.source)} ({String(evaluation.generated_utc ?? "").slice(0, 10)}). Synthetic, repetitive Fijian
        and mixed data: not evidence of real-customer accuracy.
      </p>
      <p className="eyebrow mt-3">Goldfish test accuracy: reported vs reproduced</p>
      <table className="mt-1 w-full tabular-nums">
        <tbody>
          {rows.map((r) => (
            <tr key={r.metric}>
              <td className="py-0.5 pr-2">{r.metric.replace("Test accuracy ", "").replace(/[()]/g, "")}</td>
              <td className="py-0.5 pr-2 text-slate-500">{r.reported.toFixed(3)}</td>
              <td className="py-0.5 font-semibold">{r.reproduced.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {routing && (
        <p className="mt-3">
          <span className="font-semibold">Language routing</span> (held-out, {routing.n} commands): {routing.misrouted} misrouted,{" "}
          {routing.uncertain} uncertain → asked.
        </p>
      )}
      <p className="eyebrow mt-3">End to end (automatic routing, test pool)</p>
      <ul className="mt-1 space-y-0.5">
        {e2e.map((r) => (
          <li key={String(r.language)}>
            {String(r.language)}: intent accuracy {num(r.end_to_end_intent_accuracy)?.toFixed(3)} · opened correctly{" "}
            {pct(num(r.accepted_correct))} · unsupported → money flow {pct(num(r.unsupported_into_money_flow))}
          </li>
        ))}
      </ul>
    </section>
  );
}

export function MultilingualView() {
  const [config, setConfig] = useState<MultilingualConfig | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [language, setLanguage] = useState<InputLanguage>("auto");
  const [preferred, setPreferred] = useState<"en" | "fj" | null>(null);
  const [model, setModel] = useState<string | null>(null);
  const [thresholds, setThresholds] = useState<Thresholds>({ english: null, open: null, menu: null });
  const [input, setInput] = useState("");
  const [result, setResult] = useState<UnifiedPrediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [compare, setCompare] = useState<RouteCompareEntry[] | null>(null);
  const [comparing, setComparing] = useState(false);
  const [tab, setTab] = useState(CATEGORIES[0].id);
  const reqId = useRef(0);

  useEffect(() => {
    api
      .multilingualConfig()
      .then(setConfig)
      .catch((e: unknown) => setConfigError(e instanceof ApiError ? e.message : "Multilingual configuration unavailable"));
  }, []);

  const byId = useMemo(() => Object.fromEntries((config?.models ?? []).map((m) => [m.id, m])) as Record<string, MultilingualModel>, [config]);
  const goldfish = config ? byId[config.fijian_default] : undefined;
  const english = config ? byId[config.english_default] : undefined;
  const defaults = {
    english: english?.default_threshold ?? 0.5,
    open: goldfish?.open_threshold ?? 0.988,
    menu: goldfish?.menu_threshold ?? 0.36,
  };
  const eff = { english: thresholds.english ?? defaults.english, open: thresholds.open ?? defaults.open, menu: thresholds.menu ?? defaults.menu };

  const run = useCallback(
    async (text: string, langOverride?: InputLanguage) => {
      if (!text.trim()) return;
      const id = ++reqId.current;
      setLoading(true);
      setError(null);
      setCompare(null);
      try {
        const r = await api.route(text, {
          language: langOverride ?? language,
          model,
          preferred_language: preferred,
          english_threshold: thresholds.english,
          open_threshold: thresholds.open,
          menu_threshold: thresholds.menu,
        });
        if (id === reqId.current) setResult(r);
      } catch (e) {
        if (id === reqId.current) setError(e instanceof ApiError ? e.message : "Routing failed");
      } finally {
        if (id === reqId.current) setLoading(false);
      }
    },
    [language, model, preferred, thresholds],
  );

  const runCompare = async () => {
    if (!result) return;
    setComparing(true);
    try {
      setCompare(await api.routeCompare(result.original_input, { language, preferred_language: preferred }));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Comparison failed");
    } finally {
      setComparing(false);
    }
  };

  const gate = result ? regate(result, eff) : null;
  const cat = CATEGORIES.find((c) => c.id === tab) ?? CATEGORIES[0];
  const menuInvalid = eff.menu > eff.open;

  return (
    <div className="flex flex-col gap-6 lg:grid lg:grid-cols-12 lg:items-start">
      <div className="flex min-w-0 flex-col gap-6 lg:col-span-8">
        <section aria-labelledby="ml-controls-title" className="card p-5 sm:p-6">
          <h2 id="ml-controls-title" className="card-title text-lg">
            Language and Classifier
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            English → {english?.name ?? "TF-IDF + Logistic Regression"} · Fijian and mixed → {goldfish?.name ?? "Fine-tuned Goldfish Fijian"} (Ricardo).
            Override either for benchmarking.
          </p>
          {configError && (
            <p role="alert" className="mt-3 rounded-lg bg-red-50 p-3 text-sm text-red-800">
              {configError}
            </p>
          )}
          {goldfish && !goldfish.available && (
            <p role="alert" className="mt-3 rounded-lg bg-amber-50 p-3 text-xs text-amber-800">
              {goldfish.unavailable_reason}
            </p>
          )}
          <div className="mt-4 grid gap-4 md:grid-cols-3">
            <fieldset>
              <legend className="eyebrow">Input language</legend>
              <div className="mt-1.5 flex flex-wrap gap-1.5" role="radiogroup" aria-label="Input language">
                {LANGUAGE_OPTIONS.map((o) => (
                  <button
                    key={o.id}
                    type="button"
                    role="radio"
                    aria-checked={language === o.id}
                    onClick={() => setLanguage(o.id)}
                    className={`rounded-full px-3 py-1 text-xs font-medium ${language === o.id ? "bg-navy-900 text-white" : "bg-slate-100 text-slate-600 hover:bg-slate-200"}`}
                  >
                    {o.label}
                  </button>
                ))}
              </div>
            </fieldset>
            <div>
              <label htmlFor="ml-preferred" className="eyebrow">
                Customer's preferred language
              </label>
              <select
                id="ml-preferred"
                value={preferred ?? ""}
                onChange={(e) => setPreferred(e.target.value === "" ? null : (e.target.value as "en" | "fj"))}
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm"
              >
                <option value="">Not known</option>
                <option value="en">English</option>
                <option value="fj">Fijian (iTaukei)</option>
              </select>
            </div>
            <div>
              <label htmlFor="ml-model" className="eyebrow">
                Classifier
              </label>
              <select
                id="ml-model"
                value={model ?? ""}
                onChange={(e) => setModel(e.target.value === "" ? null : e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm"
              >
                <option value="">Default for the language</option>
                {(config?.models ?? []).map((m) => (
                  <option key={m.id} value={m.id} disabled={!m.available}>
                    {m.name} (benchmark)
                  </option>
                ))}
              </select>
            </div>
          </div>
        </section>

        <CommandInput value={input} onChange={setInput} onSubmit={(t) => void run(t)} loading={loading} disabled={!config} />

        <section aria-labelledby="ml-samples-title" className="card p-5 sm:p-6">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 id="ml-samples-title" className="card-title text-lg">
              Multilingual Sample Commands
            </h2>
            <p className="text-xs text-slate-500">Demonstration examples, not an independent evaluation set</p>
          </div>
          <div role="tablist" aria-label="Multilingual sample categories" className="-mx-1 mt-4 flex gap-1.5 overflow-x-auto px-1 pb-1 sm:flex-wrap">
            {CATEGORIES.map((c) => (
              <button
                key={c.id}
                role="tab"
                type="button"
                aria-selected={c.id === tab}
                onClick={() => setTab(c.id)}
                className={`shrink-0 rounded-full px-3.5 py-1.5 text-sm font-medium whitespace-nowrap ${c.id === tab ? "bg-navy-900 text-white" : "bg-slate-100 text-slate-600 hover:bg-slate-200"}`}
              >
                {c.label}
              </button>
            ))}
          </div>
          <div role="tabpanel" className="mt-4 grid gap-2 sm:grid-cols-2">
            {cat.commands.map((c) => (
              <button
                key={c.text}
                type="button"
                disabled={!config || loading}
                onClick={() => {
                  setInput(c.text);
                  void run(c.text);
                }}
                className={`flex flex-col items-start gap-0.5 rounded-xl border px-3.5 py-2.5 text-left text-sm transition disabled:opacity-60 ${
                  result?.original_input === c.text ? "border-teal-600 bg-teal-50" : "border-slate-200 bg-white hover:border-teal-500 hover:bg-teal-50/40"
                }`}
              >
                <span className="text-slate-800">“{c.text}”</span>
                <span className="text-[10px] uppercase tracking-wide text-slate-400">{c.source}</span>
              </button>
            ))}
          </div>
          <p className="mt-3 text-[11px] text-slate-500">
            “v6 demo” = Ricardo's notebook demo; “v6 test” = held-out synthetic test commands (never used for training). Fijian and
            mixed sentences are synthetic and still need fluent-speaker review.
          </p>
        </section>

        {error && (
          <p role="alert" className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
            {error}
          </p>
        )}
        {!result && !error && (
          <div className="card border-dashed p-8 text-center text-sm text-slate-500">
            {loading ? "Routing… (Goldfish loads on first use, a few seconds)" : "Type a command or pick a sample to see the language route, classifier and gate."}
          </div>
        )}
        {result && gate && (
          <div className={loading ? "opacity-60" : ""}>
            <ResultCard r={result} gate={gate} onChooseLanguage={(l) => void run(result.original_input, l)} />
          </div>
        )}
        {result && result.routing_action !== "CLARIFY_LANGUAGE" && (
          <section aria-labelledby="ml-compare-title" className="card p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 id="ml-compare-title" className="card-title text-lg">
                Benchmark on This Command
              </h2>
              <button
                type="button"
                onClick={() => void runCompare()}
                disabled={comparing}
                className="rounded-lg bg-navy-900 px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-60"
              >
                {comparing ? "Running every model…" : "Compare all models"}
              </button>
            </div>
            {compare && <CompareTable entries={compare} thresholds={eff} />}
          </section>
        )}
      </div>

      <aside className="flex min-w-0 flex-col gap-6 lg:sticky lg:top-6 lg:col-span-4">
        <section aria-labelledby="ml-thr-title" className="card p-5">
          <h2 id="ml-thr-title" className="card-title text-base">
            Confidence Thresholds
          </h2>
          <p className="mt-0.5 text-[11px] text-slate-500">Each threshold applies only to its own model. Moving a slider re-decides instantly without re-running the model.</p>
          <div className="mt-3 space-y-3">
            <p className="eyebrow">Goldfish Fijian (calibrated, three tiers)</p>
            <Slider id="thr-open" label="Open the workflow at ≥" value={eff.open} onChange={(v) => setThresholds((t) => ({ ...t, open: v }))} hint="routing.json default 98.8%" />
            <Slider id="thr-menu" label="Show a menu at ≥" value={eff.menu} onChange={(v) => setThresholds((t) => ({ ...t, menu: v }))} hint="routing.json default 36%; below it: not understood" />
            {menuInvalid && (
              <p role="alert" className="text-[11px] font-medium text-amber-700">
                The menu threshold must not be above the open threshold.
              </p>
            )}
            <p className="eyebrow pt-2">English TF-IDF (uncalibrated, one threshold)</p>
            <Slider
              id="thr-english"
              label="Accept at ≥"
              value={eff.english}
              onChange={(v) => setThresholds((t) => ({ ...t, english: v }))}
              hint={`Assignment 1 default ${thresholdPct(defaults.english)} (95% validation coverage)`}
            />
            <button type="button" className="text-xs font-semibold text-teal-700 hover:underline" onClick={() => setThresholds({ english: null, open: null, menu: null })}>
              Reset all to defaults
            </button>
          </div>
        </section>
        <EvaluationPanel evaluation={config?.evaluation ?? null} />
      </aside>
    </div>
  );
}
