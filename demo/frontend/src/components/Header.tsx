import type { ModelSummary } from "../types";

export const COMPARE_ALL = "__compare__";
export const MULTILINGUAL = "__multilingual__";
export const AGENT = "__agent__";
export const KB_ADMIN = "__kb_admin__";

interface Props {
  models: ModelSummary[];
  selectedModel: string;
  onSelectModel: (id: string) => void;
  /** Customer support runs in academic demonstration mode (draft FAQs allowed). Shown once, here, not on each answer. */
  demoMode?: boolean;
}

function label(m: ModelSummary) {
  return `${m.name} — ${m.available ? "Available" : m.status === "coming_soon" ? "Coming Soon" : "Not available"}`;
}

export function Header({ models, selectedModel, onSelectModel, demoMode = false }: Props) {
  const primary = models.filter((m) => (m.group ?? "primary") === "primary");
  const current = models.find((m) => m.id === selectedModel);
  const status =
    selectedModel === COMPARE_ALL
      ? `Comparing ${primary.filter((m) => m.available).length} live models side by side`
      : selectedModel === MULTILINGUAL
        ? "English → TF-IDF · Fijian and mixed → Goldfish Fijian (automatic language routing)"
        : selectedModel === AGENT
          ? "Agentic assistant: tools, clarification, customer support (RAG) and secure confirmation (mock Sole backend)"
          : selectedModel === KB_ADMIN
            ? "Knowledge Base administration for Sole support staff (local development only)"
        : current?.available
        ? `Live model: ${current.name}`
        : current
          ? current.error ?? "Model not available"
          : "Model status loading…";
  return (
    <header className="bg-navy-900 text-white">
      <div className="mx-auto flex max-w-7xl flex-col gap-5 px-4 py-6 sm:px-6 md:flex-row md:items-center md:justify-between lg:px-8">
        <div className="flex items-center gap-4">
          <div aria-hidden className="grid h-12 w-12 shrink-0 place-items-center rounded-xl bg-white/10 ring-1 ring-white/15">
            <svg viewBox="0 0 32 32" className="h-8 w-8">
              <path
                d="M21 11.5c-1-1.3-2.7-2-4.6-2-2.8 0-4.6 1.5-4.6 3.5 0 4.6 9.6 2.6 9.6 7.2 0 2-2 3.6-5 3.6-2.1 0-4-.8-5.1-2.3"
                fill="none"
                stroke="#2dd4bf"
                strokeWidth="2.6"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div>
            <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">Sole Smart Actions</h1>
            <p className="text-sm text-slate-300">Intent classification in English, Fijian and mixed Fijian-English</p>
            {demoMode && (
              <p
                className="mt-1.5 inline-block rounded-full bg-white/10 px-2 py-0.5 text-[11px] font-medium tracking-wide text-amber-200 ring-1 ring-amber-200/30"
                title="Customer support may use draft FAQ records that Sole has not approved yet. Approval status is shown in the technical panel and the Knowledge Base admin page."
                data-testid="academic-demo-indicator"
              >
                Academic Demo Mode
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-col gap-1.5 md:items-end">
          <label htmlFor="model-select" className="text-[11px] font-semibold uppercase tracking-[0.08em] text-slate-400">
            Classifier
          </label>
          <div className="relative">
            <select
              id="model-select"
              value={selectedModel}
              onChange={(e) => onSelectModel(e.target.value)}
              className="w-full appearance-none rounded-lg border border-white/15 bg-navy-800 py-2 pr-9 pl-3 text-sm font-medium text-white md:w-[31rem]"
            >
              {models.length === 0 && <option value={selectedModel}>Bag of Words + Logistic Regression</option>}
              {primary.length > 0 && (
                <optgroup label="Primary comparison (Dataset V5)">
                  {primary.map((m) => (
                    <option key={m.id} value={m.id} disabled={!m.available}>
                      {label(m)}
                    </option>
                  ))}
                  <option value={COMPARE_ALL}>Compare All Models</option>
                </optgroup>
              )}
              <optgroup label="Assignment 2">
                <option value={MULTILINGUAL}>Multilingual Router: English → TF-IDF · Fijian/mixed → Goldfish</option>
                <option value={AGENT}>Sole Assistant (agentic, multilingual, customer support)</option>
                <option value={KB_ADMIN}>Knowledge Base Admin (staff, local only)</option>
              </optgroup>
            </select>
            <svg aria-hidden viewBox="0 0 20 20" className="pointer-events-none absolute top-1/2 right-3 h-4 w-4 -translate-y-1/2 text-slate-400">
              <path d="M5 7l5 5 5-5" fill="none" stroke="currentColor" strokeWidth="2" />
            </svg>
          </div>
          <p className="max-w-[31rem] text-xs text-slate-400 md:text-right">{status}</p>
        </div>
      </div>
    </header>
  );
}
