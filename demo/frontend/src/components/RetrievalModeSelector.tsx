// Development-only switch between the three support retrieval modes (TF-IDF, semantic embeddings, hybrid).
// Uses the local knowledge-base admin API (development mode, this machine only); hidden in production.
import { useState } from "react";
import { kb } from "../lib/kbAdmin";
import type { RetrievalMode } from "../types";

const LABEL: Record<RetrievalMode, string> = { tfidf: "TF-IDF", semantic: "Semantic", hybrid: "Hybrid" };

export function RetrievalModeSelector({ initial, available }: { initial: RetrievalMode; available: RetrievalMode[] }) {
  const [mode, setMode] = useState<RetrievalMode>(initial);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  async function choose(next: RetrievalMode) {
    setBusy(true);
    setNote(null);
    try {
      // a new mode uses its own tuned threshold (scores are on a different scale per mode)
      const r = await kb.applySettings(null, null, next);
      setMode(r.retrieval.requested_mode ?? next);
      setNote(r.retrieval.note ?? (next !== "tfidf" ? "The embedding model loads in the background on first use." : null));
    } catch (e) {
      setNote(e instanceof Error ? e.message : "Could not change the retrieval mode.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mb-3 rounded-lg border border-slate-200 bg-white p-2 text-xs" data-testid="retrieval-mode-selector">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold text-slate-600">Support retrieval (development):</span>
        <div className="flex gap-1" role="radiogroup" aria-label="Support retrieval mode">
          {(["tfidf", "semantic", "hybrid"] as RetrievalMode[]).map((m) => (
            <button
              key={m}
              type="button"
              role="radio"
              aria-checked={mode === m}
              disabled={busy || !available.includes(m)}
              onClick={() => void choose(m)}
              className={`rounded-md border px-2 py-0.5 ${mode === m ? "border-navy-900 bg-navy-900 text-white" : "border-slate-300 text-slate-700 hover:bg-slate-50"} disabled:opacity-50`}
              data-testid={`retrieval-mode-${m}`}
            >
              {LABEL[m]}
            </button>
          ))}
        </div>
      </div>
      {note && <p className="mt-1 text-[11px] text-slate-500">{note}</p>}
    </div>
  );
}
