import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError } from "../lib/api";
import { kb, type Checks, type FaqInput, type FaqRecord, type GapGroup, type HistoryItem, type KbStatus, type RetrievalTestResult, type ReviewItem, type SourceType, type WebsiteRun } from "../lib/kbAdmin";
import type { RetrievalMode } from "../types";

// Knowledge Base administration for Sole customer-support staff (local development only).
// Plain-language labels; every change is validated, versioned and live for the assistant without a restart.

type Tab = "faqs" | "website" | "gaps" | "test" | "history";
const TABS: { id: Tab; label: string }[] = [
  { id: "faqs", label: "FAQs" },
  { id: "website", label: "Website updates" },
  { id: "gaps", label: "Unanswered questions" },
  { id: "test", label: "Test a question" },
  { id: "history", label: "Change history" },
];
const STATUS_STYLE: Record<string, string> = {
  approved: "bg-teal-50 text-teal-800 ring-teal-600/25",
  draft: "bg-amber-50 text-amber-800 ring-amber-600/30",
  blocked: "bg-red-50 text-red-800 ring-red-600/25",
  retired: "bg-slate-100 text-slate-600 ring-slate-400/30",
  pending: "bg-amber-50 text-amber-800 ring-amber-600/30",
  rejected: "bg-slate-100 text-slate-600 ring-slate-400/30",
  open: "bg-amber-50 text-amber-800 ring-amber-600/30",
  resolved: "bg-teal-50 text-teal-800 ring-teal-600/25",
  dismissed: "bg-slate-100 text-slate-600 ring-slate-400/30",
};
const LANG: Record<string, string> = { en: "English", fj: "iTaukei", mixed: "Mixed", unknown: "Unknown" };
const when = (iso?: string | null) => (iso ? new Date(iso).toLocaleString("en-FJ", { dateStyle: "medium", timeStyle: "short" }) : "never");
const errText = (e: unknown) => (e instanceof ApiError ? e.message : "Something went wrong");

function Badge({ s }: { s: string }) {
  return <span className={`inline-block rounded-full px-2 py-0.5 text-[11px] font-semibold capitalize ring-1 ${STATUS_STYLE[s] ?? "bg-slate-100 ring-slate-300"}`}>{s}</span>;
}

function Tile({ label, value, hint, testid }: { label: string; value: string | number; hint?: string; testid?: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white px-3 py-2.5" data-testid={testid}>
      <p className="eyebrow">{label}</p>
      <p className="text-lg font-semibold text-navy-900 tabular-nums">{value}</p>
      {hint && <p className="text-[11px] text-slate-500">{hint}</p>}
    </div>
  );
}

function Btn({ children, onClick, kind = "secondary", disabled, testid }: { children: React.ReactNode; onClick: () => void; kind?: "primary" | "secondary" | "danger"; disabled?: boolean; testid?: string }) {
  const cls =
    kind === "primary"
      ? "bg-navy-900 text-white"
      : kind === "danger"
        ? "border border-red-300 text-red-800 hover:bg-red-50"
        : "border border-slate-300 text-slate-700 hover:bg-slate-50";
  return (
    <button type="button" onClick={onClick} disabled={disabled} data-testid={testid} className={`rounded-lg px-3 py-1.5 text-xs font-semibold disabled:opacity-50 ${cls}`}>
      {children}
    </button>
  );
}

function ChecksBox({ c }: { c?: Checks | null }) {
  if (!c || (!c.possible_duplicates.length && !c.possible_conflicts.length)) return null;
  return (
    <div className="mt-2 rounded-lg border border-amber-300 bg-amber-50 p-2 text-xs text-amber-900" data-testid="kb-checks">
      {c.possible_duplicates.map((d) => (
        <p key={`d${d.id}`}>
          Possible duplicate of <b>{d.id}</b> “{d.question}” (similarity {d.similarity.toFixed(2)})
        </p>
      ))}
      {c.possible_conflicts.map((d) => (
        <p key={`c${d.id}`}>
          Possible conflict with <b>{d.id}</b> “{d.question}”: {d.reason}
        </p>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------ FAQ editor
const EMPTY: FaqInput = { question: "", answer: "", category: "", language: "en", aliases: [], keywords: [], sources: [], review_note: "", effective_date: null };

function FaqEditor({ record, categories, onSaved, onClose }: { record: FaqRecord | null; categories: string[]; onSaved: (msg: string) => void; onClose: () => void }) {
  const [f, setF] = useState<FaqInput>(EMPTY);
  const [aliases, setAliases] = useState("");
  const [keywords, setKeywords] = useState("");
  const [variants, setVariants] = useState("");
  const [sources, setSources] = useState<{ id: string; url?: string | null; title?: string | null; section?: string | null }[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [checks, setChecks] = useState<Checks | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  useEffect(() => {
    setError(null);
    setChecks(null);
    if (record) {
      setF({ question: record.question, answer: record.answer, category: record.category, language: record.language, review_note: record.review_note, effective_date: record.effective_date ?? null });
      setAliases((record.aliases ?? []).join("\n"));
      setKeywords((record.keywords ?? []).join(", "));
      setVariants((record.query_variants_fj_draft ?? []).join("\n"));
      setSources((record.sources ?? []).map((s) => ({ id: s.id, url: s.url ?? null, title: s.title ?? null, section: s.section ?? null })));
      kb.faq(record.id)
        .then((d) => {
          setHistory(d.history);
          setChecks(d.checks);
        })
        .catch(() => setHistory([]));
    } else {
      setF(EMPTY);
      setAliases("");
      setKeywords("");
      setVariants("");
      setSources([{ id: "staff", title: "Sole customer support team", url: null, section: null }]);
      setHistory([]);
    }
  }, [record]);
  const body = (): FaqInput => ({
    ...f,
    aliases: aliases.split("\n").map((a) => a.trim()).filter(Boolean),
    keywords: keywords.split(",").map((a) => a.trim()).filter(Boolean),
    query_variants_fj_draft: variants.split("\n").map((a) => a.trim()).filter(Boolean),
    sources: sources.filter((s) => s.id.trim()).map((s) => ({ id: s.id.trim(), url: s.url || null, title: s.title || null, section: s.section || null })),
    effective_date: f.effective_date || null,
  });
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      if (record) {
        const r = await kb.update(record.id, body());
        setChecks(r.checks ?? null);
        onSaved(r.needs_reapproval ? `${record.id} saved as a new version. It was approved before: approve it again to make the new text live.` : `${record.id} saved.`);
      } else {
        const r = await kb.create(body());
        setChecks(r.checks);
        onSaved(`${r.id} created as a draft. Approve it to make it available to customers.`);
      }
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };
  const status = async (s: string) => {
    if (!record) return;
    setBusy(true);
    setError(null);
    try {
      await kb.setStatus(record.id, s);
      onSaved(`${record.id} is now ${s}.${s === "approved" ? " The assistant can use it immediately." : ""}`);
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };
  const input = "mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm";
  return (
    <section className="card p-4" aria-label="FAQ editor" data-testid="kb-editor">
      <div className="flex items-start justify-between gap-2">
        <h3 className="card-title text-base">{record ? `Edit ${record.id}` : "New FAQ"}</h3>
        <div className="flex items-center gap-2">
          {record && <Badge s={record.status} />}
          <Btn onClick={onClose}>Close</Btn>
        </div>
      </div>
      {record && (
        <p className="mt-1 text-[11px] text-slate-500">
          Version {record.version} · {record.eligible ? "used by the assistant" : `not used by the assistant: ${record.eligibility}`}
          {record.sensitive_effective ? " · sensitive (fees, bank details, account recovery or policy: needs approval)" : ""}
          {record.synthetic ? " · synthetic demo record" : ""}
        </p>
      )}
      <label className="mt-3 block text-xs font-medium text-slate-600">
        Customer question
        <input className={input} value={f.question ?? ""} onChange={(e) => setF({ ...f, question: e.target.value })} data-testid="kb-question" />
      </label>
      <label className="mt-2 block text-xs font-medium text-slate-600">
        Answer (only verified information; write steps in order)
        <textarea className={`${input} h-28`} value={f.answer ?? ""} onChange={(e) => setF({ ...f, answer: e.target.value })} data-testid="kb-answer" />
      </label>
      <label className="mt-2 block text-xs font-medium text-slate-600">
        Other ways customers ask this (one per line)
        <textarea className={`${input} h-16`} value={aliases} onChange={(e) => setAliases(e.target.value)} data-testid="kb-aliases" />
      </label>
      <div className="mt-2 grid gap-2 sm:grid-cols-3">
        <label className="block text-xs font-medium text-slate-600">
          Category
          <input className={input} list="kb-categories" value={f.category ?? ""} onChange={(e) => setF({ ...f, category: e.target.value })} data-testid="kb-category" />
          <datalist id="kb-categories">
            {categories.map((c) => (
              <option key={c} value={c} />
            ))}
          </datalist>
        </label>
        <label className="block text-xs font-medium text-slate-600">
          Language
          <select className={input} value={f.language} onChange={(e) => setF({ ...f, language: e.target.value as FaqInput["language"] })}>
            <option value="en">English</option>
            <option value="fj">iTaukei</option>
            <option value="mixed">Mixed</option>
          </select>
        </label>
        <label className="block text-xs font-medium text-slate-600">
          Effective date (optional)
          <input type="date" className={input} value={f.effective_date ?? ""} onChange={(e) => setF({ ...f, effective_date: e.target.value })} />
        </label>
      </div>
      <label className="mt-2 block text-xs font-medium text-slate-600">
        Mixed / iTaukei ways customers ask (search only, never shown as answers; one per line)
        <textarea className={`${input} h-12`} value={variants} onChange={(e) => setVariants(e.target.value)} data-testid="kb-variants" />
      </label>
      <label className="mt-2 block text-xs font-medium text-slate-600">
        Keywords (comma separated)
        <input className={input} value={keywords} onChange={(e) => setKeywords(e.target.value)} />
      </label>
      <fieldset className="mt-2">
        <legend className="text-xs font-medium text-slate-600">Sources</legend>
        {sources.map((s, i) => (
          <div key={i} className="mt-1 grid grid-cols-[6rem_1fr_1fr_auto] gap-1">
            <input aria-label="Source id" className="rounded border border-slate-300 px-1.5 py-1 text-xs" value={s.id} onChange={(e) => setSources(sources.map((x, j) => (j === i ? { ...x, id: e.target.value } : x)))} />
            <input aria-label="Source title" placeholder="title" className="rounded border border-slate-300 px-1.5 py-1 text-xs" value={s.title ?? ""} onChange={(e) => setSources(sources.map((x, j) => (j === i ? { ...x, title: e.target.value } : x)))} />
            <input aria-label="Source URL" placeholder="https://sole-fintech.com/..." className="rounded border border-slate-300 px-1.5 py-1 text-xs" value={s.url ?? ""} onChange={(e) => setSources(sources.map((x, j) => (j === i ? { ...x, url: e.target.value } : x)))} />
            <button type="button" aria-label="Remove source" className="px-1 text-xs text-slate-500" onClick={() => setSources(sources.filter((_, j) => j !== i))}>
              ✕
            </button>
          </div>
        ))}
        <button type="button" className="mt-1 text-xs font-semibold text-teal-700" onClick={() => setSources([...sources, { id: "", title: "", url: "" }])}>
          + Add source
        </button>
      </fieldset>
      <label className="mt-2 block text-xs font-medium text-slate-600">
        Review notes
        <input className={input} value={f.review_note ?? ""} onChange={(e) => setF({ ...f, review_note: e.target.value })} />
      </label>
      {error && (
        <p role="alert" className="mt-2 rounded-lg bg-red-50 p-2 text-xs text-red-800">
          {error}
        </p>
      )}
      <ChecksBox c={checks} />
      <div className="mt-3 flex flex-wrap gap-2">
        <Btn kind="primary" onClick={() => void save()} disabled={busy} testid="kb-save">
          {record ? "Save new version" : "Create draft"}
        </Btn>
        {record && record.status !== "approved" && (
          <Btn onClick={() => void status("approved")} disabled={busy} testid="kb-approve">
            Approve (make live)
          </Btn>
        )}
        {record && record.status !== "retired" && (
          <Btn kind="danger" onClick={() => void status("retired")} disabled={busy} testid="kb-deactivate">
            Deactivate
          </Btn>
        )}
        {record && record.status !== "blocked" && record.status !== "retired" && (
          <Btn kind="danger" onClick={() => void status("blocked")} disabled={busy}>
            Block
          </Btn>
        )}
        {record && (record.status === "retired" || record.status === "blocked") && (
          <Btn onClick={() => void status("draft")} disabled={busy}>
            Reopen as draft
          </Btn>
        )}
      </div>
      {record && (record.sources?.length ?? 0) > 0 && (
        <div className="mt-3 text-xs">
          <p className="eyebrow">Source references</p>
          <ul className="mt-1 list-disc pl-4 text-slate-700">
            {record.sources.map((s, i) => (
              <li key={`${s.id}-${i}`}>
                <b>{s.id}</b>
                {s.section ? ` §${s.section}` : ""} {s.title ?? ""} {s.type ? `(${s.type})` : ""} {s.date ?? ""}{" "}
                {s.url && (
                  <a className="text-teal-700 underline" href={s.url} target="_blank" rel="noopener noreferrer">
                    {s.url}
                  </a>
                )}
                {s.note && <span className="block text-slate-500">{s.note}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
      {record && <TranslationPanel record={record} onSaved={onSaved} />}
      {history.length > 0 && (
        <div className="mt-3 text-xs" data-testid="kb-history">
          <p className="eyebrow">Version history</p>
          <ul className="mt-1 space-y-1">
            {history.map((h, i) => (
              <li key={i} className="rounded border border-slate-100 px-2 py-1">
                {when(h.ts)} · <b>{h.action}</b> by {h.actor} · v{h.version_before ?? "–"} → v{h.version_after ?? "–"} {h.status_after ? `(${h.status_after})` : ""}
                {h.note && <span className="block text-slate-500">{h.note}</span>}
                {h.previous && (
                  <details>
                    <summary className="cursor-pointer text-slate-500">previous version</summary>
                    <p className="mt-1 text-slate-600">
                      <b>Q:</b> {h.previous.question}
                      <br />
                      <b>A:</b> {h.previous.answer}
                    </p>
                  </details>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}

const SOURCE_TYPES: { value: SourceType; label: string }[] = [
  { value: "official_source_transcription", label: "Official Sole source, transcribed" },
  { value: "official_source_adapted", label: "Official Sole source, adapted" },
  { value: "ai_translation", label: "AI translation (needs native-speaker review)" },
  { value: "human_translation", label: "Human translation" },
  { value: "manual", label: "Written by staff" },
];

/** iTaukei version of a record: its own text, aliases, provenance and approval status (independent of English). */
function TranslationPanel({ record, onSaved }: { record: FaqRecord; onSaved: (msg: string) => void }) {
  const t = record.translations?.fj;
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [aliases, setAliases] = useState("");
  const [sourceType, setSourceType] = useState<SourceType | "">("");
  const [provenance, setProvenance] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setQuestion(t?.question ?? "");
    setAnswer(t?.answer ?? "");
    setAliases((t?.aliases ?? []).join("\n"));
    setSourceType((t?.source_type as SourceType) ?? "");
    setProvenance(t?.provenance ?? "");
    setError(null);
  }, [record, t]);
  const run = async (fn: () => Promise<string>) => {
    setBusy(true);
    setError(null);
    try {
      onSaved(await fn());
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };
  const save = () =>
    run(async () => {
      const r = await kb.updateTranslation(record.id, "fj", {
        question,
        answer,
        aliases: aliases.split("\n").map((a) => a.trim()).filter(Boolean),
        source_type: sourceType || null,
        provenance: provenance || null,
      });
      if (r.unchanged) return `${record.id}: iTaukei version unchanged.`;
      return r.needs_reapproval
        ? `${record.id}: iTaukei text saved. It was approved before, so approve it again to make it live.`
        : `${record.id}: iTaukei version saved (${r.status}).`;
    });
  const setStatus = (s: string) =>
    run(async () => {
      await kb.setTranslationStatus(record.id, "fj", s);
      return `${record.id}: iTaukei answer is now ${s}.`;
    });
  const input = "mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm";
  const recordUnusable = record.status === "blocked" || record.status === "retired";
  return (
    <section className="mt-4 rounded-lg border border-slate-200 p-3" aria-label="iTaukei version" data-testid="kb-translation-fj">
      <div className="flex items-center justify-between gap-2">
        <p className="eyebrow">iTaukei (Fijian) version</p>
        {t && <Badge s={t.status} />}
      </div>
      {t ? (
        <p className="mt-1 text-[11px] text-slate-500" data-testid="kb-translation-status">
          Version {t.version} · {t.eligible ? "used by the assistant for iTaukei questions" : `not used: ${t.eligibility}`}
          {t.source_type_label ? ` · ${t.source_type_label}` : ""}
          {t.reviewed_by ? ` · approved by ${t.reviewed_by}` : ""}
        </p>
      ) : (
        <p className="mt-1 text-[11px] text-slate-500">
          No iTaukei version yet. iTaukei questions then get the English answer (translated by the LLM and labelled unreviewed).
        </p>
      )}
      {t?.source_type?.startsWith("official_source") && (
        <p className="mt-1 rounded bg-amber-50 p-1.5 text-[11px] text-amber-900">
          From an official Sole document that may be historical. That does not make it current or approved: check it, then approve it here.
        </p>
      )}
      <label className="mt-2 block text-xs font-medium text-slate-600">
        iTaukei question
        <input className={input} value={question} onChange={(e) => setQuestion(e.target.value)} data-testid="kb-fj-question" />
      </label>
      <label className="mt-2 block text-xs font-medium text-slate-600">
        Prepared iTaukei answer (shown to customers when approved, or as demo content in academic demonstration mode)
        <textarea className={`${input} h-24`} value={answer} onChange={(e) => setAnswer(e.target.value)} data-testid="kb-fj-answer" />
      </label>
      <label className="mt-2 block text-xs font-medium text-slate-600">
        Other ways customers ask this in iTaukei or mixed language (one per line)
        <textarea className={`${input} h-16`} value={aliases} onChange={(e) => setAliases(e.target.value)} data-testid="kb-fj-aliases" />
      </label>
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <label className="block text-xs font-medium text-slate-600">
          Source type
          <select className={input} value={sourceType} onChange={(e) => setSourceType(e.target.value as SourceType)} data-testid="kb-fj-source-type">
            <option value="">(not set)</option>
            {SOURCE_TYPES.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
        <label className="block text-xs font-medium text-slate-600">
          Provenance
          <input className={input} value={provenance} onChange={(e) => setProvenance(e.target.value)} />
        </label>
      </div>
      {t && t.sources.length > 0 && (
        <ul className="mt-2 list-disc pl-4 text-[11px] text-slate-600" data-testid="kb-fj-sources">
          {t.sources.map((s, i) => (
            <li key={i}>
              <b>{s.id}</b> {s.title ?? ""}{" "}
              {Object.entries(s)
                .filter(([k]) => !["id", "title", "url", "note", "type", "section"].includes(k))
                .map(([k, v]) => `${k} ${String(v)}`)
                .join(" · ")}{" "}
              {s.url && (
                <a className="text-teal-700 underline" href={s.url} target="_blank" rel="noopener noreferrer">
                  {s.url}
                </a>
              )}
            </li>
          ))}
        </ul>
      )}
      {t?.source_answer && (
        <details className="mt-2 text-[11px]" data-testid="kb-fj-source-answer">
          <summary className="cursor-pointer text-slate-600">Original source text (audit only: never searched, never shown to customers)</summary>
          <p className="mt-1 whitespace-pre-line rounded bg-slate-50 p-2 text-slate-700">{t.source_answer}</p>
        </details>
      )}
      {error && (
        <p role="alert" className="mt-2 rounded-lg bg-red-50 p-2 text-xs text-red-800">
          {error}
        </p>
      )}
      <div className="mt-2 flex flex-wrap gap-2">
        <Btn onClick={() => void save()} disabled={busy || !answer.trim()} testid="kb-fj-save">
          {t ? "Save iTaukei version" : "Add iTaukei version"}
        </Btn>
        {t && t.status !== "approved" && t.status !== "blocked" && (
          <Btn kind="primary" onClick={() => void setStatus("approved")} disabled={busy || recordUnusable} testid="kb-fj-approve">
            Approve iTaukei answer
          </Btn>
        )}
        {t && t.status !== "blocked" && (
          <Btn kind="danger" onClick={() => void setStatus("blocked")} disabled={busy}>
            Block iTaukei answer
          </Btn>
        )}
        {t && (t.status === "blocked" || t.status === "retired") && (
          <Btn onClick={() => void setStatus("draft")} disabled={busy}>
            Reopen as draft
          </Btn>
        )}
      </div>
      {recordUnusable && (
        <p className="mt-1 text-[11px] text-slate-500">The record is {record.status}: no language version of it is used, whatever its own status.</p>
      )}
    </section>
  );
}

// ------------------------------------------------------------------ tabs
function FaqTab({ onChanged, notify }: { onChanged: () => void; notify: (m: string) => void }) {
  const [q, setQ] = useState("");
  const [category, setCategory] = useState("");
  const [language, setLanguage] = useState("");
  const [status, setStatus] = useState("");
  const [items, setItems] = useState<FaqRecord[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [editing, setEditing] = useState<FaqRecord | null | "new">(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => {
    kb.faqs({ q, category, language, status })
      .then((r) => {
        setItems(r.items);
        setCategories(r.categories);
        setError(null);
      })
      .catch((e) => setError(errText(e)));
  }, [q, category, language, status]);
  useEffect(() => {
    const h = setTimeout(load, 200);
    return () => clearTimeout(h);
  }, [load]);
  const saved = (m: string) => {
    notify(m);
    load();
    onChanged();
    if (editing && editing !== "new") kb.faq(editing.id).then((d) => setEditing(d.record)).catch(() => undefined);
  };
  const sel = "rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm";
  return (
    <div className={`flex flex-col gap-4 ${editing ? "lg:grid lg:grid-cols-12 lg:items-start" : ""}`}>
      <section className={`card p-4 ${editing ? "lg:col-span-7" : ""}`} aria-label="FAQ list">
        <div className="flex flex-wrap gap-2">
          <input aria-label="Search FAQs" placeholder="Search questions and answers…" className={`${sel} min-w-[12rem] flex-1`} value={q} onChange={(e) => setQ(e.target.value)} data-testid="kb-search" />
          <select aria-label="Category" className={sel} value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="">All categories</option>
            {categories.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
          <select aria-label="Language" className={sel} value={language} onChange={(e) => setLanguage(e.target.value)}>
            <option value="">All languages</option>
            <option value="en">English</option>
            <option value="fj">iTaukei</option>
            <option value="mixed">Mixed</option>
          </select>
          <select aria-label="Status" className={sel} value={status} onChange={(e) => setStatus(e.target.value)} data-testid="kb-status-filter">
            <option value="">All statuses</option>
            <option value="approved">Approved</option>
            <option value="draft">Draft</option>
            <option value="blocked">Blocked</option>
            <option value="retired">Deactivated</option>
          </select>
          <Btn kind="primary" onClick={() => setEditing("new")} testid="kb-new">
            + New FAQ
          </Btn>
        </div>
        {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
        <ul className="mt-3 divide-y divide-slate-100" data-testid="kb-faq-list">
          {items.map((r) => (
            <li key={r.id}>
              <button type="button" onClick={() => setEditing(r)} className="flex w-full items-start gap-2 py-2 text-left hover:bg-slate-50">
                <span className="w-16 shrink-0 font-mono text-[11px] text-slate-500">{r.id}</span>
                <span className="min-w-0 flex-1">
                  <span className="block text-sm text-navy-900">{r.question}</span>
                  <span className="block truncate text-[11px] text-slate-500">{r.answer}</span>
                </span>
                <span className="flex shrink-0 flex-col items-end gap-0.5">
                  <span className="flex gap-1">
                    <Badge s={r.status} />
                    {r.translations?.fj && (
                      <span className="rounded-full bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600" title={`iTaukei answer: ${r.translations.fj.status}`}>
                        fj: {r.translations.fj.status}
                      </span>
                    )}
                  </span>
                  <span className="text-[10px] text-slate-500">
                    {r.category} · {LANG[r.language]} · v{r.version}
                    {r.synthetic ? " · synthetic" : ""}
                  </span>
                </span>
              </button>
            </li>
          ))}
          {items.length === 0 && <li className="py-3 text-sm text-slate-500">No FAQs match.</li>}
        </ul>
      </section>
      {editing && (
        <div className="min-w-0 lg:col-span-5">
          <FaqEditor record={editing === "new" ? null : editing} categories={categories} onSaved={saved} onClose={() => setEditing(null)} />
        </div>
      )}
    </div>
  );
}

function ReviewCard({ it, onDone, notify }: { it: ReviewItem; onDone: () => void; notify: (m: string) => void }) {
  const [q, setQ] = useState(it.proposed_faq?.question ?? "");
  const [a, setA] = useState(it.proposed_faq?.answer ?? "");
  const [cat, setCat] = useState(it.proposed_faq?.category ?? "general");
  const [error, setError] = useState<string | null>(null);
  const decide = async (publish: boolean | null) => {
    setError(null);
    try {
      if (publish === null) {
        await kb.rejectReview(it.id);
        notify(`${it.id} rejected.`);
      } else {
        const r = await kb.approveReview(it.id, { publish, edits: it.proposed_faq ? { question: q, answer: a, category: cat } : undefined });
        notify(
          r.faq_id
            ? `${it.id} approved: ${r.faq_id} ${publish ? "is live for the assistant now" : "created as a draft"} (knowledge base ${r.version}).`
            : `${it.id} marked as reviewed.`,
        );
      }
      onDone();
    } catch (e) {
      setError(errText(e));
    }
  };
  return (
    <li className="rounded-xl border border-slate-200 bg-white p-3" data-testid="kb-review-item">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <b className="font-mono">{it.id}</b>
        <Badge s={it.status} />
        <span className="rounded bg-slate-100 px-1.5 py-0.5">{it.change_type.replace(/_/g, " ")}</span>
        <span className="rounded bg-slate-100 px-1.5 py-0.5">{it.kind.replace(/_/g, " ")}</span>
        {it.simulated && <span className="rounded bg-amber-100 px-1.5 py-0.5 font-semibold text-amber-900">SIMULATION (local fixtures)</span>}
        <span className="text-slate-500">detected {when(it.detected_at)}</span>
      </div>
      <p className="mt-1 break-all text-xs">
        Source:{" "}
        <a className="text-teal-700 underline" href={it.source_url} target="_blank" rel="noopener noreferrer">
          {it.source_url}
        </a>
      </p>
      {it.note && <p className="mt-1 text-xs text-slate-600">{it.note}</p>}
      {it.affected_faq_ids.length > 0 && <p className="mt-1 text-xs text-amber-800">Existing FAQs from this page that may need updating: {it.affected_faq_ids.join(", ")}</p>}
      <div className="mt-2 grid gap-2 text-xs sm:grid-cols-2">
        <div>
          <p className="eyebrow">Previous content</p>
          <pre className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap rounded bg-red-50 p-2 text-[11px] text-red-900">{it.previous_excerpt || "–"}</pre>
        </div>
        <div>
          <p className="eyebrow">New content</p>
          <pre className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap rounded bg-teal-50 p-2 text-[11px] text-teal-900">{it.new_excerpt || "–"}</pre>
        </div>
      </div>
      {it.proposed_faq && it.status === "pending" && (
        <div className="mt-2 rounded-lg border border-slate-200 p-2">
          <p className="eyebrow">Proposed FAQ (edit before approving)</p>
          <input aria-label="Proposed question" className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm" value={q} onChange={(e) => setQ(e.target.value)} />
          <textarea aria-label="Proposed answer" className="mt-1 h-20 w-full rounded border border-slate-300 px-2 py-1 text-sm" value={a} onChange={(e) => setA(e.target.value)} />
          <input aria-label="Proposed category" className="mt-1 w-40 rounded border border-slate-300 px-2 py-1 text-xs" value={cat} onChange={(e) => setCat(e.target.value)} />
        </div>
      )}
      {it.proposed_faq && it.status !== "pending" && (
        <p className="mt-2 text-xs">
          Proposed FAQ: “{it.proposed_faq.question}” {it.faq_id && <b>→ {it.faq_id}</b>}
        </p>
      )}
      <ChecksBox c={{ possible_duplicates: it.possible_duplicates, possible_conflicts: it.potential_conflicts }} />
      {error && <p className="mt-1 text-xs text-red-700">{error}</p>}
      {it.status === "pending" && (
        <div className="mt-2 flex flex-wrap gap-2">
          {it.proposed_faq ? (
            <>
              <Btn kind="primary" onClick={() => void decide(true)} testid="kb-review-approve">
                Approve and publish
              </Btn>
              <Btn onClick={() => void decide(false)}>Save as draft FAQ</Btn>
            </>
          ) : (
            <Btn onClick={() => void decide(false)}>Mark as reviewed</Btn>
          )}
          <Btn kind="danger" onClick={() => void decide(null)}>
            Reject
          </Btn>
        </div>
      )}
    </li>
  );
}

function WebsiteTab({ status, onChanged, notify }: { status: KbStatus | null; onChanged: () => void; notify: (m: string) => void }) {
  const [items, setItems] = useState<ReviewItem[]>([]);
  const [filter, setFilter] = useState("pending");
  const [busy, setBusy] = useState(false);
  const [last, setLast] = useState<WebsiteRun | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => {
    kb.review(filter || undefined)
      .then((r) => setItems(r.items))
      .catch((e) => setError(errText(e)));
  }, [filter]);
  useEffect(load, [load]);
  const check = async (sim: "v1" | "v2" | null) => {
    setBusy(true);
    setError(null);
    try {
      const r = await kb.websiteCheck(sim);
      if (r.result) {
        setLast(r.result);
        notify(`Simulated check: ${r.result.status}, ${r.result.changes.length} change(s), ${r.result.review_items_added.length} new review item(s).`);
      } else {
        notify(r.started ? "Checking sole-fintech.com in the background (polite crawl: this can take a minute)…" : "A website check is already running.");
        const poll = async () => {
          for (let i = 0; i < 60; i++) {
            await new Promise((res) => setTimeout(res, 3000));
            const s = await kb.websiteStatus();
            if (!s.running) {
              setLast(s.last_manual);
              notify(`Website check finished: ${s.last_manual?.status ?? "unknown"}.`);
              break;
            }
          }
          load();
          onChanged();
        };
        void poll();
      }
      load();
      onChanged();
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="card p-4" aria-label="Website updates">
      <div className="flex flex-wrap items-center gap-2">
        <Btn kind="primary" onClick={() => void check(null)} disabled={busy || status?.website.running} testid="kb-website-check">
          Check Sole website for updates
        </Btn>
        <span className="text-xs text-slate-500">
          Last successful check: {when(status?.website.last_successful_check)} · only sole-fintech.com, robots.txt respected, nothing is published automatically
        </span>
      </div>
      <div className="mt-3 rounded-lg border border-amber-300 bg-amber-50 p-2 text-xs text-amber-900">
        <b>Simulation (clearly labelled):</b> local copies of a synthetic “Sole” help page run through the same monitoring code.{" "}
        <button type="button" className="font-semibold underline" disabled={busy} onClick={() => void check("v1")} data-testid="kb-sim-v1">
          1. Baseline
        </button>{" "}
        ·{" "}
        <button type="button" className="font-semibold underline" disabled={busy} onClick={() => void check("v2")} data-testid="kb-sim-v2">
          2. After Sole publishes an update
        </button>
      </div>
      {last && (
        <p className="mt-2 text-xs text-slate-600" data-testid="kb-website-last">
          Last run: <b>{last.status}</b>
          {last.baseline_run ? " (baseline recorded)" : ""} · {last.pages_checked} page(s) · {last.changes.length} change(s) · {last.review_items_added.length} new item(s)
          {last.note && <span className="block text-amber-800">{last.note}</span>}
          {last.errors.length > 0 && <span className="block text-slate-500">{last.errors.slice(0, 3).map((e) => `${e.url}: ${e.error}`).join(" · ")}</span>}
        </p>
      )}
      {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
      <div className="mt-3 flex items-center gap-2 text-xs">
        <span className="eyebrow">Review queue</span>
        <select aria-label="Review status" className="rounded border border-slate-300 px-1.5 py-1" value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="pending">Pending</option>
          <option value="approved">Approved</option>
          <option value="rejected">Rejected</option>
          <option value="">All</option>
        </select>
      </div>
      <ul className="mt-2 space-y-2">
        {items.map((it) => (
          <ReviewCard
            key={it.id}
            it={it}
            notify={notify}
            onDone={() => {
              load();
              onChanged();
            }}
          />
        ))}
        {items.length === 0 && <li className="text-sm text-slate-500">Nothing to review.</li>}
      </ul>
    </section>
  );
}

function GapCard({ g, onDone, notify }: { g: GapGroup; onDone: () => void; notify: (m: string) => void }) {
  const [mode, setMode] = useState<null | "convert" | "alias">(null);
  const [question, setQuestion] = useState(g.withheld ? "" : g.representative);
  const [answer, setAnswer] = useState("");
  const [category, setCategory] = useState(g.category ?? "");
  const [approve, setApprove] = useState(true);
  const [faqId, setFaqId] = useState(g.related_faqs[0]?.id ?? "");
  const [error, setError] = useState<string | null>(null);
  const run = async (fn: () => Promise<unknown>, msg: string) => {
    setError(null);
    try {
      await fn();
      notify(msg);
      onDone();
    } catch (e) {
      setError(errText(e));
    }
  };
  return (
    <li className="rounded-xl border border-slate-200 bg-white p-3" data-testid="kb-gap">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <b className="font-mono">{g.id}</b>
        <Badge s={g.status} />
        <span className="rounded-full bg-navy-900 px-2 py-0.5 font-semibold text-white">asked {g.count}×</span>
        {Object.entries(g.languages).map(([l, n]) => (
          <span key={l} className="rounded bg-slate-100 px-1.5 py-0.5">
            {LANG[l] ?? l} {n}
          </span>
        ))}
        <span className="text-slate-500">
          {Object.keys(g.reasons).map((r) => r.replace(/_/g, " ")).join(", ")} · last {when(g.last_seen)}
          {g.best_score != null ? ` · best similarity ${g.best_score.toFixed(2)}` : ""}
        </span>
      </div>
      <p className="mt-1 text-sm text-navy-900">{g.representative}</p>
      {g.examples.length > 1 && (
        <ul className="mt-1 list-disc pl-4 text-xs text-slate-600">
          {g.examples
            .filter((e) => e.text && e.text !== g.representative)
            .slice(0, 4)
            .map((e, i) => (
              <li key={i}>{e.text}</li>
            ))}
        </ul>
      )}
      {g.related_faqs.length > 0 && <p className="mt-1 text-xs text-slate-500">Related FAQs: {g.related_faqs.map((r) => `${r.id} “${r.question}” (${r.status})`).join(" · ")}</p>}
      {error && <p className="mt-1 text-xs text-red-700">{error}</p>}
      {g.status === "open" && (
        <div className="mt-2 flex flex-wrap gap-2">
          <Btn kind="primary" onClick={() => setMode(mode === "convert" ? null : "convert")} testid="kb-gap-convert">
            Create FAQ from this
          </Btn>
          {g.related_faqs.length > 0 && !g.withheld && <Btn onClick={() => setMode(mode === "alias" ? null : "alias")}>Add as another way to ask an FAQ</Btn>}
          <Btn onClick={() => void run(() => kb.gapStatus(g.id, "resolved"), `${g.id} resolved.`)}>Mark resolved</Btn>
          <Btn kind="danger" onClick={() => void run(() => kb.gapStatus(g.id, "dismissed"), `${g.id} dismissed.`)}>
            Dismiss
          </Btn>
        </div>
      )}
      {mode === "convert" && (
        <div className="mt-2 rounded-lg border border-slate-200 p-2 text-xs" data-testid="kb-gap-form">
          <label className="block">
            Question
            <input className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm" value={question} onChange={(e) => setQuestion(e.target.value)} />
          </label>
          <label className="mt-1 block">
            Verified answer (written by staff)
            <textarea className="mt-1 h-20 w-full rounded border border-slate-300 px-2 py-1 text-sm" value={answer} onChange={(e) => setAnswer(e.target.value)} data-testid="kb-gap-answer" />
          </label>
          <label className="mt-1 block">
            Category
            <input className="mt-1 w-40 rounded border border-slate-300 px-2 py-1" value={category} onChange={(e) => setCategory(e.target.value)} data-testid="kb-gap-category" />
          </label>
          <label className="mt-1 flex items-center gap-1">
            <input type="checkbox" checked={approve} onChange={(e) => setApprove(e.target.checked)} /> Approve now (the assistant can answer immediately)
          </label>
          <div className="mt-2">
            <Btn
              kind="primary"
              disabled={!question.trim() || !answer.trim() || !category.trim()}
              testid="kb-gap-save"
              onClick={() =>
                void run(
                  () => kb.convertGap(g.id, { question, answer, category, language: "en", aliases: g.examples.map((e) => e.text ?? "").filter((t) => t && t !== question).slice(0, 5), approve }),
                  `FAQ created from ${g.id}${approve ? " and approved: it is live now" : " as a draft"}.`,
                )
              }
            >
              Save FAQ
            </Btn>
          </div>
        </div>
      )}
      {mode === "alias" && (
        <div className="mt-2 flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 p-2 text-xs">
          <select aria-label="FAQ" className="rounded border border-slate-300 px-1.5 py-1" value={faqId} onChange={(e) => setFaqId(e.target.value)}>
            {g.related_faqs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.id} {r.question}
              </option>
            ))}
          </select>
          <Btn kind="primary" onClick={() => void run(() => kb.gapAlias(g.id, faqId, g.representative), `Added to ${faqId} as another way to ask.`)}>
            Add “{g.representative.slice(0, 40)}”
          </Btn>
        </div>
      )}
    </li>
  );
}

function GapsTab({ onChanged, notify }: { onChanged: () => void; notify: (m: string) => void }) {
  const [items, setItems] = useState<GapGroup[]>([]);
  const [status, setStatus] = useState("open");
  const [language, setLanguage] = useState("");
  const [category, setCategory] = useState("");
  const [sort, setSort] = useState("frequency");
  const load = useCallback(() => {
    kb.gaps({ status, language: language || undefined, category: category || undefined, sort })
      .then((r) => setItems(r.items))
      .catch(() => setItems([]));
  }, [status, language, category, sort]);
  useEffect(load, [load]);
  const categories = useMemo(() => Array.from(new Set(items.map((g) => g.category).filter(Boolean))) as string[], [items]);
  const sel = "rounded border border-slate-300 bg-white px-1.5 py-1 text-xs";
  return (
    <section className="card p-4" aria-label="Unanswered questions">
      <p className="text-xs text-slate-600">
        Questions the assistant could not answer reliably, grouped by similarity. Questions are stored without names, numbers or e-mail addresses; anything that looked like a PIN, password or code was not stored at all.
        Customer questions never become answers automatically.
      </p>
      <div className="mt-2 flex flex-wrap gap-2">
        <select aria-label="Gap status" className={sel} value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="open">Open</option>
          <option value="resolved">Resolved</option>
          <option value="dismissed">Dismissed</option>
          <option value="">All</option>
        </select>
        <select aria-label="Gap language" className={sel} value={language} onChange={(e) => setLanguage(e.target.value)}>
          <option value="">All languages</option>
          <option value="en">English</option>
          <option value="fj">iTaukei</option>
          <option value="mixed">Mixed</option>
        </select>
        <select aria-label="Gap category" className={sel} value={category} onChange={(e) => setCategory(e.target.value)}>
          <option value="">All categories</option>
          {categories.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
        <select aria-label="Sort" className={sel} value={sort} onChange={(e) => setSort(e.target.value)}>
          <option value="frequency">Most frequent first</option>
          <option value="recent">Most recent first</option>
        </select>
      </div>
      <ul className="mt-3 space-y-2">
        {items.map((g) => (
          <GapCard
            key={g.id}
            g={g}
            notify={notify}
            onDone={() => {
              load();
              onChanged();
            }}
          />
        ))}
        {items.length === 0 && <li className="text-sm text-slate-500">No unanswered questions here.</li>}
      </ul>
    </section>
  );
}

function TestTab({ status, notify, onChanged }: { status: KbStatus | null; notify: (m: string) => void; onChanged: () => void }) {
  const [question, setQuestion] = useState("How do I create a GroupWealth account?");
  const [language, setLanguage] = useState("");
  const [mode, setMode] = useState<RetrievalMode>((status?.support.retrieval?.mode as RetrievalMode) ?? "tfidf");
  const modeThreshold = (m: RetrievalMode) => status?.support.mode_thresholds?.[m] ?? 0.2;
  const [threshold, setThreshold] = useState<number>(status?.support.threshold ?? 0.2);
  const [topK, setTopK] = useState<number>(status?.support.top_k ?? 3);
  const maxThreshold = mode === "hybrid" ? 2.5 : mode === "semantic" ? 1 : 0.8;
  const [res, setRes] = useState<RetrievalTestResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const run = async () => {
    setError(null);
    try {
      setRes(await kb.testRetrieval(question, language || null, threshold, topK, mode));
    } catch (e) {
      setError(errText(e));
    }
  };
  const dev = status?.access.app_env !== "production";
  return (
    <section className="card p-4" aria-label="Test retrieval">
      <div className="flex flex-wrap items-end gap-2">
        <label className="min-w-[14rem] flex-1 text-xs font-medium text-slate-600">
          Sample customer question
          <input className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm" value={question} onChange={(e) => setQuestion(e.target.value)} data-testid="kb-test-question" />
        </label>
        <label className="text-xs font-medium text-slate-600">
          Language
          <select className="mt-1 block rounded-lg border border-slate-300 px-2 py-1.5 text-sm" value={language} onChange={(e) => setLanguage(e.target.value)}>
            <option value="">auto</option>
            <option value="en">English</option>
            <option value="fj">iTaukei</option>
            <option value="mixed">Mixed</option>
          </select>
        </label>
        <label className="text-xs font-medium text-slate-600">
          Retrieval mode
          <select
            className="mt-1 block rounded-lg border border-slate-300 px-2 py-1.5 text-sm"
            value={mode}
            onChange={(e) => {
              const m = e.target.value as RetrievalMode;
              setMode(m);
              setThreshold(modeThreshold(m));
            }}
            data-testid="kb-test-mode"
          >
            <option value="tfidf">TF-IDF</option>
            <option value="semantic">Semantic</option>
            <option value="hybrid">Hybrid</option>
          </select>
        </label>
        <label className="text-xs font-medium text-slate-600">
          {mode === "hybrid" ? "Relevance" : "Similarity"} threshold {threshold.toFixed(2)}
          <input type="range" min={0} max={maxThreshold} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="mt-2 block w-36" />
        </label>
        <label className="text-xs font-medium text-slate-600">
          Results
          <input type="number" min={1} max={5} value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="mt-1 block w-16 rounded-lg border border-slate-300 px-2 py-1.5 text-sm" />
        </label>
        <Btn kind="primary" onClick={() => void run()} testid="kb-test-run">
          Test
        </Btn>
        {dev && (
          <Btn
            onClick={() =>
              void kb.applySettings(threshold, topK, mode).then(() => {
                notify(`Assistant now uses ${mode} retrieval, threshold ${threshold.toFixed(2)} and ${topK} result(s) (development only, until restart).`);
                onChanged();
              })
            }
          >
            Use for the assistant (dev)
          </Btn>
        )}
      </div>
      {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
      {res && (
        <div className="mt-3 text-xs" data-testid="kb-test-result">
          <p>
            Decision: <b>{res.decision}</b> ({res.reason.replace(/_/g, " ")}) · direct answer without LLM: {res.direct.eligible ? "yes" : "no"} ({res.direct.why}) · {res.latency_ms} ms
          </p>
          <p className="text-slate-500">
            Mode {res.retrieval_mode} · question type {res.resolution?.kind ?? "–"} · retrieval query “{res.retrieval_query}” · {res.score_note}
          </p>
          {res.mode_note && <p className="text-amber-700">{res.mode_note}</p>}
          <table className="mt-2 w-full">
            <thead>
              <tr className="text-left text-slate-500">
                <th className="font-medium">FAQ</th>
                <th className="font-medium">Score</th>
                <th className="font-medium">Status</th>
              </tr>
            </thead>
            <tbody>
              {res.candidates.map((h) => (
                <tr key={h.faq_id} className={h.eligible && h.score >= res.threshold ? "" : "text-slate-400"}>
                  <td className="py-0.5 pr-2">
                    {h.faq_id} {h.question}
                  </td>
                  <td className="pr-2 tabular-nums">
                    <span className="inline-block h-2 rounded bg-teal-600 align-middle" style={{ width: `${Math.round(Math.min(1, h.score / maxThreshold) * 120)}px` }} /> {h.score.toFixed(3)}
                  </td>
                  <td>{h.eligible ? (h.demo_content ? "draft (demo mode)" : "approved") : h.eligibility}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {res.hits_full[0] && (
            <p className="mt-2 rounded-lg bg-teal-50 p-2">
              <b>Answer the assistant would use:</b> {res.hits_full[0].answer}
            </p>
          )}
        </div>
      )}
    </section>
  );
}

function HistoryTab() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  useEffect(() => {
    kb.history()
      .then((r) => setItems(r.items))
      .catch(() => setItems([]));
  }, []);
  return (
    <section className="card p-4" aria-label="Change history">
      <ul className="space-y-1 text-xs">
        {items.map((h, i) => (
          <li key={i} className="rounded border border-slate-100 px-2 py-1">
            {when(h.ts)} · <b>{h.faq_id}</b> {h.action} by {h.actor} · v{h.version_before ?? "–"} → v{h.version_after ?? "–"} {h.status_after ? `(${h.status_after})` : ""}
            {h.note && <span className="text-slate-500"> · {h.note}</span>}
          </li>
        ))}
        {items.length === 0 && <li className="text-sm text-slate-500">No changes recorded yet.</li>}
      </ul>
    </section>
  );
}

// ------------------------------------------------------------------ page
export function KnowledgeAdminView() {
  const [status, setStatus] = useState<KbStatus | null>(null);
  const [tab, setTab] = useState<Tab>("faqs");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const refresh = useCallback(() => {
    kb.status()
      .then((s) => {
        setStatus(s);
        setError(null);
      })
      .catch((e) => setError(e instanceof ApiError && e.status === 404 ? "Knowledge-base administration is disabled (APP_ENV is not development)." : errText(e)));
  }, []);
  useEffect(refresh, [refresh]);
  const notify = (m: string) => setNotice(m);

  const doExport = async () => {
    const doc = await kb.exportDoc();
    const blob = new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `sole_faq_export_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
    notify("Exported. The file contains the FAQ content: keep it private.");
  };
  const doImport = async (file: File, mode: "merge" | "replace") => {
    try {
      const doc = JSON.parse(await file.text());
      const r = await kb.importDoc(doc, mode);
      notify(`Imported (${mode}): ${r.added.length} added, ${r.updated.length} updated as drafts. Backup: ${r.backup}`);
      refresh();
    } catch (e) {
      setError(e instanceof SyntaxError ? "That file is not valid JSON." : errText(e));
    }
  };
  const [importMode, setImportMode] = useState<"merge" | "replace">("merge");
  const s = status?.stats;
  return (
    <div className="flex flex-col gap-4" data-testid="kb-admin">
      <section className="card p-4 sm:p-5" aria-label="Knowledge base overview">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="card-title text-lg">Knowledge Base</h2>
            <p className="text-xs text-slate-500">
              Sole FAQ content used by the assistant. Changes are validated, versioned and live immediately (no restart, no model retraining).
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            {status && (
              <span className={`rounded-full px-2.5 py-1 font-medium ring-1 ${status.support.mode === "academic_demo" ? "bg-amber-50 text-amber-800 ring-amber-600/30" : "bg-teal-50 text-teal-800 ring-teal-600/25"}`} data-testid="kb-mode">
                {status.support.mode === "academic_demo" ? "Academic demonstration mode: draft FAQs may be used (approval status shown here and in the technical panel)" : "Production mode: approved FAQs only"}
              </span>
            )}
            {s && <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-600">{s.source_kind === "public_demo" ? "Public demo knowledge base" : "Private knowledge base"} · {s.version}</span>}
          </div>
        </div>
        {error && (
          <p role="alert" className="mt-2 rounded-lg bg-red-50 p-2 text-sm text-red-800">
            {error}
          </p>
        )}
        {s?.last_reload_error && (
          <p role="alert" className="mt-2 rounded-lg bg-red-50 p-2 text-xs text-red-800">
            The FAQ file on disk is invalid ({s.last_reload_error.message}); the last valid version is still in use. {s.last_reload_error.errors.slice(0, 3).join("; ")}
          </p>
        )}
        {s && status && (
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6" data-testid="kb-stats">
            <Tile label="Total FAQs" value={s.total} testid="kb-total" />
            <Tile label="Approved" value={s.approved} />
            <Tile label="Draft" value={s.draft} />
            <Tile label="Blocked" value={s.blocked} hint={s.retired ? `${s.retired} deactivated` : undefined} />
            <Tile label="Categories" value={s.categories} />
            <Tile label="Languages" value={s.languages.length} hint={s.languages.map((l) => LANG[l] ?? l).join(", ")} />
            {s.translations?.fj && (
              <Tile
                label="iTaukei answers"
                value={`${s.translations.fj.approved}/${s.translations.fj.total}`}
                hint={`approved · ${s.translations.fj.draft} draft, ${s.translations.fj.blocked} blocked · ${s.translations.fj.by_source_type.ai_translation ?? 0} AI-translated, ${
                  (s.translations.fj.by_source_type.official_source_transcription ?? 0) + (s.translations.fj.by_source_type.official_source_adapted ?? 0)
                } from official Sole sources`}
                testid="kb-fj-tile"
              />
            )}
            <Tile label="Pending website updates" value={status.website.pending_review} />
            <Tile label="Unresolved gaps" value={status.gaps.open_groups} hint={`${status.gaps.open_questions} question(s)`} />
            <Tile label="Used by the assistant" value={s.eligible_now} hint="eligible in the current mode" />
            <Tile label="Last knowledge-base update" value={when(s.last_kb_update)} />
            <Tile label="Last index rebuild" value={when(s.last_index_rebuild)} hint={`${s.index_build_ms} ms`} />
            <Tile label="Last website check" value={when(status.website.last_successful_check)} />
          </div>
        )}
        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
          <Btn
            onClick={() =>
              void kb.rebuild().then((r) => {
                notify(r.ok ? "Index rebuilt from the FAQ file." : `Rebuild failed: ${r.errors.join("; ")}`);
                refresh();
              })
            }
            testid="kb-rebuild"
          >
            Rebuild index
          </Btn>
          <Btn onClick={() => void doExport()}>Export JSON</Btn>
          <label className="flex items-center gap-1 rounded-lg border border-slate-300 px-2 py-1 font-semibold text-slate-700">
            Import JSON
            <select aria-label="Import mode" value={importMode} onChange={(e) => setImportMode(e.target.value as "merge" | "replace")} className="rounded border border-slate-200 text-[11px]">
              <option value="merge">merge</option>
              <option value="replace">replace all</option>
            </select>
            <input type="file" accept="application/json,.json" className="w-44 text-[11px]" onChange={(e) => e.target.files?.[0] && void doImport(e.target.files[0], importMode)} />
          </label>
          {status && (
            <span className="text-slate-500">
              {status.quality.possible_duplicates} possible duplicate(s) · {status.quality.possible_conflicts} possible conflict(s) · answered without an LLM:{" "}
              {String(status.support.counters.answered_direct_no_llm ?? 0)} · with an LLM: {String(status.support.counters.answered_with_llm ?? 0)} · escalated:{" "}
              {Number(status.support.counters.escalated_no_llm ?? 0) + Number(status.support.counters.escalated_after_llm ?? 0)}
            </span>
          )}
        </div>
        {notice && (
          <p className="mt-2 rounded-lg bg-teal-50 p-2 text-xs text-teal-900" role="status" data-testid="kb-notice">
            {notice}
          </p>
        )}
        <p className="mt-2 text-[11px] text-slate-500">
          Staff tool for local development only: available from this computer, disabled when APP_ENV=production. Not visible to customers.
        </p>
      </section>
      <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Knowledge base sections">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            onClick={() => setTab(t.id)}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${tab === t.id ? "bg-navy-900 text-white" : "border border-slate-300 bg-white text-slate-700"}`}
          >
            {t.label}
            {t.id === "website" && status?.website.pending_review ? ` (${status.website.pending_review})` : ""}
            {t.id === "gaps" && status?.gaps.open_groups ? ` (${status.gaps.open_groups})` : ""}
          </button>
        ))}
      </div>
      {tab === "faqs" && <FaqTab onChanged={refresh} notify={notify} />}
      {tab === "website" && <WebsiteTab status={status} onChanged={refresh} notify={notify} />}
      {tab === "gaps" && <GapsTab onChanged={refresh} notify={notify} />}
      {tab === "test" && <TestTab status={status} notify={notify} onChanged={refresh} />}
      {tab === "history" && <HistoryTab />}
    </div>
  );
}
