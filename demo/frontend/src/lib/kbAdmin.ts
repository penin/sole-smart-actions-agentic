// Knowledge-base administration API (local development only; see demo/backend/support_api.py).
import { request } from "./api";
import type { RetrievalMode, SupportLookupTrace } from "../types";

export interface FaqSource {
  id: string;
  section?: string | null;
  url?: string;
  title?: string;
  type?: string;
  date?: string;
  note?: string;
}

export interface FaqRecord {
  id: string;
  category: string;
  question: string;
  aliases: string[];
  keywords: string[];
  answer: string;
  language: "en" | "fj" | "mixed";
  status: "draft" | "approved" | "blocked" | "retired";
  version: number;
  sources: FaqSource[];
  review_note: string;
  created_at?: string | null;
  updated_at?: string | null;
  last_reviewed_at?: string | null;
  reviewed_by?: string | null;
  effective_date?: string | null;
  sensitive?: boolean | null;
  sensitive_effective: boolean;
  synthetic?: boolean;
  origin?: string | null;
  translations?: Record<string, TranslationView>;
  query_variants_fj_draft?: string[];
  eligible: boolean;
  eligibility: string;
}

export type SourceType = "official_source_transcription" | "official_source_adapted" | "ai_translation" | "human_translation" | "manual";

/** A prepared answer in another language (iTaukei), with its own approval status and provenance. */
export interface TranslationView {
  question: string;
  answer: string;
  aliases: string[];
  status: "draft" | "approved" | "blocked" | "retired";
  provenance?: string | null;
  source_type?: SourceType | null;
  source_type_label?: string | null;
  sources: FaqSource[];
  source_answer?: string | null; // audit only: never indexed, never shown to customers
  source_answer_usage?: string | null;
  related_website_page?: number | null;
  version: number;
  reviewed_by?: string | null;
  last_reviewed_at?: string | null;
  eligible: boolean;
  eligibility: string;
}

export interface TranslationInput {
  question?: string;
  answer?: string;
  aliases?: string[];
  provenance?: string | null;
  source_type?: SourceType | null;
  note?: string;
}

export interface FaqInput {
  question?: string;
  answer?: string;
  category?: string;
  language?: "en" | "fj" | "mixed";
  aliases?: string[];
  keywords?: string[];
  sources?: { id: string; section?: string | null; url?: string | null; title?: string | null }[];
  review_note?: string;
  effective_date?: string | null;
  query_variants_fj_draft?: string[];
  note?: string;
}

export interface Checks {
  possible_duplicates: { id: string; question: string; similarity: number }[];
  possible_conflicts: { id: string; question: string; similarity: number; reason: string }[];
}

export interface HistoryItem {
  ts: string;
  faq_id: string;
  action: string;
  actor: string;
  note?: string;
  version_before: number | null;
  version_after?: number;
  status_after?: string;
  previous: FaqRecord | null;
}

export interface KbStatus {
  stats: {
    total: number;
    approved: number;
    draft: number;
    blocked: number;
    retired: number;
    categories: number;
    languages: string[];
    eligible_now: number;
    sensitive: number;
    translations?: Record<string, { total: number; approved: number; draft: number; blocked: number; retired: number; eligible_now: number; by_source_type: Record<string, number> }>;
    version: string;
    path: string;
    source_kind: string;
    last_kb_update: string | null;
    last_index_rebuild: string;
    index_build_ms: number;
    warnings: string[];
    last_reload_error: { at: string; message: string; errors: string[] } | null;
    retriever: Record<string, unknown>;
  };
  gaps: { open_groups: number; open_questions: number; resolved: number; dismissed: number };
  website: { last_successful_check: string | null; last_run: { at: string; status: string } | null; pending_review: number; running: boolean;
    recent_runs: WebsiteRun[] };
  support: { mode: string; threshold: number; top_k: number;
    runtime_overrides: { threshold: number | null; top_k: number | null; retrieval_mode?: RetrievalMode | null };
    retrieval?: { mode: RetrievalMode; requested_mode: RetrievalMode; note: string | null; threshold: number; available_modes: RetrievalMode[];
      embedding_model?: { name: string; loaded: boolean; load_ms: number | null; memory_mb: number | null; error: string | null };
      embedding_index?: { documents: number; views: number; build_ms: number; newly_embedded_texts: number } };
    mode_thresholds?: Record<RetrievalMode, number>;
    counters: Record<string, number | Record<string, number>>; cache: Record<string, number>; settings: Record<string, unknown> };
  quality: { possible_duplicates: number; possible_conflicts: number };
  access: { loopback_only: boolean; token_required: boolean; app_env: string };
}

export interface WebsiteRun {
  status: string;
  started_at: string;
  trigger: string;
  simulation: string | null;
  pages_checked: number;
  changes: { url: string; change_type: string }[];
  review_items_added: string[];
  errors: { url: string; error: string }[];
  note?: string | null;
  baseline_run?: boolean;
}

export interface ReviewItem {
  id: string;
  kind: "faq_candidate" | "source_changed" | "content_changed" | "page_removed" | "suspicious_content";
  detected_at: string;
  source_url: string;
  page_title: string;
  change_type: string;
  status: string;
  simulated: boolean;
  previous_excerpt: string;
  new_excerpt: string;
  affected_faq_ids: string[];
  proposed_faq: { question: string; answer: string; category: string; sources: FaqSource[] } | null;
  potential_conflicts: Checks["possible_conflicts"];
  possible_duplicates: Checks["possible_duplicates"];
  note?: string;
  faq_id?: string;
  decided_by?: string;
}

export interface GapGroup {
  id: string;
  representative: string;
  withheld: boolean;
  reason: string;
  status: string;
  count: number;
  languages: Record<string, number>;
  reasons: Record<string, number>;
  examples: { text: string | null; withheld: boolean; language: string; reason: string; top_score: number | null; at: string }[];
  first_seen: string;
  last_seen: string;
  category: string | null;
  related_faqs: { id: string; question: string; status: string }[];
  best_score: number | null;
  resolution: { at: string; by: string; note: string; faq_id: string | null } | null;
}

export type RetrievalTestResult = SupportLookupTrace & {
  hits_full: { faq_id: string; question: string; score: number; status: string; answer: string; demo_content: boolean }[];
  score_note: string;
};

const ADMIN = "/api/support/admin";
const post = <T,>(path: string, body: unknown, method = "POST") =>
  request<T>(`${ADMIN}${path}`, { method, body: JSON.stringify(body ?? {}) });

export const kb = {
  status: () => request<KbStatus>(`${ADMIN}/status`),
  faqs: (f: { q?: string; category?: string; language?: string; status?: string }) => {
    const p = new URLSearchParams(Object.entries(f).filter(([, v]) => v) as [string, string][]);
    return request<{ items: FaqRecord[]; count: number; categories: string[]; version: string }>(`${ADMIN}/faqs?${p}`);
  },
  faq: (id: string) => request<{ record: FaqRecord; history: HistoryItem[]; checks: Checks }>(`${ADMIN}/faqs/${encodeURIComponent(id)}`),
  create: (f: FaqInput) => post<{ id: string; checks: Checks; version: string }>("/faqs", f),
  update: (id: string, f: FaqInput) => post<{ id: string; checks?: Checks; needs_reapproval?: boolean; version: string }>(`/faqs/${encodeURIComponent(id)}`, f, "PUT"),
  setStatus: (id: string, status: string, note = "") => post<{ id: string; status: string }>(`/faqs/${encodeURIComponent(id)}/status`, { status, note }),
  updateTranslation: (id: string, lang: "fj", t: TranslationInput) =>
    post<{ id: string; lang: string; status: string; needs_reapproval?: boolean; unchanged?: boolean }>(`/faqs/${encodeURIComponent(id)}/translations/${lang}`, t, "PUT"),
  setTranslationStatus: (id: string, lang: "fj", status: string, note = "") =>
    post<{ id: string; lang: string; status: string }>(`/faqs/${encodeURIComponent(id)}/translations/${lang}/status`, { status, note }),
  history: () => request<{ items: HistoryItem[] }>(`${ADMIN}/history`),
  exportDoc: () => request<Record<string, unknown>>(`${ADMIN}/export`),
  importDoc: (document: unknown, mode: "merge" | "replace") => post<{ added: string[]; updated: string[]; backup: string }>("/import", { document, mode }),
  rebuild: () => post<{ ok: boolean; errors: string[]; warnings: string[] }>("/rebuild", {}),
  testRetrieval: (question: string, language: string | null, threshold: number | null, top_k: number | null, retrieval_mode: RetrievalMode | null = null) =>
    post<RetrievalTestResult>("/test-retrieval", { question, language, threshold, top_k, retrieval_mode }),
  applySettings: (threshold: number | null, top_k: number | null, retrieval_mode: RetrievalMode | null = null) =>
    post<{ retrieval: { mode: RetrievalMode; requested_mode: RetrievalMode; note: string | null } } & Record<string, unknown>>("/settings", {
      threshold,
      top_k,
      retrieval_mode,
    }),
  websiteCheck: (simulation: "v1" | "v2" | null) => post<{ started: boolean; running?: boolean; result?: WebsiteRun }>("/website/check", { simulation }),
  websiteStatus: () => request<{ running: boolean; last_manual: WebsiteRun | null; last_successful_check: string | null }>(`${ADMIN}/website/status`),
  review: (status?: string) => request<{ items: ReviewItem[] }>(`${ADMIN}/website/review${status ? `?status=${status}` : ""}`),
  approveReview: (id: string, body: { edits?: FaqInput; publish: boolean; note?: string; update_faq_id?: string | null }) =>
    post<{ faq_id?: string; version: string }>(`/website/review/${encodeURIComponent(id)}/approve`, body),
  rejectReview: (id: string, note = "") => post<ReviewItem>(`/website/review/${encodeURIComponent(id)}/reject`, { status: "dismissed", note }),
  gaps: (f: { status?: string; language?: string; category?: string; sort?: string }) => {
    const p = new URLSearchParams(Object.entries(f).filter(([, v]) => v !== undefined) as [string, string][]);
    return request<{ items: GapGroup[]; summary: KbStatus["gaps"] }>(`${ADMIN}/gaps?${p}`);
  },
  convertGap: (id: string, body: { question: string; answer: string; category: string; language: string; aliases: string[]; approve: boolean; note?: string }) =>
    post<{ id: string; approved: boolean; version: string }>(`/gaps/${encodeURIComponent(id)}/convert`, body),
  gapAlias: (id: string, faq_id: string, alias: string) => post<unknown>(`/gaps/${encodeURIComponent(id)}/alias`, { faq_id, alias }),
  gapStatus: (id: string, status: string, note = "") => post<GapGroup>(`/gaps/${encodeURIComponent(id)}/status`, { status, note }),
};
