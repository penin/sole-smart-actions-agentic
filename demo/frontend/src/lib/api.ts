import type {
  AsrStatus,
  Transcription,
  VoiceMeta,
  AgentConfig,
  AgentMode,
  AgentTurnResult,
  BudgetOp,
  CompareEntry,
  Draft,
  Receipt,
  Comparison,
  Decision,
  ModelInfo,
  ModelSummary,
  MultilingualConfig,
  Prediction,
  RouteCompareEntry,
  RouteOptions,
  UnifiedPrediction,
} from "../types";

export class ApiError extends Error {
  status: number;
  code?: string; // stable backend error code (e.g. AUTHORIZATION_FAILED), used to localise the message
  constructor(message: string, status: number, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) } });
  } catch {
    throw new ApiError("Cannot reach the model server. Is the backend running? (see demo/README.md)", 0);
  }
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* non-JSON error page */
  }
  if (!res.ok) {
    const b = body as { detail?: string | { message?: string; error?: string }; errors?: { field: string; message: string }[] } | null;
    const raw = b?.detail;
    const detail = b?.errors?.length
      ? b.errors.map((e) => `${e.field}: ${e.message}`).join("; ")
      : typeof raw === "object" && raw !== null
        ? raw.message
        : raw;
    const code = typeof raw === "object" && raw !== null ? raw.error : undefined;
    throw new ApiError(detail || `Request failed (HTTP ${res.status})`, res.status, code);
  }
  return body as T;
}

export const api = {
  models: () => request<ModelSummary[]>("/api/models"),
  modelInfo: (modelId: string) => request<ModelInfo>(`/api/model-info?model_id=${encodeURIComponent(modelId)}`),
  predict: (text: string, threshold: number, modelId: string) =>
    request<Prediction>("/api/predict", {
      method: "POST",
      body: JSON.stringify({ text, threshold, model_id: modelId }),
    }),
  decide: (probabilities: Record<string, number>, threshold: number, modelId: string) =>
    request<Decision>("/api/decide", {
      method: "POST",
      body: JSON.stringify({ probabilities, threshold, model_id: modelId }),
    }),
  /** Same command through every primary model; threshold null = each model's own default. */
  compare: (text: string, threshold: number | null) =>
    request<CompareEntry[]>("/api/compare", { method: "POST", body: JSON.stringify({ text, threshold }) }),
  comparison: () => request<Comparison>("/api/comparison"),
  // Assignment 2: multilingual routing
  multilingualConfig: () => request<MultilingualConfig>("/api/multilingual/config"),
  route: (text: string, opts: RouteOptions) =>
    request<UnifiedPrediction>("/api/route", { method: "POST", body: JSON.stringify({ text, ...opts }) }),
  routeCompare: (text: string, opts: Omit<RouteOptions, "model">) =>
    request<RouteCompareEntry[]>("/api/route/compare", { method: "POST", body: JSON.stringify({ text, ...opts }) }),
  // Assignment 2: agent (the session token is a simulated sign-in; the backend maps it to the customer)
  agentConfig: () => request<AgentConfig>("/api/agent/config"),
  agentSignIn: (customerId: string) =>
    request<{ session_token: string; customer_id: string; name: string }>("/api/agent/session", {
      method: "POST",
      body: JSON.stringify({ customer_id: customerId }),
    }),
  agentMessage: (
    token: string,
    body: {
      text: string;
      conversation_id: string | null;
      mode: AgentMode;
      selected_contact_id?: string | null;
      none_of_these?: boolean;
      selected_bucket_id?: string | null;
      selected_recipient_bucket_id?: string | null;
      budget_op?: BudgetOp | null;
      input_meta?: VoiceMeta | null;
    },
  ) => request<AgentTurnResult>("/api/agent/message", { method: "POST", headers: { "X-Session": token }, body: JSON.stringify(body) }),
  agentConfirm: (token: string, draftId: string, version: number, planHash?: string) =>
    request<Draft>(`/api/agent/drafts/${encodeURIComponent(draftId)}/confirm`, {
      method: "POST",
      headers: { "X-Session": token },
      body: JSON.stringify(planHash ? { version, plan_hash: planHash } : { version }),
    }),
  agentAuthorize: (token: string, draftId: string, pin: string, conversationId: string | null) =>
    request<Receipt>(`/api/agent/drafts/${encodeURIComponent(draftId)}/authorize`, {
      method: "POST",
      headers: { "X-Session": token },
      body: JSON.stringify({ simulated_pin: pin, conversation_id: conversationId }),
    }),
  // Confirmed EMPTY bucket creation only (no money moves); anything that moves money uses agentAuthorize (PIN).
  agentExecute: (token: string, draftId: string, conversationId: string | null) =>
    request<Receipt>(`/api/agent/drafts/${encodeURIComponent(draftId)}/execute`, {
      method: "POST",
      headers: { "X-Session": token },
      body: JSON.stringify({ conversation_id: conversationId }),
    }),
  agentCancel: (token: string, draftId: string, conversationId: string | null) =>
    request<Draft>(`/api/agent/drafts/${encodeURIComponent(draftId)}/cancel`, {
      method: "POST",
      headers: { "X-Session": token },
      body: JSON.stringify({ conversation_id: conversationId }),
    }),
  agentReset: () => request<{ ok: boolean }>("/api/agent/reset", { method: "POST" }),
  // Voice input: the recorded audio goes to the Sole backend, which forwards it to the self-hosted ASR service.
  asrStatus: () => request<AsrStatus>("/api/asr/status"),
  asrTranscribe: (token: string, audio: Blob, mimeType: string, lang: string | null, captureInfo?: Record<string, unknown>) =>
    request<Transcription>(`/api/asr/transcribe${lang ? `?lang=${encodeURIComponent(lang)}` : ""}`, {
      method: "POST",
      headers: {
        "X-Session": token,
        "Content-Type": mimeType || "application/octet-stream",
        ...(captureInfo ? { "X-Capture-Info": JSON.stringify(captureInfo).slice(0, 480) } : {}),
      },
      body: audio,
    }),
};
