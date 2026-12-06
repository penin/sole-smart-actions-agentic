import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AgentView } from "../components/AgentView";
import { KnowledgeAdminView } from "../components/KnowledgeAdminView";
import type { AgentTurnResult } from "../types";

// Hand-made test doubles for the customer support (RAG) UI and the Knowledge Base admin page.
const json = (status: number, body: unknown) =>
  Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));

const supportAnswer = (debug = true): AgentTurnResult => ({
  conversation_id: "CONV-1",
  conversation_state: {},
  trace: debug
    ? ({
        request_id: "r", original_input: "How do I create a GroupWealth account?", mode: "HYBRID_ALWAYS_LLM", path: "support_direct",
        routing_reason: "direct FAQ answer", fast_path: {}, language: { route: "english" }, classifier: null, provider: null, llm_invoked: false,
        llm_calls: [], tool_calls: [], iterations: 0, final_response_type: "SUPPORT_ANSWER", errors: [], notes: [], disagreements: [],
        support: {
          gate: { kind: "instruction", reason: "asks how", escalation_reason: null, source: "rules" }, kb_version: "r42-abc", mode: "academic_demo",
          classifier_intent: "VIEW_GROUP", classifier_confidence: 0.61, outcome: "grounded_answer", answer_source: "direct_faq", faq_ids_used: ["FAQ-021"],
          demo_content: true,
          answer: { kind: "prepared_answer", language: "fj", provenance: "official Sole source, adapted", source_type: "official_source_adapted",
            status: "draft", provenance_note: "Sole Fijian DOCX; historical source", retrieval_confidence: 0.524, faq_id: "FAQ-021" },
          lookups: [{ original_query: "How do I create a GroupWealth account?", retrieval_query: "How do I create a GroupWealth account?", language: "en",
            normalization: { glossary_words: [], glossary_status: null, llm_translation: null, variant: "original", cleaned: null }, follow_up: null,
            threshold: 0.22, top_k: 3, latency_ms: 1.2, decision: "answer", reason: "relevant record found", kb_version: "r42-abc", mode: "academic_demo",
            withheld_match: null, conflict: null, direct: { eligible: true, why: "single clear match" },
            hits: [], candidates: [{ faq_id: "FAQ-021", question: "How do I create a GroupWealth account?", category: "groups", score: 0.49, status: "draft",
              eligible: true, eligibility: "draft (academic demonstration mode: unverified)", demo_content: true, sensitive: false }] }],
        },
        totals: { llm_calls: 0, tool_calls: 0, usage: { calls: 0, input_tokens: null, cached_input_tokens: null, output_tokens: null, reasoning_tokens: null,
          total_tokens: null, source: "unavailable" }, estimated_cost: { amount: 0, currency: "USD", status: "no_llm_calls" },
          latency_ms: { classifier: 1, llm: 0, tools: 0, total: 4 } },
      } as unknown as AgentTurnResult["trace"])
    : null,
  response: {
    type: "SUPPORT_ANSWER", message: "Open Profile > GroupWealth > +.", language: "en", conversation_id: "CONV-1", draft_id: null, ui_action: "SHOW_SUPPORT_ANSWER",
    screen: null,
    data: { support: { grounded: true, answer_source: "direct_faq", faq_ids: ["FAQ-021"], demo_content: true, demo_label: "Unverified demonstration content",
      kb_version: "r42-abc", mode: "academic_demo", translation: null, offer: null,
      sources: [{ faq_id: "FAQ-021", question: "How do I create a GroupWealth account?", category: "groups", status: "draft", version: 1, demo_content: true,
        synthetic: false, similarity: 0.49, sources: [{ id: "english", url: "https://sole-fintech.com/faq.pdf", title: "Sole FAQ" }] }] } },
  },
});

const escalation: AgentTurnResult = {
  conversation_id: "CONV-1", conversation_state: {}, trace: null,
  response: { type: "SUPPORT_ESCALATION", message: "I can't investigate individual transfers from here.", language: "en", conversation_id: "CONV-1", draft_id: null,
    ui_action: "SHOW_SUPPORT_ESCALATION", screen: null, data: { choices: [{ label: "Show my recent transactions" }],
      support: { grounded: false, kb_version: "r42", mode: "academic_demo", escalation: { reason: "missing_payment", contact_verified: true,
        contact_demo_content: true, investigation: true, ticket_created: false, handoff: "contact_sole_support" } } } },
};

// A hybrid-mode follow-up: the question is rewritten with the previous topic and every retriever's top results are shown.
const followUp = (): AgentTurnResult => {
  const base = supportAnswer(true);
  const lk = { ...(base.trace as any).support.lookups[0], original_query: "What documents do I need?", retrieval_mode: "hybrid", threshold: 0.88,
    retrieval_query: "What documents do I need for GroupWealth?",
    normalization: { glossary_words: [], glossary_status: null, llm_translation: null, variant: "original", cleaned: null, synonyms: [],
      normalized_query: "What documents do I need for GroupWealth?" },
    resolution: { kind: "follow_up", question: "What documents do I need?", resolved_query: "What documents do I need for GroupWealth?",
      previous_topic: "GroupWealth", reason: "no topic of its own" },
    diagnostics: { tfidf: [{ faq_id: "FAQ-020", score: 0.44 }], semantic: [{ faq_id: "FAQ-020", score: 0.81 }],
      hybrid: [{ faq_id: "FAQ-020", score: 1.62, rrf: 0.0328, tfidf_rank: 1, semantic_rank: 1 }] },
    candidates: [{ faq_id: "FAQ-020", question: "What documents do I need for GroupWealth?", category: "groups", score: 1.62, tfidf_score: 0.44,
      semantic_score: 0.81, rrf: 0.0328, status: "draft", eligible: true, eligibility: "draft", demo_content: true, sensitive: false }] };
  (base.trace as any).support = { ...(base.trace as any).support, lookups: [lk], cache: { used: false, eligible: false } };
  return base;
};

let debugVisible = true;
let settingsCalls: unknown[] = [];
let translationCalls: unknown[] = [];
beforeEach(() => {
  debugVisible = true;
  settingsCalls = [];
  translationCalls = [];
  vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    if (url.endsWith("/api/agent/config"))
      return json(200, { settings: {}, provider: { provider: "mock", model: "scripted-policy", mock: true }, provider_error: null,
        modes: ["HYBRID_ALWAYS_LLM"], default_mode: "HYBRID_ALWAYS_LLM", business_date: "2026-11-20",
        customers: [{ customer_id: "CUST-001", name: "Litia Naivalu", simulated_demo_pin: "2468" }], debug_visible: debugVisible,
        support: { available: true, mode: "academic_demo", admin_enabled: true, retrieval_mode: "hybrid", available_retrieval_modes: ["tfidf", "semantic", "hybrid"] } });
    if (url.endsWith("/api/support/admin/settings")) {
      settingsCalls.push(body);
      return json(200, { retrieval: { mode: body.retrieval_mode, requested_mode: body.retrieval_mode, note: null } });
    }
    if (url.endsWith("/api/agent/session")) return json(200, { session_token: "tok", customer_id: "CUST-001", name: "Litia" });
    if (url.endsWith("/api/asr/status")) return json(200, { enabled: false, ready: false });
    if (url.endsWith("/api/agent/message"))
      return json(200, String(body.text).startsWith("Where is") ? escalation : String(body.text).startsWith("What documents") ? followUp() : supportAnswer(debugVisible));
    // admin
    if (url.endsWith("/api/support/admin/status"))
      return json(200, { stats: { total: 42, approved: 0, draft: 32, blocked: 10, retired: 0, categories: 13, languages: ["en"], eligible_now: 29,
        sensitive: 12, version: "r42-abc", path: "knowledge_base/sole_faq.json", source_kind: "private", last_kb_update: "2026-12-04T10:00:00",
        last_index_rebuild: "2026-12-04T10:00:00+00:00", index_build_ms: 12, warnings: [], last_reload_error: null, retriever: {} },
        gaps: { open_groups: 2, open_questions: 5, resolved: 0, dismissed: 0 },
        website: { last_successful_check: null, last_run: null, pending_review: 3, running: false, recent_runs: [] },
        support: { mode: "academic_demo", threshold: 0.22, top_k: 3, runtime_overrides: { threshold: null, top_k: null },
          counters: { answered_direct_no_llm: 4, answered_with_llm: 2, escalated_no_llm: 1, escalated_after_llm: 0 }, cache: {}, settings: {} },
        quality: { possible_duplicates: 0, possible_conflicts: 2 }, access: { loopback_only: true, token_required: false, app_env: "development" } });
    if (url.includes("/api/support/admin/faqs?"))
      return json(200, { items: [{ id: "FAQ-021", category: "groups", question: "How do I create a GroupWealth account?", aliases: [], keywords: [],
        answer: "Open Profile > GroupWealth > +.", language: "en", status: "draft", version: 1, sources: [], review_note: "", sensitive_effective: false,
        eligible: true, eligibility: "draft (academic demonstration mode: unverified)",
        translations: { fj: { question: "Au na dolava vakacava e dua na akaude ni ilawalawa?", answer: "Dolava na GroupWealth.", aliases: [], status: "draft",
          provenance: "AI translation; native speaker review required", source_type: "ai_translation", source_type_label: "AI translation (needs native-speaker review)",
          sources: [{ id: "fijian_docx", page: "3" }], source_answer: "Original historical text", version: 1, eligible: true,
          eligibility: "fj answer draft (academic demonstration mode: unverified)" } } }], count: 1, categories: ["groups"], version: "r42-abc" });
    if (url.includes("/translations/fj/status")) {
      translationCalls.push(body);
      return json(200, { id: "FAQ-021", lang: "fj", status: body.status });
    }
    if (/\/api\/support\/admin\/faqs\/FAQ-021$/.test(url)) return json(200, { record: {}, history: [], checks: { possible_duplicates: [], possible_conflicts: [] } });
    if (url.endsWith("/api/support/admin/website/check"))
      return json(200, { started: false, result: { status: "ok", started_at: "x", trigger: "simulation", simulation: body.simulation, pages_checked: 2,
        changes: [{ url: "https://sole-fintech.com/support/faq/", change_type: "changed" }], review_items_added: ["WEB-0001"], errors: [], baseline_run: false } });
    if (url.includes("/api/support/admin/website/review")) return json(200, { items: [] });
    return json(404, { detail: "not mocked" });
  });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("customer support answers", () => {
  it("shows a grounded answer with its 'Based on' sources, no per-answer demo badge, and the support trace", async () => {
    const user = userEvent.setup();
    render(<AgentView />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument());
    await user.type(screen.getByLabelText("Message to the assistant"), "How do I create a GroupWealth account?");
    await user.click(screen.getByRole("button", { name: "Send" }));
    const msg = await screen.findByTestId("assistant-message");
    expect(msg).toHaveAttribute("data-type", "SUPPORT_ANSWER");
    expect(within(msg).queryByTestId("support-demo-label")).not.toBeInTheDocument();      // no per-answer badge
    expect(msg).not.toHaveTextContent("Unverified demonstration content");
    expect(within(msg).getByTestId("support-sources")).toHaveTextContent("How do I create a GroupWealth account?");
    expect(within(msg).getByRole("link", { name: "Sole FAQ" })).toHaveAttribute("href", "https://sole-fintech.com/faq.pdf");
    expect(screen.getByTestId("tech-support-gate")).toHaveTextContent("instruction");
    expect(screen.getByTestId("tech-support-retrieval")).toHaveTextContent("not a");
    expect(screen.getByTestId("tech-support-hits")).toHaveTextContent("0.490");
    const ans = screen.getByTestId("tech-support-answer");
    expect(ans).toHaveTextContent("prepared answer (no LLM text)");
    expect(ans).toHaveTextContent("answer language fj");
    expect(ans).toHaveTextContent("official Sole source, adapted");
    expect(ans).toHaveTextContent("retrieval confidence 0.524");
  });

  it("shows an escalation without claiming a ticket and offers what the assistant can do", async () => {
    const user = userEvent.setup();
    render(<AgentView />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument());
    await user.type(screen.getByLabelText("Message to the assistant"), "Where is my RIA transfer?");
    await user.click(screen.getByRole("button", { name: "Send" }));
    const msg = await screen.findByTestId("assistant-message");
    expect(msg).toHaveAttribute("data-type", "SUPPORT_ESCALATION");
    expect(within(msg).getByTestId("support-escalation")).toHaveTextContent("No support ticket was created");
    expect(within(msg).getByRole("button", { name: "Show my recent transactions" })).toBeInTheDocument();
  });

  it("labels support sample questions separately from transactional commands", async () => {
    const user = userEvent.setup();
    render(<AgentView />);
    const tabs = within(await screen.findByRole("tablist", { name: "Sample command languages" })).getAllByRole("tab");
    await user.click(tabs.find((t) => t.textContent === "Support: English")!);
    expect(screen.getByTestId("support-samples-note")).toHaveTextContent("never moves money");
    expect(within(screen.getByLabelText("Sample support questions")).getByRole("button", { name: /How do I pay my EFL bill\?/ })).toBeInTheDocument();
  });

  it("hides the technical panel when the backend says debug information is not visible (production)", async () => {
    debugVisible = false;
    render(<AgentView />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument());
    await waitFor(() => expect(screen.queryByTestId("tech-panel")).not.toBeInTheDocument());
  });
});

describe("retrieval debugging", () => {
  it("shows the question type, standalone query, mode and each retriever's results", async () => {
    const user = userEvent.setup();
    render(<AgentView />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument());
    await user.type(screen.getByLabelText("Message to the assistant"), "What documents do I need?");
    await user.click(screen.getByRole("button", { name: "Send" }));
    await screen.findByTestId("assistant-message");
    expect(screen.getByTestId("tech-support-resolution")).toHaveTextContent("follow-up");
    expect(screen.getByTestId("tech-support-resolution")).toHaveTextContent("previous topic: GroupWealth");
    expect(screen.getByTestId("tech-support-resolution")).toHaveTextContent("What documents do I need for GroupWealth?");
    expect(screen.getByTestId("tech-support-mode")).toHaveTextContent("hybrid");
    expect(screen.getByTestId("tech-support-mode")).toHaveTextContent("cache: not applicable");
    expect(screen.getByTestId("tech-support-retrievers")).toHaveTextContent("TF-IDF: FAQ-020 0.440");
    expect(screen.getByTestId("tech-support-retrievers")).toHaveTextContent("semantic: FAQ-020 0.810");
    expect(screen.getByTestId("tech-support-hits")).toHaveTextContent("0.440 / 0.810");
  });

  it("switches the retrieval mode from the development selector", async () => {
    const user = userEvent.setup();
    render(<AgentView />);
    const selector = await screen.findByTestId("retrieval-mode-selector");
    expect(within(selector).getByTestId("retrieval-mode-hybrid")).toHaveAttribute("aria-checked", "true");
    await user.click(within(selector).getByTestId("retrieval-mode-semantic"));
    await waitFor(() => expect(within(selector).getByTestId("retrieval-mode-semantic")).toHaveAttribute("aria-checked", "true"));
    expect(settingsCalls).toEqual([{ threshold: null, top_k: null, retrieval_mode: "semantic" }]);
  });

  it("does not show the selector when debug information is hidden (production)", async () => {
    debugVisible = false;
    render(<AgentView />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument());
    expect(screen.queryByTestId("retrieval-mode-selector")).not.toBeInTheDocument();
  });
});

describe("Knowledge Base admin", () => {
  it("shows the summary statistics, the FAQ list and runs the labelled website simulation", async () => {
    const user = userEvent.setup();
    render(<KnowledgeAdminView />);
    expect(await screen.findByTestId("kb-total")).toHaveTextContent("42");
    expect(screen.getByTestId("kb-mode")).toHaveTextContent("Academic demonstration mode");
    for (const label of ["Approved", "Draft", "Blocked", "Categories", "Languages", "Pending website updates", "Unresolved gaps", "Last index rebuild",
      "Last website check"])
      expect(within(screen.getByTestId("kb-stats")).getByText(label)).toBeInTheDocument();
    expect(await within(await screen.findByTestId("kb-faq-list")).findByText("How do I create a GroupWealth account?")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: /Website updates/ }));
    await user.click(screen.getByTestId("kb-sim-v2"));
    expect(await screen.findByTestId("kb-website-last")).toHaveTextContent("1 change(s)");
  });

  it("edits the iTaukei version separately: own status, provenance, audit-only source text, approval", async () => {
    const user = userEvent.setup();
    render(<KnowledgeAdminView />);
    const list = await screen.findByTestId("kb-faq-list");
    expect(await within(list).findByText("fj: draft")).toBeInTheDocument();
    await user.click(await within(list).findByText("How do I create a GroupWealth account?"));
    const panel = await screen.findByTestId("kb-translation-fj");
    expect(within(panel).getByTestId("kb-translation-status")).toHaveTextContent("AI translation (needs native-speaker review)");
    expect(within(panel).getByTestId("kb-fj-source-answer")).toHaveTextContent("audit only");
    expect(within(panel).getByTestId("kb-fj-question")).toHaveValue("Au na dolava vakacava e dua na akaude ni ilawalawa?");
    await user.click(within(panel).getByTestId("kb-fj-approve"));
    await waitFor(() => expect(translationCalls).toEqual([{ status: "approved", note: "" }]));
  });

  it("explains when administration is disabled", async () => {
    vi.stubGlobal("fetch", () => json(404, { detail: "Not found" }));
    render(<KnowledgeAdminView />);
    expect(await screen.findByRole("alert")).toHaveTextContent("disabled");
  });
});
