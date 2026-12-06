import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AgentView } from "../components/AgentView";
import type { AgentTrace, AgentTurnResult, Draft } from "../types";

// Mock backend: hand-made test doubles (not model output) exercising the UI flow only.
type Call = { url: string; body: Record<string, unknown> | null; headers: Record<string, string> };
let calls: Call[] = [];
let authorized = 0;

const json = (status: number, body: unknown) =>
  Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));

const draft = (amount: string, id = "DRF-1"): Draft => ({
  draft_id: id, type: "transfer", status: "prepared", version: 1, recipient_type: "contact", recipient_id: "CON-103",
  recipient_name: "Mere Tawake", amount, fee: "0.25", total: (Number(amount) + 0.25).toFixed(2), currency: "FJD", expires_in_seconds: 600,
});

function trace(path: string, llm: number, mode = "HYBRID_ALWAYS_LLM"): AgentTrace {
  return {
    request_id: "r", original_input: "x", mode: mode as AgentTrace["mode"], path, routing_reason: path === "fast_path" ? "simple CHECK_BALANCE enquiry" : "mode: agent",
    fast_path: {}, language: { route: "english", input_language: "en", response_language: "en", evidence: "English word(s)" },
    classifier: { model: "tfidf", intent: "TRANSFER_MONEY", confidence: 0.99, confidence_type: "uncalibrated", routing_action: "ACCEPT_INTENT",
      top_predictions: [{ intent: "TRANSFER_MONEY", confidence: 0.99 }, { intent: "VIEW_GROUP", confidence: 0.005 }] },
    provider: { provider: "mock", model: "scripted-policy", mock: true }, llm_invoked: llm > 0, llm_calls: [],
    tool_calls: llm ? [{ tool: "prepare_transfer", ok: true, arguments: { contact_id: "CON-103", amount: "50.00" }, result: { total: "50.25" }, error: null, latency_ms: 1 }] : [],
    iterations: llm, final_response_type: "X", errors: [], notes: [], disagreements: [],
    totals: { llm_calls: llm, tool_calls: llm ? 1 : 0,
      usage: { calls: llm, input_tokens: llm ? 1200 : null, cached_input_tokens: 0, output_tokens: llm ? 40 : null, reasoning_tokens: 0, total_tokens: null, source: "estimated" },
      estimated_cost: llm ? { amount: 0, currency: "USD", status: "not_applicable" } : { amount: 0, currency: "USD", status: "no_llm_calls" },
      latency_ms: { classifier: 2, llm: 5, tools: 0.1, total: 9 } },
  };
}

function reply(text: string, body: Record<string, unknown>): AgentTurnResult {
  const base = { conversation_id: "CONV-1", conversation_state: {} };
  if (text === "Send $50 to Jone")
    return { ...base, trace: trace("agent", 2), response: { type: "CONTACT_SELECTION_REQUIRED", message: "Which Jone?", language: "en", conversation_id: "CONV-1",
      draft_id: null, data: { options: [{ contact_id: "CON-101", name: "Jone Waqainabete" }, { contact_id: "CON-102", name: "Jone Ratu" }] }, ui_action: "SHOW_CONTACT_PICKER", screen: null } };
  if (text === "Pay a bill")
    return { ...base, trace: { ...trace("agent", 3), response_handling: { outputs: [{ call: 1, purpose: "agent", format: "native_tool_call", native: true, tools: ["get_registered_billers"], error: null },
      { call: 2, purpose: "agent", format: "textual_tool_call", native: false, tools: ["respond"], error: null }], final_source: "local_parse", normalization_required: true,
      compatibility_parsing: true, regeneration: false, recovery_attempts: 0, validation_errors: [], recovery_outcome: "recovered_locally", exposure_cleaned: [],
      template_fallback: false, upgraded_to_navigation: false, navigation: null, recovery_llm_calls: 0, recovery_usage: { input_tokens: null, output_tokens: null },
      recovery_estimated_cost: { amount: 0, currency: "USD", status: "no_llm_calls" }, recovery_latency_ms: 0, native_tool_calling_used: true, all_outputs_native: false } },
      response: { type: "CLARIFICATION_REQUIRED", message: "Which bill would you like to pay?", language: "en", conversation_id: "CONV-1", draft_id: null,
        data: { choices: [{ label: "Energy Fiji Limited (EFL)" }, { label: "Water Authority of Fiji (WAF)" }] }, ui_action: null, screen: null } };
  if (text === "How much money do I have?")
    return { ...base, trace: trace("fast_path", 0, String(body.mode)), response: { type: "SHOW_BALANCE", message: "Your available balance is FJD 1250.75.", language: "en",
      conversation_id: "CONV-1", draft_id: null, data: { balance: { available_balance: "1250.75", wallet_balance: "1280.75", pending_holds: "30.00", currency: "FJD", as_of: "2026-11-20" } },
      ui_action: "SHOW_BALANCE_CARD", screen: null } };
  if (text.startsWith("Au via vakauta e lima")) {
    const d = { ...draft("5.00"), recipient_name: "Mere Tawake" };
    const tr: AgentTrace = { ...trace("agent", 3),
      language: { route: "fijian_present", input_language: "fj", source: "automatic", detected_language: "fj", certainty: "high", evidence_count: 6,
        response_language: "fj", switch: { detected: false, applied: false }, follow_up: false, evidence: "iTaukei: au, vakauta, e, lima, na, dola, vei; no English words" },
      classifier: { model: "goldfish_fijian", intent: "TRANSFER_MONEY", confidence: 0.97, confidence_type: "calibrated", routing_action: "ACCEPT_INTENT", top_predictions: [{ intent: "TRANSFER_MONEY", confidence: 0.97 }] },
      entities: { amount: { status: "unique", value: "5.00", source_text: "lima na dola", candidates: [], reason: "currency unit or sign" }, recipient: "Mere", biller: null,
        bill_category: null, currency: "FJD", transaction_type: "transfer", account_reference: null, date_range: null, transaction_count: null, remaining_balance: null },
      localization: { response_language: "fj", template_key: "transfer_confirmation", deterministic_template: true, template_review: "PENDING_FLUENT_SPEAKER_REVIEW",
        llm_generated_text: false, reply_language_detected: null, normalization_used: true } };
    return { ...base, conversation_state: { draft: d }, trace: tr, response: { type: "NAVIGATE_TO_TRANSFER_CONFIRMATION",
      message: "Kerekere raica na nomu vakau ilavo e FJD 5.00 vei Mere Tawake.", language: "fj", conversation_id: "CONV-1", draft_id: d.draft_id, data: { draft: d },
      ui_action: "OPEN_TRANSFER_CONFIRMATION", screen: null } };
  }
  const amount = text.includes("75") ? "75.00" : "50.00";
  const d = draft(amount, amount === "75.00" ? "DRF-2" : "DRF-1");
  if (body.selected_contact_id) d.recipient_name = "Jone Ratu";
  return { ...base, conversation_state: { draft: d }, trace: trace("agent", 3), response: { type: "NAVIGATE_TO_TRANSFER_CONFIRMATION",
    message: "Please review the transfer.", language: "en", conversation_id: "CONV-1", draft_id: d.draft_id, data: { draft: d }, ui_action: "OPEN_TRANSFER_CONFIRMATION", screen: null } };
}

beforeEach(() => {
  calls = [];
  authorized = 0;
  vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    calls.push({ url, body, headers: (init?.headers ?? {}) as Record<string, string> });
    if (url === "/api/agent/config")
      return json(200, { settings: {}, provider: { provider: "mock", model: "scripted-policy", mock: true }, provider_error: null,
        modes: ["PREDICTIVE_ONLY", "LLM_ONLY", "HYBRID_ALWAYS_LLM", "HYBRID_SELECTIVE_LLM"], default_mode: "HYBRID_ALWAYS_LLM",
        business_date: "2026-11-20", customers: [{ customer_id: "CUST-001", name: "Litia Naivalu", simulated_demo_pin: "2468" }] });
    if (url === "/api/agent/session") return json(200, { session_token: "tok-123", customer_id: body.customer_id, name: "Litia" });
    if (url === "/api/agent/message") return json(200, reply(body.text, body));
    if (url.endsWith("/confirm")) return json(200, { ...draft("50.00"), status: "confirmed" });
    if (url.endsWith("/authorize")) {
      if (body.simulated_pin !== "2468") return json(400, { detail: { error: "AUTHORIZATION_FAILED", message: "The simulated PIN was not accepted." } });
      authorized += 1;
      return json(200, { receipt_id: "RCPT-TX-5001", transaction_id: "TX-5001", draft_id: "DRF-1", type: "transfer", recipient_name: "Mere Tawake",
        amount: "50.00", fee: "0.25", total: "50.25", currency: "FJD", date: "2026-11-20", new_available_balance: "1200.50", simulated: true });
    }
    if (url.endsWith("/cancel")) return json(200, { ...draft("50.00"), status: "cancelled" });
    return json(404, { detail: "not found" });
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function ready() {
  render(<AgentView />);
  await waitFor(() => expect(screen.getByTestId("provider-badge")).toHaveTextContent("mock: scripted, not an LLM"));
  await waitFor(() => expect(calls.some((c) => c.url === "/api/agent/session")).toBe(true));
}

describe("AgentView", () => {
  it("offers the four modes and the scenario samples, and sends the simulated session header", async () => {
    const user = userEvent.setup();
    await ready();
    const modes = within(screen.getByLabelText("Execution mode")).getAllByRole("option").map((o) => (o as HTMLOptionElement).value);
    expect(modes).toEqual(["PREDICTIVE_ONLY", "LLM_ONLY", "HYBRID_ALWAYS_LLM", "HYBRID_SELECTIVE_LLM"]);
    await user.click(screen.getByRole("button", { name: /Send \$50 to Mere/ }));
    await waitFor(() => expect(screen.getByTestId("confirmation-card")).toBeInTheDocument());
    const msg = calls.find((c) => c.url === "/api/agent/message")!;
    expect(msg.headers["X-Session"]).toBe("tok-123");
    expect(msg.body).toMatchObject({ text: "Send $50 to Mere", mode: "HYBRID_ALWAYS_LLM", conversation_id: null });
  });

  it("shows backend draft values, then confirm → simulated PIN → receipt, once", async () => {
    const user = userEvent.setup();
    await ready();
    await user.type(screen.getByLabelText("Message to the assistant"), "Send $50 to Mere{Enter}");
    const card = await screen.findByTestId("confirmation-card");
    expect(within(card).getByTestId("confirm-recipient")).toHaveTextContent("Mere Tawake");
    expect(within(card).getByTestId("confirm-fee")).toHaveTextContent("0.25");
    expect(within(card).getByTestId("confirm-total")).toHaveTextContent("50.25");
    await user.click(within(card).getByRole("button", { name: "Confirm Transfer" }));
    const dialog = await screen.findByRole("dialog", { name: "Simulated PIN authorisation" });
    expect(dialog).toHaveTextContent("not a real PIN");
    await user.type(within(dialog).getByLabelText("Simulated PIN"), "1111");
    await user.click(within(dialog).getByRole("button", { name: "Authorise" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("not accepted");
    await user.clear(within(dialog).getByLabelText("Simulated PIN"));
    await user.type(within(dialog).getByLabelText("Simulated PIN"), "2468");
    await user.click(within(dialog).getByRole("button", { name: "Authorise" }));
    expect(await screen.findByTestId("receipt")).toHaveTextContent("50.25");
    // heading = what the recipient receives; the fee and the total debit are shown separately
    expect(screen.getByTestId("receipt-heading")).toHaveTextContent("FJD 50.00 sent to Mere Tawake");
    expect(screen.getByTestId("receipt-heading")).not.toHaveTextContent("50.25");
    expect(screen.getByTestId("receipt-fee-line")).toHaveTextContent("Transaction fee FJD 0.25");
    expect(screen.getByTestId("receipt-fee-line")).toHaveTextContent("Total debit FJD 50.25");
    expect(authorized).toBe(1);
    expect(within(screen.getByTestId("confirmation-card")).queryByRole("button", { name: "Confirm Transfer" })).not.toBeInTheDocument();
    expect(calls.filter((c) => c.url === "/api/agent/message")).toHaveLength(1);   // the agent never authorises
  });

  it("disables an old confirmation once the amount changes", async () => {
    const user = userEvent.setup();
    await ready();
    await user.type(screen.getByLabelText("Message to the assistant"), "Send $50 to Mere{Enter}");
    await screen.findByTestId("confirmation-card");
    await user.type(screen.getByLabelText("Message to the assistant"), "actually make it $75{Enter}");
    await waitFor(() => expect(screen.getAllByTestId("confirmation-card")).toHaveLength(2));
    const [oldCard, newCard] = screen.getAllByTestId("confirmation-card");
    expect(oldCard).toHaveTextContent("no longer active");
    expect(within(newCard).getByTestId("confirm-total")).toHaveTextContent("75.25");
    expect(calls.filter((c) => c.url === "/api/agent/message").at(-1)!.body).toMatchObject({ conversation_id: "CONV-1" });
  });

  it("sends the chosen contact id for contact selection", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("button", { name: /Send \$50 to Jone/ }));
    const picker = await screen.findByLabelText("Choose a contact");
    await user.click(within(picker).getByRole("button", { name: "Jone Ratu" }));
    await waitFor(() => expect(calls.filter((c) => c.url === "/api/agent/message").at(-1)!.body).toMatchObject({ selected_contact_id: "CON-102", text: "Jone Ratu" }));
    expect(await screen.findByTestId("confirm-recipient")).toHaveTextContent("Jone Ratu");
  });

  it("technical panel shows zero LLM calls and cost for the fast path", async () => {
    const user = userEvent.setup();
    await ready();
    await user.selectOptions(screen.getByLabelText("Execution mode"), "HYBRID_SELECTIVE_LLM");
    await user.click(screen.getByRole("button", { name: /How much money do I have\?/ }));
    expect(await screen.findByTestId("balance-card")).toHaveTextContent("1,250.75");
    expect(screen.getByTestId("tech-llm")).toHaveTextContent("no · 0 calls");
    expect(screen.getByTestId("tech-cost")).toHaveTextContent("0 (no LLM call)");
    expect(screen.getByTestId("tech-path")).toHaveTextContent("fast_path");
  });

  it("technical panel shows classifier, tools and estimated-token labels for agent turns", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("button", { name: /Send \$50 to Mere/ }));
    await screen.findByTestId("confirmation-card");
    expect(screen.getByTestId("tech-classifier")).toHaveTextContent("tfidf: TRANSFER_MONEY");
    expect(screen.getByTestId("tech-tools")).toHaveTextContent("prepare_transfer");
    expect(screen.getByTestId("tech-tokens")).toHaveTextContent("estimated from request size (mock)");
    expect(screen.getByTestId("tech-cost")).toHaveTextContent("not applicable (mock provider)");
    await user.click(screen.getByRole("button", { name: "Hide technical panel" }));
    expect(screen.queryByTestId("tech-panel")).not.toBeInTheDocument();
  });
});

describe("customer-facing safety and selection UI", () => {
  it("never displays raw JSON, tool calls or internal identifiers", async () => {
    const { customerText } = await import("../components/AgentView");
    for (const bad of [
      'respond({"response_type": "CONTACT_SELECTION_REQUIRED", "message": "Which Jone?"})',
      '{"response_type": "MESSAGE", "message": "hi"}',
      "```json\n{\"name\": \"prepare_transfer\"}\n```",
      "I prepared DRF-BA54157A14 for CON-102",
      "search_contacts({search_term: 'Jone'})",
    ]) {
      expect(customerText(bad)).toBe("Sorry, I couldn't complete that request. Please try again.");
    }
    expect(customerText("Your available balance is FJD 1250.75.")).toBe("Your available balance is FJD 1250.75.");
  });

  it("confirmation card shows names and amounts, no draft or contact ids", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("button", { name: /Send \$50 to Mere/ }));
    const card = await screen.findByTestId("confirmation-card");
    expect(card).toHaveTextContent("Confirm Transfer");
    expect(card).toHaveTextContent("Sending to:");
    expect(card).toHaveTextContent("Transaction fee");
    expect(card).toHaveTextContent("Total debit");
    expect(card.textContent).not.toMatch(/DRF-|CON-/);
    expect(screen.getByTestId("chat-log").textContent).not.toMatch(/DRF-|CON-|response_type|\{"/);
  });

  it("lists contacts as numbered full names, with a masked secondary only for identical names", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("button", { name: /Send \$50 to Jone/ }));
    const picker = await screen.findByLabelText("Choose a contact");
    const items = within(picker).getAllByRole("button").map((b) => b.textContent);
    expect(items).toEqual(["1.Jone Waqainabete", "2.Jone Ratu"]);
    expect(picker.textContent).not.toMatch(/CON-/);
  });
});

describe("biller choices and recovery details", () => {
  it("biller options are clickable and send the name; the panel reports local recovery", async () => {
    const user = userEvent.setup();
    await ready();
    await user.type(screen.getByLabelText("Message to the assistant"), "Pay a bill{Enter}");
    const choices = await screen.findByLabelText("Choose an option");
    expect(screen.getByTestId("tech-response")).toHaveTextContent("Recovered locally (text/JSON tool call parsed and validated)");
    expect(screen.getByTestId("tech-response")).toHaveTextContent("textual_tool_call");
    await user.click(within(choices).getByRole("button", { name: "Energy Fiji Limited (EFL)" }));
    await waitFor(() => expect(calls.filter((c) => c.url === "/api/agent/message").at(-1)!.body).toMatchObject({ text: "Energy Fiji Limited (EFL)" }));
  });
});

describe("multilingual interaction components", () => {
  it("offers equivalent sample commands in English, iTaukei and mixed", async () => {
    const user = userEvent.setup();
    await ready();
    const tabs = within(screen.getByRole("tablist", { name: "Sample command languages" })).getAllByRole("tab");
    expect(tabs.map((t) => t.textContent)).toEqual([
      "English",
      "iTaukei (Fijian)",
      "Mixed iTaukei-English",
      "Buckets",
      "Budget & new buckets",
      "Support: English",
      "Support: iTaukei",
      "Support: mixed",
    ]);
    await user.click(tabs[1]);
    expect(within(screen.getByLabelText("Sample commands")).getByRole("button", { name: /E vica na ilavo e tiko ena noqu akaude/ })).toBeInTheDocument();
    expect(screen.getByText("iTaukei wording pending fluent-speaker review.")).toBeInTheDocument();
    await user.click(tabs[2]);
    expect(within(screen.getByLabelText("Sample commands")).getByRole("button", { name: /Au via check taka na noqu balance/ })).toBeInTheDocument();
  });

  it("an iTaukei conversation gets an iTaukei confirmation card, PIN dialog, error and receipt with backend values", async () => {
    const user = userEvent.setup();
    await ready();
    await user.type(screen.getByLabelText("Message to the assistant"), "Au via vakauta e lima na dola vei Mere{Enter}");
    const card = await screen.findByTestId("confirmation-card");
    expect(card).toHaveTextContent("Vakadeitaka na Vakau Ilavo");
    expect(card).toHaveTextContent("Isau ni veiqaravi");
    expect(within(card).getByTestId("confirm-amount")).toHaveTextContent("FJD 5.00");
    expect(within(card).getByTestId("confirm-total")).toHaveTextContent("5.25");
    expect(within(card).getByTestId("confirm-recipient")).toHaveTextContent("Mere Tawake");      // names are not translated
    await user.click(within(card).getByRole("button", { name: "Vakadeitaka na Vakau Ilavo" }));
    const dialog = await screen.findByRole("dialog", { name: "Vakadonuya ena PIN (vakatovotovo)" });
    await user.type(within(dialog).getByLabelText("PIN (vakatovotovo)"), "1111");
    await user.click(within(dialog).getByRole("button", { name: "Vakadonuya" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("E sega ni ciqomi na PIN.");
    await user.clear(within(dialog).getByLabelText("PIN (vakatovotovo)"));
    await user.type(within(dialog).getByLabelText("PIN (vakatovotovo)"), "2468");
    await user.click(within(dialog).getByRole("button", { name: "Vakadonuya" }));
    const receipt = await screen.findByTestId("receipt");
    expect(receipt).toHaveTextContent("Risiti (vakatovotovo)");
    expect(receipt).toHaveTextContent("vei Mere Tawake");
  });

  it("the technical panel shows the detected language, the classifier, the parsed amount and the template", async () => {
    const user = userEvent.setup();
    await ready();
    await user.type(screen.getByLabelText("Message to the assistant"), "Au via vakauta e lima na dola vei Mere{Enter}");
    await screen.findByTestId("confirmation-card");
    expect(screen.getByTestId("tech-language")).toHaveTextContent("iTaukei (Fijian)");
    expect(screen.getByTestId("tech-language")).toHaveTextContent("rule-based, no probability");
    expect(screen.getByTestId("tech-classifier")).toHaveTextContent("goldfish_fijian");
    expect(screen.getByTestId("tech-entities")).toHaveTextContent("5.00 (customer wrote “lima na dola”)");
    expect(screen.getByTestId("tech-entities")).toHaveTextContent("number normalisation used");
    expect(screen.getByTestId("tech-localization")).toHaveTextContent("transfer_confirmation");
    expect(screen.getByTestId("tech-localization")).toHaveTextContent("pending fluent speaker review");
  });
});
