import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MultilingualView } from "../components/MultilingualView";
import type { MultilingualConfig, UnifiedPrediction } from "../types";

// Mock backend. Predictions here are hand-made test doubles (not model output): they exercise the UI logic only.
const GF_CLASSES = ["TRANSFER_MONEY", "CHECK_BALANCE", "VIEW_TRANSACTIONS", "WITHDRAW_MONEY", "BILL_PAY", "HELP_SUPPORT", "MANAGE_CONTACTS", "VIEW_GROUP"];
const EN_CLASSES = [...GF_CLASSES, "CHECK_SPENDING"];

let goldfishAvailable = true;
const CONFIG = (): MultilingualConfig => ({
  english_default: "tfidf",
  fijian_default: "goldfish_fijian",
  languages: ["auto", "en", "fj", "mixed"],
  language_detection: { method: "rule_based_lexicon", version: 1, uncertain_policy: "ask" },
  evaluation: null,
  models: [
    { id: "tfidf", name: "TF-IDF + Logistic Regression", classes: EN_CLASSES, n_classes: 9, available: true, unavailable_reason: null, loaded: false,
      confidence_type: "uncalibrated", gate: "single", trained_on: "English", default_for: "english", default_threshold: 0.404 },
    { id: "goldfish_fijian", name: "Fine-tuned Goldfish Fijian", classes: GF_CLASSES, n_classes: 8, available: goldfishAvailable,
      unavailable_reason: goldfishAvailable ? null : "Goldfish weights not found", loaded: false, confidence_type: "calibrated",
      gate: "three-tier", trained_on: "3 languages", default_for: "fijian_present", temperature: 1.46, open_threshold: 0.988,
      menu_threshold: 0.36, menu_size: 3 },
  ],
});

function probs(classes: string[], top: string, p: number) {
  const rest = (1 - p) / (classes.length - 1);
  return Object.fromEntries(classes.map((c) => [c, c === top ? p : rest]));
}

function prediction(text: string, body: Record<string, unknown>): UnifiedPrediction {
  const manual = body.language && body.language !== "auto";
  const fijian = manual ? body.language !== "en" : /\b(au|vei|na)\b/i.test(text);
  if (!manual && !body.preferred_language && /^(Balance|50|EFL)$/.test(text)) {
    return {
      original_input: text, input_language: "undetermined", input_language_source: "automatic", language_route: "uncertain",
      language_confidence: null, language_detection: { route: "uncertain", input_language: "undetermined", method: "rule_based_lexicon_v2", confidence: null,
        fijian_markers_found: [], english_markers_found: [], reason: "no language evidence", latency_ms: 0.01 },
      model: null, model_name: null, model_selection: "none", intent: null, confidence: null, confidence_type: null, uncalibrated_confidence: null,
      top_predictions: [], routing_action: "CLARIFY_LANGUAGE", menu_options: ["en", "fj"], gate: { type: "language", reason: "no language evidence" },
      response_language: null, language_switch_detected: false, supported_intents: [], probabilities: {}, uncalibrated_probabilities: {},
      latency_ms: 0.02, latency_breakdown: { language_detection_ms: 0.01, inference_ms: 0 }, notes: [],
    };
  }
  const model = (body.model as string | null) ?? (fijian ? "goldfish_fijian" : "tfidf");
  const gf = model === "goldfish_fijian";
  const classes = gf ? GF_CLASSES : EN_CLASSES;
  const p = probs(classes, "TRANSFER_MONEY", gf ? 0.995 : 0.9);
  return {
    original_input: text, input_language: manual ? String(body.language) : fijian ? "fj" : "en",
    input_language_source: manual ? "manual" : "automatic", language_route: fijian ? "fijian_present" : "english", language_confidence: null,
    language_detection: { route: fijian ? "fijian_present" : "english", input_language: fijian ? "fj" : "en", method: "rule_based_lexicon_v2",
      confidence: null, fijian_markers_found: fijian ? ["au"] : [], english_markers_found: [], reason: fijian ? "iTaukei word(s) present: au" : "English word(s)", latency_ms: 0.01 },
    model, model_name: gf ? "Fine-tuned Goldfish Fijian" : "TF-IDF + Logistic Regression", model_selection: body.model ? "manual_override" : "default_for_language",
    intent: "TRANSFER_MONEY", confidence: p.TRANSFER_MONEY, confidence_type: gf ? "calibrated" : "uncalibrated", uncalibrated_confidence: gf ? 0.9997 : 0.9,
    top_predictions: Object.entries(p).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([intent, confidence]) => ({ intent, confidence })),
    routing_action: "ACCEPT_INTENT", menu_options: [],
    gate: gf ? { type: "three_tier", open_threshold: 0.988, menu_threshold: 0.36, menu_size: 3, temperature: 1.46, reason: "" } : { type: "single_threshold", threshold: 0.404, reason: "" },
    response_language: (body.preferred_language as "en" | "fj" | null) ?? (fijian ? "fj" : "en"), language_switch_detected: false,
    supported_intents: classes, probabilities: p, uncalibrated_probabilities: p, latency_ms: 12, latency_breakdown: { language_detection_ms: 0.01, inference_ms: 11 }, notes: [],
  };
}

type Call = { url: string; body: Record<string, unknown> | null };
let calls: Call[] = [];
const routeCalls = () => calls.filter((c) => c.url === "/api/route");
const json = (status: number, body: unknown) =>
  Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));

beforeEach(() => {
  calls = [];
  goldfishAvailable = true;
  vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    calls.push({ url, body });
    if (url === "/api/multilingual/config") return json(200, CONFIG());
    if (url === "/api/route") return json(200, prediction(body.text, body));
    if (url === "/api/route/compare")
      return json(200, ["tfidf", "goldfish_fijian"].map((m) => ({ model: m, ok: true, prediction: prediction(body.text, { ...body, model: m }) })));
    return json(404, { detail: "not found" });
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function ready() {
  render(<MultilingualView />);
  await waitFor(() => expect(screen.getByText(/Fijian and mixed → Fine-tuned Goldfish Fijian/)).toBeInTheDocument());
}

describe("MultilingualView", () => {
  it("offers English, Fijian, mixed, unsupported and ambiguous samples with their sources", async () => {
    await ready();
    const tabs = within(screen.getByRole("tablist", { name: "Multilingual sample categories" })).getAllByRole("tab").map((t) => t.textContent);
    expect(tabs).toEqual(["English", "Fijian", "Mixed Fijian-English", "Unsupported", "Language unclear"]);
    expect(screen.getAllByText("v6 demo").length).toBeGreaterThan(0);
    expect(screen.getByText(/not an independent evaluation set/)).toBeInTheDocument();
  });

  it("routes a Fijian sample to Goldfish with calibrated confidence and a Fijian response", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("tab", { name: "Fijian" }));
    await user.click(screen.getByRole("button", { name: /Au via vakauta na ilavo vei Jone/ }));
    await waitFor(() => expect(screen.getByTestId("classifier")).toHaveTextContent("Fine-tuned Goldfish Fijian"));
    expect(routeCalls().at(-1)!.body).toMatchObject({ language: "auto", model: null, preferred_language: null });
    expect(screen.getByTestId("routing-action")).toHaveTextContent("Open the workflow");
    expect(screen.getByTestId("response-language")).toHaveTextContent("Fijian (iTaukei)");
    expect(screen.getByTestId("confidence-type")).toHaveTextContent("calibrated confidence");
    expect(screen.getByTestId("language-route")).toHaveTextContent("Fijian present");
  });

  it("keeps English on TF-IDF with its own threshold; Goldfish sliders do not affect it", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("button", { name: /Send \$50 to Jone/ }));
    await waitFor(() => expect(screen.getByTestId("classifier")).toHaveTextContent("TF-IDF + Logistic Regression"));
    expect(screen.getByTestId("confidence-type")).toHaveTextContent("uncalibrated");
    const n = routeCalls().length;
    fireEvent.change(screen.getByLabelText("Open the workflow at ≥"), { target: { value: "1" } });
    expect(screen.getByTestId("routing-action")).toHaveTextContent("Open the workflow");
    fireEvent.change(screen.getByLabelText("Accept at ≥"), { target: { value: "0.95" } });
    expect(screen.getByTestId("routing-action")).toHaveTextContent("Not understood");
    expect(routeCalls().length).toBe(n); // re-decided locally, no new inference
  });

  it("moves a Goldfish result between the three tiers when its thresholds change (no re-inference)", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("tab", { name: "Mixed Fijian-English" }));
    await user.click(screen.getByRole("button", { name: /Au via send taka \$50 vei Jone/ }));
    await waitFor(() => expect(screen.getByTestId("routing-action")).toHaveTextContent("Open the workflow"));
    const n = routeCalls().length;
    fireEvent.change(screen.getByLabelText("Open the workflow at ≥"), { target: { value: "0.999" } });
    expect(screen.getByTestId("routing-action")).toHaveTextContent("Show a menu");
    expect(within(screen.getByTestId("menu-options")).getAllByRole("listitem").map((l) => l.textContent)).toContain("Something else");
    fireEvent.change(screen.getByLabelText("Show a menu at ≥"), { target: { value: "0.998" } });
    expect(screen.getByTestId("routing-action")).toHaveTextContent("Not understood");
    expect(routeCalls().length).toBe(n);
    await user.click(screen.getByRole("button", { name: "Reset all to defaults" }));
    expect(screen.getByTestId("routing-action")).toHaveTextContent("Open the workflow");
  });

  it("asks for the language when it is unclear, then re-runs with the customer's choice", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("tab", { name: "Language unclear" }));
    await user.click(screen.getByRole("button", { name: /“Balance”/ }));
    await waitFor(() => expect(screen.getByTestId("routing-action")).toHaveTextContent("Language unclear"));
    expect(screen.getByTestId("classifier")).toHaveTextContent("None (no model run)");
    expect(screen.queryByText("Benchmark on This Command")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "iTaukei (Fijian)" }));
    await waitFor(() => expect(routeCalls().at(-1)!.body).toMatchObject({ text: "Balance", language: "fj" }));
    await waitFor(() => expect(screen.getByTestId("classifier")).toHaveTextContent("Fine-tuned Goldfish Fijian"));
  });

  it("sends manual language, preferred language and model overrides", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("radio", { name: "Mixed" }));
    await user.selectOptions(screen.getByLabelText("Customer's preferred language"), "fj");
    await user.selectOptions(screen.getByLabelText("Classifier"), "tfidf");
    await user.type(screen.getByLabelText("Customer command"), "50 dollars{Enter}");
    await waitFor(() => expect(routeCalls().at(-1)!.body).toMatchObject({ text: "50 dollars", language: "mixed", preferred_language: "fj", model: "tfidf" }));
    await waitFor(() => expect(screen.getByTestId("classifier")).toHaveTextContent("manual override"));
  });

  it("compares the benchmark models on demand, labelling confidence types", async () => {
    const user = userEvent.setup();
    await ready();
    await user.click(screen.getByRole("button", { name: /Send \$50 to Jone/ }));
    await waitFor(() => expect(screen.getByTestId("ml-result")).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Compare all models" }));
    await waitFor(() => expect(screen.getByTestId("ml-compare-goldfish_fijian")).toHaveTextContent("(calibrated)"));
    expect(screen.getByTestId("ml-compare-tfidf")).toHaveTextContent("(uncalibrated)");
    expect(screen.getByText(/never compared to choose a model/)).toBeInTheDocument();
  });

  it("explains when the Goldfish weights are missing", async () => {
    goldfishAvailable = false;
    await ready();
    expect(screen.getByRole("alert")).toHaveTextContent("Goldfish weights not found");
  });
});
