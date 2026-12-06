import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AgentView } from "../components/AgentView";
import { BucketIcon, BucketList, BucketPicker, safeDisplay, SavingsProgress } from "../components/Buckets";
import type { AgentTurnResult, Bucket, Draft } from "../types";

// Hand-made backend doubles (not model output). Presentation classes are whatever the "backend" sends.
const elec: Bucket = { bucket_id: "BKT-302", name: "Electricity", category: "Utilities", subcategory: "Electricity", balance: "40.00",
  available_balance: "40.00", currency: "FJD", policy_class: "ordinary", is_locked: false, restrictions: [],
  display: { background_class: "bg-orange", icon_class: "bi-lightning-charge" } };
const groc: Bucket = { ...elec, bucket_id: "BKT-303", name: "Groceries", category: "Groceries", subcategory: "Groceries", balance: "30.00",
  available_balance: "30.00", display: { background_class: "bg-pink", icon_class: "bi-cart" } };
const savings: Bucket = { ...elec, bucket_id: "BKT-304", name: "Locked Savings", category: "Savings", subcategory: "General Savings",
  balance: "50.00", available_balance: "50.00", policy_class: "savings", is_locked: true, restrictions: ["SAVINGS_LOCKED"],
  display: { background_class: "bg-green", icon_class: "bi-piggy-bank" } };

describe("bucket presentation", () => {
  afterEach(cleanup);

  it("renders the backend's classes and falls back safely for invalid ones", () => {
    render(<BucketIcon display={elec.display} />);
    const icon = screen.getByTestId("bucket-icon");
    expect(icon).toHaveClass("sole-bucket-icon", "bg-orange");
    expect(icon.querySelector("i")).toHaveClass("bi", "bi-lightning-charge");
    expect(safeDisplay({ background_class: "bg-<script>", icon_class: "bi-cart" })).toMatchObject({ background_class: "bg-gray", fallback: true });
    expect(safeDisplay({ background_class: "bg-pink", icon_class: "javascript:alert(1)" }).icon_class).toBe("bi-wallet2");
    expect(safeDisplay(undefined).background_class).toBe("bg-gray");
  });

  it("changing the backend's metadata changes the rendering (no frontend category mapping)", () => {
    render(<BucketList buckets={[{ ...elec, display: { background_class: "bg-purple", icon_class: "bi-bank" } }]} lang="en" />);
    expect(screen.getByTestId("bucket-icon")).toHaveClass("bg-purple");
    expect(screen.getByTestId("bucket-icon").querySelector("i")).toHaveClass("bi-bank");
  });

  it("shows lock status and totals in the bucket list", () => {
    render(<BucketList buckets={[elec, savings]} totals={{ wallet_balance: "90.00", unrestricted_funds: "40.00", locked_savings: "50.00", restricted_investments: "0.00" }} lang="en" />);
    expect(screen.getByText("Locked")).toBeInTheDocument();
    expect(screen.getByTestId("bucket-totals")).toHaveTextContent("Unrestricted");
    expect(screen.getByTestId("bucket-totals")).toHaveTextContent("FJD 40.00");
  });

  it("offers only eligible buckets as options and explains the others", async () => {
    const picked: Bucket[] = [];
    const user = userEvent.setup();
    render(<BucketPicker options={[elec, groc]} ineligible={[{ ...savings, reason: "SAVINGS_LOCKED", reason_text: "locked until its goal is reached" }]} lang="en" onPick={(b) => picked.push(b)} />);
    const options = screen.getAllByTestId("bucket-option");
    expect(options).toHaveLength(2);
    expect(screen.getByTestId("ineligible-buckets")).toHaveTextContent("Locked Savings");
    expect(within(screen.getByTestId("ineligible-buckets")).queryByRole("button")).toBeNull();
    await user.click(options[1]);
    expect(picked.map((b) => b.bucket_id)).toEqual(["BKT-303"]);
  });

  it("recipient bucket options never show balances", () => {
    const rb: Bucket = { bucket_id: "RB-JR-2", name: "School Fees", category: "Education", subcategory: "Education", accepts_incoming_transfers: true,
      display: { background_class: "bg-green", icon_class: "bi-layers-half" } };
    render(<BucketPicker options={[rb]} lang="en" recipient onPick={() => undefined} />);
    expect(screen.getByTestId("recipient-bucket-picker")).not.toHaveTextContent("FJD");
  });

  it("renders savings progress from backend values", () => {
    render(<SavingsProgress rows={[{ ...savings, goal_amount: "200.00", remaining_to_goal: "150.00", progress_percent: 25, goal_reached: false }]} lang="en" />);
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "25");
    expect(screen.getByTestId("savings-progress")).toHaveTextContent("FJD 150.00 to go");
  });
});

// ---------------------------------------------------------------- AgentView flows
let calls: { url: string; body: Record<string, unknown> | null }[] = [];

const composite: Draft = {
  draft_id: "DRF-C", type: "transfer", status: "prepared", version: 1, recipient_type: "contact", recipient_id: "CON-301", recipient_name: "Jone Ratu",
  amount: "60.00", fee: "0.25", total: "60.25", currency: "FJD", expires_in_seconds: 600, composite: true, plan_hash: "abc123",
  source_bucket: { ...elec, balance_before: "40.00", balance_after: "0.00" },
  destination_bucket: { bucket_id: "RB-JR-1", name: "Disposable", owner: "recipient", default_destination: true, display: { background_class: "bg-pink", icon_class: "bi-cash-coin" } },
  movements: [{ from_bucket: groc, to_bucket: elec, amount: "20.25", fee: "0.00" }], internal_movement_count: 1,
  fee_savings: { amount: "0.25", comparison: "2 separate payments x fee" }, total_fees: "0.25", total_wallet_deduction: "60.25",
  resulting_balances: [{ ...elec, before: "40.00", after: "0.00" }, { ...groc, before: "30.00", after: "9.75" }],
};

function reply(body: Record<string, unknown>): AgentTurnResult {
  const base = { conversation_id: "CONV-1", conversation_state: {}, trace: null as unknown as AgentTurnResult["trace"] };
  if (body.selected_bucket_id)
    return { ...base, response: { type: "NAVIGATE_TO_TRANSFER_CONFIRMATION", message: "Please review.", language: "en", conversation_id: "CONV-1",
      draft_id: "DRF-1", data: { draft: { ...composite, draft_id: "DRF-1", composite: false, movements: undefined, amount: "30.00", total: "30.25" } },
      ui_action: "OPEN_TRANSFER_CONFIRMATION", screen: null } };
  if (body.text === "Send $30 to Jone Ratu")
    return { ...base, response: { type: "BUCKET_SELECTION_REQUIRED", message: "Which bucket would you like to send $30 to Jone Ratu from?", language: "en",
      conversation_id: "CONV-1", draft_id: null, data: { bucket_options: [elec, groc], bucket_selection: { purpose: "source", ineligible: [] } },
      ui_action: "SHOW_SOURCE_BUCKET_PICKER", screen: null } };
  return { ...base, response: { type: "NAVIGATE_TO_CONSOLIDATED_PAYMENT_CONFIRMATION", message: "None of your buckets has enough on its own...",
    language: "en", conversation_id: "CONV-1", draft_id: "DRF-C", data: { draft: composite }, ui_action: "OPEN_CONSOLIDATED_PAYMENT_CONFIRMATION", screen: null } };
}

const json = (status: number, body: unknown) =>
  Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));

describe("bucket flows in the assistant", () => {
  beforeEach(() => {
    calls = [];
    vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const body = init?.body ? JSON.parse(String(init.body)) : null;
      calls.push({ url, body });
      if (url === "/api/agent/config")
        return json(200, { settings: {}, provider: { provider: "mock", model: "scripted-policy", mock: true }, provider_error: null,
          modes: ["HYBRID_ALWAYS_LLM"], default_mode: "HYBRID_ALWAYS_LLM", business_date: "2026-11-20",
          customers: [{ customer_id: "CUST-003", name: "Salote Tuilau", simulated_demo_pin: "8642" }] });
      if (url === "/api/agent/session") return json(200, { session_token: "tok", customer_id: "CUST-003", name: "Salote" });
      if (url === "/api/agent/message") return json(200, reply(body));
      if (url.endsWith("/confirm")) return json(200, { ...composite, status: "confirmed" });
      if (url.endsWith("/authorize"))
        return json(200, { receipt_id: "RCPT-TX-5003", transaction_id: "TX-5003", draft_id: "DRF-C", type: "transfer", recipient_name: "Jone Ratu",
          amount: "60.00", fee: "0.25", total: "60.25", currency: "FJD", date: "2026-11-20", new_available_balance: "164.75", simulated: true,
          composite: true, total_wallet_deduction: "60.25", source_bucket: { ...elec, balance_after: "0.00" }, destination_bucket: composite.destination_bucket,
          movements: composite.movements, fee_savings: composite.fee_savings, resulting_balances: [{ ...elec, after: "0.00" }, { ...groc, after: "9.75" }] });
      return json(404, { detail: "not found" });
    });
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  async function start() {
    render(<AgentView />);
    await waitFor(() => expect(calls.some((c) => c.url === "/api/agent/session")).toBe(true));
  }

  it("a clicked source bucket is sent as selected_bucket_id and reaches the confirmation", async () => {
    const user = userEvent.setup();
    await start();
    await user.type(screen.getByLabelText("Message to the assistant"), "Send $30 to Jone Ratu");
    await user.click(screen.getByRole("button", { name: "Send" }));
    const options = await screen.findAllByTestId("bucket-option");
    await user.click(options[0]);
    await screen.findByTestId("confirmation-card");
    const sent = calls.filter((c) => c.url === "/api/agent/message").at(-1)!.body!;
    expect(sent.selected_bucket_id).toBe("BKT-302");
    expect(sent.selected_contact_id).toBeNull();
    expect(screen.getByTestId("confirm-source-bucket")).toHaveTextContent("Electricity");
  });

  it("a consolidated payment is one card, one button and one PIN; the receipt shows the movements", async () => {
    const user = userEvent.setup();
    await start();
    await user.type(screen.getByLabelText("Message to the assistant"), "Send $60 to Jone Ratu");
    await user.click(screen.getByRole("button", { name: "Send" }));
    const card = await screen.findByTestId("confirmation-card");
    expect(card).toHaveAttribute("data-composite", "true");
    expect(within(card).getByTestId("consolidation-movements")).toHaveTextContent("Groceries");
    expect(within(card).getByTestId("confirm-fee-savings")).toHaveTextContent("FJD 0.25");
    expect(within(card).getByTestId("confirm-wallet-deduction")).toHaveTextContent("FJD 60.25");
    expect(within(card).getByTestId("resulting-balances")).toHaveTextContent("FJD 9.75");
    const buttons = within(card).getAllByRole("button");
    expect(buttons.map((b) => b.textContent)).toEqual(["Confirm consolidation and transfer", "Cancel"]);
    await user.click(within(card).getByTestId("confirm-button"));
    const confirmCall = calls.find((c) => c.url.endsWith("/confirm"))!;
    expect(confirmCall.body).toEqual({ version: 1, plan_hash: "abc123" });
    await user.type(await screen.findByLabelText("Simulated PIN"), "8642");
    await user.click(screen.getByRole("button", { name: "Authorise" }));
    const receipt = await screen.findByTestId("receipt");
    expect(within(receipt).getByTestId("receipt-buckets")).toHaveTextContent("Groceries");
    expect(calls.filter((c) => c.url.endsWith("/authorize"))).toHaveLength(1);
  });
});
