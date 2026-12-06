import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BudgetPlanCard, SetupConfirmationCard, SetupReceipt } from "../components/Budget";
import { BucketList } from "../components/Buckets";
import type { Bucket, BudgetLine, BudgetPlanView, Draft, Receipt } from "../types";

// Hand-made backend doubles (the shape the backend returns; figures computed by the backend, not here).
const disp: Bucket = { bucket_id: "BKT-101", name: "Disposable", category: "Disposable", subcategory: "Disposable", balance: "180.75",
  held: "30.00", available_balance: "150.75", currency: "FJD", policy_class: "ordinary", display: { background_class: "bg-pink", icon_class: "bi-cash-coin" } };
const shop: Bucket = { bucket_id: "BKT-103", name: "Weekly Shopping", category: "Groceries", subcategory: "Groceries", balance: "95.00",
  available_balance: "95.00", display: { background_class: "bg-pink", icon_class: "bi-cart" } };
const car: Bucket = { bucket_id: "BKT-105", name: "New Car Fund", category: "Savings", subcategory: "General Savings", policy_class: "savings",
  display: { background_class: "bg-green", icon_class: "bi-piggy-bank" } };
const emer: Bucket = { ...car, bucket_id: "BKT-106", name: "Emergency Fund" };

function line(id: string, purpose: string, amount: string, resolution: BudgetLine["resolution"]): BudgetLine {
  return { line_id: id, purpose, amount, frequency: "fortnightly", plan_period_amount: amount, resolution };
}

const rent = line("L1", "rent", "200.00", { status: "new", proposal: { name: "Rent", category_key: "rent.rent", category: "Rent", subcategory: "Rent",
  display: { background_class: "bg-red", icon_class: "bi-house" }, restrictions: "No restrictions" } });
const groc = line("L2", "groceries", "100.00", { status: "existing", bucket: shop });
const sav = line("L5", "savings", "100.00", { status: "choose", candidates: [car, emer],
  new_option: { name: "Savings", category_key: "savings.general_savings", policy_class: "savings", display: { background_class: "bg-green", icon_class: "bi-piggy-bank" } } });

function plan(over: Partial<BudgetPlanView> = {}): BudgetPlanView {
  return { plan_id: "BGT-1", version: 1, currency: "FJD", frequency: "fortnightly", period_label: "fortnight", income: "800.00",
    income_frequency: "fortnightly", lines: [rent, groc, sav], total_allocated: "400.00", unallocated: "400.00", shortfall: null,
    over_budget: false, percent_allocated: "50.00", annual: { periods_per_year: 26, allocated: "10400.00", income: "20800.00", remaining: "10400.00", note: "Estimate" },
    counts: { existing: 1, new: 1, unresolved: 1, restricted: 0 }, ready: false,
    actions: { setup_only: false, fund_now: false, fund_existing: false },
    funding: { total_to_fund: "400.00", existing_only_total: "100.00", suggested_source: { ...disp, suggested: true, sufficient: false },
      source_options: [{ ...disp, suggested: true }, { ...shop, available_balance: "95.00" }] }, ...over };
}

describe("budget plan card", () => {
  afterEach(cleanup);

  it("shows backend totals, income vs wallet wording, a proportional bar with backend colours and line statuses", () => {
    render(<BudgetPlanCard plan={plan()} live lang="en" onOp={vi.fn()} />);
    expect(screen.getByTestId("budget-income")).toHaveTextContent("FJD 800.00 per fortnight");
    expect(screen.getByTestId("budget-planning-note")).toHaveTextContent("not money in your wallet");
    expect(screen.getByTestId("budget-allocated")).toHaveTextContent("FJD 400.00");
    expect(screen.getByTestId("budget-unallocated")).toHaveTextContent("FJD 400.00");
    expect(screen.getByTestId("budget-percent")).toHaveTextContent("50.00%");
    const segs = screen.getAllByTestId("budget-bar-segment");
    expect(segs).toHaveLength(3);
    expect(segs[0]).toHaveClass("bg-red");
    expect(segs[0].style.width).toBe("25%");
    expect(segs[2]).toHaveClass("bg-green");              // the new option's backend colour while undecided
    expect(screen.getByRole("img", { name: /50.00%/ })).toBeInTheDocument();
    expect(screen.getAllByTestId("budget-line-status").map((s) => s.dataset.status)).toEqual(["new", "existing", "choose"]);
    expect(screen.getByTestId("budget-annual")).toHaveTextContent("FJD 20,800.00");
  });

  it("hides every action while a line still needs a choice, and offers the choices", async () => {
    const onOp = vi.fn();
    render(<BudgetPlanCard plan={plan()} live lang="en" onOp={onOp} />);
    expect(screen.queryByTestId("budget-actions")).not.toBeInTheDocument();
    expect(screen.getByTestId("budget-resolve-first")).toBeInTheDocument();
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: /Emergency Fund/ }));
    expect(onOp).toHaveBeenCalledWith({ op: "choose", line_id: "L5", bucket_id: "BKT-106" }, "Emergency Fund");
    const goal = screen.getByTestId("budget-goal-input");
    const use = screen.getByRole("button", { name: "Use" });
    expect(use).toBeDisabled();                           // a new Savings bucket needs a goal from the customer
    await user.type(goal, "2000");
    await user.click(use);
    expect(onOp).toHaveBeenLastCalledWith(expect.objectContaining({ op: "choose", line_id: "L5", goal: "2000" }), expect.any(String));
  });

  it("edits, removes and adds lines through backend operations", async () => {
    const onOp = vi.fn();
    render(<BudgetPlanCard plan={plan()} live lang="en" onOp={onOp} />);
    const user = userEvent.setup();
    const amt = screen.getAllByTestId("budget-amount-input")[1];
    await user.clear(amt);
    await user.type(amt, "150{Enter}");
    expect(onOp).toHaveBeenCalledWith({ op: "set", line_id: "L2", amount: "150" }, "groceries: FJD 150.00");
    await user.click(screen.getByRole("button", { name: "Remove rent" }));
    expect(onOp).toHaveBeenCalledWith({ op: "remove", line_id: "L1" }, "Remove: rent");
    await user.type(screen.getByLabelText("Purpose"), "transport");
    await user.type(screen.getByLabelText("Amount"), "40");
    await user.click(screen.getByRole("button", { name: "+ Add" }));
    expect(onOp).toHaveBeenCalledWith({ op: "add", purpose: "transport", amount: "40" }, "Add: transport FJD 40.00");
  });

  it("never pre-selects a funding source; setup-only says no money moves", async () => {
    const onOp = vi.fn();
    const ready = plan({ ready: true, counts: { existing: 2, new: 1, unresolved: 0, restricted: 0 },
      actions: { setup_only: true, fund_now: true, fund_existing: true }, lines: [rent, groc] });
    render(<BudgetPlanCard plan={ready} live lang="en" onOp={onOp} />);
    const select = screen.getByTestId("budget-source-select") as HTMLSelectElement;
    expect(select.value).toBe("");
    expect(within(select).getByRole("option", { name: /Disposable .*suggested/ })).toBeInTheDocument();
    expect(screen.getByText("Setting up buckets moves no money.")).toBeInTheDocument();
    const user = userEvent.setup();
    await user.click(screen.getByTestId("budget-fund-now"));
    expect(onOp).toHaveBeenLastCalledWith({ op: "action", action: "fund_now" }, "Set up and fund now");    // backend asks
    await user.selectOptions(select, "BKT-101");
    expect(screen.getByText(/Held FJD 30.00/)).toBeInTheDocument();
    await user.click(screen.getByTestId("budget-fund-now"));
    expect(onOp).toHaveBeenLastCalledWith({ op: "action", action: "fund_now", source_bucket_id: "BKT-101" }, "Set up and fund now");
    await user.click(screen.getByTestId("budget-setup-only"));
    expect(onOp).toHaveBeenLastCalledWith({ op: "action", action: "setup_only" }, "Set up buckets only");
  });

  it("shows the shortfall in red when allocations exceed income, and an outdated card is read-only", () => {
    render(<BudgetPlanCard plan={plan({ over_budget: true, shortfall: "50.00", unallocated: "0.00" })} live={false} lang="en" onOp={vi.fn()} />);
    expect(screen.getByTestId("budget-unallocated")).toHaveTextContent("FJD 50.00");
    expect(screen.getByText("Over by")).toBeInTheDocument();
    expect(screen.queryAllByTestId("budget-amount-input")).toHaveLength(0);
    expect(screen.getByText(/plan has changed/)).toBeInTheDocument();
  });

  it("renders bucket names as text, never markup", () => {
    const evil = line("L9", "x", "1.00", { status: "existing", bucket: { ...shop, name: "<img src=x onerror=alert(1)>" } });
    const { container } = render(<BudgetPlanCard plan={plan({ lines: [evil] })} live lang="en" onOp={vi.fn()} />);
    expect(container.querySelector("img")).toBeNull();
    expect(screen.getByText("<img src=x onerror=alert(1)>")).toBeInTheDocument();
  });
});

const setupDraft = (over: Partial<Draft> = {}): Draft => ({ draft_id: "DRF-9", type: "bucket_setup", status: "prepared", version: 1,
  recipient_type: "setup", recipient_id: "BGT-1", recipient_name: "Budget setup", amount: "530.00", fee: "0.00", total: "530.00",
  currency: "FJD", expires_in_seconds: 600, plan_hash: "h", setup_kind: "budget", requires_pin: true, money_moves: true,
  new_buckets: [{ name: "Rent", category_key: "rent.rent", category: "Rent", subcategory: "Rent", initial_balance: "0.00",
    display: { background_class: "bg-red", icon_class: "bi-house" }, restrictions: "No restrictions: it can fund transfers and bill payments." }],
  allocations: [{ to: { bucket_id: "", name: "Rent", new: true, balance_before: "0.00", balance_after: "200.00" }, amount: "200.00", fee: "0.00", purposes: ["rent"] },
    { to: { ...shop, new: false, balance_before: "95.00", balance_after: "195.00" }, amount: "100.00", fee: "0.00", purposes: ["groceries", "food"], combined_lines: true }],
  retained: [], total_allocated: "530.00", total_fees: "0.00",
  source_bucket: { ...disp, balance_before: "820.00", balance_after: "290.00", available_before: "820.00", held: "0.00" },
  wallet_balance_before: "1400.00", wallet_balance_after: "1400.00", ...over });

describe("setup confirmation and receipts", () => {
  afterEach(cleanup);

  it("lists new buckets, the source, every allocation, fees and an unchanged wallet; one confirmation and one PIN", async () => {
    const onConfirm = vi.fn();
    render(<SetupConfirmationCard draft={setupDraft()} live lang="en" onConfirm={onConfirm} onCancel={vi.fn()} />);
    const card = screen.getByTestId("setup-confirmation-card");
    expect(card.dataset.requiresPin).toBe("true");
    expect(screen.getByTestId("new-bucket")).toHaveTextContent("Rent");
    expect(screen.getByTestId("setup-source")).toHaveTextContent("FJD 820.00 → FJD 290.00");
    expect(screen.getAllByTestId("setup-allocation")).toHaveLength(2);
    expect(screen.getAllByTestId("setup-allocation")[1]).toHaveTextContent("combined: groceries + food");
    expect(screen.getByTestId("setup-total")).toHaveTextContent("FJD 530.00");
    expect(screen.getByTestId("setup-wallet")).toHaveTextContent("(unchanged)");
    expect(screen.getByText(/One confirmation and one PIN/)).toBeInTheDocument();
    const buttons = within(card).getAllByRole("button");
    expect(buttons.map((b) => b.textContent)).toEqual(["Confirm setup and funding", "Cancel"]);   // no per-movement approvals
    await userEvent.setup().click(screen.getByTestId("confirm-button"));
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it("an empty bucket creation is confirm-only and says no PIN", () => {
    const d = setupDraft({ setup_kind: "creation", requires_pin: false, money_moves: false, allocations: [], source_bucket: undefined,
      total_allocated: "0.00", new_buckets: [{ name: "Netflix", category_key: "subscriptions.streaming_services_eg_netflix", category: "Subscriptions",
        subcategory: "Streaming Services (Eg: Netflix)", initial_balance: "0.00", display: { background_class: "bg-teal", icon_class: "bi-tv" } }] });
    render(<SetupConfirmationCard draft={d} live lang="en" onConfirm={vi.fn()} onCancel={vi.fn()} />);
    expect(screen.getByRole("heading", { name: "Confirm New Bucket" })).toBeInTheDocument();
    expect(screen.getByTestId("confirm-button")).toHaveTextContent("Create bucket");
    expect(screen.getByText(/no PIN/)).toBeInTheDocument();
    expect(screen.queryByTestId("setup-allocations")).not.toBeInTheDocument();
    expect(screen.getByTestId("bucket-icon")).toHaveClass("bg-teal");
  });

  it("the setup receipt distinguishes created buckets, allocations and fees", () => {
    const r: Receipt = { receipt_id: "RCPT-CTX-5001", transaction_id: "CTX-5001", draft_id: "DRF-9", type: "bucket_setup", recipient_name: "Budget setup",
      amount: "530.00", fee: "0.00", total: "530.00", currency: "FJD", date: "2026-12-06", new_available_balance: "1400.00", simulated: true,
      setup_kind: "budget", created_buckets: [{ bucket_id: "BKT-N001", name: "Rent", display: { background_class: "bg-red", icon_class: "bi-house" } }],
      allocations: [{ to: { bucket_id: "BKT-N001", name: "Rent" }, amount: "200.00", fee: "0.00", purposes: ["rent"] }],
      total_allocated: "530.00", total_fees: "0.00", new_wallet_balance: "1400.00" };
    render(<SetupReceipt receipt={r} lang="en" />);
    expect(screen.getByTestId("setup-receipt")).toHaveTextContent("Bucket setup complete");
    expect(screen.getByTestId("setup-receipt")).toHaveTextContent("Created:Rent");
    expect(screen.getByTestId("receipt-allocations")).toHaveTextContent("+FJD 200.00");
    expect(screen.getByTestId("setup-receipt")).toHaveTextContent("RCPT-CTX-5001");
  });

  it("bucket rows label gross balance, held amount and available balance separately", () => {
    render(<BucketList buckets={[disp]} lang="en" />);
    expect(screen.getByTestId("bucket-row")).toHaveTextContent("FJD 180.75");
    expect(screen.getByTestId("bucket-held")).toHaveTextContent("Held FJD 30.00 · Available FJD 150.75");
  });

  it("works in iTaukei (draft strings)", () => {
    render(<BudgetPlanCard plan={plan()} live lang="fj" onOp={vi.fn()} />);
    expect(screen.getByText("Iyalayala ni ilavo")).toBeInTheDocument();
  });
});
