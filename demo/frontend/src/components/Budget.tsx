// Budget plan card, bucket-creation / budget-setup confirmation card and setup receipt.
// Every figure, icon and colour comes from the backend (plan view, draft, receipt); this file never computes totals
// and never maps categories to styles. Controls only send a request to the backend (which validates the plan version
// and every value again); nothing here creates a bucket or moves money.
import { useState } from "react";
import type { Bucket, BudgetLine, BudgetOp, BudgetPlanView, Draft, NewBucketProposal, Receipt } from "../types";
import { UI, type UiLang } from "../lib/i18n";
import { BucketIcon, fmtMoney, safeDisplay } from "./Buckets";

type OpSender = (op: Omit<BudgetOp, "plan_id" | "version">, label: string) => void;

function lineDisplay(l: BudgetLine) {
  const r = l.resolution;
  return r.bucket?.display ?? r.proposal?.display ?? r.new_option?.display ?? null;
}

function lineName(l: BudgetLine): string {
  const r = l.resolution;
  return r.bucket?.name ?? r.proposal?.name ?? l.purpose;
}

function StatusChip({ l, lang }: { l: BudgetLine; lang: UiLang }) {
  const t = UI[lang];
  const s = l.resolution.status;
  const map: Record<string, [string, string]> = {
    existing: [t.statusExisting, "bg-teal-50 text-teal-800 ring-teal-600/20"],
    new: [t.statusNew, "bg-indigo-50 text-indigo-800 ring-indigo-600/20"],
    choose: [t.statusChoose, "bg-amber-50 text-amber-900 ring-amber-600/30"],
    needs_goal: [t.statusNeedsGoal, "bg-amber-50 text-amber-900 ring-amber-600/30"],
    needs_category: [t.statusNeedsCategory, "bg-amber-50 text-amber-900 ring-amber-600/30"],
    restricted: [t.statusRestricted, "bg-red-50 text-red-800 ring-red-600/20"],
  };
  const [label, cls] = map[s] ?? [s, "bg-slate-100 text-slate-700 ring-slate-300"];
  return (
    <span className={`rounded-md px-1.5 py-0.5 text-[10px] font-semibold ring-1 ${cls}`} data-testid="budget-line-status" data-status={s}>
      {label}
    </span>
  );
}

/** Proportional stacked bar: one segment per line (backend colour classes), the unallocated rest in grey. */
function StackedBar({ plan, lang }: { plan: BudgetPlanView; lang: UiLang }) {
  const t = UI[lang];
  const total = Number(plan.total_allocated);
  const base = Math.max(Number(plan.income ?? 0), total) || 1;
  const label = plan.income
    ? `${t.allocatedLabel} ${fmtMoney(plan.total_allocated)} ${t.ofIncome} ${fmtMoney(plan.income)} (${plan.percent_allocated}%)`
    : `${t.allocatedLabel} ${fmtMoney(plan.total_allocated)}`;
  return (
    <div className="mt-3 flex h-3 w-full overflow-hidden rounded-full bg-slate-100" role="img" aria-label={label} data-testid="budget-bar">
      {plan.lines.map((l) => {
        const pct = (Number(l.plan_period_amount) / base) * 100;
        return (
          <span
            key={l.line_id}
            title={`${lineName(l)}: ${fmtMoney(l.plan_period_amount)}`}
            className={`h-full border-r-2 border-white last:border-r-0 ${safeDisplay(lineDisplay(l)).background_class}`}
            style={{ width: `${pct}%` }}
            data-testid="budget-bar-segment"
          />
        );
      })}
    </div>
  );
}

function AmountInput({ l, lang, disabled, onOp }: { l: BudgetLine; lang: UiLang; disabled: boolean; onOp: OpSender }) {
  const t = UI[lang];
  const [v, setV] = useState(l.amount);
  const commit = () => {
    const clean = v.replace(/[^0-9.]/g, "");
    if (clean && Number(clean) > 0 && Number(clean) !== Number(l.amount)) onOp({ op: "set", line_id: l.line_id, amount: clean }, `${l.purpose}: FJD ${Number(clean).toFixed(2)}`);
    else setV(l.amount);
  };
  return (
    <input
      aria-label={`${t.editAmount} ${l.purpose}`}
      inputMode="decimal"
      value={v}
      disabled={disabled}
      onChange={(e) => setV(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") (e.target as HTMLInputElement).blur();
      }}
      className="w-20 rounded-md border border-slate-300 px-1.5 py-0.5 text-right text-sm tabular-nums disabled:border-transparent disabled:bg-transparent"
      data-testid="budget-amount-input"
    />
  );
}

function LineChoice({ l, lang, onOp }: { l: BudgetLine; lang: UiLang; onOp: OpSender }) {
  const t = UI[lang];
  const r = l.resolution;
  const [goal, setGoal] = useState("");
  const newSavings = r.status === "needs_goal" || (r.status === "choose" && r.new_option?.policy_class === "savings");
  const goalOk = Number(goal.replace(/[^0-9.]/g, "")) > 0;
  const sendGoal = () => onOp({ op: "choose", line_id: l.line_id, goal: goal.replace(/[^0-9.]/g, "") }, `${t.newSavingsBucket}: ${t.goalPlaceholder.split(",")[0]} FJD ${Number(goal.replace(/[^0-9.]/g, "")).toFixed(2)}`);
  return (
    <div className="mt-1.5 flex flex-wrap items-center gap-1.5" data-testid="budget-line-choice">
      {(r.candidates ?? []).map((c) => (
        <button key={c.bucket_id} type="button" onClick={() => onOp({ op: "choose", line_id: l.line_id, bucket_id: c.bucket_id }, c.name)} className="flex items-center gap-1.5 rounded-full border border-teal-600 bg-white px-2 py-0.5 text-xs text-teal-900 hover:bg-teal-50" data-testid="budget-choice-existing">
          <BucketIcon display={c.display} small />
          {c.name}
        </button>
      ))}
      {(r.category_options ?? []).map((o) => (
        <button key={o.category_key} type="button" onClick={() => onOp({ op: "choose", line_id: l.line_id, category_key: o.category_key }, `${o.category}: ${o.subcategory}`)} className="flex items-center gap-1.5 rounded-full border border-teal-600 bg-white px-2 py-0.5 text-xs text-teal-900 hover:bg-teal-50">
          <BucketIcon display={o.display} small />
          {o.category}: {o.subcategory}
        </button>
      ))}
      {r.status === "choose" && r.new_option && r.new_option.policy_class !== "savings" && (
        <button type="button" onClick={() => onOp({ op: "choose", line_id: l.line_id }, `${t.newBucketOption}: ${r.new_option?.name}`)} className="rounded-full border border-slate-300 bg-white px-2 py-0.5 text-xs text-slate-700 hover:bg-slate-50">
          + {t.newBucketOption} ({r.new_option.name})
        </button>
      )}
      {newSavings && (
        <span className="flex items-center gap-1 text-xs">
          <span className="text-slate-600">+ {t.newSavingsBucket}:</span>
          <input aria-label={`${t.goalPlaceholder} ${l.purpose}`} inputMode="decimal" placeholder={t.goalPlaceholder} value={goal} onChange={(e) => setGoal(e.target.value)} className="w-24 rounded-md border border-slate-300 px-1.5 py-0.5 text-right tabular-nums" data-testid="budget-goal-input" />
          <button type="button" disabled={!goalOk} onClick={sendGoal} className="rounded-md bg-navy-900 px-2 py-0.5 font-semibold text-white disabled:opacity-50">
            {t.setGoal}
          </button>
        </span>
      )}
    </div>
  );
}

export function BudgetPlanCard({ plan, live, lang, problem, onOp }: {
  plan: BudgetPlanView; live: boolean; lang: UiLang; problem?: { code: string; available?: string; required?: string; shortfall?: string; held?: string; balance?: string } | null; onOp: OpSender;
}) {
  const t = UI[lang];
  const [source, setSource] = useState("");
  const [purpose, setPurpose] = useState("");
  const [amount, setAmount] = useState("");
  const per = plan.period_label ? ` ${t.perPeriod} ${plan.period_label}` : "";
  const chosen = plan.funding.source_options.find((b) => b.bucket_id === source) ?? null;
  const act = (action: "setup_only" | "fund_now" | "fund_existing", label: string) =>
    onOp({ op: "action", action, ...(action !== "setup_only" && source ? { source_bucket_id: source } : {}) }, label);
  return (
    <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 shadow-sm" data-testid="budget-card" data-live={live ? "true" : "false"} data-version={plan.version}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-base font-semibold text-navy-900">{t.budgetTitle}</h3>
        {plan.income && (
          <p className="text-sm" data-testid="budget-income">
            <span className="text-slate-500">{t.expectedIncome}: </span>
            <span className="font-semibold tabular-nums">{fmtMoney(plan.income)}</span>
            <span className="text-slate-500">{per}</span>
          </p>
        )}
      </div>
      <p className="text-[11px] text-amber-800" data-testid="budget-planning-note">{t.planningOnly}</p>
      <StackedBar plan={plan} lang={lang} />
      <ul className="mt-3 flex flex-col gap-2">
        {plan.lines.map((l) => (
          <li key={l.line_id} className="rounded-lg border border-slate-100 px-2 py-1.5" data-testid="budget-line" data-line-id={l.line_id}>
            <div className="flex items-center gap-2">
              <BucketIcon display={lineDisplay(l)} small />
              <div className="min-w-0 flex-1">
                <p className="flex flex-wrap items-center gap-1.5 text-sm font-semibold text-navy-900">
                  <span className="truncate">{lineName(l)}</span>
                  <StatusChip l={l} lang={lang} />
                </p>
                <p className="truncate text-[11px] text-slate-500">
                  {l.purpose}
                  {l.resolution.proposal?.savings_goal ? ` · goal ${fmtMoney(l.resolution.proposal.savings_goal)}` : ""}
                  {l.normalised_from ? ` · ${fmtMoney(l.amount)} / ${l.normalised_from}` : ""}
                </p>
              </div>
              <div className="flex items-center gap-1">
                <span className="text-[11px] text-slate-400">FJD</span>
                {live && !l.normalised_from ? <AmountInput l={l} lang={lang} disabled={!live} onOp={onOp} /> : <span className="text-sm font-semibold tabular-nums">{Number(l.plan_period_amount).toFixed(2)}</span>}
                {live && (
                  <button type="button" aria-label={`${t.removeLine} ${l.purpose}`} onClick={() => onOp({ op: "remove", line_id: l.line_id }, `${t.removeLine}: ${l.purpose}`)} className="rounded px-1 text-slate-400 hover:text-red-700">
                    <i className="bi bi-x-lg" aria-hidden />
                  </button>
                )}
              </div>
            </div>
            {live && ["choose", "needs_goal", "needs_category"].includes(l.resolution.status) && <LineChoice l={l} lang={lang} onOp={onOp} />}
          </li>
        ))}
      </ul>
      {live && (
        <form
          className="mt-2 flex flex-wrap items-center gap-1.5 text-xs"
          onSubmit={(e) => {
            e.preventDefault();
            const a = amount.replace(/[^0-9.]/g, "");
            if (purpose.trim() && Number(a) > 0) {
              onOp({ op: "add", purpose: purpose.trim().slice(0, 40), amount: a }, `${t.addLine}: ${purpose.trim()} FJD ${Number(a).toFixed(2)}`);
              setPurpose("");
              setAmount("");
            }
          }}
        >
          <input aria-label={t.purposePlaceholder} placeholder={t.purposePlaceholder} value={purpose} maxLength={40} onChange={(e) => setPurpose(e.target.value)} className="min-w-0 flex-1 rounded-md border border-slate-300 px-2 py-1" />
          <input aria-label={t.amountPlaceholder} placeholder={t.amountPlaceholder} inputMode="decimal" value={amount} onChange={(e) => setAmount(e.target.value)} className="w-24 rounded-md border border-slate-300 px-2 py-1 text-right" />
          <button type="submit" className="rounded-md border border-slate-300 px-2 py-1 font-semibold">+ {t.addLine}</button>
        </form>
      )}
      <dl className="mt-3 grid grid-cols-3 gap-2 border-t border-slate-100 pt-2 text-xs" data-testid="budget-totals">
        <div>
          <dt className="text-slate-500">{t.allocatedLabel}</dt>
          <dd className="font-semibold tabular-nums" data-testid="budget-allocated">{fmtMoney(plan.total_allocated)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">{plan.over_budget ? t.overBy : t.unallocatedLabel}</dt>
          <dd className={`font-semibold tabular-nums ${plan.over_budget ? "text-red-700" : ""}`} data-testid="budget-unallocated">
            {plan.income ? fmtMoney(plan.over_budget ? plan.shortfall ?? "" : plan.unallocated ?? "") : "–"}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">%</dt>
          <dd className="font-semibold tabular-nums" data-testid="budget-percent">{plan.percent_allocated ? `${plan.percent_allocated}%` : "–"}</dd>
        </div>
      </dl>
      {plan.annual?.income && (
        <p className="mt-1 text-[11px] text-slate-500" data-testid="budget-annual">
          {t.yearlyEstimate}: {fmtMoney(plan.annual.income)} · {t.allocatedLabel} {fmtMoney(plan.annual.allocated)} · {t.unallocatedLabel} {fmtMoney(plan.annual.remaining)}
        </p>
      )}
      {problem?.code === "INSUFFICIENT_AVAILABLE_FUNDS" && (
        <dl className="mt-2 grid grid-cols-3 gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs" data-testid="budget-funding-problem">
          <div><dt className="text-slate-600">{t.needed}</dt><dd className="font-semibold tabular-nums">{fmtMoney(problem.required)}</dd></div>
          <div><dt className="text-slate-600">{t.availableLabel}</dt><dd className="font-semibold tabular-nums">{fmtMoney(problem.available)}</dd></div>
          <div><dt className="text-slate-600">{t.shortfall}</dt><dd className="font-semibold tabular-nums">{fmtMoney(problem.shortfall)}</dd></div>
        </dl>
      )}
      {live && !plan.ready && <p className="mt-2 text-[11px] text-slate-600" data-testid="budget-resolve-first">{t.resolveFirst}</p>}
      {live && plan.ready && (plan.actions.setup_only || plan.actions.fund_now || plan.actions.fund_existing) && (
        <div className="mt-3 flex flex-col gap-2" data-testid="budget-actions">
          {(plan.actions.fund_now || plan.actions.fund_existing) && plan.funding.source_options.length > 0 && (
            <label className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-slate-600">{t.fundingFrom}</span>
              <select value={source} onChange={(e) => setSource(e.target.value)} className="rounded-md border border-slate-300 bg-white px-2 py-1" data-testid="budget-source-select">
                <option value="">{t.chooseSource}</option>
                {plan.funding.source_options.map((b) => (
                  <option key={b.bucket_id} value={b.bucket_id}>
                    {b.name} · {fmtMoney(b.available_balance)} {t.availableNow}
                    {b.suggested ? ` (${t.suggested})` : ""}
                  </option>
                ))}
              </select>
              {chosen && chosen.held && Number(chosen.held) > 0 && (
                <span className="text-slate-500">
                  {t.balanceLabel} {fmtMoney(chosen.balance)} · {t.heldLabel} {fmtMoney(chosen.held)}
                </span>
              )}
            </label>
          )}
          <div className="flex flex-wrap gap-2">
            {plan.actions.setup_only && (
              <button type="button" onClick={() => act("setup_only", t.setupOnly)} className="rounded-lg border border-navy-900 px-3 py-1.5 text-sm font-semibold text-navy-900" data-testid="budget-setup-only">
                {t.setupOnly}
              </button>
            )}
            {plan.actions.fund_now && (
              <button type="button" onClick={() => act("fund_now", t.setupAndFund)} className="rounded-lg bg-navy-900 px-3 py-1.5 text-sm font-semibold text-white" data-testid="budget-fund-now">
                {plan.counts.new > 0 ? t.setupAndFund : t.fundNow}
              </button>
            )}
            {plan.actions.fund_existing && (
              <button type="button" onClick={() => act("fund_existing", t.fundExisting)} className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-semibold text-slate-700" data-testid="budget-fund-existing">
                {t.fundExisting}
              </button>
            )}
          </div>
          {plan.actions.setup_only && <p className="text-[11px] text-slate-500">{t.noMoneyMoves}</p>}
        </div>
      )}
      {!live && <p className="mt-2 text-[11px] text-slate-500">{t.cardOutdated}</p>}
    </div>
  );
}

function NewBucketRow({ b, lang }: { b: NewBucketProposal; lang: UiLang }) {
  const t = UI[lang];
  return (
    <li className="rounded-lg border border-indigo-100 bg-indigo-50/40 px-2 py-1.5" data-testid="new-bucket">
      <div className="flex items-center gap-2">
        <BucketIcon display={b.display} />
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-semibold text-navy-900">{b.name}</p>
          <p className="truncate text-[11px] text-slate-500">
            {b.category}
            {b.subcategory && b.subcategory !== b.category ? ` / ${b.subcategory}` : ""}
          </p>
        </div>
        <div className="text-right text-[11px] text-slate-600">
          {t.startsAt} {fmtMoney(b.initial_balance ?? "0.00")}
          {b.savings_goal && <span className="block font-semibold text-navy-900">{t.goal} {fmtMoney(b.savings_goal)}</span>}
        </div>
      </div>
      {b.restrictions && <p className="mt-1 text-[11px] text-slate-600" data-testid="new-bucket-restrictions">{b.restrictions}</p>}
    </li>
  );
}

function LockChip({ before, after, lang }: { before?: boolean; after?: boolean; lang: UiLang }) {
  const t = UI[lang];
  if (after === undefined || before === after) return null;
  return <span className="rounded bg-slate-100 px-1 text-[10px]">{after ? t.lockedAfter : t.unlockedAfter}</span>;
}

/** Confirmation for a bucket_setup draft: creation, create-and-fund or budget setup / funding. One confirm, at most one PIN. */
export function SetupConfirmationCard({ draft, live, lang, onConfirm, onCancel }: {
  draft: Draft; live: boolean; lang: UiLang; onConfirm: (d: Draft) => void; onCancel: (d: Draft) => void;
}) {
  const t = UI[lang];
  const creation = draft.setup_kind === "creation";
  const moves = !!draft.money_moves;
  const title = creation ? t.confirmCreation : t.confirmSetup;
  const button = creation ? (moves ? t.confirmCreateFund : t.confirmCreationButton) : moves ? t.confirmSetupFundButton : t.confirmSetupButton;
  const src = draft.source_bucket;
  return (
    <div className="mt-2 rounded-xl border border-slate-200 bg-white p-4 shadow-sm" data-testid="setup-confirmation-card" data-requires-pin={draft.requires_pin ? "true" : "false"}>
      <h3 className="text-base font-semibold text-navy-900">{title}</h3>
      {(draft.new_buckets ?? []).length > 0 && (
        <section className="mt-2">
          <p className="eyebrow">{t.newBuckets}</p>
          <ul className="mt-1 flex flex-col gap-1.5">
            {(draft.new_buckets ?? []).map((b) => (
              <NewBucketRow key={b.ref ?? b.name} b={b} lang={lang} />
            ))}
          </ul>
        </section>
      )}
      {moves && src && (
        <section className="mt-3 text-sm" data-testid="setup-source">
          <p className="text-[11px] text-slate-500">{t.fundingFrom}</p>
          <div className="flex items-center gap-2">
            <BucketIcon display={src.display} small />
            <span className="flex-1 font-semibold">{src.name}</span>
            <span className="text-right text-[11px] tabular-nums text-slate-600">
              {fmtMoney(src.balance_before)} → <span className="font-semibold text-navy-900">{fmtMoney(src.balance_after)}</span>
              {src.held && Number(src.held) > 0 && <span className="block">{t.heldLabel} {fmtMoney(src.held)} · {t.availableLabel} {fmtMoney(src.available_before)}</span>}
            </span>
          </div>
        </section>
      )}
      {moves && (
        <section className="mt-3">
          <p className="eyebrow">{t.allocationsLabel}</p>
          <ul className="mt-1 flex flex-col gap-1 text-xs" data-testid="setup-allocations">
            {(draft.allocations ?? []).map((a, i) => (
              <li key={i} className="flex items-center gap-2" data-testid="setup-allocation">
                <BucketIcon display={a.to.display} small />
                <span className="min-w-0 flex-1 truncate font-medium">
                  {a.to.name}
                  {a.to.new && <span className="ml-1 rounded bg-indigo-50 px-1 text-[10px] text-indigo-800">{t.statusNew}</span>}
                  {a.combined_lines && <span className="ml-1 text-[10px] text-slate-500">({t.combinedLines}: {a.purposes.join(" + ")})</span>}
                  <LockChip before={a.to.locked_before} after={a.to.locked_after} lang={lang} />
                </span>
                <span className="font-semibold tabular-nums">+{fmtMoney(a.amount)}</span>
                <span className="w-28 text-right tabular-nums text-slate-500">
                  {fmtMoney(a.to.balance_before)} → {fmtMoney(a.to.balance_after)}
                </span>
              </li>
            ))}
            {(draft.retained ?? []).map((r) => (
              <li key={`ret-${r.bucket_id}`} className="flex items-center gap-2 text-slate-600">
                <BucketIcon display={r.display} small />
                <span className="flex-1">{t.retainedLabel} {r.name} ({r.purposes.join(", ")})</span>
                <span className="tabular-nums">{fmtMoney(r.amount)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
      <dl className="mt-3 space-y-0.5 border-t border-slate-100 pt-2 text-xs">
        {moves && (
          <div className="flex justify-between"><dt className="text-slate-500">{t.totalAllocated}</dt><dd className="font-semibold tabular-nums" data-testid="setup-total">{fmtMoney(draft.total_allocated)}</dd></div>
        )}
        <div className="flex justify-between"><dt className="text-slate-500">{t.totalFees}</dt><dd className="tabular-nums" data-testid="setup-fees">{fmtMoney(draft.total_fees)}</dd></div>
        <div className="flex justify-between font-semibold">
          <dt>{t.walletBalance}</dt>
          <dd className="tabular-nums" data-testid="setup-wallet">
            {fmtMoney(draft.wallet_balance_before)} → {fmtMoney(draft.wallet_balance_after)}
            {draft.wallet_balance_before === draft.wallet_balance_after ? ` (${t.unchanged})` : ""}
          </dd>
        </div>
      </dl>
      <p className="mt-2 text-[11px] text-slate-600">{draft.requires_pin ? t.onePinAll : t.noPinNeeded}</p>
      {live ? (
        <div className="mt-3 flex gap-2">
          <button type="button" onClick={() => onConfirm(draft)} className="flex-1 rounded-lg bg-navy-900 px-3 py-2 text-sm font-semibold text-white" data-testid="confirm-button">
            {button}
          </button>
          <button type="button" onClick={() => onCancel(draft)} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-semibold text-slate-700">
            {t.cancel}
          </button>
        </div>
      ) : (
        <p className="mt-2 text-[11px] text-slate-500">{t.inactive}</p>
      )}
    </div>
  );
}

export function SetupReceipt({ receipt, lang }: { receipt: Receipt; lang: UiLang }) {
  const t = UI[lang];
  return (
    <div data-testid="setup-receipt">
      <p className="mt-1 font-semibold text-navy-900">{t.setupDone}</p>
      {(receipt.created_buckets ?? []).length > 0 && (
        <p className="mt-1 flex flex-wrap items-center gap-1.5 text-xs">
          <span className="text-slate-600">{t.createdLabel}:</span>
          {(receipt.created_buckets ?? []).map((b: Bucket) => (
            <span key={b.bucket_id} className="flex items-center gap-1 font-semibold">
              <BucketIcon display={b.display} small />
              {b.name}
            </span>
          ))}
        </p>
      )}
      {(receipt.allocations ?? []).length > 0 && (
        <ul className="mt-1 flex flex-col gap-0.5 text-xs" data-testid="receipt-allocations">
          {(receipt.allocations ?? []).map((a, i) => (
            <li key={i} className="flex items-center gap-2">
              <BucketIcon display={a.to.display} small />
              <span className="flex-1">{a.to.name}</span>
              <span className="tabular-nums font-semibold">+{fmtMoney(a.amount)}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-1 text-xs text-slate-600">
        {receipt.total_allocated && Number(receipt.total_allocated) > 0 ? `${t.totalAllocated} ${fmtMoney(receipt.total_allocated)} · ` : ""}
        {t.totalFees} {fmtMoney(receipt.total_fees)} · {t.walletBalance} {fmtMoney(receipt.new_wallet_balance)} · {t.referenceLabel} {receipt.receipt_id}
      </p>
    </div>
  );
}
