// Reusable bucket presentation. Every icon and colour comes from the backend (`bucket.display`); this file never maps
// categories to colours or icons. Unknown or invalid classes fall back to a generic style (the backend validates too).
import type { Bucket, BucketDisplay, BucketMovement, Draft, Receipt, ResultingBalance, SavingsBucket } from "../types";
import { UI, type UiLang } from "../lib/i18n";

// Classes the compatibility stylesheet (styles/sole-buckets.css) can render. Not a category mapping.
const BACKGROUNDS = new Set(["bg-orange", "bg-green", "bg-theme", "bg-red", "bg-cyan", "bg-indigo", "bg-yellow", "bg-pink",
  "bg-blue", "bg-teal", "bg-purple", "bg-gray"]);
const ICON = /^bi-[a-z0-9-]{1,40}$/;
export const FALLBACK_DISPLAY: BucketDisplay = { background_class: "bg-gray", icon_class: "bi-wallet2", fallback: true };

export function safeDisplay(d: BucketDisplay | undefined | null): BucketDisplay {
  if (!d || !BACKGROUNDS.has(d.background_class) || !ICON.test(d.icon_class)) return FALLBACK_DISPLAY;
  return d;
}

export function fmtMoney(v: string | undefined, c = "FJD"): string {
  if (v === undefined || v === null || v === "") return "";
  return `${c} ${Number(v).toLocaleString("en-FJ", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function BucketIcon({ display, small = false }: { display?: BucketDisplay | null; small?: boolean }) {
  const d = safeDisplay(display);
  return (
    <span aria-hidden className={`sole-bucket-icon ${small ? "sole-bucket-icon-sm" : ""} ${d.background_class}`} data-testid="bucket-icon" data-bg={d.background_class} data-icon={d.icon_class}>
      <i className={`bi ${d.icon_class}`} />
    </span>
  );
}

function StatusChip({ b, lang }: { b: Bucket; lang: UiLang }) {
  const t = UI[lang];
  if (b.is_locked) return <span className="rounded-md bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900"><i className="bi bi-lock-fill" aria-hidden /> {t.locked}</span>;
  if (b.policy_class === "investment") return <span className="rounded-md bg-indigo-100 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-900"><i className="bi bi-shield-lock" aria-hidden /> {t.restricted}</span>;
  return null;
}

/** One bucket row. Balances are shown only when present (recipient buckets never carry them). */
export function BucketRow({ b, lang, right }: { b: Bucket; lang: UiLang; right?: React.ReactNode }) {
  const t = UI[lang];
  const sub = b.subcategory && b.subcategory !== b.name ? b.subcategory : b.category && b.category !== b.name ? b.category : null;
  return (
    <div className="flex items-center gap-3" data-testid="bucket-row" data-bucket-id={b.bucket_id}>
      <BucketIcon display={b.display} />
      <div className="min-w-0 flex-1">
        <p className="flex flex-wrap items-center gap-1.5 truncate text-sm font-semibold text-navy-900">
          <span className="truncate">{b.name}</span>
          <StatusChip b={b} lang={lang} />
        </p>
        {sub && <p className="truncate text-[11px] text-slate-500">{sub}</p>}
      </div>
      {right ?? (b.balance !== undefined && (
        <div className="text-right">
          <p className="text-sm font-semibold tabular-nums text-navy-900">{fmtMoney(b.balance, b.currency)}</p>
          {b.held !== undefined && Number(b.held) > 0 ? (
            // gross balance, held amount and available balance are labelled separately (display only)
            <p className="text-[10px] text-slate-500" data-testid="bucket-held">
              {t.heldLabel} {fmtMoney(b.held, b.currency)} · {t.availableLabel} {fmtMoney(b.available_balance, b.currency)}
            </p>
          ) : (
            b.available_balance !== undefined && b.available_balance !== b.balance && (
              <p className="text-[10px] text-slate-500">{fmtMoney(b.available_balance, b.currency)} {t.available}</p>
            )
          )}
        </div>
      ))}
    </div>
  );
}

export function BucketList({ buckets, totals, lang }: { buckets: Bucket[]; totals?: Record<string, string>; lang: UiLang }) {
  const t = UI[lang];
  return (
    <div className="mt-2 rounded-xl border border-slate-200 bg-white p-3" data-testid="bucket-list">
      <ul className="flex flex-col gap-2.5">
        {buckets.map((b) => (
          <li key={b.bucket_id}>
            <BucketRow b={b} lang={lang} />
          </li>
        ))}
      </ul>
      {totals && buckets.length > 1 && (
        <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-0.5 border-t border-slate-100 pt-2 text-[11px] sm:grid-cols-4" data-testid="bucket-totals">
          <div><dt className="text-slate-500">{t.totalWallet}</dt><dd className="font-semibold tabular-nums">{fmtMoney(totals.wallet_balance)}</dd></div>
          <div><dt className="text-slate-500">{t.unrestricted}</dt><dd className="font-semibold tabular-nums">{fmtMoney(totals.unrestricted_funds)}</dd></div>
          <div><dt className="text-slate-500">{t.lockedSavings}</dt><dd className="font-semibold tabular-nums">{fmtMoney(totals.locked_savings)}</dd></div>
          <div><dt className="text-slate-500">{t.investments}</dt><dd className="font-semibold tabular-nums">{fmtMoney(totals.restricted_investments)}</dd></div>
        </dl>
      )}
    </div>
  );
}

/** Selectable bucket options (eligible buckets only); ineligible buckets are explained separately, never selectable. */
export function BucketPicker({ options, ineligible = [], lang, recipient = false, onPick }: {
  options: Bucket[]; ineligible?: Bucket[]; lang: UiLang; recipient?: boolean; onPick: (b: Bucket) => void;
}) {
  const t = UI[lang];
  return (
    <div className="mt-2" data-testid={recipient ? "recipient-bucket-picker" : "bucket-picker"}>
      <ol className="flex flex-col gap-1.5" aria-label={recipient ? t.chooseRecipientBucket : t.chooseBucket}>
        {options.map((b, i) => (
          <li key={b.bucket_id}>
            <button type="button" onClick={() => onPick(b)} className="w-full rounded-xl border border-teal-600 bg-white px-3 py-2 text-left hover:bg-teal-50" data-testid="bucket-option">
              <BucketRow
                b={b}
                lang={lang}
                right={
                  <span className="text-right text-xs">
                    {!recipient && b.available_balance && <span className="block font-semibold tabular-nums text-navy-900">{fmtMoney(b.available_balance)}</span>}
                    <span className="text-slate-400">{b.position ?? i + 1}</span>
                  </span>
                }
              />
            </button>
          </li>
        ))}
      </ol>
      {ineligible.length > 0 && (
        <details className="mt-1.5 text-[11px] text-slate-600" data-testid="ineligible-buckets">
          <summary className="cursor-pointer">{t.notAvailableFor} ({ineligible.length})</summary>
          <ul className="mt-1 flex flex-col gap-1">
            {ineligible.map((b) => (
              <li key={b.bucket_id ?? b.name} className="flex items-center gap-2">
                <BucketIcon display={b.display} small />
                <span className="font-medium">{b.name}</span>
                <span className="text-slate-500">{b.reason_text}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

export function SavingsProgress({ rows, lang }: { rows: SavingsBucket[]; lang: UiLang }) {
  const t = UI[lang];
  return (
    <div className="mt-2 flex flex-col gap-2" data-testid="savings-progress">
      {rows.map((b) => {
        const pct = Math.max(0, Math.min(100, b.progress_percent ?? 0));
        return (
          <div key={b.bucket_id} className="rounded-xl border border-slate-200 bg-white p-3">
            <BucketRow b={b} lang={lang} />
            {b.goal_amount ? (
              <>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-100" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label={`${b.name} ${pct}%`}>
                  <div className="h-full rounded-full bg-teal-600" style={{ width: `${pct}%` }} />
                </div>
                <p className="mt-1 flex justify-between text-[11px] text-slate-600">
                  <span>{pct}% · {t.goal} {fmtMoney(b.goal_amount, b.currency)}</span>
                  <span>{b.goal_reached ? t.goalReached : `${fmtMoney(b.remaining_to_goal, b.currency)} ${t.remaining}`}</span>
                </p>
              </>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

function Line({ label, value, strong = false, testid }: { label: React.ReactNode; value: React.ReactNode; strong?: boolean; testid?: string }) {
  return (
    <div className={`flex justify-between gap-3 ${strong ? "border-t border-slate-100 pt-1 font-semibold" : ""}`}>
      <dt className={strong ? "" : "text-slate-500"}>{label}</dt>
      <dd className="tabular-nums" data-testid={testid}>{value}</dd>
    </div>
  );
}

function Movements({ moves, lang }: { moves: BucketMovement[]; lang: UiLang }) {
  const t = UI[lang];
  return (
    <ol className="mt-1 flex flex-col gap-1.5" data-testid="consolidation-movements">
      {moves.map((m, i) => (
        <li key={i} className="flex items-center gap-2 text-xs">
          <BucketIcon display={m.from_bucket.display} small />
          <span className="font-medium">{m.from_bucket.name}</span>
          <i className="bi bi-arrow-right text-slate-400" aria-hidden />
          <BucketIcon display={m.to_bucket.display} small />
          <span className="font-medium">{m.to_bucket.name}</span>
          <span className="ml-auto tabular-nums font-semibold">{fmtMoney(m.amount)}</span>
          <span className="text-[10px] text-slate-500">{t.internalFee} {fmtMoney(m.fee)}</span>
        </li>
      ))}
    </ol>
  );
}

function Balances({ rows, lang }: { rows: ResultingBalance[]; lang: UiLang }) {
  return (
    <ul className="mt-1 flex flex-col gap-1" data-testid="resulting-balances">
      {rows.map((r) => (
        <li key={r.bucket_id} className="flex items-center gap-2 text-xs">
          <BucketIcon display={r.display} small />
          <span className="flex-1 font-medium">{r.name}</span>
          {r.before !== undefined && <span className="tabular-nums text-slate-500">{fmtMoney(r.before)} →</span>}
          <span className="tabular-nums font-semibold" data-lang={lang}>{fmtMoney(r.after)}</span>
        </li>
      ))}
    </ul>
  );
}

/** The bucket-aware part of every confirmation card: source, destination, plan, totals and resulting balances. */
export function DraftBucketDetails({ draft, lang, section }: { draft: Draft; lang: UiLang; section: "movements" | "parties" | "summary" }) {
  const t = UI[lang];
  const src = draft.source_bucket;
  const dst = draft.destination_bucket;
  if (section === "movements") {
    return draft.movements && draft.movements.length > 0 ? (
      <section className="mt-3" data-testid="draft-movements">
        <p className="eyebrow">{t.consolidationMoves}</p>
        <Movements moves={draft.movements} lang={lang} />
        <p className="eyebrow mt-3">{t.finalPayment}</p>
      </section>
    ) : null;
  }
  return (
    <div className="mt-3 flex flex-col gap-2 text-sm" data-testid={section === "parties" ? "draft-bucket-details" : "draft-summary"}>
      {section === "parties" && src && (
        <div data-testid="confirm-source-bucket">
          <p className="text-[11px] text-slate-500">{t.fromBucket}</p>
          <BucketRow b={src} lang={lang} right={src.balance_after !== undefined ? <span className="text-right text-[11px] text-slate-500">{t.balanceAfter}<br /><span className="font-semibold tabular-nums text-navy-900">{fmtMoney(src.balance_after)}</span></span> : undefined} />
        </div>
      )}
      {section === "parties" && dst && (
        <div data-testid="confirm-destination-bucket">
          <p className="text-[11px] text-slate-500">{dst.owner === "recipient" ? t.recipientBucket : t.toBucket}</p>
          <BucketRow b={dst} lang={lang} right={dst.default_destination ? <span className="text-[10px] text-slate-500">{t.defaultDestination}</span> : dst.balance_after !== undefined ? <span className="text-right text-[11px] text-slate-500">{t.balanceAfter}<br /><span className="font-semibold tabular-nums text-navy-900">{fmtMoney(dst.balance_after)}</span></span> : <span />} />
        </div>
      )}
      {section === "summary" && draft.composite && (
        <section>
          <p className="eyebrow">{t.summary}</p>
          <dl className="mt-1 space-y-0.5 text-xs">
            <Line label={t.totalFees} value={fmtMoney(draft.total_fees)} />
            {draft.fee_savings && <Line label={t.feeSavings} value={fmtMoney(draft.fee_savings.amount)} testid="confirm-fee-savings" />}
            <Line label={t.walletDeduction} value={fmtMoney(draft.total_wallet_deduction)} strong testid="confirm-wallet-deduction" />
          </dl>
          {draft.resulting_balances && (
            <>
              <p className="eyebrow mt-2">{t.resultingBalances}</p>
              <Balances rows={draft.resulting_balances} lang={lang} />
            </>
          )}
        </section>
      )}
    </div>
  );
}

export function ReceiptBuckets({ receipt, lang }: { receipt: Receipt; lang: UiLang }) {
  const t = UI[lang];
  return (
    <div className="mt-2 flex flex-col gap-1.5 text-xs" data-testid="receipt-buckets">
      {receipt.movements && receipt.movements.length > 0 && (
        <>
          <p className="eyebrow">{t.movedSteps}</p>
          <Movements moves={receipt.movements} lang={lang} />
        </>
      )}
      {receipt.source_bucket && (
        <p className="flex items-center gap-2">
          <BucketIcon display={receipt.source_bucket.display} small />
          {t.fromBucket} <span className="font-semibold">{receipt.source_bucket.name}</span>
          {receipt.destination_bucket && (
            <>
              <i className="bi bi-arrow-right text-slate-400" aria-hidden />
              <BucketIcon display={receipt.destination_bucket.display} small />
              <span className="font-semibold">{receipt.destination_bucket.name}</span>
            </>
          )}
        </p>
      )}
      {receipt.composite && receipt.fee_savings && (
        <p>{t.feeSavings}: <span className="font-semibold">{fmtMoney(receipt.fee_savings.amount)}</span></p>
      )}
      {receipt.resulting_balances && <Balances rows={receipt.resulting_balances} lang={lang} />}
    </div>
  );
}
