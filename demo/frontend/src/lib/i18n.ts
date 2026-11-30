// Customer-facing labels of the banking interaction components (confirmation card, PIN dialog, receipt, notices).
// The active language follows the conversation (the language of the latest assistant reply).
// iTaukei strings are a DRAFT pending fluent-speaker review, like the backend templates (agent/locales/fj.json).
// Not translated on purpose: names, biller names, references, currency codes and developer diagnostics.

export type UiLang = "en" | "fj";

const en = {
  confirmTransfer: "Confirm Transfer",
  confirmBill: "Confirm Bill Payment",
  sendingTo: "Sending to:",
  paying: "Paying:",
  accountEnding: "Account ending",
  transferAmount: "Transfer amount",
  paymentAmount: "Payment amount",
  fee: "Transaction fee",
  total: "Total debit",
  confirmTransferButton: "Confirm Transfer",
  confirmPaymentButton: "Confirm Payment",
  cancel: "Cancel",
  inactive: "This request is no longer active.",
  nothingSent: "Nothing is sent until you confirm and authorise.",
  pinTitle: "Simulated PIN authorisation",
  pinNote: "Demo only. This is not a real PIN and no real money moves. Synthetic customer's demo PIN:",
  pinLabel: "Simulated PIN",
  authorise: "Authorise",
  close: "Close",
  pinRejected: "The simulated PIN was not accepted.",
  receipt: "Receipt (simulated)",
  duplicate: "duplicate request, no second debit",
  to: "to",
  amount: "Amount",
  feeShort: "fee",
  newBalance: "new balance",
  cancelled: "Cancelled. Nothing was sent or paid.",
  availableBalance: "Available balance",
  wallet: "Wallet",
  holds: "pending holds",
  asOf: "as of",
  chooseContact: "Choose a contact",
  chooseOption: "Choose an option",
  reviewPending: "",
};

const fj: typeof en = {
  confirmTransfer: "Vakadeitaka na Vakau Ilavo",
  confirmBill: "Vakadeitaka na Sausaumi ni Bili",
  sendingTo: "Vakau vei:",
  paying: "Saumi vei:",
  accountEnding: "Akaude e cava ena",
  transferAmount: "Ilavo e vakau",
  paymentAmount: "Ilavo e saumi",
  fee: "Isau ni veiqaravi",
  total: "Ilavo kece e kau mai na nomu akaude",
  confirmTransferButton: "Vakadeitaka na Vakau Ilavo",
  confirmPaymentButton: "Vakadeitaka na Sausaumi",
  cancel: "Bokoca",
  inactive: "E sa sega ni yaga na kerekere oqo.",
  nothingSent: "E sega ni vakau e dua na ilavo me yacova ni o vakadeitaka ka vakadonuya.",
  pinTitle: "Vakadonuya ena PIN (vakatovotovo)",
  pinNote: "Vakatovotovo ga. E sega ni PIN dina oqo ka sega ni toso e dua na ilavo dina. PIN ni vakatovotovo:",
  pinLabel: "PIN (vakatovotovo)",
  authorise: "Vakadonuya",
  close: "Sogota",
  pinRejected: "E sega ni ciqomi na PIN.",
  receipt: "Risiti (vakatovotovo)",
  duplicate: "kerekere vakarua, e sega ni kau vakarua na ilavo",
  to: "vei",
  amount: "Ilavo",
  feeShort: "isau",
  newBalance: "ilavo e vo",
  cancelled: "Sa bokoci. E sega ni vakau se saumi e dua na ilavo.",
  availableBalance: "Ilavo e rawa ni vakayagataki",
  wallet: "Wallet",
  holds: "ilavo e tarovi tiko",
  asOf: "ena",
  chooseContact: "Digitaka e dua",
  chooseOption: "Digitaka e dua na ka",
  reviewPending: "iTaukei draft: pending fluent-speaker review",
};

export const UI: Record<UiLang, typeof en> = { en, fj };

export function uiLang(lang: string | null | undefined): UiLang {
  return lang === "fj" ? "fj" : "en";
}

// Backend error codes with a customer-facing iTaukei wording (otherwise the backend's English message is shown).
const ERRORS_FJ: Record<string, string> = {
  AUTHORIZATION_FAILED: fj.pinRejected,
  DRAFT_CHANGED: "E sa veisau na itukutuku; kerekere raica tale na vakadeitaki vou.",
  DRAFT_STATE: "E sa sega ni rawa ni vakayagataki na kerekere oqo.",
  DRAFT_NOT_FOUND: "E sega ni kunei na kerekere oqo.",
  CONFIRMATION_REQUIRED: "Kerekere vakadeitaka taumada na veisau.",
  INSUFFICIENT_FUNDS: "E sega ni rauta na nomu ilavo e tiko.",
};

export function localiseError(lang: UiLang, code: string | undefined, fallback: string): string {
  return lang === "fj" && code && ERRORS_FJ[code] ? ERRORS_FJ[code] : fallback;
}
