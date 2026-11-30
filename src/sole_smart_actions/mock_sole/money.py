"""Money as integer minor units (cents). No floating point anywhere in financial logic."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CURRENCY = "FJD"


class AmountError(ValueError):
    pass


def to_cents(value) -> int:
    """'50', 50, '50.5', '$1,250.75' -> integer cents. Rejects negatives, NaN, more than 2 decimals."""
    if isinstance(value, bool):
        raise AmountError("amount must be a number")
    if isinstance(value, int):
        d = Decimal(value)
    else:
        text = str(value).strip().replace(",", "").removeprefix("FJD").removeprefix("$").strip()
        try:
            d = Decimal(text)
        except InvalidOperation:
            raise AmountError(f"not an amount: {value!r}") from None
    if not d.is_finite():
        raise AmountError("amount must be finite")
    if d < 0:
        raise AmountError("amount must not be negative")
    if d.as_tuple().exponent < -2 and d != d.quantize(Decimal("0.01")):
        raise AmountError("amount has more than 2 decimal places")
    return int((d * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def fmt(cents: int) -> str:
    """12345 -> '123.45' (a string, so JSON never carries a float)."""
    sign = "-" if cents < 0 else ""
    cents = abs(int(cents))
    return f"{sign}{cents // 100}.{cents % 100:02d}"


def money(cents: int) -> dict:
    return {"amount": fmt(cents), "currency": CURRENCY}
