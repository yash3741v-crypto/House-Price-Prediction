"""Indian Rupee (INR) formatting and conversion utilities."""

from __future__ import annotations

import math

CURRENCY_CODE: str = "INR"
CURRENCY_SYMBOL: str = "₹"
DEFAULT_USD_TO_INR_RATE: float = 85.0

# 2026 indicative average residential base prices (₹ per sq ft, built-up area)
# sourced from industry benchmarks (ANAROCK / Knight Frank summaries).
INDIA_CITY_RATES_PER_SQFT: dict[str, float] = {
    "Pan-India Avg (Top 7 Cities)": 9_700.0,
    "Mumbai MMR": 17_950.0,
    "Delhi NCR": 9_980.0,
    "Bengaluru": 9_600.0,
    "Pune": 8_420.0,
    "Hyderabad": 8_200.0,
    "Chennai": 7_345.0,
    "Kolkata": 6_500.0,
}
RAW_MODEL_LABEL: str = "Baseline Model (Unadjusted)"


def calibrate_price_for_city(
    amount: float,
    baseline_mean_pps: float,
    city: str,
) -> tuple[float, float]:
    """Scale a baseline ML price estimate to a selected Indian city benchmark rate.

    Preserves the trained model's relative feature adjustments (area, bedrooms,
    bathrooms, stories, parking) while anchoring the average price/sq ft to the
    selected city's indicative 2026 market rate.

    Returns ``(calibrated_amount, scale_factor)``.
    """
    if city == RAW_MODEL_LABEL:
        return float(amount), 1.0
    if city not in INDIA_CITY_RATES_PER_SQFT:
        raise ValueError(
            f"Unknown city '{city}'. Valid options: {list(INDIA_CITY_RATES_PER_SQFT.keys()) + [RAW_MODEL_LABEL]}"
        )
    if baseline_mean_pps <= 0:
        raise ValueError("baseline_mean_pps must be positive.")

    factor = INDIA_CITY_RATES_PER_SQFT[city] / float(baseline_mean_pps)
    return float(amount) * factor, factor


def _group_indian_digits(digits: str) -> str:
    """Apply Indian digit grouping (last 3 digits, then pairs of 2)."""
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        groups.append(head[-2:])
        head = head[:-2]
    if head:
        groups.append(head)
    groups.reverse()
    return ",".join(groups) + "," + tail


def format_inr(
    amount: float,
    decimals: int = 2,
    symbol: str = CURRENCY_SYMBOL,
) -> str:
    """Format a number in Indian Rupees using lakhs/crores comma grouping.

    Examples
    --------
    >>> format_inr(533060.61)
    '₹5,33,060.61'
    >>> format_inr(45310151.85)
    '₹4,53,10,151.85'
    >>> format_inr(-2300.5, decimals=0)
    '-₹2,300'
    """
    value = float(amount)
    if math.isnan(value):
        return f"{symbol}NaN"
    if math.isinf(value):
        return f"-{symbol}inf" if value < 0 else f"{symbol}inf"

    negative = value < 0
    abs_val = abs(value)
    fixed = f"{abs_val:.{decimals}f}"
    if decimals > 0:
        int_part, frac_part = fixed.split(".")
        grouped = f"{_group_indian_digits(int_part)}.{frac_part}"
    else:
        grouped = _group_indian_digits(fixed)

    prefix = f"-{symbol}" if negative else symbol
    return f"{prefix}{grouped}"


def format_inr_short(
    amount: float,
    decimals: int = 2,
    symbol: str = CURRENCY_SYMBOL,
) -> str:
    """Format INR values using compact Indian units (Cr, L, k)."""
    value = float(amount)
    if math.isnan(value):
        return f"{symbol}NaN"
    if math.isinf(value):
        return f"-{symbol}inf" if value < 0 else f"{symbol}inf"

    negative = value < 0
    abs_val = abs(value)
    prefix = f"-{symbol}" if negative else symbol

    if abs_val >= 1e7:
        return f"{prefix}{abs_val / 1e7:.{decimals}f} Cr"
    if abs_val >= 1e5:
        return f"{prefix}{abs_val / 1e5:.{decimals}f} L"
    if abs_val >= 1e3:
        return f"{prefix}{abs_val / 1e3:.1f}k"
    return f"{prefix}{abs_val:,.0f}"


def format_inr_axis(amount: float, symbol: str = CURRENCY_SYMBOL) -> str:
    """Concise tick formatter for Matplotlib axes in INR (Cr / L / k)."""
    value = float(amount)
    if value == 0:
        return f"{symbol}0"
    negative = value < 0
    abs_val = abs(value)
    prefix = f"-{symbol}" if negative else symbol

    def _trim(num_str: str) -> str:
        return num_str.rstrip("0").rstrip(".") if "." in num_str else num_str

    if abs_val >= 1e7:
        return f"{prefix}{_trim(f'{abs_val / 1e7:.2f}')}Cr"
    if abs_val >= 1e5:
        return f"{prefix}{_trim(f'{abs_val / 1e5:.2f}')}L"
    if abs_val >= 1e3:
        return f"{prefix}{_trim(f'{abs_val / 1e3:.1f}')}k"
    return f"{prefix}{abs_val:.0f}"


def convert_to_inr(amount: float, exchange_rate: float = DEFAULT_USD_TO_INR_RATE) -> float:
    """Convert a monetary amount using the given exchange rate."""
    if exchange_rate <= 0:
        raise ValueError("exchange_rate must be positive.")
    return float(amount) * float(exchange_rate)
