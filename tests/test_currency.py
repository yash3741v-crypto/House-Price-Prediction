"""Tests for Indian Rupee (INR) formatting and conversion helpers."""

from __future__ import annotations

import math

import pytest

from src.currency import (
    INDIA_CITY_RATES_PER_SQFT,
    RAW_MODEL_LABEL,
    calibrate_price_for_city,
    convert_to_inr,
    format_inr,
    format_inr_axis,
    format_inr_short,
)


def test_format_inr_indian_grouping() -> None:
    assert format_inr(0) == "₹0.00"
    assert format_inr(999) == "₹999.00"
    assert format_inr(1000) == "₹1,000.00"
    assert format_inr(123456.78) == "₹1,23,456.78"
    assert format_inr(45310151.85) == "₹4,53,10,151.85"
    assert format_inr(1234567890, decimals=0) == "₹1,23,45,67,890"


def test_format_inr_negative_and_special_values() -> None:
    assert format_inr(-2300.27) == "-₹2,300.27"
    assert format_inr(-1500000, decimals=0) == "-₹15,00,000"
    assert format_inr(float("nan")) == "₹NaN"
    assert format_inr(float("inf")) == "₹inf"
    assert format_inr(float("-inf")) == "-₹inf"


def test_format_inr_short_units() -> None:
    assert format_inr_short(0) == "₹0"
    assert format_inr_short(12500) == "₹12.5k"
    assert format_inr_short(1302491.55) == "₹13.02 L"
    assert format_inr_short(45310151.85) == "₹4.53 Cr"
    assert format_inr_short(-195523.22) == "-₹1.96 L"


def test_format_inr_axis_ticks() -> None:
    assert format_inr_axis(0) == "₹0"
    assert format_inr_axis(50000) == "₹50k"
    assert format_inr_axis(1500000) == "₹15L"
    assert format_inr_axis(25000000) == "₹2.5Cr"
    assert format_inr_axis(-2000000) == "-₹20L"


def test_convert_to_inr() -> None:
    assert math.isclose(convert_to_inr(1000, 85.0), 85000.0)
    with pytest.raises(ValueError):
        convert_to_inr(1000, 0)


def test_calibrate_price_for_city() -> None:
    raw, factor = calibrate_price_for_city(50_000_000, 24_295.54, RAW_MODEL_LABEL)
    assert raw == 50_000_000
    assert factor == 1.0

    blr, blr_factor = calibrate_price_for_city(50_000_000, 24_295.54, "Bengaluru")
    assert math.isclose(blr_factor, INDIA_CITY_RATES_PER_SQFT["Bengaluru"] / 24_295.54)
    assert blr < 50_000_000

    with pytest.raises(ValueError, match="Unknown city"):
        calibrate_price_for_city(50_000_000, 24_295.54, "Atlantis")
