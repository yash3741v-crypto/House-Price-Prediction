"""Tests for model inference, validation, extrapolation warnings, and batch scoring."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from src.config import DEMO_SAMPLE
from src.predict import (
    PredictionInputError,
    load_model_bundle,
    predict_batch,
    predict_single,
)


def test_predict_single_emits_no_sklearn_warnings() -> None:
    pipeline, metadata = load_model_bundle()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = predict_single(DEMO_SAMPLE, pipeline=pipeline, metadata=metadata)

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert result.estimated_price > 0
    assert result.lower_bound <= result.estimated_price <= result.upper_bound
    assert result.price_per_sqft is not None and result.price_per_sqft > 0


def test_predict_single_rejects_negative_area() -> None:
    pipeline, metadata = load_model_bundle()
    bad = dict(DEMO_SAMPLE, Area=-500)
    with pytest.raises(PredictionInputError):
        predict_single(bad, pipeline=pipeline, metadata=metadata)


def test_predict_single_rejects_fractional_bedrooms() -> None:
    pipeline, metadata = load_model_bundle()
    bad = dict(DEMO_SAMPLE, Bedrooms=2.5)
    with pytest.raises(PredictionInputError):
        predict_single(bad, pipeline=pipeline, metadata=metadata)


def test_predict_single_rejects_missing_feature() -> None:
    pipeline, metadata = load_model_bundle()
    bad = dict(DEMO_SAMPLE)
    bad.pop("Parking")
    with pytest.raises(PredictionInputError):
        predict_single(bad, pipeline=pipeline, metadata=metadata)


def test_predict_single_flags_extrapolation_and_floor() -> None:
    pipeline, metadata = load_model_bundle()
    tiny_house = {"Area": 150, "Bedrooms": 1, "Bathrooms": 1, "Stories": 1, "Parking": 0}
    result = predict_single(tiny_house, pipeline=pipeline, metadata=metadata)
    assert result.estimated_price >= 0.0
    assert any("outside the training range" in w for w in result.warnings)


def test_predict_batch_appends_expected_columns() -> None:
    pipeline, metadata = load_model_bundle()
    df = pd.DataFrame(
        [
            {"Area": 1200, "Bedrooms": 3, "Bathrooms": 2, "Stories": 1, "Parking": 1},
            {"Area": 2400, "Bedrooms": 5, "Bathrooms": 4, "Stories": 3, "Parking": 2},
        ]
    )
    scored = predict_batch(df, pipeline=pipeline, metadata=metadata)
    assert len(scored) == 2
    for col in (
        "Predicted_Price_INR",
        "Lower_95_CI_INR",
        "Upper_95_CI_INR",
        "Predicted_Price_per_SqFt_INR",
        "Warnings",
    ):
        assert col in scored.columns
    assert scored.loc[1, "Predicted_Price_INR"] > scored.loc[0, "Predicted_Price_INR"]


def test_predict_batch_rejects_invalid_row_values() -> None:
    pipeline, metadata = load_model_bundle()
    df = pd.DataFrame(
        [
            {"Area": 1200, "Bedrooms": 3, "Bathrooms": 2, "Stories": 1, "Parking": 1},
            {"Area": -100, "Bedrooms": 3, "Bathrooms": 2, "Stories": 1, "Parking": 1},
        ]
    )
    with pytest.raises(PredictionInputError, match="Row 2"):
        predict_batch(df, pipeline=pipeline, metadata=metadata)


def test_predict_batch_rejects_empty_dataframe() -> None:
    pipeline, metadata = load_model_bundle()
    df = pd.DataFrame(columns=["Area", "Bedrooms", "Bathrooms", "Stories", "Parking"])
    with pytest.raises(PredictionInputError, match="no rows"):
        predict_batch(df, pipeline=pipeline, metadata=metadata)
