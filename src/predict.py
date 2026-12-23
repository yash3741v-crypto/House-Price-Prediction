"""Model artifact loading, input validation, uncertainty intervals, and inference."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    DEFAULT_TRAINING_CONFIG,
    FEATURE_RULES,
    METADATA_PATH,
    MODEL_ARTIFACT_PATH,
)
from src.currency import CURRENCY_CODE, CURRENCY_SYMBOL, format_inr


class PredictionInputError(ValueError):
    """Raised when prediction inputs fail validation."""


@dataclass
class PredictionResult:
    """Structured prediction output including uncertainty range and warnings."""

    estimated_price: float
    raw_price: float
    lower_bound: float
    upper_bound: float
    price_per_sqft: Optional[float]
    model_name: str
    features: Dict[str, Any]
    currency_code: str = CURRENCY_CODE
    currency_symbol: str = CURRENCY_SYMBOL
    warnings: List[str] = field(default_factory=list)


def load_model_bundle(
    model_path: Path = MODEL_ARTIFACT_PATH,
    metadata_path: Path = METADATA_PATH,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Load the persisted scikit-learn pipeline and its accompanying metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run 'python main.py --train' first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {metadata_path}. Run 'python main.py --train' first."
        )

    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return pipeline, metadata


def validate_features(
    raw_features: Mapping[str, Any],
    metadata: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    """Validate and coerce feature values; return cleaned dict and soft warnings."""
    expected_cols: List[str] = list(metadata["feature_columns"])
    numeric_cols: List[str] = list(metadata.get("numeric_features", expected_cols))
    bounds: Dict[str, Dict[str, float]] = metadata.get("feature_bounds", {})

    missing = [col for col in expected_cols if col not in raw_features]
    if missing:
        raise PredictionInputError(f"Missing required features: {missing}")

    cleaned: Dict[str, Any] = {}
    warnings: List[str] = []

    for col in expected_cols:
        val = raw_features[col]
        if col in numeric_cols:
            try:
                num_val = float(val)
            except (TypeError, ValueError) as exc:
                raise PredictionInputError(f"Feature '{col}' must be a number, got {val!r}.") from exc

            if math.isnan(num_val) or math.isinf(num_val):
                raise PredictionInputError(f"Feature '{col}' must be finite, got {val!r}.")

            if col in FEATURE_RULES:
                low, high, target_type = FEATURE_RULES[col]
                if num_val < low or num_val > high:
                    raise PredictionInputError(
                        f"Feature '{col}' ({num_val}) is outside allowed range [{low}, {high}]."
                    )
                if target_type is int:
                    if not num_val.is_integer():
                        raise PredictionInputError(
                            f"Feature '{col}' must be a whole number, got {val!r}."
                        )
                    num_val = int(num_val)
                cleaned[col] = float(num_val) if target_type is float else int(num_val)
            else:
                cleaned[col] = num_val

            if col in bounds:
                b_min = bounds[col]["min"]
                b_max = bounds[col]["max"]
                if num_val < b_min or num_val > b_max:
                    warnings.append(
                        f"{col}={num_val} is outside the training range [{b_min:g}, {b_max:g}] "
                        "(extrapolating; accuracy may degrade)."
                    )
        else:
            if val is None or str(val).strip() == "":
                raise PredictionInputError(f"Categorical feature '{col}' cannot be empty.")
            cleaned[col] = str(val).strip()

    if "Bedrooms" in cleaned and "Bathrooms" in cleaned:
        if cleaned["Bathrooms"] > cleaned["Bedrooms"] + 3:
            warnings.append(
                "Bathrooms significantly exceed Bedrooms; verify property details."
            )

    return cleaned, warnings


def predict_single(
    raw_features: Mapping[str, Any],
    pipeline: Optional[Pipeline] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> PredictionResult:
    """Predict house price for a single property using a named DataFrame."""
    if pipeline is None or metadata is None:
        pipeline, metadata = load_model_bundle()

    cleaned, warnings = validate_features(raw_features, metadata)
    ordered_cols: List[str] = list(metadata["feature_columns"])
    input_df = pd.DataFrame([cleaned], columns=ordered_cols)

    raw_pred = float(pipeline.predict(input_df)[0])
    min_floor = DEFAULT_TRAINING_CONFIG.min_predicted_price
    estimated = max(min_floor, raw_pred)
    symbol = str(metadata.get("currency_symbol", CURRENCY_SYMBOL))
    if raw_pred < min_floor:
        warnings.append(
            f"Raw model estimate ({format_inr(raw_pred, symbol=symbol)}) was negative due to extrapolation; "
            f"floored at {format_inr(min_floor, symbol=symbol)}."
        )

    half_width = float(metadata.get("interval_half_width", 0.0))
    lower = max(min_floor, estimated - half_width)
    upper = max(estimated, estimated + half_width)

    pps: Optional[float] = None
    if "Area" in cleaned and float(cleaned["Area"]) > 0:
        pps = round(estimated / float(cleaned["Area"]), 2)

    return PredictionResult(
        estimated_price=round(estimated, 2),
        raw_price=round(raw_pred, 2),
        lower_bound=round(lower, 2),
        upper_bound=round(upper, 2),
        price_per_sqft=pps,
        model_name=str(metadata["best_model_name"]),
        features=cleaned,
        currency_code=str(metadata.get("currency_code", CURRENCY_CODE)),
        currency_symbol=symbol,
        warnings=warnings,
    )


def predict_batch(
    df: pd.DataFrame,
    pipeline: Optional[Pipeline] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Validate and predict prices for a DataFrame of properties."""
    if pipeline is None or metadata is None:
        pipeline, metadata = load_model_bundle()

    if df.empty:
        raise PredictionInputError("Batch CSV contains no rows.")

    expected_cols: List[str] = list(metadata["feature_columns"])
    missing = [col for col in expected_cols if col not in df.columns]
    if missing:
        raise PredictionInputError(f"Batch CSV is missing required columns: {missing}")

    cleaned_rows: List[Dict[str, Any]] = []
    validation_errors: List[str] = []
    row_warnings: List[str] = []

    for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
        try:
            cleaned, warns = validate_features(row.to_dict(), metadata)
            cleaned_rows.append(cleaned)
            row_warnings.append("; ".join(warns))
        except PredictionInputError as exc:
            validation_errors.append(f"Row {row_idx}: {exc}")

    if validation_errors:
        preview = " | ".join(validation_errors[:5])
        suffix = (
            f" ... and {len(validation_errors) - 5} more error(s)."
            if len(validation_errors) > 5
            else ""
        )
        raise PredictionInputError(f"Batch CSV validation failed: {preview}{suffix}")

    ordered_df = pd.DataFrame(cleaned_rows, columns=expected_cols)
    raw_preds = pipeline.predict(ordered_df)
    half_width = float(metadata.get("interval_half_width", 0.0))

    result = df.copy().reset_index(drop=True)
    result["Predicted_Price_INR"] = raw_preds.clip(min=0.0).round(2)
    result["Lower_95_CI_INR"] = (result["Predicted_Price_INR"] - half_width).clip(lower=0.0).round(2)
    result["Upper_95_CI_INR"] = (result["Predicted_Price_INR"] + half_width).clip(lower=0.0).round(2)
    if "Area" in ordered_df.columns:
        safe_area = ordered_df["Area"].replace(0, pd.NA)
        result["Predicted_Price_per_SqFt_INR"] = (result["Predicted_Price_INR"] / safe_area).round(2)
    result["Warnings"] = row_warnings
    return result
