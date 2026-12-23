"""FastAPI REST service for the House Price Prediction System (INR)."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import EDA_JSON_PATH, FEATURE_RULES, METADATA_PATH, MODEL_ARTIFACT_PATH
from src.currency import (
    CURRENCY_CODE,
    CURRENCY_SYMBOL,
    INDIA_CITY_RATES_PER_SQFT,
    RAW_MODEL_LABEL,
    calibrate_price_for_city,
    format_inr,
    format_inr_short,
)
from src.predict import (
    PredictionInputError,
    load_model_bundle,
    predict_batch,
    predict_single,
)

app = FastAPI(
    title="House Price Prediction API (INR)",
    description=(
        "Production-structured REST API serving the trained House Price Prediction "
        "scikit-learn pipeline with Indian Rupee (₹) outputs, validation, and uncertainty bounds."
    ),
    version="2.1.0",
)


class HouseFeaturesRequest(BaseModel):
    Area: float = Field(..., ge=FEATURE_RULES["Area"][0], le=FEATURE_RULES["Area"][1], examples=[1930])
    Bedrooms: int = Field(..., ge=FEATURE_RULES["Bedrooms"][0], le=FEATURE_RULES["Bedrooms"][1], examples=[4])
    Bathrooms: int = Field(..., ge=FEATURE_RULES["Bathrooms"][0], le=FEATURE_RULES["Bathrooms"][1], examples=[3])
    Stories: int = Field(..., ge=FEATURE_RULES["Stories"][0], le=FEATURE_RULES["Stories"][1], examples=[2])
    Parking: int = Field(..., ge=FEATURE_RULES["Parking"][0], le=FEATURE_RULES["Parking"][1], examples=[2])
    city: Optional[str] = Field(
        default=None,
        description="Optional Indian city benchmark from GET /city-rates to calibrate ₹/sq ft.",
        examples=["Bengaluru"],
    )


class BatchPredictionRequest(BaseModel):
    houses: List[HouseFeaturesRequest] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    model_name: str
    city_benchmark: str
    scale_factor: float
    currency_code: str
    currency_symbol: str
    estimated_price_inr: float
    estimated_price_formatted: str
    estimated_price_short: str
    raw_model_price_inr: float
    lower_bound_inr: float
    upper_bound_inr: float
    price_per_sqft_inr: Optional[float]
    warnings: List[str]


def _get_baseline_mean_pps() -> float:
    if EDA_JSON_PATH.exists():
        eda = json.loads(EDA_JSON_PATH.read_text(encoding="utf-8"))
        val = eda.get("price_per_sqft", {}).get("mean")
        if val:
            return float(val)
    return 24_295.54


@app.get("/city-rates")
def city_rates() -> Dict[str, Any]:
    return {
        "currency": CURRENCY_CODE,
        "baseline_mean_price_per_sqft_inr": _get_baseline_mean_pps(),
        "note": "Indicative 2026 average residential base-selling prices (₹/sq ft, built-up area).",
        "cities": INDIA_CITY_RATES_PER_SQFT,
    }


@lru_cache(maxsize=1)
def _get_bundle():
    return load_model_bundle(MODEL_ARTIFACT_PATH, METADATA_PATH)


@app.get("/health")
def health() -> Dict[str, Any]:
    artifacts_ready = MODEL_ARTIFACT_PATH.exists() and METADATA_PATH.exists()
    return {
        "status": "ok" if artifacts_ready else "degraded",
        "model_loaded": artifacts_ready,
        "currency": CURRENCY_CODE,
    }


@app.get("/model-info")
def model_info() -> Dict[str, Any]:
    try:
        _, metadata = _get_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "best_model_name": metadata["best_model_name"],
        "currency_code": metadata.get("currency_code", CURRENCY_CODE),
        "currency_symbol": metadata.get("currency_symbol", CURRENCY_SYMBOL),
        "raw_dataset_currency": metadata.get("raw_dataset_currency"),
        "feature_columns": metadata["feature_columns"],
        "dataset_rows": metadata["dataset_rows"],
        "cv_r2_mean": metadata["cv_r2_mean"],
        "cv_rmse_mean": metadata["cv_rmse_mean"],
        "test_metrics": metadata["test_metrics"],
        "fit_diagnosis": metadata["fit_diagnosis"],
        "trained_at_utc": metadata["trained_at_utc"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: HouseFeaturesRequest) -> PredictionResponse:
    try:
        pipeline, metadata = _get_bundle()
        raw_features = payload.model_dump(exclude={"city"})
        res = predict_single(raw_features, pipeline=pipeline, metadata=metadata)
        city_label = payload.city or RAW_MODEL_LABEL
        cal_price, factor = calibrate_price_for_city(
            res.estimated_price, _get_baseline_mean_pps(), city_label
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cal_lower = round(res.lower_bound * factor, 2)
    cal_upper = round(res.upper_bound * factor, 2)
    cal_pps = round(res.price_per_sqft * factor, 2) if res.price_per_sqft is not None else None
    cal_price = round(cal_price, 2)

    return PredictionResponse(
        model_name=res.model_name,
        city_benchmark=city_label,
        scale_factor=round(factor, 4),
        currency_code=res.currency_code,
        currency_symbol=res.currency_symbol,
        estimated_price_inr=cal_price,
        estimated_price_formatted=format_inr(cal_price, symbol=res.currency_symbol),
        estimated_price_short=format_inr_short(cal_price, symbol=res.currency_symbol),
        raw_model_price_inr=res.estimated_price,
        lower_bound_inr=cal_lower,
        upper_bound_inr=cal_upper,
        price_per_sqft_inr=cal_pps,
        warnings=res.warnings,
    )


@app.post("/batch-predict")
def batch_predict(payload: BatchPredictionRequest) -> Dict[str, Any]:
    try:
        pipeline, metadata = _get_bundle()
        df = pd.DataFrame([item.model_dump(exclude={"city"}) for item in payload.houses])
        scored = predict_batch(df, pipeline=pipeline, metadata=metadata)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except PredictionInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    sym = metadata.get("currency_symbol", CURRENCY_SYMBOL)
    records = scored.to_dict(orient="records")
    for row in records:
        row["Predicted_Price_Formatted"] = format_inr(row["Predicted_Price_INR"], symbol=sym)
        row["Predicted_Price_Short"] = format_inr_short(row["Predicted_Price_INR"], symbol=sym)

    return {
        "model_name": metadata["best_model_name"],
        "currency_code": metadata.get("currency_code", CURRENCY_CODE),
        "count": len(records),
        "predictions": records,
    }
