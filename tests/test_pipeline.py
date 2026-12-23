"""Tests for feature engineering, pipelines, and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import (
    COMPARISON_CSV_PATH,
    DEFAULT_DATA_PATH,
    EDA_JSON_PATH,
    FEATURE_IMPORTANCE_CSV_PATH,
    GRAPHS_DIR,
    METADATA_PATH,
    METRICS_JSON_PATH,
    MODEL_ARTIFACT_PATH,
)
from src.data_loader import load_dataset, split_features_target
from src.evaluate import adjusted_r2_score, compute_regression_metrics, diagnose_fit
from src.features import HouseFeatureEngineer, build_model_pipeline


def test_feature_engineer_creates_expected_columns() -> None:
    df = pd.DataFrame(
        {
            "Area": [1200, 1800],
            "Bedrooms": [3, 4],
            "Bathrooms": [2, 3],
            "Stories": [1, 2],
            "Parking": [1, 2],
        }
    )
    eng = HouseFeatureEngineer(enabled=True)
    transformed = eng.fit_transform(df)
    for col in ("Total_Rooms", "Bathrooms_per_Bedroom", "Area_per_Bedroom", "Area_per_Story"):
        assert col in transformed.columns
    assert transformed.loc[0, "Total_Rooms"] == 5
    assert transformed.loc[0, "Area_per_Bedroom"] == 400.0


def test_feature_engineer_handles_zero_divisors() -> None:
    df = pd.DataFrame({"Area": [1000], "Bedrooms": [0], "Bathrooms": [1], "Stories": [0], "Parking": [0]})
    transformed = HouseFeatureEngineer(enabled=True).fit_transform(df)
    assert np.isfinite(transformed.to_numpy()).all()


def test_pipeline_supports_custom_categorical_dataset() -> None:
    df = pd.DataFrame(
        {
            "Area": [900, 1100, 1300, 1500, 1700, 1900, 2100, 2300, 2500, 2700],
            "Bedrooms": [2, 2, 3, 3, 3, 4, 4, 4, 5, 5],
            "Neighborhood": ["North", "South"] * 5,
            "Price": [220000, 260000, 320000, 370000, 420000, 480000, 530000, 590000, 650000, 710000],
        }
    )
    X, y, num_cols, cat_cols = split_features_target(df)
    pipe = build_model_pipeline(
        Ridge(alpha=1.0),
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        engineer_features=False,
        scale_numeric=True,
    )
    pipe.fit(X, y)
    preds = pipe.predict(pd.DataFrame([{"Area": 1600, "Bedrooms": 3, "Neighborhood": "Unseen"}]))
    assert preds.shape == (1,)
    assert np.isfinite(preds[0])


def test_regression_metrics_perfect_prediction() -> None:
    yt = np.array([200000.0, 400000.0, 600000.0, 800000.0])
    metrics = compute_regression_metrics(yt, yt, n_features=2)
    assert metrics["r2"] == 1.0
    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["mape"] == 0.0


def test_adjusted_r2_invalid_dof_returns_nan() -> None:
    assert np.isnan(adjusted_r2_score(0.95, n_samples=5, n_features=5))


def test_diagnose_fit_categories() -> None:
    assert diagnose_fit(0.99, 0.98, 0.98)["status"] == "well_generalized"
    assert diagnose_fit(0.99, 0.80, 0.85)["status"] == "possible_overfitting"
    assert diagnose_fit(0.60, 0.55, 0.58)["status"] == "possible_underfitting"


def test_training_artifacts_exist() -> None:
    for path in (
        DEFAULT_DATA_PATH,
        MODEL_ARTIFACT_PATH,
        METADATA_PATH,
        COMPARISON_CSV_PATH,
        METRICS_JSON_PATH,
        EDA_JSON_PATH,
        FEATURE_IMPORTANCE_CSV_PATH,
    ):
        assert path.exists(), f"Missing expected artifact: {path}"

    for plot_name in (
        "correlation_heatmap.png",
        "target_distribution.png",
        "model_comparison.png",
        "actual_vs_predicted.png",
        "residual_plot.png",
        "residual_distribution.png",
        "feature_coefficients.png",
        "permutation_importance.png",
    ):
        assert (GRAPHS_DIR / plot_name).exists(), f"Missing plot: {plot_name}"
