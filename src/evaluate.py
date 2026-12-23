"""Regression evaluation metrics and residual diagnostics."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)


def adjusted_r2_score(r2: float, n_samples: int, n_features: int) -> float:
    """Compute Adjusted R²; returns NaN if degrees of freedom are invalid."""
    denominator = n_samples - n_features - 1
    if denominator <= 0:
        return float("nan")
    return 1.0 - (1.0 - r2) * (n_samples - 1) / denominator


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int,
) -> Dict[str, float]:
    """Return comprehensive regression metrics for true vs predicted targets."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    r2 = float(r2_score(yt, yp))
    adj_r2 = float(adjusted_r2_score(r2, len(yt), n_features))
    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))

    nonzero = np.abs(yt) > 1e-9
    mape = float(np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])) * 100.0)
    max_error = float(np.max(np.abs(yt - yp)))

    return {
        "r2": round(r2, 4),
        "adjusted_r2": round(adj_r2, 4) if not np.isnan(adj_r2) else float("nan"),
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
        "max_error": round(max_error, 2),
    }


def compute_residual_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Summarize residual distribution (y_true - y_pred)."""
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return {
        "mean": round(float(residuals.mean()), 2),
        "std": round(float(residuals.std(ddof=1)) if len(residuals) > 1 else 0.0, 2),
        "min": round(float(residuals.min()), 2),
        "q25": round(float(np.quantile(residuals, 0.25)), 2),
        "median": round(float(np.median(residuals)), 2),
        "q75": round(float(np.quantile(residuals, 0.75)), 2),
        "max": round(float(residuals.max()), 2),
    }


def diagnose_fit(train_r2: float, test_r2: float, cv_r2_mean: float) -> Dict[str, Any]:
    """Provide a plain-language overfitting/underfitting check."""
    gap = train_r2 - test_r2
    cv_gap = train_r2 - cv_r2_mean
    if cv_r2_mean < 0.7:
        status = "possible_underfitting"
        note = "Cross-validated R² is below 0.70; richer features or models may help."
    elif gap > 0.08 or cv_gap > 0.08:
        status = "possible_overfitting"
        note = "Large gap between training and validation R² suggests overfitting."
    else:
        status = "well_generalized"
        note = "Training, cross-validation, and test R² scores are closely aligned."
    return {
        "status": status,
        "train_test_r2_gap": round(float(gap), 4),
        "train_cv_r2_gap": round(float(cv_gap), 4),
        "note": note,
    }
