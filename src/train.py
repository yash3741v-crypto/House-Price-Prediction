"""End-to-end training, cross-validation, tuning, evaluation, and artifact saving."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    COMPARISON_CSV_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_TRAINING_CONFIG,
    FEATURE_IMPORTANCE_CSV_PATH,
    GRAPHS_DIR,
    EDA_JSON_PATH,
    METADATA_PATH,
    METRICS_JSON_PATH,
    MODEL_ARTIFACT_PATH,
    TARGET_COLUMN,
    TrainingConfig,
    ensure_directories,
)
from src.currency import CURRENCY_CODE, CURRENCY_SYMBOL, DEFAULT_USD_TO_INR_RATE, format_inr
from src.data_loader import (
    compute_file_hash,
    generate_eda_summary,
    load_dataset,
    split_features_target,
)
from src.evaluate import compute_regression_metrics, compute_residual_summary, diagnose_fit
from src.features import build_model_pipeline
from src.visualize import (
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_feature_coefficients,
    plot_model_comparison,
    plot_permutation_importance,
    plot_residual_distribution,
    plot_residuals,
    plot_target_distribution,
)

logger = logging.getLogger(__name__)


@dataclass
class CandidateSpec:
    """Configuration for a benchmarked regression model."""

    name: str
    estimator: Any
    param_grid: Dict[str, List[Any]]
    engineer_features: bool = False
    scale_numeric: bool = True


def _build_candidates(random_state: int) -> List[CandidateSpec]:
    """Define baseline linear, regularized, engineered, and tree ensemble models."""
    return [
        CandidateSpec(
            name="Linear Regression (Baseline)",
            estimator=LinearRegression(),
            param_grid={},
            engineer_features=False,
            scale_numeric=True,
        ),
        CandidateSpec(
            name="Ridge Regression",
            estimator=Ridge(),
            param_grid={"model__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]},
            engineer_features=False,
            scale_numeric=True,
        ),
        CandidateSpec(
            name="Lasso Regression",
            estimator=Lasso(max_iter=20000, random_state=random_state),
            param_grid={"model__alpha": [10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0]},
            engineer_features=False,
            scale_numeric=True,
        ),
        CandidateSpec(
            name="ElasticNet Regression",
            estimator=ElasticNet(max_iter=20000, random_state=random_state),
            param_grid={
                "model__alpha": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0],
                "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
            },
            engineer_features=False,
            scale_numeric=True,
        ),
        CandidateSpec(
            name="Linear Regression + Engineered",
            estimator=LinearRegression(),
            param_grid={},
            engineer_features=True,
            scale_numeric=True,
        ),
        CandidateSpec(
            name="Ridge + Engineered",
            estimator=Ridge(),
            param_grid={"model__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]},
            engineer_features=True,
            scale_numeric=True,
        ),
        CandidateSpec(
            name="Random Forest",
            estimator=RandomForestRegressor(random_state=random_state),
            param_grid={
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 6, 10],
                "model__min_samples_leaf": [1, 2],
            },
            engineer_features=False,
            scale_numeric=False,
        ),
        CandidateSpec(
            name="Gradient Boosting",
            estimator=GradientBoostingRegressor(random_state=random_state),
            param_grid={
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
            engineer_features=False,
            scale_numeric=False,
        ),
    ]


def _fit_baseline_ols_coefficients(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute raw and standardized OLS coefficients on numeric features."""
    raw_df = X_train[numeric_cols].astype(float)
    raw_model = LinearRegression().fit(raw_df, y_train)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(raw_df)
    std_model = LinearRegression().fit(scaled, y_train)
    return raw_model.coef_, std_model.coef_, float(raw_model.intercept_)


def _resolve_currency_multiplier(data_file: Path, price_multiplier: float | None) -> float:
    """Determine price multiplier (USD->INR for baseline dataset, 1.0 for custom CSVs)."""
    if price_multiplier is not None:
        if price_multiplier <= 0:
            raise ValueError("price_multiplier must be positive.")
        return float(price_multiplier)
    if data_file.resolve() == DEFAULT_DATA_PATH.resolve():
        return float(os.getenv("USD_TO_INR_RATE", str(DEFAULT_USD_TO_INR_RATE)))
    return 1.0


def train_and_evaluate(
    data_path: Path | str = DEFAULT_DATA_PATH,
    target_column: str = TARGET_COLUMN,
    config: TrainingConfig = DEFAULT_TRAINING_CONFIG,
    save_artifacts: bool = True,
    price_multiplier: float | None = None,
) -> Dict[str, Any]:
    """Run the full training, benchmarking, evaluation, plotting, and persistence pipeline."""
    data_file = Path(data_path)
    df = load_dataset(data_file, target_column=target_column)
    multiplier = _resolve_currency_multiplier(data_file, price_multiplier)
    if multiplier != 1.0:
        df = df.copy()
        df[target_column] = (df[target_column].astype(float) * multiplier).round(2)
        logger.info(
            "Converted target column '%s' to %s using multiplier %.4f (source CSV untouched).",
            target_column,
            CURRENCY_CODE,
            multiplier,
        )
    eda_summary = generate_eda_summary(df, target_column=target_column)
    eda_summary["currency_code"] = CURRENCY_CODE
    eda_summary["currency_symbol"] = CURRENCY_SYMBOL
    eda_summary["price_multiplier"] = round(multiplier, 4)

    X, y, numeric_cols, categorical_cols = split_features_target(df, target_column=target_column)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    cv = KFold(n_splits=config.cv_splits, shuffle=True, random_state=config.random_state)
    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
    }

    comparison_rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    best_params_map: Dict[str, Dict[str, Any]] = {}
    test_preds_map: Dict[str, np.ndarray] = {}

    for spec in _build_candidates(config.random_state):
        base_pipe = build_model_pipeline(
            estimator=spec.estimator,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            engineer_features=spec.engineer_features,
            scale_numeric=spec.scale_numeric,
        )

        if spec.param_grid:
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=spec.param_grid,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            best_pipe: Pipeline = search.best_estimator_
            best_params = search.best_params_
        else:
            best_pipe = base_pipe.fit(X_train, y_train)
            best_params = {}

        # Evaluate cross-validation strictly on the training fold (no test leakage).
        cv_scores = cross_validate(best_pipe, X_train, y_train, cv=cv, scoring=scoring)
        train_pred = best_pipe.predict(X_train)
        test_pred = best_pipe.predict(X_test)

        n_raw_features = len(X.columns)
        train_metrics = compute_regression_metrics(y_train.to_numpy(), train_pred, n_raw_features)
        test_metrics = compute_regression_metrics(y_test.to_numpy(), test_pred, n_raw_features)

        cv_r2_mean = float(np.mean(cv_scores["test_r2"]))
        cv_r2_std = float(np.std(cv_scores["test_r2"]))
        cv_mae_mean = float(-np.mean(cv_scores["test_mae"]))
        cv_mae_std = float(np.std(-cv_scores["test_mae"]))
        cv_rmse_mean = float(-np.mean(cv_scores["test_rmse"]))
        cv_rmse_std = float(np.std(-cv_scores["test_rmse"]))

        comparison_rows.append(
            {
                "model": spec.name,
                "engineered": spec.engineer_features,
                "cv_rmse_mean": round(cv_rmse_mean, 2),
                "cv_rmse_std": round(cv_rmse_std, 2),
                "cv_mae_mean": round(cv_mae_mean, 2),
                "cv_mae_std": round(cv_mae_std, 2),
                "cv_r2_mean": round(cv_r2_mean, 4),
                "cv_r2_std": round(cv_r2_std, 4),
                "train_r2": train_metrics["r2"],
                "test_r2": test_metrics["r2"],
                "test_adj_r2": test_metrics["adjusted_r2"],
                "test_rmse": test_metrics["rmse"],
                "test_mae": test_metrics["mae"],
                "test_mse": test_metrics["mse"],
                "test_mape": test_metrics["mape"],
                "best_params": json.dumps(best_params) if best_params else "{}",
            }
        )
        fitted_models[spec.name] = best_pipe
        best_params_map[spec.name] = best_params
        test_preds_map[spec.name] = test_pred

        logger.info(
            "Model %-32s | CV RMSE: %s | CV R²: %.4f | Test RMSE: %s | Test R²: %.4f",
            spec.name,
            format_inr(cv_rmse_mean),
            cv_r2_mean,
            format_inr(test_metrics["rmse"]),
            test_metrics["r2"],
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("cv_rmse_mean", ascending=True).reset_index(drop=True)
    best_row = comparison_df.iloc[0].to_dict()
    best_name = str(best_row["model"])
    best_pipeline = fitted_models[best_name]
    best_test_pred = test_preds_map[best_name]
    best_train_pred = best_pipeline.predict(X_train)

    best_train_metrics = compute_regression_metrics(y_train.to_numpy(), best_train_pred, len(X.columns))
    best_test_metrics = compute_regression_metrics(y_test.to_numpy(), best_test_pred, len(X.columns))
    residual_summary = compute_residual_summary(y_test.to_numpy(), best_test_pred)
    fit_diagnosis = diagnose_fit(
        train_r2=best_train_metrics["r2"],
        test_r2=best_test_metrics["r2"],
        cv_r2_mean=float(best_row["cv_r2_mean"]),
    )

    # Model-agnostic permutation importance on untouched held-out test set.
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=30,
        random_state=config.random_state,
        scoring="neg_root_mean_squared_error",
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": X.columns.tolist(),
                "importance_mean": np.round(perm.importances_mean, 2),
                "importance_std": np.round(perm.importances_std, 2),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    raw_coefs, std_coefs, raw_intercept = _fit_baseline_ols_coefficients(X_train, y_train, numeric_cols)
    baseline_coefficients = {
        col: {
            "raw": round(float(rc), 4),
            "standardized": round(float(sc), 4),
        }
        for col, rc, sc in zip(numeric_cols, raw_coefs, std_coefs)
    }

    metadata: Dict[str, Any] = {
        "best_model_name": best_name,
        "selection_criterion": f"{config.cv_splits}-Fold CV RMSE (computed on training split only)",
        "best_params": best_params_map[best_name],
        "feature_columns": X.columns.tolist(),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "target_column": target_column,
        "feature_bounds": eda_summary["feature_bounds"],
        "dataset_path": str(data_file.name),
        "dataset_rows": int(len(df)),
        "dataset_sha256": compute_file_hash(data_file),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "cv_splits": int(config.cv_splits),
        "random_state": int(config.random_state),
        "cv_rmse_mean": float(best_row["cv_rmse_mean"]),
        "cv_rmse_std": float(best_row["cv_rmse_std"]),
        "cv_mae_mean": float(best_row["cv_mae_mean"]),
        "cv_r2_mean": float(best_row["cv_r2_mean"]),
        "prediction_interval_z": float(config.prediction_interval_z),
        "interval_half_width": round(float(config.prediction_interval_z * best_row["cv_rmse_mean"]), 2),
        "train_metrics": best_train_metrics,
        "test_metrics": best_test_metrics,
        "residual_summary": residual_summary,
        "fit_diagnosis": fit_diagnosis,
        "baseline_ols_intercept": round(raw_intercept, 4),
        "baseline_ols_coefficients": baseline_coefficients,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "currency_code": CURRENCY_CODE,
        "currency_symbol": CURRENCY_SYMBOL,
        "price_multiplier": round(multiplier, 4),
        "raw_dataset_currency": (
            f"USD (converted to {CURRENCY_CODE} at 1 USD = {CURRENCY_SYMBOL}{multiplier:g})"
            if multiplier != 1.0
            else f"{CURRENCY_CODE} (as provided)"
        ),
    }

    metrics_payload: Dict[str, Any] = {
        "selected_model": best_name,
        "currency_code": CURRENCY_CODE,
        "currency_symbol": CURRENCY_SYMBOL,
        "price_multiplier": round(multiplier, 4),
        "cv_metrics": {
            "r2_mean": float(best_row["cv_r2_mean"]),
            "r2_std": float(best_row["cv_r2_std"]),
            "mae_mean": float(best_row["cv_mae_mean"]),
            "mae_std": float(best_row["cv_mae_std"]),
            "rmse_mean": float(best_row["cv_rmse_mean"]),
            "rmse_std": float(best_row["cv_rmse_std"]),
        },
        "train_metrics": best_train_metrics,
        "test_metrics": best_test_metrics,
        "residual_summary": residual_summary,
        "fit_diagnosis": fit_diagnosis,
        "baseline_ols_intercept": round(raw_intercept, 4),
        "baseline_ols_coefficients": baseline_coefficients,
    }

    if save_artifacts:
        ensure_directories()
        joblib.dump(best_pipeline, MODEL_ARTIFACT_PATH)
        METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        EDA_JSON_PATH.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
        comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)
        importance_df.to_csv(FEATURE_IMPORTANCE_CSV_PATH, index=False)

        plot_correlation_heatmap(df, GRAPHS_DIR / "correlation_heatmap.png")
        plot_target_distribution(df, target_column, GRAPHS_DIR / "target_distribution.png")
        plot_model_comparison(comparison_df, GRAPHS_DIR / "model_comparison.png")
        plot_actual_vs_predicted(
            y_test.to_numpy(),
            best_test_pred,
            best_test_metrics,
            best_name,
            GRAPHS_DIR / "actual_vs_predicted.png",
        )
        plot_residuals(
            y_test.to_numpy(),
            best_test_pred,
            best_name,
            GRAPHS_DIR / "residual_plot.png",
        )
        plot_residual_distribution(
            y_test.to_numpy(),
            best_test_pred,
            best_name,
            GRAPHS_DIR / "residual_distribution.png",
        )
        plot_feature_coefficients(
            numeric_cols,
            std_coefs,
            raw_coefs,
            GRAPHS_DIR / "feature_coefficients.png",
        )
        plot_permutation_importance(
            importance_df,
            best_name,
            GRAPHS_DIR / "permutation_importance.png",
        )
        logger.info("Saved best model to %s and regenerated all reports/graphs.", MODEL_ARTIFACT_PATH)

    return {
        "best_model_name": best_name,
        "pipeline": best_pipeline,
        "metadata": metadata,
        "comparison_df": comparison_df,
        "importance_df": importance_df,
        "eda_summary": eda_summary,
        "metrics": metrics_payload,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    train_and_evaluate()
