"""Dataset loading, schema validation, and exploratory data analysis utilities."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import CORE_FEATURES, DEFAULT_DATA_PATH, TARGET_COLUMN

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when the input dataset fails schema or integrity checks."""


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hash for dataset reproducibility tracking."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(
    data_path: Path | str = DEFAULT_DATA_PATH,
    target_column: str = TARGET_COLUMN,
    required_features: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load and validate a house price CSV dataset.

    Parameters
    ----------
    data_path:
        Path to the CSV file.
    target_column:
        Name of the numeric target column.
    required_features:
        Optional list of required feature column names. Defaults to
        ``CORE_FEATURES`` when loading the default dataset.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path.resolve()}")
    if path.suffix.lower() != ".csv":
        raise DataValidationError(f"Expected a .csv file, got: {path.name}")

    df = pd.read_csv(path)
    if df.empty:
        raise DataValidationError(f"Dataset is empty: {path.name}")

    # Normalize accidental surrounding whitespace in column headers.
    df.columns = [str(col).strip() for col in df.columns]

    if required_features is None and path.resolve() == DEFAULT_DATA_PATH.resolve():
        required_features = list(CORE_FEATURES)

    validate_dataset(df, target_column=target_column, required_features=required_features)
    logger.info("Loaded dataset %s with shape %s", path.name, df.shape)
    return df


def validate_dataset(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    required_features: Optional[List[str]] = None,
) -> None:
    """Validate required columns, target integrity, and basic row count."""
    if target_column not in df.columns:
        raise DataValidationError(
            f"Missing target column '{target_column}'. Found columns: {list(df.columns)}"
        )

    if required_features:
        missing_cols = [col for col in required_features if col not in df.columns]
        if missing_cols:
            raise DataValidationError(f"Missing required feature columns: {missing_cols}")

    if not pd.api.types.is_numeric_dtype(df[target_column]):
        raise DataValidationError(f"Target column '{target_column}' must be numeric.")

    if df[target_column].isna().any():
        raise DataValidationError(
            f"Target column '{target_column}' contains missing values."
        )

    if (df[target_column] <= 0).any():
        raise DataValidationError(
            f"Target column '{target_column}' contains non-positive values."
        )

    feature_cols = [c for c in df.columns if c != target_column]
    if not feature_cols:
        raise DataValidationError("Dataset must contain at least one feature column.")

    if len(df) < 10:
        raise DataValidationError(
            f"Dataset has too few rows ({len(df)}) for train/test splitting and CV."
        )


def split_features_target(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    feature_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Separate features and target, identifying numeric and categorical columns."""
    if feature_columns is None:
        feature_columns = [c for c in df.columns if c != target_column]

    X = df[feature_columns].copy()
    y = df[target_column].astype(float).copy()

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_columns if c not in numeric_cols]
    return X, y, numeric_cols, categorical_cols


def compute_vif(df: pd.DataFrame, numeric_features: List[str]) -> Dict[str, float]:
    """Compute Variance Inflation Factor (VIF) for numeric features."""
    if len(numeric_features) < 2:
        return {col: 1.0 for col in numeric_features}

    clean = df[numeric_features].dropna().astype(float)
    vif_scores: Dict[str, float] = {}
    for col in numeric_features:
        others = [c for c in numeric_features if c != col]
        if clean[col].std() == 0:
            vif_scores[col] = float("inf")
            continue
        reg = LinearRegression().fit(clean[others], clean[col])
        r2 = float(reg.score(clean[others], clean[col]))
        vif_scores[col] = round(1.0 / (1.0 - r2), 2) if r2 < 0.999999 else float("inf")
    return vif_scores


def detect_outliers_iqr(df: pd.DataFrame, numeric_columns: List[str]) -> Dict[str, int]:
    """Count 1.5x IQR outliers per numeric column."""
    counts: Dict[str, int] = {}
    for col in numeric_columns:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        counts[col] = int(((series < lower) | (series > upper)).sum())
    return counts


def generate_eda_summary(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> Dict[str, Any]:
    """Compute a comprehensive JSON-serializable EDA report for the dataset."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [c for c in numeric_cols if c != target_column]
    categorical_features = [c for c in df.columns if c not in numeric_cols]

    describe_dict = df[numeric_cols].describe().round(2).to_dict()
    corr_matrix = df[numeric_cols].corr().round(4).to_dict()
    target_corr = (
        df[numeric_cols]
        .corr()[target_column]
        .drop(labels=[target_column], errors="ignore")
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    feature_bounds = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": round(float(df[col].mean()), 2),
            "median": round(float(df[col].median()), 2),
        }
        for col in numeric_features
    }

    price_per_sqft_stats: Optional[Dict[str, float]] = None
    if "Area" in df.columns and target_column in df.columns:
        pps = (df[target_column] / df["Area"].replace(0, np.nan)).dropna()
        price_per_sqft_stats = {
            "min": round(float(pps.min()), 2),
            "max": round(float(pps.max()), 2),
            "mean": round(float(pps.mean()), 2),
            "median": round(float(pps.median()), 2),
            "std": round(float(pps.std()), 2),
        }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "missing_values": {col: int(cnt) for col, cnt in df.isnull().sum().items()},
        "total_missing": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(
            df.duplicated(subset=[c for c in df.columns if c != target_column]).sum()
        ),
        "outliers_iqr": detect_outliers_iqr(df, numeric_cols),
        "summary_statistics": describe_dict,
        "feature_bounds": feature_bounds,
        "target_correlations": target_corr,
        "correlation_matrix": corr_matrix,
        "vif": compute_vif(df, numeric_features),
        "price_per_sqft": price_per_sqft_stats,
    }
