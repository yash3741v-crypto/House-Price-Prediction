"""Centralized configuration for paths, schemas, validation bounds, and training."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from src.currency import CURRENCY_CODE, CURRENCY_SYMBOL, DEFAULT_USD_TO_INR_RATE

# Project root resolved dynamically so scripts work from any working directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DEFAULT_DATA_PATH: Path = PROJECT_ROOT / "house_prices.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
GRAPHS_DIR: Path = PROJECT_ROOT / "graphs"

MODEL_ARTIFACT_PATH: Path = MODELS_DIR / "best_model.joblib"
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
COMPARISON_CSV_PATH: Path = REPORTS_DIR / "model_comparison.csv"
METRICS_JSON_PATH: Path = REPORTS_DIR / "metrics.json"
EDA_JSON_PATH: Path = REPORTS_DIR / "eda_summary.json"
FEATURE_IMPORTANCE_CSV_PATH: Path = REPORTS_DIR / "feature_importance.csv"

TARGET_COLUMN: str = "Price"
CORE_FEATURES: List[str] = [
    "Area",
    "Bedrooms",
    "Bathrooms",
    "Stories",
    "Parking",
]

# Sensible real-world input bounds for validation (hard errors outside these).
FEATURE_RULES: Dict[str, Tuple[float, float, type]] = {
    "Area": (100.0, 50_000.0, float),
    "Bedrooms": (1, 20, int),
    "Bathrooms": (1, 20, int),
    "Stories": (1, 10, int),
    "Parking": (0, 15, int),
}

# Representative unseen example for non-interactive demo runs (not in house_prices.csv).
DEMO_SAMPLE: Dict[str, float | int] = {
    "Area": 1930,
    "Bedrooms": 4,
    "Bathrooms": 3,
    "Stories": 2,
    "Parking": 2,
}


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible training and evaluation settings."""

    test_size: float = 0.2
    random_state: int = 42
    cv_splits: int = 5
    prediction_interval_z: float = 1.96  # ~95% empirical residual interval
    min_predicted_price: float = 0.0


DEFAULT_TRAINING_CONFIG = TrainingConfig()


def ensure_directories() -> None:
    """Create output directories if they do not exist."""
    for directory in (MODELS_DIR, REPORTS_DIR, GRAPHS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
