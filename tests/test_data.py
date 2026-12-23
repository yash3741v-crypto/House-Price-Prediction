"""Tests for dataset loading, schema validation, and EDA utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import CORE_FEATURES, DEFAULT_DATA_PATH, TARGET_COLUMN
from src.data_loader import (
    DataValidationError,
    generate_eda_summary,
    load_dataset,
    split_features_target,
)


def test_load_default_dataset_integrity() -> None:
    df = load_dataset(DEFAULT_DATA_PATH)
    assert df.shape == (99, 6)
    assert list(df.columns) == CORE_FEATURES + [TARGET_COLUMN]
    assert df.isnull().sum().sum() == 0
    assert df.duplicated().sum() == 0


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(Path("does_not_exist.csv"))


def test_non_csv_raises(tmp_path: Path) -> None:
    bad = tmp_path / "data.txt"
    bad.write_text("Area,Price\n1000,200000\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_dataset(bad)


def test_missing_target_column_raises(tmp_path: Path) -> None:
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"Area": [1000, 1200] * 6, "Bedrooms": [2, 3] * 6}).to_csv(csv, index=False)
    with pytest.raises(DataValidationError):
        load_dataset(csv)


def test_non_positive_target_raises(tmp_path: Path) -> None:
    csv = tmp_path / "neg.csv"
    df = pd.DataFrame(
        {"Area": [1000 + i * 100 for i in range(12)], "Price": [200000] * 11 + [-5000]}
    )
    df.to_csv(csv, index=False)
    with pytest.raises(DataValidationError):
        load_dataset(csv)


def test_eda_summary_and_vif() -> None:
    df = load_dataset(DEFAULT_DATA_PATH)
    eda = generate_eda_summary(df)
    assert eda["rows"] == 99
    assert eda["total_missing"] == 0
    assert set(eda["vif"].keys()) == set(CORE_FEATURES)
    assert eda["vif"]["Area"] > 10.0  # Known high multicollinearity
    assert eda["price_per_sqft"] is not None
    assert eda["price_per_sqft"]["mean"] > 0


def test_split_features_target_detects_categoricals() -> None:
    df = pd.DataFrame(
        {
            "Area": [1000, 1500, 2000],
            "Neighborhood": ["A", "B", "A"],
            "Price": [300000, 450000, 600000],
        }
    )
    X, y, num_cols, cat_cols = split_features_target(df)
    assert list(X.columns) == ["Area", "Neighborhood"]
    assert num_cols == ["Area"]
    assert cat_cols == ["Neighborhood"]
    assert len(y) == 3
