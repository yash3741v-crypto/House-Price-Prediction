"""Feature engineering and scikit-learn preprocessing pipeline builders."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific feature generator for housing datasets.

    Creates safe ratio and aggregate features only when their source columns
    exist, so the transformer works seamlessly on both the baseline 5-feature
    dataset and richer custom datasets.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.added_features_: List[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> "HouseFeatureEngineer":
        df = self._ensure_dataframe(X)
        added: List[str] = []
        if self.enabled:
            if {"Bedrooms", "Bathrooms"}.issubset(df.columns):
                added.append("Total_Rooms")
                added.append("Bathrooms_per_Bedroom")
            if {"Area", "Bedrooms"}.issubset(df.columns):
                added.append("Area_per_Bedroom")
            if {"Area", "Stories"}.issubset(df.columns):
                added.append("Area_per_Story")
        self.added_features_ = added
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_dataframe(X).copy()
        if not self.enabled:
            return df

        if {"Bedrooms", "Bathrooms"}.issubset(df.columns):
            beds = df["Bedrooms"].astype(float)
            baths = df["Bathrooms"].astype(float)
            df["Total_Rooms"] = beds + baths
            df["Bathrooms_per_Bedroom"] = baths / np.where(beds > 0, beds, 1.0)

        if {"Area", "Bedrooms"}.issubset(df.columns):
            beds = df["Bedrooms"].astype(float)
            area = df["Area"].astype(float)
            df["Area_per_Bedroom"] = area / np.where(beds > 0, beds, 1.0)

        if {"Area", "Stories"}.issubset(df.columns):
            stories = df["Stories"].astype(float)
            area = df["Area"].astype(float)
            df["Area_per_Story"] = area / np.where(stories > 0, stories, 1.0)

        return df

    @staticmethod
    def _ensure_dataframe(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HouseFeatureEngineer expects a pandas DataFrame input.")
        return X


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric and categorical inputs."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=num_steps)

    transformers = [("num", numeric_pipeline, numeric_cols)]
    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_model_pipeline(
    estimator: BaseEstimator,
    numeric_cols: List[str],
    categorical_cols: List[str],
    *,
    engineer_features: bool = False,
    scale_numeric: bool = True,
) -> Pipeline:
    """Assemble an end-to-end Pipeline with optional engineering and scaling."""
    effective_numeric = list(numeric_cols)
    if engineer_features:
        dummy_cols = set(numeric_cols)
        if {"Bedrooms", "Bathrooms"}.issubset(dummy_cols):
            effective_numeric.extend(["Total_Rooms", "Bathrooms_per_Bedroom"])
        if {"Area", "Bedrooms"}.issubset(dummy_cols):
            effective_numeric.append("Area_per_Bedroom")
        if {"Area", "Stories"}.issubset(dummy_cols):
            effective_numeric.append("Area_per_Story")

    preprocessor = build_preprocessor(
        numeric_cols=effective_numeric,
        categorical_cols=categorical_cols,
        scale_numeric=scale_numeric,
    )

    steps = []
    if engineer_features:
        steps.append(("engineer", HouseFeatureEngineer(enabled=True)))
    steps.append(("preprocessor", preprocessor))
    steps.append(("model", estimator))
    return Pipeline(steps=steps)
