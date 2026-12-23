"""CLI entrypoint for the upgraded House Price Prediction System."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import (
    COMPARISON_CSV_PATH,
    DEFAULT_DATA_PATH,
    DEMO_SAMPLE,
    EDA_JSON_PATH,
    FEATURE_RULES,
    METADATA_PATH,
    MODEL_ARTIFACT_PATH,
    TARGET_COLUMN,
)
from src.currency import format_inr, format_inr_short
from src.predict import (
    PredictionInputError,
    PredictionResult,
    load_model_bundle,
    predict_single,
)


def _print_banner(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def _print_comparison_table(comparison_df: pd.DataFrame) -> None:
    _print_banner("MODEL BENCHMARK COMPARISON (Sorted by 5-Fold CV RMSE — INR)")
    cols = ["model", "cv_rmse_mean", "cv_r2_mean", "train_r2", "test_r2", "test_rmse", "test_mae", "test_mape"]
    view = comparison_df[cols].copy()
    for money_col in ("cv_rmse_mean", "test_rmse", "test_mae"):
        view[money_col] = view[money_col].map(format_inr_short)
    view.columns = ["Model", "CV RMSE (₹)", "CV R²", "Train R²", "Test R²", "Test RMSE (₹)", "Test MAE (₹)", "MAPE (%)"]
    print(view.to_string(index=False))


def _print_eda_summary(eda: Dict[str, Any]) -> None:
    _print_banner("EXPLORATORY DATA ANALYSIS & MULTICOLLINEARITY (VIF)")
    print(f"Rows: {eda['rows']} | Columns: {eda['columns']} | Missing: {eda['total_missing']} | Duplicates: {eda['duplicate_rows']}")
    if eda.get("price_per_sqft"):
        pps = eda["price_per_sqft"]
        print(
            f"Price/sq ft (INR): min={format_inr(pps['min'])}, "
            f"mean={format_inr(pps['mean'])}, max={format_inr(pps['max'])}"
        )
    print("\nTarget Pearson Correlations:")
    for feat, corr in eda["target_correlations"].items():
        print(f"  {feat:12s}: {corr:+.4f}")
    print("\nVariance Inflation Factor (VIF) — values > 10 indicate severe multicollinearity:")
    for feat, vif in eda["vif"].items():
        print(f"  {feat:12s}: {vif:.2f}")


def _print_prediction(result: PredictionResult) -> None:
    _print_banner("PREDICTION RESULT (INDIAN RUPEES)")
    sym = result.currency_symbol
    print(f"Model Used          : {result.model_name}")
    print("Input Features      : " + ", ".join(f"{k}={v}" for k, v in result.features.items()))
    print(
        f"Estimated Price     : {format_inr(result.estimated_price, symbol=sym)} "
        f"({format_inr_short(result.estimated_price, symbol=sym)})"
    )
    print(
        f"Approx. 95% Interval: {format_inr(result.lower_bound, symbol=sym)}  to  "
        f"{format_inr(result.upper_bound, symbol=sym)}"
    )
    if result.price_per_sqft is not None:
        print(f"Implied Price/sq ft : {format_inr(result.price_per_sqft, symbol=sym)}")
    if result.warnings:
        print("\nWarnings:")
        for warning in result.warnings:
            print(f"  - {warning}")


def _prompt_for_features(metadata: Dict[str, Any], max_attempts: int = 3) -> Optional[Dict[str, Any]]:
    """Interactively collect and validate user inputs with re-prompting."""
    _print_banner("ENTER HOUSE FEATURES FOR PRICE PREDICTION")
    values: Dict[str, Any] = {}
    feature_cols: List[str] = list(metadata["feature_columns"])
    numeric_cols: List[str] = list(metadata.get("numeric_features", feature_cols))

    for col in feature_cols:
        hint = ""
        if col in FEATURE_RULES:
            low, high, ttype = FEATURE_RULES[col]
            hint = f" [{low:g}-{high:g}, {ttype.__name__}]"
        for attempt in range(1, max_attempts + 1):
            try:
                raw = input(f"Enter {col}{hint}: ").strip()
            except EOFError:
                print("\nNo interactive input detected; using unseen demo sample.")
                return None

            if raw == "":
                print(f"  Please enter a value for {col}.")
                continue

            if col in numeric_cols:
                try:
                    num = float(raw)
                except ValueError:
                    print(f"  Invalid number ({raw!r}). Attempt {attempt}/{max_attempts}.")
                    continue
                if col in FEATURE_RULES:
                    low, high, ttype = FEATURE_RULES[col]
                    if num < low or num > high:
                        print(f"  Value must be between {low:g} and {high:g}. Attempt {attempt}/{max_attempts}.")
                        continue
                    if ttype is int and not num.is_integer():
                        print(f"  Please enter a whole number. Attempt {attempt}/{max_attempts}.")
                        continue
                    values[col] = int(num) if ttype is int else float(num)
                else:
                    values[col] = num
                break
            else:
                values[col] = raw
                break
        else:
            print(f"Too many invalid attempts for {col}; aborting interactive input.")
            return None
    return values


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="House Price Prediction System (Multi-Model ML Pipeline & CLI)",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to housing CSV dataset.")
    parser.add_argument("--target", type=str, default=TARGET_COLUMN, help="Target column name.")
    parser.add_argument("--train", action="store_true", help="Train, benchmark, evaluate, and save models & graphs.")
    parser.add_argument("--compare", action="store_true", help="Print the saved model comparison table.")
    parser.add_argument("--eda", action="store_true", help="Print the saved EDA and VIF summary.")
    parser.add_argument("--predict", action="store_true", help="Run prediction using CLI flags or interactive prompt.")
    parser.add_argument("--demo", action="store_true", help="Predict using the unseen demo sample.")
    parser.add_argument("--area", type=float, help="House area in sq ft.")
    parser.add_argument("--bedrooms", type=int, help="Number of bedrooms.")
    parser.add_argument("--bathrooms", type=int, help="Number of bathrooms.")
    parser.add_argument("--stories", type=int, help="Number of stories/floors.")
    parser.add_argument("--parking", type=int, help="Number of parking spaces.")
    parser.add_argument(
        "--price-multiplier",
        type=float,
        default=None,
        help="Optional target multiplier (defaults to USD_TO_INR_RATE=85 for baseline house_prices.csv, 1.0 for custom CSVs).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable INFO-level logging.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s | %(message)s",
    )

    run_default_flow = not any([args.train, args.compare, args.eda, args.predict, args.demo])

    if args.train or (run_default_flow and (not MODEL_ARTIFACT_PATH.exists() or not METADATA_PATH.exists())):
        # Lazy import so inference/reporting commands don't require plotting libs.
        from src.train import train_and_evaluate

        _print_banner("HOUSE PRICE PREDICTION — TRAINING & BENCHMARKING PIPELINE")
        artifacts = train_and_evaluate(
            data_path=args.data,
            target_column=args.target,
            save_artifacts=True,
            price_multiplier=args.price_multiplier,
        )
        meta = artifacts["metadata"]
        _print_eda_summary(artifacts["eda_summary"])
        _print_comparison_table(artifacts["comparison_df"])
        _print_banner("SELECTED BEST MODEL SUMMARY")
        print(f"Winner       : {meta['best_model_name']}")
        print(f"Currency     : {meta['currency_code']} ({meta['raw_dataset_currency']})")
        print(f"Best Params  : {meta['best_params']}")
        print(
            f"CV R²        : {meta['cv_r2_mean']:.4f} | "
            f"CV RMSE: {format_inr(meta['cv_rmse_mean'])} ± {format_inr(meta['cv_rmse_std'])}"
        )
        tm = meta["test_metrics"]
        print(
            f"Test Metrics : R²={tm['r2']:.4f} | Adj R²={tm['adjusted_r2']:.4f} | "
            f"MAE={format_inr(tm['mae'])} | RMSE={format_inr(tm['rmse'])} | MAPE={tm['mape']:.2f}%"
        )
        print(f"Fit Check    : {meta['fit_diagnosis']['status']} — {meta['fit_diagnosis']['note']}")
        print(f"Saved Model  : {MODEL_ARTIFACT_PATH}")
        if args.train and not (args.predict or args.demo):
            return 0

    if args.eda:
        if not EDA_JSON_PATH.exists():
            print("EDA summary not found. Run 'python main.py --train' first.", file=sys.stderr)
            return 1
        _print_eda_summary(json.loads(EDA_JSON_PATH.read_text(encoding="utf-8")))

    if args.compare:
        if not COMPARISON_CSV_PATH.exists():
            print("Model comparison report not found. Run 'python main.py --train' first.", file=sys.stderr)
            return 1
        _print_comparison_table(pd.read_csv(COMPARISON_CSV_PATH))

    if args.predict or args.demo or run_default_flow:
        pipeline, metadata = load_model_bundle()

        cli_values = {
            "Area": args.area,
            "Bedrooms": args.bedrooms,
            "Bathrooms": args.bathrooms,
            "Stories": args.stories,
            "Parking": args.parking,
        }
        provided = {k: v for k, v in cli_values.items() if v is not None}

        if args.demo:
            features = dict(DEMO_SAMPLE)
        elif len(provided) == len(metadata["feature_columns"]):
            features = provided
        elif provided:
            missing = [c for c in metadata["feature_columns"] if c not in provided]
            print(f"Error: missing CLI feature flags for: {missing}", file=sys.stderr)
            return 2
        else:
            prompted = _prompt_for_features(metadata)
            features = prompted if prompted is not None else dict(DEMO_SAMPLE)

        try:
            result = predict_single(features, pipeline=pipeline, metadata=metadata)
        except PredictionInputError as exc:
            print(f"Input validation error: {exc}", file=sys.stderr)
            return 2

        _print_prediction(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
