"""Interactive Streamlit Dashboard for the House Price Prediction System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st

from src.config import (
    COMPARISON_CSV_PATH,
    DEFAULT_DATA_PATH,
    DEMO_SAMPLE,
    EDA_JSON_PATH,
    FEATURE_IMPORTANCE_CSV_PATH,
    FEATURE_RULES,
    GRAPHS_DIR,
    METADATA_PATH,
    MODEL_ARTIFACT_PATH,
)
from src.currency import (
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

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource
def get_model_bundle():
    return load_model_bundle(MODEL_ARTIFACT_PATH, METADATA_PATH)


@st.cache_data
def load_json_file(path_str: str) -> Dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def load_csv_file(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def render_image_if_exists(filename: str, caption: str) -> None:
    img_path = GRAPHS_DIR / filename
    if img_path.exists():
        st.image(str(img_path), caption=caption, use_container_width=True)
    else:
        st.info(f"Plot `{filename}` not generated yet. Run `python main.py --train`.")


def main() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"] {
            font-size: 1.55rem;
            white-space: nowrap;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("🏠 House Price Prediction System")
    st.caption(
        "End-to-end machine learning pipeline with multi-model benchmarking, "
        "cross-validation, multicollinearity diagnostics, and uncertainty estimates."
    )

    if not MODEL_ARTIFACT_PATH.exists() or not METADATA_PATH.exists():
        st.error("Trained model artifacts not found. Run `python main.py --train` first.")
        st.stop()

    pipeline, metadata = get_model_bundle()

    with st.sidebar:
        st.header("Active Model")
        st.success(metadata["best_model_name"])
        sym = metadata.get("currency_symbol", CURRENCY_SYMBOL)
        st.metric("5-Fold CV R²", f"{metadata['cv_r2_mean']:.4f}")
        st.metric("5-Fold CV RMSE", format_inr_short(metadata["cv_rmse_mean"], symbol=sym))
        st.metric("Held-out Test R²", f"{metadata['test_metrics']['r2']:.4f}")
        st.divider()
        st.caption(
            f"**Currency:** {metadata.get('raw_dataset_currency', 'INR (₹)')}\n\n"
            f"**Dataset:** `{metadata['dataset_path']}` ({metadata['dataset_rows']} rows)\n\n"
            f"**Split:** {metadata['train_samples']} train / {metadata['test_samples']} test\n\n"
            f"**Selection:** {metadata['selection_criterion']}\n\n"
            f"**Trained:** {metadata['trained_at_utc'][:19]} UTC"
        )
        st.caption("To retrain after updating data, run:\n`python main.py --train`")

    tab_predict, tab_batch, tab_models, tab_eda = st.tabs(
        ["🔮 Predict Price", "📂 Batch CSV Scoring", "📊 Model Comparison", "🔍 EDA & Explainability"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Single Property Prediction
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Estimate a House Price")
        baseline_mean_pps = 24_295.54
        if EDA_JSON_PATH.exists():
            eda_info = load_json_file(str(EDA_JSON_PATH))
            if eda_info.get("price_per_sqft", {}).get("mean"):
                baseline_mean_pps = float(eda_info["price_per_sqft"]["mean"])

        city_options = list(INDIA_CITY_RATES_PER_SQFT.keys()) + [RAW_MODEL_LABEL]
        col_left, col_right = st.columns([0.95, 1.15], gap="large")

        with col_left:
            selected_city = st.selectbox(
                "City / Market Rate Benchmark (2026 Indicative ₹/sq ft)",
                options=city_options,
                index=0,
                format_func=lambda c: (
                    f"{c} — ~{format_inr(INDIA_CITY_RATES_PER_SQFT[c], decimals=0)}/sq ft"
                    if c in INDIA_CITY_RATES_PER_SQFT
                    else f"{c} (~{format_inr(baseline_mean_pps, decimals=0)}/sq ft)"
                ),
                help=(
                    "Preserves the ML model's learned feature relationships (Area, Bedrooms, "
                    "Bathrooms, Stories, Parking) while scaling average ₹/sq ft to the selected "
                    "city's 2026 residential market benchmark."
                ),
            )
            with st.form("single_prediction_form"):
                bounds = metadata.get("feature_bounds", {})
                area_default = float(DEMO_SAMPLE["Area"])
                area = st.number_input(
                    "Area (sq ft)",
                    min_value=float(FEATURE_RULES["Area"][0]),
                    max_value=float(FEATURE_RULES["Area"][1]),
                    value=area_default,
                    step=50.0,
                    help=(
                        f"Training range: {bounds.get('Area', {}).get('min', 800):g}–"
                        f"{bounds.get('Area', {}).get('max', 3300):g} sq ft"
                    ),
                )
                c1, c2 = st.columns(2)
                with c1:
                    bedrooms = st.number_input(
                        "Bedrooms",
                        min_value=int(FEATURE_RULES["Bedrooms"][0]),
                        max_value=int(FEATURE_RULES["Bedrooms"][1]),
                        value=int(DEMO_SAMPLE["Bedrooms"]),
                        step=1,
                    )
                    stories = st.number_input(
                        "Stories",
                        min_value=int(FEATURE_RULES["Stories"][0]),
                        max_value=int(FEATURE_RULES["Stories"][1]),
                        value=int(DEMO_SAMPLE["Stories"]),
                        step=1,
                    )
                with c2:
                    bathrooms = st.number_input(
                        "Bathrooms",
                        min_value=int(FEATURE_RULES["Bathrooms"][0]),
                        max_value=int(FEATURE_RULES["Bathrooms"][1]),
                        value=int(DEMO_SAMPLE["Bathrooms"]),
                        step=1,
                    )
                    parking = st.number_input(
                        "Parking Spaces",
                        min_value=int(FEATURE_RULES["Parking"][0]),
                        max_value=int(FEATURE_RULES["Parking"][1]),
                        value=int(DEMO_SAMPLE["Parking"]),
                        step=1,
                    )
                submitted = st.form_submit_button("Predict House Price", type="primary", use_container_width=True)

        features = {
            "Area": area,
            "Bedrooms": int(bedrooms),
            "Bathrooms": int(bathrooms),
            "Stories": int(stories),
            "Parking": int(parking),
        }

        with col_right:
            try:
                result = predict_single(features, pipeline=pipeline, metadata=metadata)
                cal_price, factor = calibrate_price_for_city(
                    result.estimated_price, baseline_mean_pps, selected_city
                )
                cal_lower = result.lower_bound * factor
                cal_upper = result.upper_bound * factor
                cal_pps = (result.price_per_sqft * factor) if result.price_per_sqft is not None else None

                label_suffix = (
                    f"({selected_city})" if selected_city != RAW_MODEL_LABEL else "(Unadjusted ML)"
                )
                st.metric(
                    f"Estimated Price {label_suffix}",
                    format_inr(cal_price, decimals=0, symbol=sym),
                    help=f"Exact value: {format_inr(cal_price, symbol=sym)}",
                )
                st.caption(f"**{format_inr_short(cal_price, symbol=sym)}**")
                m1, m2 = st.columns(2)
                m1.metric("Lower (~95% CI)", format_inr_short(cal_lower, symbol=sym))
                m2.metric("Upper (~95% CI)", format_inr_short(cal_upper, symbol=sym))
                if cal_pps is not None:
                    st.metric(
                        "Implied Price / Sq Ft",
                        format_inr(cal_pps, decimals=0, symbol=sym),
                    )
                if selected_city != RAW_MODEL_LABEL:
                    st.caption(
                        f"Benchmark scale factor: `{factor:.4f}×` applied to raw ML estimate "
                        f"**{format_inr_short(result.estimated_price, symbol=sym)}** "
                        f"({format_inr(result.price_per_sqft or 0, decimals=0, symbol=sym)}/sq ft)."
                    )
                if result.warnings:
                    for warning in result.warnings:
                        st.warning(warning)
                else:
                    st.success("All inputs lie within the training dataset domain.")
                if not submitted:
                    st.caption("Showing live estimate for the inputs on the left.")

                st.divider()
                st.markdown("#### City-wise Estimate Comparison (Same Property)")
                city_rows = []
                for city_name, rate in INDIA_CITY_RATES_PER_SQFT.items():
                    c_price, _ = calibrate_price_for_city(
                        result.estimated_price, baseline_mean_pps, city_name
                    )
                    c_pps = (result.price_per_sqft or 0) * (rate / baseline_mean_pps)
                    city_rows.append(
                        {
                            "City / Benchmark": city_name,
                            "Market Avg (₹/sq ft)": format_inr(rate, decimals=0, symbol=sym),
                            "Estimated Price": format_inr_short(c_price, symbol=sym),
                            "Exact Price (₹)": format_inr(c_price, decimals=0, symbol=sym),
                            "Implied ₹/sq ft": format_inr(c_pps, decimals=0, symbol=sym),
                        }
                    )
                st.dataframe(pd.DataFrame(city_rows), use_container_width=True, hide_index=True)
                st.caption(
                    "Note: City rates are indicative 2026 average base-selling prices (built-up area) "
                    "for comparison and are not a substitute for locality-specific property appraisals."
                )
            except PredictionInputError as exc:
                st.error(f"Invalid input: {exc}")

    # ------------------------------------------------------------------
    # TAB 2: Batch CSV Prediction
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Score Multiple Properties")
        expected_cols = metadata["feature_columns"]
        st.write(f"Upload a CSV containing columns: `{', '.join(expected_cols)}`")

        template_df = pd.DataFrame([DEMO_SAMPLE])
        st.download_button(
            "Download Sample CSV Template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_houses.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                scored_df = predict_batch(batch_df, pipeline=pipeline, metadata=metadata)
                st.success(f"Scored {len(scored_df)} rows using {metadata['best_model_name']}.")
                st.dataframe(scored_df, use_container_width=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="predicted_house_prices.csv",
                    mime="text/csv",
                    type="primary",
                )
            except Exception as exc:
                st.error(f"Could not score CSV: {exc}")

    # ------------------------------------------------------------------
    # TAB 3: Model Comparison & Diagnostics
    # ------------------------------------------------------------------
    with tab_models:
        st.subheader("Model Benchmark & Held-Out Test Diagnostics")
        tm = metadata["test_metrics"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Test R²", f"{tm['r2']:.4f}")
        k2.metric("Test Adj R²", f"{tm['adjusted_r2']:.4f}")
        k3.metric("Test RMSE", format_inr_short(tm["rmse"], symbol=sym))
        k4.metric("Test MAE", format_inr_short(tm["mae"], symbol=sym))
        k5.metric("Test MAPE", f"{tm['mape']:.2f}%")

        fit = metadata["fit_diagnosis"]
        st.info(f"**Fit Diagnosis ({fit['status'].replace('_', ' ').title()}):** {fit['note']} "
                f"(Train–Test R² gap: {fit['train_test_r2_gap']:+.4f})")

        if COMPARISON_CSV_PATH.exists():
            comp_df = load_csv_file(str(COMPARISON_CSV_PATH)).copy()
            for col in ("cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_mae_std", "test_rmse", "test_mae"):
                if col in comp_df.columns:
                    comp_df[col] = comp_df[col].map(lambda v: format_inr_short(v, symbol=sym))
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        render_image_if_exists("model_comparison.png", "5-Fold Cross-Validation Benchmark (RMSE & R²)")
        c_left, c_right = st.columns(2)
        with c_left:
            render_image_if_exists("actual_vs_predicted.png", "Actual vs Predicted (Held-Out Test Set)")
        with c_right:
            render_image_if_exists("residual_plot.png", "Residual Error vs Predicted Price")
        render_image_if_exists("residual_distribution.png", "Test Residual Distribution")

    # ------------------------------------------------------------------
    # TAB 4: EDA & Explainability
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("Dataset Health, Multicollinearity & Feature Importance")
        if EDA_JSON_PATH.exists():
            eda = load_json_file(str(EDA_JSON_PATH))
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Rows", eda["rows"])
            e2.metric("Missing Values", eda["total_missing"])
            e3.metric("Duplicate Rows", eda["duplicate_rows"])
            e4.metric("Outliers (IQR)", sum(eda["outliers_iqr"].values()))

            st.markdown("#### Multicollinearity Check (VIF)")
            vif_df = pd.DataFrame(
                [
                    {
                        "Feature": k,
                        "Pearson r w/ Price": eda["target_correlations"].get(k),
                        "VIF": v,
                        "Severity": "Severe (>10)" if v > 10 else ("Moderate (5-10)" if v > 5 else "Low"),
                    }
                    for k, v in eda["vif"].items()
                ]
            )
            st.dataframe(vif_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            render_image_if_exists("correlation_heatmap.png", "Pearson Correlation Heatmap")
        with c2:
            render_image_if_exists("target_distribution.png", "Price & Price-per-Sq-Ft Distributions")

        render_image_if_exists(
            "feature_coefficients.png",
            "Baseline OLS: Standardized vs Raw Coefficients (Explains Multicollinearity)",
        )
        render_image_if_exists(
            "permutation_importance.png",
            "Model-Agnostic Permutation Importance (Held-Out Test Set)",
        )

        if FEATURE_IMPORTANCE_CSV_PATH.exists():
            st.markdown("#### Permutation Importance Table (RMSE Increase in ₹)")
            imp_df = load_csv_file(str(FEATURE_IMPORTANCE_CSV_PATH)).copy()
            for col in ("importance_mean", "importance_std"):
                if col in imp_df.columns:
                    imp_df[col] = imp_df[col].map(lambda v: format_inr_short(v, symbol=sym))
            st.dataframe(imp_df, use_container_width=True, hide_index=True)

        if DEFAULT_DATA_PATH.exists():
            with st.expander("Preview Raw Baseline Dataset (`house_prices.csv` — original USD-scale values)"):
                st.dataframe(load_csv_file(str(DEFAULT_DATA_PATH)), use_container_width=True)


if __name__ == "__main__":
    main()
