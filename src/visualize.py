"""Publication-grade, headless-safe visualization generators."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.currency import format_inr, format_inr_axis, format_inr_short

sns.set_theme(style="whitegrid", context="notebook")


def _save_figure(fig: plt.Figure, output_path: Path, dpi: int = 200) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
    """Save Pearson correlation heatmap across all numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.85},
        ax=ax,
    )
    ax.set_title("Feature & Target Correlation Heatmap (Pearson)", fontweight="bold", pad=12)
    return _save_figure(fig, output_path)


def plot_target_distribution(
    df: pd.DataFrame,
    target_column: str,
    output_path: Path,
) -> Path:
    """Save side-by-side Price and Price-per-sq-ft distribution charts."""
    has_area = "Area" in df.columns
    ncols = 2 if has_area else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.8))
    if ncols == 1:
        axes = [axes]

    sns.histplot(df[target_column], kde=True, bins=16, color="#2563eb", ax=axes[0])
    axes[0].set_title(f"{target_column} Distribution (INR)", fontweight="bold")
    axes[0].set_xlabel(f"{target_column} (₹)")
    axes[0].set_ylabel("Count")
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))

    if has_area:
        pps = (df[target_column] / df["Area"].replace(0, np.nan)).dropna()
        sns.histplot(pps, kde=True, bins=16, color="#0d9488", ax=axes[1])
        axes[1].axvline(
            pps.mean(),
            color="#dc2626",
            linestyle="--",
            lw=1.6,
            label=f"Mean: {format_inr(pps.mean(), decimals=0)}/sqft",
        )
        axes[1].set_title("Price per Sq Ft Distribution (INR)", fontweight="bold")
        axes[1].set_xlabel("Price / Sq Ft (₹)")
        axes[1].set_ylabel("Count")
        axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))
        axes[1].legend()

    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_model_comparison(comparison_df: pd.DataFrame, output_path: Path) -> Path:
    """Save side-by-side model comparison chart (CV RMSE and CV R²)."""
    ordered = comparison_df.sort_values("cv_rmse_mean", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(ordered))
    colors = ["#059669" if i == 0 else "#3b82f6" for i in range(len(ordered))]

    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.8, 0.58 * len(ordered))))

    axes[0].barh(
        y_pos,
        ordered["cv_rmse_mean"],
        xerr=ordered["cv_rmse_std"],
        color=colors,
        capsize=4,
        alpha=0.9,
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ordered["model"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("5-Fold CV RMSE (₹ — lower is better)")
    axes[0].set_title("Cross-Validation RMSE Comparison", fontweight="bold")
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))

    max_rmse_edge = float((ordered["cv_rmse_mean"] + ordered["cv_rmse_std"]).max())
    axes[0].set_xlim(0, max_rmse_edge * 1.24)
    for i, val in enumerate(ordered["cv_rmse_mean"]):
        axes[0].text(
            val + ordered["cv_rmse_std"].iloc[i] + max_rmse_edge * 0.02,
            i,
            format_inr_short(val),
            va="center",
            fontsize=8.5,
        )

    axes[1].barh(
        y_pos,
        ordered["cv_r2_mean"],
        xerr=ordered["cv_r2_std"],
        color=colors,
        capsize=4,
        alpha=0.9,
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("5-Fold CV R² Score (higher is better)")
    axes[1].set_title("Cross-Validation R² Comparison", fontweight="bold")
    min_r2 = max(0.0, float((ordered["cv_r2_mean"] - ordered["cv_r2_std"]).min() - 0.015))
    max_r2_edge = float((ordered["cv_r2_mean"] + ordered["cv_r2_std"]).max())
    axes[1].set_xlim(min_r2, max_r2_edge + 0.014)

    for i, val in enumerate(ordered["cv_r2_mean"]):
        offset = val + ordered["cv_r2_std"].iloc[i] + 0.0012
        axes[1].text(offset, i, f"{val:.4f}", va="center", ha="left", fontsize=8.5)

    fig.suptitle("Model Benchmark Summary (Green = Selected Best Model)", fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Dict[str, float],
    model_name: str,
    output_path: Path,
) -> Path:
    """Save Actual vs Predicted scatter plot with perfect-fit line and metrics box."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.scatter(yt, yp, alpha=0.82, s=55, color="#2563eb", edgecolor="white", linewidth=0.7, label="Test Samples")

    low = min(float(yt.min()), float(yp.min()))
    high = max(float(yt.max()), float(yp.max()))
    pad = (high - low) * 0.04
    ax.plot([low - pad, high + pad], [low - pad, high + pad], "r--", lw=2, label="Perfect Prediction")

    ax.set_xlabel("Actual Price (₹)", fontsize=11)
    ax.set_ylabel("Predicted Price (₹)", fontsize=11)
    ax.set_title(f"Actual vs Predicted House Prices — {model_name}", fontsize=13, fontweight="bold")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))

    info_text = (
        f"R² = {metrics['r2']:.4f}\n"
        f"RMSE = {format_inr_short(metrics['rmse'])}\n"
        f"MAE = {format_inr_short(metrics['mae'])}\n"
        f"MAPE = {metrics['mape']:.2f}%"
    )
    ax.text(
        0.04,
        0.96,
        info_text,
        transform=ax.transAxes,
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.legend(loc="lower right")
    return _save_figure(fig, output_path)


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path,
) -> Path:
    """Save Residual vs Predicted diagnostic plot (consistent y_true, y_pred order)."""
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.scatter(yp, residuals, alpha=0.82, s=55, color="#059669", edgecolor="white", linewidth=0.7)
    ax.axhline(0, color="#dc2626", linestyle="--", lw=1.8, label="Zero Residual")
    ax.axhline(rmse, color="#f59e0b", linestyle=":", lw=1.4, label=f"+1 RMSE (+{format_inr_short(rmse)})")
    ax.axhline(-rmse, color="#f59e0b", linestyle=":", lw=1.4, label=f"-1 RMSE (-{format_inr_short(rmse)})")

    ax.set_xlabel("Predicted Price (₹)", fontsize=11)
    ax.set_ylabel("Residual Error: Actual − Predicted (₹)", fontsize=11)
    ax.set_title(f"Residual Plot — {model_name}", fontsize=13, fontweight="bold")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))
    ax.legend()
    return _save_figure(fig, output_path)


def plot_residual_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path,
) -> Path:
    """Save histogram and KDE of test residuals."""
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(residuals, kde=True, bins=12, color="#7c3aed", ax=ax)
    ax.axvline(0, color="#dc2626", linestyle="--", lw=1.8, label="Zero Error")
    ax.axvline(float(residuals.mean()), color="#0f172a", linestyle="-.", lw=1.4, label=f"Mean: {format_inr_short(residuals.mean())}")
    ax.set_title(f"Residual Distribution — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Residual Error (₹)")
    ax.set_ylabel("Count")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))
    ax.legend()
    return _save_figure(fig, output_path)


def plot_feature_coefficients(
    feature_names: List[str],
    standardized_coefs: np.ndarray,
    raw_coefs: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot standardized (comparable) vs raw OLS coefficients with fixed label positions."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for ax, values, title, ylabel in (
        (
            axes[0],
            standardized_coefs,
            "Standardized OLS Coefficients (Fair Comparison)",
            "Price Change per +1 SD (₹)",
        ),
        (
            axes[1],
            raw_coefs,
            "Raw OLS Coefficients (Unscaled Units)",
            "Price Change per +1 Unit (₹)",
        ),
    ):
        vals = np.asarray(values, dtype=float)
        colors = ["#2563eb" if v >= 0 else "#dc2626" for v in vals]
        bars = ax.bar(feature_names, vals, color=colors, alpha=0.88)
        ax.axhline(0, color="#334155", linewidth=0.9)

        span = max(float(np.max(np.abs(vals))), 1.0)
        pad = span * 0.03
        min_v = min(float(vals.min()), 0.0)
        max_v = max(float(vals.max()), 0.0)
        ax.set_ylim(min_v - span * 0.16, max_v + span * 0.16)

        for bar in bars:
            h = bar.get_height()
            if h >= 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + pad,
                    format_inr_short(h),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h - pad,
                    format_inr_short(h),
                    ha="center",
                    va="top",
                    fontsize=8.5,
                )

        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))

    fig.suptitle("Baseline Linear Regression Coefficients (Negative = Red, Multicollinearity Indicator)", fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_permutation_importance(
    importance_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> Path:
    """Save horizontal permutation importance chart with standard deviation bars."""
    ordered = importance_df.sort_values("importance_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(8.5, max(4.5, 0.55 * len(ordered))))
    colors = ["#0d9488" if v >= 0 else "#94a3b8" for v in ordered["importance_mean"]]
    ax.barh(
        ordered["feature"],
        ordered["importance_mean"],
        xerr=ordered["importance_std"],
        color=colors,
        capsize=4,
        alpha=0.9,
    )
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_xlabel("Increase in RMSE When Feature Is Shuffled (₹)")
    ax.set_title(f"Permutation Feature Importance — {model_name}", fontsize=13, fontweight="bold")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_inr_axis(x)))
    fig.tight_layout()
    return _save_figure(fig, output_path)
