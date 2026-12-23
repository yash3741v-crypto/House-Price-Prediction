# House Price Prediction System (v2.1 — INR)

An end-to-end, modular Python machine learning system upgraded from a single-script Multiple Linear Regression mini-project into a tested, API-enabled, interactive House Price Prediction application priced in **Indian Rupees (`₹` / INR)**.

---

## Key Features

- **Indian Rupee (`₹` / INR) support end-to-end (`src/currency.py`)**: Indian digit grouping (`₹5,00,44,175.00`) and compact Lakhs/Crores formatting (`₹5.00 Cr`, `₹13.03 L`) across CLI, Streamlit dashboard, FastAPI responses, reports, and Matplotlib/Seaborn charts.
  - The baseline dataset (`house_prices.csv`) is kept **completely untouched** and converted from USD-scale values to INR at training time using `1 USD = ₹85` (configurable via `USD_TO_INR_RATE` env var or `--price-multiplier`; defaults to `1.0` for custom CSV datasets so real INR datasets are never double-scaled).
- **Modular ML architecture (`src/`)**: Config, data validation/EDA/VIF, feature engineering, evaluation metrics, visualization, training, currency formatting, and inference.
- **Multi-model benchmarking (8 models)** with leak-free **5-Fold Cross-Validation & `GridSearchCV`** strictly on the training split (original `LinearRegression` retained as baseline).
- **Hardened inference (`src/predict.py`)**: Saved `joblib` pipeline + metadata, named DataFrame inference, strict bounds & per-row batch CSV validation, extrapolation warnings, non-negative floor, and approximate 95% residual-based prediction intervals.
- **Interactive web dashboard (`app.py`)**: Streamlit UI with **2026 Indian city rate selector** (Pan-India avg + 7 metros + unadjusted baseline ML view), city-wise comparison table, batch CSV scoring/download, model comparison dashboard, and EDA/explainability views.
- **REST API (`api.py`)**: FastAPI service with Pydantic validation, OpenAPI docs (`/docs`), `/health`, `/model-info`, `/city-rates`, `/predict` (with optional `city` calibration), and `/batch-predict`.
- **Deployment & CI**: `Dockerfile` + GitHub Actions CI (`.github/workflows/ci.yml`).
- **Automated testing (`tests/`)**: `34` passing `pytest` unit & integration tests covering INR formatting, city rate calibration, data validation, pipelines, metrics, inference, batch validation, and FastAPI endpoints.
- **Lazy CLI imports (`main.py`)**: Prediction/reporting flags (`--demo`, `--predict`, `--compare`, `--eda`) run without importing plotting libraries.

---

## Architecture

```text
House_Price_Prediction/
├── house_prices.csv          # Original baseline dataset (99 rows × 6 cols, unmodified)
├── main.py                   # CLI entrypoint (--train, --predict, --demo, --compare, --eda)
├── app.py                    # Interactive Streamlit dashboard (INR)
├── api.py                    # FastAPI REST API (INR)
├── Dockerfile                # Container image (defaults to FastAPI on :8000)
├── requirements.txt          # Version-constrained dependencies
├── .github/workflows/ci.yml  # GitHub Actions CI pipeline
├── src/
│   ├── __init__.py
│   ├── config.py             # Paths, schema, validation bounds, CV/training config
│   ├── currency.py           # INR grouping, Lakhs/Crores & axis tick formatters
│   ├── data_loader.py        # Safe CSV loading, validation, EDA summary, VIF
│   ├── features.py           # HouseFeatureEngineer & ColumnTransformer pipeline builder
│   ├── evaluate.py           # R², Adj R², MAE, MSE, RMSE, MAPE, fit diagnosis
│   ├── visualize.py          # Headless-safe INR diagnostic, EDA, and explainability plots
│   ├── train.py              # Multi-model CV benchmark, GridSearchCV, INR scaling, joblib persistence
│   └── predict.py            # Artifact loading, single & validated batch inference
├── models/
│   ├── best_model.joblib     # Persisted best scikit-learn Pipeline (predicts INR)
│   └── model_metadata.json   # Schema, currency metadata, bounds, metrics, dataset SHA-256
├── reports/
│   ├── model_comparison.csv  # Full 8-model benchmark table (INR)
│   ├── metrics.json          # Selected model train/CV/test & residual metrics (INR)
│   ├── eda_summary.json      # Summary stats, correlations, VIF, outliers (INR)
│   └── feature_importance.csv# Permutation importance table (INR)
├── graphs/
│   ├── model_comparison.png
│   ├── actual_vs_predicted.png
│   ├── residual_plot.png
│   ├── residual_distribution.png
│   ├── correlation_heatmap.png
│   ├── target_distribution.png
│   ├── feature_coefficients.png
│   └── permutation_importance.png
└── tests/
    ├── test_api.py
    ├── test_currency.py
    ├── test_data.py
    ├── test_pipeline.py
    └── test_predict.py
```

---

## Verified Dataset Facts (`house_prices.csv`)

- **Shape:** `99` rows × `6` integer columns (`Area`, `Bedrooms`, `Bathrooms`, `Stories`, `Parking`, `Price`)
- **SHA-256:** `fc69dc2a398cd7d935acc838826c477632777cf1cbe9e14d211e57e94fb24924` (unmodified)
- **Data quality:** `0` missing values, `0` duplicate rows, `0` IQR (1.5×) outliers
- **Target range (converted at `1 USD = ₹85`):** `₹1,61,50,000` (`₹1.62 Cr`) to `₹8,92,50,000` (`₹8.93 Cr`)
- **Price per sq ft (INR):** min `₹18,789.47` | mean `₹24,295.54` | max `₹28,513.94`
- **Multicollinearity (VIF):** `Area` = **29.09**, `Bathrooms` = **20.33**, `Bedrooms` = **18.84**, `Stories` = **9.03**, `Parking` = **6.96**  
  *(Severe collinearity explains why unscaled baseline OLS assigns negative raw coefficients to `Bedrooms` (`-₹1,95,522.83`) and `Parking` (`-₹1,85,723.21`).)*

---

## Verified Model Benchmark Results (INR)

Train/Test split: **79 train / 20 test** (`test_size=0.2, random_state=42`).  
Selection criterion: **5-Fold CV RMSE computed strictly on the training split** (no test leakage).  
Currency: **INR (`₹`)**, converted from baseline `house_prices.csv` at `1 USD = ₹85`.

| Model | CV RMSE (₹) | CV R² | Train R² | Test R² | Test RMSE (₹) | Test MAE (₹) | MAPE (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(Selected)* | **₹13.03 L** | **0.9950** | 0.9994 | **0.9954** | **₹13.55 L** | **₹10.09 L** | **2.19%** |
| Gradient Boosting | ₹13.89 L | 0.9943 | 0.9999 | 0.9941 | ₹15.31 L | ₹10.95 L | 2.43% |
| Ridge + Engineered | ₹14.76 L | 0.9938 | 0.9954 | 0.9903 | ₹19.69 L | ₹15.49 L | 3.30% |
| Linear Regression + Engineered | ₹14.78 L | 0.9938 | 0.9954 | 0.9902 | ₹19.76 L | ₹15.49 L | 3.28% |
| Lasso Regression | ₹15.06 L | 0.9935 | 0.9947 | 0.9918 | ₹18.15 L | ₹14.60 L | 3.50% |
| Linear Regression (Baseline) | ₹15.09 L | 0.9935 | 0.9947 | 0.9917 | ₹18.19 L | ₹14.61 L | 3.50% |
| ElasticNet Regression | ₹15.09 L | 0.9935 | 0.9947 | 0.9917 | ₹18.18 L | ₹14.62 L | 3.50% |
| Ridge Regression | ₹15.10 L | 0.9935 | 0.9947 | 0.9917 | ₹18.18 L | ₹14.62 L | 3.50% |

- **Selected hyperparameters:** `{'model__max_depth': None, 'model__min_samples_leaf': 1, 'model__n_estimators': 200}`
- **Exact CV RMSE:** `₹13,02,907.76 ± ₹4,47,371.46`
- **Exact Test Metrics:** `R² = 0.9954` | `Adj R² = 0.9938` | `MAE = ₹10,08,843.75` | `RMSE = ₹13,54,799.26` | `MAPE = 2.19%`
- **Fit Diagnosis:** `well_generalized` (`Train–Test R² gap = +0.0040`)

**Permutation Importance (Selected Random Forest, Test Set):**

| Feature | Mean RMSE Increase (₹) | Std (₹) |
| --- | ---: | ---: |
| `Area` | ₹2.09 Cr (`₹2,08,59,988.75`) | ₹24.55 L |
| `Parking` | ₹12.11 L (`₹12,11,251.47`) | ₹2.93 L |
| `Bathrooms` | ₹6.17 L (`₹6,17,372.21`) | ₹2.40 L |
| `Stories` | ₹4.51 L (`₹4,51,400.97`) | ₹1.58 L |
| `Bedrooms` | ₹2.08 L (`₹2,08,217.79`) | ₹1.15 L |

---

## Setup & Usage

### 1. Install Dependencies
```bash
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train & Benchmark Models (INR)
```bash
# Default baseline dataset (converted at 1 USD = ₹85; override with --price-multiplier or USD_TO_INR_RATE)
python main.py --train --verbose

# Custom real Indian housing dataset (price multiplier defaults to 1.0)
python main.py --data path/to/indian_housing.csv --target Price --train
```

### 3. CLI Predictions & Reports
```bash
# Interactive prediction (with validation & re-prompting)
python main.py

# Scriptable single prediction
python main.py --predict --area 1930 --bedrooms 4 --bathrooms 3 --stories 2 --parking 2

# Unseen demo sample (outputs ₹5,00,44,175.00 / ₹5.00 Cr)
python main.py --demo

# Saved benchmark & EDA tables
python main.py --compare
python main.py --eda
```

### 4. Launch Streamlit Web Dashboard
```bash
streamlit run app.py
```

### 5. Launch FastAPI REST API
```bash
uvicorn api:app --reload
# Interactive Swagger docs: http://127.0.0.1:8000/docs
```

Endpoints:
- `GET /health`
- `GET /model-info`
- `GET /city-rates`
- `POST /predict` *(optional `city` field for 2026 Indian benchmark calibration)*
- `POST /batch-predict`

### 6. Run with Docker
```bash
docker build -t house-price-inr .
# FastAPI server
docker run -p 8000:8000 house-price-inr
# Streamlit dashboard
docker run -p 8501:8501 house-price-inr streamlit run app.py --server.address 0.0.0.0
```

### 7. Run Automated Tests
```bash
python -m pytest -v
```
Verified: **34 passed** (`test_api.py`, `test_currency.py`, `test_data.py`, `test_pipeline.py`, `test_predict.py`).

---

## Limitations & Next Steps

- **Dataset size & realism:** `house_prices.csv` contains only 99 synthetic-looking rows with 5 numeric features (no city/locality, age, furnishing, or amenities). Real-world Indian housing accuracy requires a larger dataset (e.g., Bangalore/Mumbai/Hyderabad listings) via `--data`.
- **Tree extrapolation:** Random Forest cannot extrapolate beyond the converted training target range (`₹1.62 Cr–₹8.93 Cr`); extrapolation warnings are surfaced automatically during inference.
- **Lasso alpha scale:** When targets are in INR (`~₹1.6 Cr–₹8.9 Cr`), larger `alpha` values should be included in the Lasso grid if tuning for regularized linear sparsity.
