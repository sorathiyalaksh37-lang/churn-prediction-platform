# Customer Churn Prediction & Analytics Platform

An end-to-end, production-ready machine learning system and full-stack analytics web application for predicting telecom customer churn, explaining individual drivers with **SHAP**, persisting live predictions in **SQLite**, and surfacing real-time KPIs through a **FastAPI + React + Tailwind CSS + Recharts** dashboard.

---

## Key Highlights

- **Leakage-Free ML Pipeline (`12` Notebooks, Phases 1–14)**: Stratified 80/20 split (`5,634` train / `1,409` untouched test), `ColumnTransformer` fitted exclusively on `X_train`, 5-fold stratified CV comparison across Logistic Regression, Random Forest, and XGBoost, `RandomizedSearchCV` hyperparameter tuning, and out-of-fold threshold optimization (`0.45`).
- **Strong Churn Detection Performance**: Selected **Tuned XGBoost** at threshold **`0.45`** achieves **77.81% Recall** (`291 / 374` churners identified) and **84.67% ROC-AUC** on the untouched test set.
- **Explainable AI (`shap.TreeExplainer`)**: Global feature drivers plus per-customer local SHAP log-odds explanations returned on every API call and rendered in the UI.
- **Full-Stack Production Architecture**:
  - **FastAPI Backend**: Single prediction (`/predict`), JSON batch (`/predict/batch`), strictly validated CSV upload (`/predict/batch-csv`), paginated history (`/history`), live prediction analytics (`/analytics`), and operational telemetry (`/monitoring`).
  - **Security & Reliability**: Configurable `X-API-Key` authentication, restricted CORS allowlist, per-IP sliding-window rate limiting, atomic SQLite batch transactions, file-size/row limits, and data-retention endpoints.
  - **React + Vite Dashboard**: Responsive 3-view UI (*Dashboard*, *Predict Customer*, *Prediction History*) built with Tailwind CSS, Recharts, and Axios.
  - **DevOps**: Dockerfiles, `docker-compose.yml` with persistent SQLite volume, and GitHub Actions CI.

---

## System Architecture

```mermaid
flowchart LR
    UI["React + Vite + Tailwind + Recharts"] -->|"Axios + X-API-Key"| API["FastAPI Backend"]
    API -->|"Pydantic v2 + Strict CSV Validation"| FE["Phase 6 Feature Builder"]
    FE -->|"ColumnTransformer + Tuned XGBoost"| MODEL["final_churn_model.joblib"]
    MODEL -->|"Probability & Threshold 0.45"| RISK["Risk Tiering (Low / Medium / High)"]
    MODEL -->|"shap.TreeExplainer"| SHAP["Local SHAP Log-Odds Drivers"]
    API -->|"Atomic SQLite Transaction"| DB[("SQLite predictions.db")]
    DB -->|"Paginated /history & Live /analytics"| UI
```

---

## Business Problem & Dataset

- **Problem**: Binary supervised classification (`Churn`: `Yes = 1`, `No = 0`) to identify telecom customers likely to discontinue service so retention teams can intervene proactively.
- **Dataset**: IBM / Kaggle Telco Customer Churn (`7,043` customers × `21` raw attributes; class distribution `73.46%` No Churn / `26.54%` Churn).
- **Data Cleaning (Phase 5)**: Converted `TotalCharges` to `float64`, imputed the `11` blank entries (`tenure == 0`, `Churn == "No"`) with `0.0`, excluded `customerID` from model features, and retained valid `"No internet service"` / `"No phone service"` categories.
- **Engineered Features (Phase 6)**:
  - `TenureGroup`: Lifecycle stage (`New`: 0–12m, `Early`: 13–24m, `Established`: 25–48m, `Loyal`: 49–72m)
  - `TotalServices`: Count of active subscribed services (`1`–`9`)
  - `IsLongTermContract`: `1` for `One year` / `Two year`, `0` for `Month-to-month`
  - `HasFamily`: `1` if `Partner == "Yes"` or `Dependents == "Yes"`, else `0`

---

## Model Training, Tuning & Evaluation

### 1. Phase 10 Baseline vs. Class-Weighted 5-Fold Stratified CV (`X_train`, `n = 5,634`)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Unweighted) | 0.8062 | 0.6682 | 0.5358 | 0.5941 | 0.8460 | 0.6643 |
| Logistic Regression (Balanced) | 0.7492 | 0.5179 | 0.7967 | 0.6275 | 0.8458 | 0.6637 |
| Random Forest (Unweighted) | 0.7851 | 0.6244 | 0.4776 | 0.5409 | 0.8222 | 0.6148 |
| Random Forest (Balanced) | 0.7845 | 0.6282 | 0.4622 | 0.5325 | 0.8225 | 0.6121 |
| XGBoost (Baseline, `scale_pos_weight=1`) | 0.7772 | 0.5977 | 0.4963 | 0.5419 | 0.8132 | 0.6104 |
| XGBoost (Weighted, `scale_pos_weight=2.77`) | 0.7655 | 0.5544 | 0.5933 | 0.5731 | 0.8134 | 0.6097 |

### 2. Phase 11 Hyperparameter Tuning (`RandomizedSearchCV`, 5-Fold CV Mean ± Std)

| Tuned Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Tuned Logistic Regression (Balanced) | 0.7488 ± 0.0135 | 0.5175 ± 0.0172 | **0.7980 ± 0.0348** | 0.6276 ± 0.0204 | 0.8458 ± 0.0122 | 0.6628 ± 0.0126 |
| Tuned Logistic Regression (Unweighted) | **0.8067 ± 0.0069** | **0.6701 ± 0.0162** | 0.5358 ± 0.0367 | 0.5947 ± 0.0231 | 0.8461 ± 0.0123 | 0.6643 ± 0.0129 |
| **Tuned XGBoost** | 0.7843 ± 0.0094 | 0.5764 ± 0.0150 | 0.7070 ± 0.0301 | **0.6348 ± 0.0186** | **0.8486 ± 0.0105** | **0.6682 ± 0.0199** |
| Tuned Random Forest | 0.7787 ± 0.0113 | 0.5652 ± 0.0164 | 0.7177 ± 0.0342 | 0.6322 ± 0.0223 | 0.8447 ± 0.0085 | 0.6570 ± 0.0189 |

### 3. Phase 12 Threshold Optimization & Final Untouched Test Evaluation (`n = 1,409`)

Using 5-fold out-of-fold training probabilities (`Recall >= 0.75`, maximizing `F1-score`), **Tuned XGBoost** at threshold **`0.45`** was selected and evaluated once on the untouched test set:

| Metric | OOF Training (`th=0.45`) | Untouched Test (`th=0.45`) |
|---|---:|---:|
| **Recall** | 76.52% | **77.81%** (`291 / 374`) |
| **Precision** | 54.27% | **53.39%** |
| **F1-score** | 63.50% | **63.33%** |
| **Accuracy** | 76.66% | **76.08%** |
| **ROC-AUC** | 84.78% | **84.67%** |
| **PR-AUC** | 66.38% | **65.73%** |

Test Confusion Matrix: `TN = 781`, `FP = 254`, `FN = 83`, `TP = 291`.

| Confusion Matrix | ROC Curve | Precision-Recall Curve |
|---|---|---|
| ![Confusion Matrix](results/phase12_confusion_matrix.png) | ![ROC Curve](results/phase12_roc_curve.png) | ![Precision-Recall Curve](results/phase12_precision_recall_curve.png) |

---

## Model Explainability (SHAP)

**Top 5 Global Churn Drivers (`mean |SHAP|` in XGBoost log-odds space)**:
1. `num__IsLongTermContract` (`0.7424`) — long-term contract pushes strongly away from churn
2. `num__tenure` (`0.2432`) — longer tenure reduces churn risk
3. `cat__InternetService_Fiber optic` (`0.1819`) — pushes toward churn
4. `num__MonthlyCharges` (`0.1752`) — higher monthly charges push toward churn
5. `cat__OnlineSecurity_No` (`0.1706`) — lack of online security pushes toward churn

| Global SHAP Summary (Beeswarm) | Global Feature Importance | Local Waterfall (High-Risk Customer) |
|---|---|---|
| ![SHAP Summary](explainability/shap_summary.png) | ![SHAP Bar](explainability/shap_bar.png) | ![Customer 1 Waterfall](explainability/customer_1_waterfall.png) |

---

## Threshold vs. Business Risk Tiers

- **Classification Threshold (`0.45`)**: Determines the binary class (`Churn` if $p \ge 0.45$, else `No Churn`).
- **Business Risk Bands** (applied on top of predicted probability):
  - `Low`: $p < 0.30$
  - `Medium`: $0.30 \le p < 0.45$
  - `High`: $p \ge 0.45$

> **Interpretation Notes**:
> - Per-customer SHAP values represent **log-odds contributions in XGBoost's output space**, not direct percentage-point probability deltas.
> - Dashboard analytics reflect **model predictions on customers scored so far**, not historical business-wide churn rates.

---

## Quick Start

### Option 1: Local Development
```bash
# Terminal 1 — FastAPI Backend
cd deployment
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 — React Dashboard
cd frontend
npm install
npm run dev
```
- React Dashboard: `http://localhost:5173`
- FastAPI Swagger Docs: `http://localhost:8000/docs`

### Option 2: Docker Compose (with Persistent SQLite Volume)
```bash
cp .env.example .env
docker compose up --build
```
- React Dashboard: `http://localhost:3000`
- FastAPI Backend: `http://localhost:8000`
- SQLite history persists across restarts in Docker volume `churn_sqlite_data:/app/data`.

### Cloud Deployment Guidance
For platforms such as Render, Railway, or Fly.io, mount a **persistent disk** at `/app/data` (or configure Postgres) so `predictions.db` survives redeployments. Set `API_KEY` and restrict `ALLOWED_ORIGINS` to your deployed frontend domain.

---

## API Reference & Error Handling

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Model readiness, threshold (`0.45`), model type, auth status |
| `POST` | `/predict` | `X-API-Key` (if set) | Predict churn + top 5 local SHAP log-odds factors; persist to SQLite |
| `POST` | `/predict/batch` | `X-API-Key` (if set) | Score up to 500 JSON customers inside one atomic SQLite transaction |
| `POST` | `/predict/batch-csv` | `X-API-Key` (if set) | Strictly validate CSV (≤ 2 MB, ≤ 500 rows) and score atomically |
| `GET` | `/history` | `X-API-Key` (if set) | Server-side paginated history (`?page=1&page_size=20&risk=High&search=...`) |
| `DELETE` | `/history/{id}` | `X-API-Key` (if set) | Delete a single prediction record |
| `DELETE` | `/history/retention` | `X-API-Key` (if set) | Delete records older than `?days=90` |
| `GET` | `/analytics` | `X-API-Key` (if set) | Live KPIs, churn/risk distributions, and aggregated SHAP drivers |
| `GET` | `/monitoring` | `X-API-Key` (if set) | API telemetry (requests, 4xx/5xx, latency) and input drift metrics |

**Error Responses**:
- `401 Unauthorized`: Missing or invalid `X-API-Key` when `API_KEY` is enabled.
- `413 Content Too Large`: CSV exceeds `2 MB`.
- `422 Unprocessable Entity`: Invalid field/category, extra/missing CSV column, or malformed row (atomic batch rollback — zero partial DB writes).
- `429 Too Many Requests`: Sliding-window per-IP rate limit exceeded.

---

## Testing & CI

```bash
# Backend unit, SHAP consistency, CSV safety, transaction & auth tests (6 tests)
cd deployment && pytest -v tests/test_api.py

# Frontend production build check
cd frontend && npm run build
```
Automated checks run on every push/PR via [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## Repository Structure

```text
├── .github/workflows/ci.yml      # GitHub Actions CI (backend pytest, frontend build, smoke check)
├── artifacts/                    # Preprocessing pipeline, imbalance config, CV & tuning tables
├── dataset/                      # Raw, cleaned, engineered, and frozen train/test splits
├── deployment/                   # FastAPI app, Dockerfile, SQLite persistence & pytest suite
├── explainability/               # Global & local SHAP plots, top features CSV, insights JSON
├── frontend/                     # React + Vite + Tailwind + Recharts + Axios dashboard
├── models/                       # Baseline, tuned, and final_churn_model.joblib pipelines
├── notebooks/                    # 12 sequential notebooks (01_Data_Inspection -> 12_Model_Deployment)
├── results/                      # Phase 12 threshold sweep, final test metrics JSON & curves
├── docker-compose.yml            # Multi-service container setup with persistent SQLite volume
├── .env.example                  # Sample security & frontend environment variables
└── README.md
```

---

## Limitations & Future Work
- Post-deployment **accuracy** cannot be verified from predictions alone; it requires joining scored records with delayed actual customer churn outcomes.
- SHAP explanations capture learned correlations in historical Telco data rather than causal proof; retention offers should be validated via controlled A/B experiments.
