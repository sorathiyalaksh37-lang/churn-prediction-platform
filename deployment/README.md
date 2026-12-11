# Customer Churn Prediction API (Phase 14 & Phase 15)

FastAPI backend serving the trained preprocessing + Tuned XGBoost pipeline (`models/final_churn_model.joblib`) with an active classification threshold of **`0.45`**, local **SHAP** factor explanations, batch scoring, and **SQLite** prediction persistence (`data/predictions.db`).

## Project Layout

```text
deployment/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI app, CORS, /, /health, /predict, /predict/batch*, /history, /analytics
│   ├── schemas.py         # Pydantic request/response validation schemas
│   ├── model_loader.py    # Joblib model loader, Phase 6 feature builder, SHAP factors, risk rules
│   └── database.py        # SQLite persistence for live predictions
├── models/
│   └── final_churn_model.joblib
├── data/
│   └── predictions.db     # Created automatically at runtime
├── requirements.txt
└── README.md
```

## How to Run Locally

1. Start the FastAPI backend from `deployment/`:
   ```bash
   cd deployment
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
2. Start the React dashboard from `frontend/`:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
3. Open:
   - React Dashboard: `http://localhost:5173`
   - FastAPI Swagger UI: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/health`

## Endpoints

- `GET /health` — Confirms loaded model type (`XGBClassifier`) and active threshold (`0.45`).
- `POST /predict` — Validates 19 customer attributes, computes engineered features, predicts churn probability/class/risk + top 5 local SHAP factors, and persists to SQLite.
- `POST /predict/batch` — Scores a JSON array of customers (`{"customers": [...]}`) and persists results.
- `POST /predict/batch-csv` — Accepts a `.csv` upload (up to 500 rows), validates every row, scores, and persists results.
- `GET /history` — Returns customer-level prediction history (supports `?limit=` and `?risk=High|Medium|Low`).
- `DELETE /history` — Clears persisted prediction history.
- `GET /analytics` — Computes live dashboard KPIs, churn distribution, risk tier breakdown, and aggregated SHAP drivers from stored predictions.

## Risk Category Business Rules

| Probability Range | Predicted Class | Risk Category |
|---|---|---|
| $p < 0.30$ | `No Churn` | `Low` |
| $0.30 \le p < 0.45$ | `No Churn` | `Medium` |
| $p \ge 0.45$ | `Churn` | `High` |
