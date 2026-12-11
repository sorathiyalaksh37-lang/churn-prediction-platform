"""FastAPI entrypoint for the Customer Churn Prediction API (Phase 16 hardened)."""

from collections import defaultdict
import io
import os
import time
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from app.config import (
    ALLOWED_ORIGINS,
    DEFAULT_RETENTION_DAYS,
    MAX_BATCH_ROWS,
    MAX_CSV_BYTES,
    RATE_LIMIT_PER_MINUTE,
)
from app.database import (
    clear_predictions,
    delete_prediction_by_id,
    delete_predictions_older_than,
    fetch_all_predictions,
    init_db,
    list_predictions_paginated,
)
from app.model_loader import (
    RAW_MODEL_INPUT_COLUMNS,
    ChurnModelService,
    get_model_service,
)
from app.monitoring import MonitoringState, get_client_ip, log_event
from app.schemas import (
    AnalyticsSummary,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ChurnPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    MonitoringSummary,
    PaginatedHistoryResponse,
    PredictionHistoryItem,
)

monitoring_state = MonitoringState(rate_limit_per_minute=RATE_LIMIT_PER_MINUTE)

app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Production-ready churn prediction service wrapping the preprocessing + Tuned XGBoost pipeline "
        "(classification threshold 0.45), local SHAP log-odds explanations, strict CSV validation, "
        "transactional SQLite persistence, and live operational monitoring."
    ),
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce X-API-Key header whenever API_KEY environment variable is configured."""
    expected_key = os.getenv("API_KEY", "").strip()
    if expected_key and x_api_key != expected_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key header.",
        )


def enforce_rate_limit(request: Request) -> None:
    """Apply per-IP sliding-window rate limit."""
    monitoring_state.check_rate_limit(get_client_ip(request))


@app.middleware("http")
async def request_monitoring_middleware(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        monitoring_state.record_request(response.status_code, latency_ms)
        log_event(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=latency_ms,
        )
        return response
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        monitoring_state.record_request(500, latency_ms)
        log_event(
            "http_error",
            method=request.method,
            path=request.url.path,
            error=str(exc),
            latency_ms=latency_ms,
        )
        raise


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/", tags=["Info"])
def root() -> dict[str, str]:
    """Basic API welcome endpoint."""
    return {
        "message": "Customer Churn Prediction API is running",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "predict_batch": "/predict/batch",
        "predict_batch_csv": "/predict/batch-csv",
        "history": "/history",
        "analytics": "/analytics",
        "monitoring": "/monitoring",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(
    service: ChurnModelService = Depends(get_model_service),
) -> HealthResponse:
    """Public health check reporting model readiness, threshold, and auth status."""
    auth_enabled = bool(os.getenv("API_KEY", "").strip())
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        threshold=service.threshold,
        model_type=service.model_type,
        auth_enabled=auth_enabled,
    )


@app.post(
    "/predict",
    response_model=ChurnPredictionResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    tags=["Prediction"],
)
def predict_churn(
    customer: CustomerFeatures,
    service: ChurnModelService = Depends(get_model_service),
) -> ChurnPredictionResponse:
    """Validate customer attributes, compute engineered features & SHAP log-odds drivers, persist, and predict churn."""
    result = service.predict(customer, persist=True)
    log_event(
        "prediction_single",
        prediction_id=result.prediction_id,
        probability=result.churn_probability,
        prediction=result.prediction,
        risk_category=result.risk_category,
    )
    return result


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    tags=["Prediction"],
)
def predict_churn_batch(
    payload: BatchPredictionRequest,
    service: ChurnModelService = Depends(get_model_service),
) -> BatchPredictionResponse:
    """Score a validated JSON batch atomically inside a single SQLite transaction."""
    if len(payload.customers) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"Batch exceeds maximum allowed size of {MAX_BATCH_ROWS} rows.",
        )

    results = service.predict_batch(payload.customers, source="batch", persist=True)
    churn_count = sum(1 for r in results if r.prediction == "Churn")
    high_count = sum(1 for r in results if r.risk_category == "High")
    log_event(
        "prediction_batch",
        total_processed=len(results),
        predicted_churners=churn_count,
        high_risk_count=high_count,
    )
    return BatchPredictionResponse(
        total_processed=len(results),
        predicted_churners=churn_count,
        high_risk_count=high_count,
        predictions=results,
    )


def _validate_and_parse_csv_rows(df: pd.DataFrame) -> list[CustomerFeatures]:
    """Strictly validate CSV schema and every row before scoring or persisting."""
    required_set = set(RAW_MODEL_INPUT_COLUMNS)
    optional_set = {"customerID", "customer_label", "Churn"}
    allowed_set = required_set | optional_set
    actual_cols = set(df.columns.tolist())

    missing_cols = sorted(required_set - actual_cols)
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"CSV is missing required columns: {missing_cols}",
        )

    unexpected_cols = sorted(actual_cols - allowed_set)
    if unexpected_cols:
        raise HTTPException(
            status_code=422,
            detail=f"CSV contains unexpected columns: {unexpected_cols}",
        )

    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"Batch CSV upload supports at most {MAX_BATCH_ROWS} rows (received {len(df)}).",
        )

    customers: list[CustomerFeatures] = []
    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        # Reject unexpected NaNs in required non-TotalCharges columns
        for req_col in RAW_MODEL_INPUT_COLUMNS:
            val = row_dict.get(req_col)
            if req_col == "TotalCharges":
                if pd.isna(val) or (isinstance(val, str) and val.strip() == ""):
                    # Only blank TotalCharges for tenure == 0 matches Phase 5 cleaning rule
                    tenure_val = row_dict.get("tenure")
                    if pd.notna(tenure_val) and float(tenure_val) == 0:
                        row_dict["TotalCharges"] = 0.0
                    else:
                        raise HTTPException(
                            status_code=422,
                            detail=f"Row {idx + 1}: missing TotalCharges for non-zero tenure.",
                        )
                else:
                    try:
                        row_dict["TotalCharges"] = float(val)
                    except (TypeError, ValueError) as exc:
                        raise HTTPException(
                            status_code=422,
                            detail=f"Row {idx + 1}: invalid numeric TotalCharges '{val}'.",
                        ) from exc
            elif pd.isna(val):
                raise HTTPException(
                    status_code=422,
                    detail=f"Row {idx + 1}: missing required value in column '{req_col}'.",
                )

        if "customerID" in row_dict:
            cid = row_dict.pop("customerID")
            if pd.notna(cid) and not row_dict.get("customer_label"):
                row_dict["customer_label"] = str(cid)
        if "customer_label" in row_dict and pd.isna(row_dict["customer_label"]):
            row_dict["customer_label"] = None
        row_dict.pop("Churn", None)

        try:
            customers.append(CustomerFeatures(**row_dict))
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Row {idx + 1} failed validation: {exc.errors()}",
            ) from exc

    return customers


@app.post(
    "/predict/batch-csv",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    tags=["Prediction"],
)
async def predict_churn_batch_csv(
    file: UploadFile = File(...),
    service: ChurnModelService = Depends(get_model_service),
) -> BatchPredictionResponse:
    """Strictly validate a CSV upload (max 2 MB, max 500 rows), score atomically, and persist."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read(MAX_CSV_BYTES + 1)
    if len(content) > MAX_CSV_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"CSV file exceeds maximum allowed size of {MAX_CSV_BYTES // (1024 * 1024)} MB.",
        )

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no rows.")

    customers = _validate_and_parse_csv_rows(df)
    results = service.predict_batch(customers, source="batch_csv", persist=True)
    churn_count = sum(1 for r in results if r.prediction == "Churn")
    high_count = sum(1 for r in results if r.risk_category == "High")
    log_event(
        "prediction_batch_csv",
        filename=file.filename,
        total_processed=len(results),
        predicted_churners=churn_count,
    )
    return BatchPredictionResponse(
        total_processed=len(results),
        predicted_churners=churn_count,
        high_risk_count=high_count,
        predictions=results,
    )


@app.get(
    "/history",
    response_model=PaginatedHistoryResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    tags=["Analytics"],
)
def get_prediction_history(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    risk: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    service: ChurnModelService = Depends(get_model_service),
) -> PaginatedHistoryResponse:
    """Return paginated customer-level prediction history from SQLite (newest first)."""
    page_data = list_predictions_paginated(
        page=page,
        page_size=page_size,
        risk_category=risk,
        search=search,
        db_path=service.db_path,
    )
    return PaginatedHistoryResponse(
        items=[PredictionHistoryItem(**row) for row in page_data["items"]],
        total=page_data["total"],
        page=page_data["page"],
        page_size=page_data["page_size"],
        total_pages=page_data["total_pages"],
    )


@app.delete(
    "/history/retention",
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    tags=["Analytics"],
)
def enforce_retention_policy(
    days: int = Query(default=DEFAULT_RETENTION_DAYS, ge=1, le=3650),
    service: ChurnModelService = Depends(get_model_service),
) -> dict[str, int]:
    """Delete prediction records older than `days` days."""
    deleted = delete_predictions_older_than(days=days, db_path=service.db_path)
    return {"deleted": deleted, "retention_days": days}


@app.delete(
    "/history/{row_id}",
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    tags=["Analytics"],
)
def delete_single_prediction(
    row_id: int,
    service: ChurnModelService = Depends(get_model_service),
) -> dict[str, bool]:
    """Delete a single prediction record by ID."""
    deleted = delete_prediction_by_id(row_id=row_id, db_path=service.db_path)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Prediction id={row_id} not found.")
    return {"deleted": True}


@app.delete(
    "/history",
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    tags=["Analytics"],
)
def reset_prediction_history(
    service: ChurnModelService = Depends(get_model_service),
) -> dict[str, int]:
    """Clear all stored prediction history."""
    deleted = clear_predictions(db_path=service.db_path)
    return {"deleted": deleted}


@app.get(
    "/analytics",
    response_model=AnalyticsSummary,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    tags=["Analytics"],
)
def get_live_analytics(
    service: ChurnModelService = Depends(get_model_service),
) -> AnalyticsSummary:
    """Compute dashboard KPIs from scored predictions stored in SQLite."""
    rows = fetch_all_predictions(db_path=service.db_path)
    total = len(rows)
    scope_note = (
        "Metrics reflect model predictions on customers scored so far "
        "(classification threshold 0.45; risk tiers Low < 0.30, Medium 0.30-0.44, High >= 0.45), "
        "not overall historical telecom churn rates."
    )

    if total == 0:
        return AnalyticsSummary(
            total_analyzed=0,
            predicted_churners=0,
            predicted_non_churners=0,
            predicted_churn_rate=0.0,
            high_risk_count=0,
            medium_risk_count=0,
            low_risk_count=0,
            avg_churn_probability=0.0,
            analytics_scope_note=scope_note,
            churn_distribution=[
                {"name": "No Churn", "count": 0},
                {"name": "Churn", "count": 0},
            ],
            risk_distribution=[
                {"name": "Low", "count": 0},
                {"name": "Medium", "count": 0},
                {"name": "High", "count": 0},
            ],
            top_churn_factors=[],
            recent_predictions=[],
        )

    churners = sum(1 for r in rows if r["prediction"] == "Churn")
    non_churners = total - churners
    high_count = sum(1 for r in rows if r["risk_category"] == "High")
    medium_count = sum(1 for r in rows if r["risk_category"] == "Medium")
    low_count = sum(1 for r in rows if r["risk_category"] == "Low")
    avg_prob = round(sum(r["churn_probability"] for r in rows) / total, 4)

    factor_abs_totals: dict[str, list[float]] = defaultdict(list)
    factor_signed_totals: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for f in row["top_factors"]:
            factor_abs_totals[f["label"]].append(abs(f["shap_value"]))
            factor_signed_totals[f["label"]].append(f["shap_value"])

    top_factors = sorted(
        [
            {
                "label": label,
                "mean_abs_shap": round(sum(vals) / len(vals), 4),
                "mean_signed_shap": round(sum(factor_signed_totals[label]) / len(vals), 4),
                "occurrences": len(vals),
            }
            for label, vals in factor_abs_totals.items()
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )[:8]

    return AnalyticsSummary(
        total_analyzed=total,
        predicted_churners=churners,
        predicted_non_churners=non_churners,
        predicted_churn_rate=round(churners / total * 100, 2),
        high_risk_count=high_count,
        medium_risk_count=medium_count,
        low_risk_count=low_count,
        avg_churn_probability=avg_prob,
        analytics_scope_note=scope_note,
        churn_distribution=[
            {"name": "No Churn", "count": non_churners},
            {"name": "Churn", "count": churners},
        ],
        risk_distribution=[
            {"name": "Low", "count": low_count},
            {"name": "Medium", "count": medium_count},
            {"name": "High", "count": high_count},
        ],
        top_churn_factors=top_factors,
        recent_predictions=[PredictionHistoryItem(**r) for r in rows[:10]],
    )


@app.get(
    "/monitoring",
    response_model=MonitoringSummary,
    dependencies=[Depends(verify_api_key)],
    tags=["Monitoring"],
)
def get_monitoring_summary(
    service: ChurnModelService = Depends(get_model_service),
) -> MonitoringSummary:
    """Return operational API telemetry and live scored feature-distribution metrics."""
    snap = monitoring_state.snapshot()
    rows = fetch_all_predictions(db_path=service.db_path)
    risk_dist = {"Low": 0, "Medium": 0, "High": 0}
    for r in rows:
        risk_dist[r["risk_category"]] = risk_dist.get(r["risk_category"], 0) + 1

    if rows:
        avg_tenure = round(sum(r["input_data"]["tenure"] for r in rows) / len(rows), 2)
        avg_monthly = round(sum(r["input_data"]["MonthlyCharges"] for r in rows) / len(rows), 2)
        mtm_pct = round(
            sum(1 for r in rows if r["input_data"]["Contract"] == "Month-to-month")
            / len(rows)
            * 100,
            2,
        )
    else:
        avg_tenure = 0.0
        avg_monthly = 0.0
        mtm_pct = 0.0

    return MonitoringSummary(
        **snap,
        total_predictions_stored=len(rows),
        risk_distribution=risk_dist,
        feature_drift_baseline={
            "scored_avg_tenure_months": avg_tenure,
            "scored_avg_monthly_charges": avg_monthly,
            "scored_month_to_month_pct": mtm_pct,
            "training_ref_avg_tenure_months": 32.37,
            "training_ref_avg_monthly_charges": 64.76,
        },
        accuracy_monitoring_note=(
            "Prediction volume, latency, and input drift are monitored in real time; "
            "evaluating post-deployment accuracy requires collecting delayed actual customer churn outcomes."
        ),
    )
