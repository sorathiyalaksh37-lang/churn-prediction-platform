"""Pydantic request and response schemas for the Customer Churn Prediction API."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Validated customer record matching the 19 cleaned input attributes."""

    customer_label: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional tracking label (e.g. CUST-1001). Excluded from ML model inputs.",
    )
    gender: Literal["Female", "Male"] = Field(..., description="Customer gender")
    SeniorCitizen: Literal[0, 1] = Field(..., description="Senior citizen indicator (0 = No, 1 = Yes)")
    Partner: Literal["Yes", "No"] = Field(..., description="Whether customer has a partner")
    Dependents: Literal["Yes", "No"] = Field(..., description="Whether customer has dependents")
    tenure: int = Field(..., ge=0, le=1200, description="Number of months the customer has stayed")
    PhoneService: Literal["Yes", "No"] = Field(..., description="Whether phone service is active")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(
        ..., description="Whether customer has multiple phone lines"
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., description="Type of internet service"
    )
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether online security add-on is enabled"
    )
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether online backup add-on is enabled"
    )
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether device protection add-on is enabled"
    )
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether technical support add-on is enabled"
    )
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether streaming TV add-on is enabled"
    )
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether streaming movies add-on is enabled"
    )
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., description="Customer contract term"
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(
        ..., description="Whether paperless billing is enabled"
    )
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., description="Customer payment method")
    MonthlyCharges: float = Field(..., gt=0, le=100000, description="Monthly charge amount")
    TotalCharges: float = Field(..., ge=0, le=10000000, description="Total accumulated charges")

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "customer_label": "CUST-1001",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 5,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 80.0,
                "TotalCharges": 400.0,
            }
        },
    )


class FactorContribution(BaseModel):
    """Per-customer SHAP contribution in XGBoost log-odds output space."""

    feature: str
    label: str
    shap_value: float = Field(..., description="SHAP log-odds contribution (not direct % probability delta)")
    direction: Literal["toward_churn", "away_from_churn"]


class ChurnPredictionResponse(BaseModel):
    """Prediction response returned by POST /predict.

    Threshold vs. Risk Rules:
    - Classification threshold (0.45) determines binary prediction ('Churn' if p >= 0.45 else 'No Churn').
    - Risk category is a separate business tier: Low (< 0.30), Medium (0.30 <= p < 0.45), High (>= 0.45).
    """

    id: Optional[int] = None
    prediction_id: Optional[str] = None
    customer_label: Optional[str] = None
    created_at: Optional[str] = None
    churn_probability: float = Field(..., ge=0.0, le=1.0, description="Predicted probability of churn")
    prediction: Literal["Churn", "No Churn"] = Field(..., description="Binary churn classification")
    threshold: float = Field(..., description="Classification probability cutoff (0.45)")
    risk_category: Literal["Low", "Medium", "High"] = Field(
        ..., description="Business risk tier derived from churn probability"
    )
    shap_unit: str = Field(
        default="log-odds",
        description="Unit of top_factors shap_value (model log-odds space)",
    )
    top_factors: list[FactorContribution] = Field(
        default_factory=list,
        description="Top local SHAP features in model log-odds space",
    )


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload containing multiple customers."""

    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Batch prediction summary and per-customer predictions."""

    total_processed: int
    predicted_churners: int
    high_risk_count: int
    predictions: list[ChurnPredictionResponse]


class PredictionHistoryItem(BaseModel):
    """Persisted prediction history item."""

    id: int
    prediction_id: str
    customer_label: str
    created_at: str
    source: str
    input_data: dict[str, Any]
    churn_probability: float
    prediction: Literal["Churn", "No Churn"]
    threshold: float
    risk_category: Literal["Low", "Medium", "High"]
    top_factors: list[FactorContribution]


class PaginatedHistoryResponse(BaseModel):
    """Paginated prediction history response."""

    items: list[PredictionHistoryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class AnalyticsSummary(BaseModel):
    """Live dashboard analytics aggregated strictly from scored predictions."""

    total_analyzed: int
    predicted_churners: int
    predicted_non_churners: int
    predicted_churn_rate: float
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    avg_churn_probability: float
    analytics_scope_note: str
    churn_distribution: list[dict[str, Any]]
    risk_distribution: list[dict[str, Any]]
    top_churn_factors: list[dict[str, Any]]
    recent_predictions: list[PredictionHistoryItem]


class MonitoringSummary(BaseModel):
    """Operational telemetry and input distribution monitoring summary."""

    uptime_seconds: float
    total_requests: int
    validation_errors: int
    server_errors: int
    rate_limited_requests: int
    avg_latency_ms: float
    total_predictions_stored: int
    risk_distribution: dict[str, int]
    feature_drift_baseline: dict[str, Any]
    accuracy_monitoring_note: str


class HealthResponse(BaseModel):
    """Health check response returned by GET /health."""

    status: str
    model_loaded: bool
    threshold: float
    model_type: str
    auth_enabled: bool
