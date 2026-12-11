"""Model loading, deterministic feature engineering, SHAP explainability, and prediction helpers."""

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal
import uuid
import joblib
import numpy as np
import pandas as pd
import shap

from app.config import CLASSIFICATION_THRESHOLD, DB_PATH, MODEL_PATH
from app.database import save_predictions_batch
from app.schemas import ChurnPredictionResponse, CustomerFeatures, FactorContribution

YES_SERVICE_COLUMNS = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

RAW_MODEL_INPUT_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

EXPECTED_PIPELINE_COLUMNS = RAW_MODEL_INPUT_COLUMNS + [
    "TenureGroup",
    "TotalServices",
    "IsLongTermContract",
    "HasFamily",
]


def format_feature_label(transformed_name: str) -> str:
    """Turn ColumnTransformer names like 'cat__InternetService_Fiber optic' into readable labels."""
    clean = transformed_name.replace("num__", "").replace("cat__", "")
    if "_" in clean:
        col, val = clean.split("_", 1)
        return f"{col}: {val}"
    return clean


def compute_tenure_group(tenure: int) -> str:
    """Map customer tenure in months to the Phase 6 TenureGroup category."""
    if tenure <= 12:
        return "New"
    if tenure <= 24:
        return "Early"
    if tenure <= 48:
        return "Established"
    return "Loyal"


def build_feature_dataframe(customers: list[CustomerFeatures]) -> pd.DataFrame:
    """Convert validated customer records into the exact 23-column pipeline DataFrame."""
    rows = []
    for customer in customers:
        record = customer.model_dump(exclude={"customer_label"})
        record["TenureGroup"] = compute_tenure_group(record["tenure"])
        record["TotalServices"] = sum(
            1 for col in YES_SERVICE_COLUMNS if record[col] == "Yes"
        ) + (1 if record["InternetService"] in ("DSL", "Fiber optic") else 0)
        record["IsLongTermContract"] = 1 if record["Contract"] in ("One year", "Two year") else 0
        record["HasFamily"] = 1 if (record["Partner"] == "Yes" or record["Dependents"] == "Yes") else 0
        rows.append(record)

    return pd.DataFrame(rows, columns=EXPECTED_PIPELINE_COLUMNS)


def classify_risk(probability: float, threshold: float = CLASSIFICATION_THRESHOLD) -> Literal["Low", "Medium", "High"]:
    """Map predicted churn probability to a separate business risk tier.

    Ranges:
    - Low:    probability < 0.30
    - Medium: 0.30 <= probability < threshold (0.45)
    - High:   probability >= threshold (0.45)
    """
    if probability >= threshold:
        return "High"
    if probability >= 0.30:
        return "Medium"
    return "Low"


class ChurnModelService:
    """Encapsulates the saved scikit-learn/XGBoost pipeline, SHAP explainer, and persistence."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        threshold: float = CLASSIFICATION_THRESHOLD,
        db_path: Path = DB_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.threshold = float(threshold)
        self.db_path = Path(db_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at: {self.model_path}")
        self.pipeline = joblib.load(self.model_path)
        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.classifier = self.pipeline.named_steps["classifier"]
        self.feature_names = self.preprocessor.get_feature_names_out().tolist()
        self.explainer = shap.TreeExplainer(self.classifier)

    @property
    def model_type(self) -> str:
        return type(self.classifier).__name__

    def _compute_local_factors(
        self, transformed_matrix: np.ndarray, top_k: int = 5
    ) -> list[list[FactorContribution]]:
        """Compute top-k local SHAP contributors (in log-odds output space) per row."""
        shap_vals = self.explainer.shap_values(transformed_matrix)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        all_factors: list[list[FactorContribution]] = []
        for row_idx in range(shap_vals.shape[0]):
            row_sv = shap_vals[row_idx]
            top_indices = np.argsort(np.abs(row_sv))[::-1][:top_k]
            factors = [
                FactorContribution(
                    feature=self.feature_names[idx],
                    label=format_feature_label(self.feature_names[idx]),
                    shap_value=round(float(row_sv[idx]), 4),
                    direction="toward_churn" if row_sv[idx] >= 0 else "away_from_churn",
                )
                for idx in top_indices
            ]
            all_factors.append(factors)
        return all_factors

    def predict_batch(
        self,
        customers: list[CustomerFeatures],
        source: str = "single",
        persist: bool = True,
    ) -> list[ChurnPredictionResponse]:
        """Run feature engineering, probability prediction, local SHAP factors, and transactional persistence."""
        features_df = build_feature_dataframe(customers)
        transformed = self.preprocessor.transform(features_df)
        probs = self.classifier.predict_proba(transformed)[:, 1]
        local_factors_list = self._compute_local_factors(transformed, top_k=5)

        now_iso = datetime.now(timezone.utc).isoformat()
        records_to_save: list[dict] = []
        prepared_responses: list[dict] = []

        for idx, customer in enumerate(customers):
            prob = float(probs[idx])
            pred_label: Literal["Churn", "No Churn"] = (
                "Churn" if prob >= self.threshold else "No Churn"
            )
            risk_tier = classify_risk(prob, self.threshold)
            factors = local_factors_list[idx]
            raw_input = customer.model_dump(exclude={"customer_label"})
            pred_uuid = str(uuid.uuid4())
            label = customer.customer_label or f"PRED-{pred_uuid[:8].upper()}"

            record_payload = {
                "prediction_id": pred_uuid,
                "customer_label": label,
                "created_at": now_iso,
                "source": source,
                "input_data": raw_input,
                "churn_probability": round(prob, 4),
                "prediction": pred_label,
                "threshold": self.threshold,
                "risk_category": risk_tier,
                "top_factors": [f.model_dump() for f in factors],
            }
            records_to_save.append(record_payload)
            prepared_responses.append(
                {
                    "prediction_id": pred_uuid,
                    "customer_label": label,
                    "created_at": now_iso,
                    "churn_probability": round(prob, 4),
                    "prediction": pred_label,
                    "threshold": self.threshold,
                    "risk_category": risk_tier,
                    "top_factors": factors,
                }
            )

        saved_meta: list[dict] = []
        if persist:
            saved_meta = save_predictions_batch(records_to_save, db_path=self.db_path)

        responses: list[ChurnPredictionResponse] = []
        for idx, resp in enumerate(prepared_responses):
            row_id = saved_meta[idx]["id"] if persist else None
            responses.append(ChurnPredictionResponse(id=row_id, **resp))

        return responses

    def predict(self, customer: CustomerFeatures, persist: bool = True) -> ChurnPredictionResponse:
        """Predict churn for a single customer."""
        return self.predict_batch([customer], source="single", persist=persist)[0]


@lru_cache(maxsize=1)
def get_model_service() -> ChurnModelService:
    """Return a cached singleton ChurnModelService instance."""
    return ChurnModelService()
