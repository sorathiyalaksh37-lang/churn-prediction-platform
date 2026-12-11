"""Automated Phase 16 test suite covering API, SHAP consistency, CSV safety, DB transactions, and security."""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import shap
from fastapi.testclient import TestClient

DEPLOYMENT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = DEPLOYMENT_DIR.parent
if str(DEPLOYMENT_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOYMENT_DIR))

from app.main import app  # noqa: E402
from app.model_loader import ChurnModelService, build_feature_dataframe, get_model_service  # noqa: E402
from app.schemas import CustomerFeatures  # noqa: E402


VALID_CUSTOMER = {
    "customer_label": "TEST-HIGH-01",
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
    "TotalCharges": 412.5,
}


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    """Provide a TestClient backed by an isolated temporary SQLite database."""
    monkeypatch.delenv("API_KEY", raising=False)
    test_db = tmp_path / "test_predictions.db"
    service = ChurnModelService(db_path=test_db)
    app.dependency_overrides[get_model_service] = lambda: service
    with TestClient(app) as client:
        yield client, service
    app.dependency_overrides.clear()


def test_health_and_root(isolated_client):
    client, _ = isolated_client
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "monitoring" in r_root.json()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["threshold"] == 0.45
    assert body["model_type"] == "XGBClassifier"
    assert body["auth_enabled"] is False


def test_single_prediction_and_shap_consistency(isolated_client):
    client, service = isolated_client
    resp = client.post("/predict", json=VALID_CUSTOMER)
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction_id"]
    assert data["threshold"] == 0.45
    assert data["shap_unit"] == "log-odds"
    assert len(data["top_factors"]) == 5

    # Verify exact match with direct pipeline + TreeExplainer on preprocessed features
    raw_pipe = joblib.load(DEPLOYMENT_DIR / "models" / "final_churn_model.joblib")
    features_df = build_feature_dataframe([CustomerFeatures(**VALID_CUSTOMER)])
    expected_prob = round(float(raw_pipe.predict_proba(features_df)[0, 1]), 4)
    assert data["churn_probability"] == expected_prob

    transformed = raw_pipe.named_steps["preprocessor"].transform(features_df)
    explainer = shap.TreeExplainer(raw_pipe.named_steps["classifier"])
    sv = explainer.shap_values(transformed)[0]
    top_idx = int(np.argmax(np.abs(sv)))
    expected_top_feature = service.feature_names[top_idx]
    assert data["top_factors"][0]["feature"] == expected_top_feature
    assert data["top_factors"][0]["shap_value"] == round(float(sv[top_idx]), 4)


def test_extra_field_rejected(isolated_client):
    client, _ = isolated_client
    bad = {**VALID_CUSTOMER, "unexpected_field": "hack"}
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_csv_safety_and_atomic_batch_rollback(isolated_client):
    client, _ = isolated_client

    # Build a clean 2-row CSV
    base_row = {k: v for k, v in VALID_CUSTOMER.items() if k != "customer_label"}
    df_valid = pd.DataFrame([base_row, {**base_row, "Contract": "Two year", "tenure": 60}])
    csv_ok = df_valid.to_csv(index=False).encode("utf-8")

    r_ok = client.post("/predict/batch-csv", files={"file": ("ok.csv", csv_ok, "text/csv")})
    assert r_ok.status_code == 200
    assert r_ok.json()["total_processed"] == 2

    # Clear and verify atomic failure on bad CSVs (zero partial writes)
    client.delete("/history")

    # 1. Unexpected column
    df_extra = df_valid.copy()
    df_extra["evil_col"] = "x"
    r_extra = client.post(
        "/predict/batch-csv",
        files={"file": ("extra.csv", df_extra.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert r_extra.status_code == 422

    # 2. Missing required column
    df_missing = df_valid.drop(columns=["Contract"])
    r_missing = client.post(
        "/predict/batch-csv",
        files={"file": ("missing.csv", df_missing.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert r_missing.status_code == 422

    # 3. Malformed TotalCharges on second row (must fail whole batch)
    df_bad_row = df_valid.copy()
    df_bad_row["TotalCharges"] = df_bad_row["TotalCharges"].astype(object)
    df_bad_row.loc[1, "TotalCharges"] = "not-a-number"
    r_bad_row = client.post(
        "/predict/batch-csv",
        files={"file": ("bad_row.csv", df_bad_row.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert r_bad_row.status_code == 422

    # 4. Oversized file (> 2 MB)
    oversized = b"a" * (2 * 1024 * 1024 + 10)
    r_big = client.post(
        "/predict/batch-csv",
        files={"file": ("big.csv", oversized, "text/csv")},
    )
    assert r_big.status_code == 413

    # Confirm zero rows were persisted from any failed batch
    hist = client.get("/history").json()
    assert hist["total"] == 0


def test_pagination_delete_analytics_and_monitoring(isolated_client):
    client, _ = isolated_client
    customers = [{**VALID_CUSTOMER, "customer_label": f"CUST-{i:03d}"} for i in range(7)]
    r_batch = client.post("/predict/batch", json={"customers": customers})
    assert r_batch.status_code == 200
    assert r_batch.json()["total_processed"] == 7

    p1 = client.get("/history?page=1&page_size=4").json()
    assert p1["total"] == 7
    assert p1["total_pages"] == 2
    assert len(p1["items"]) == 4

    p2 = client.get("/history?page=2&page_size=4").json()
    assert len(p2["items"]) == 3

    # Delete a single record
    target_id = p1["items"][0]["id"]
    r_del = client.delete(f"/history/{target_id}")
    assert r_del.status_code == 200

    analytics = client.get("/analytics").json()
    assert analytics["total_analyzed"] == 6
    assert "scored so far" in analytics["analytics_scope_note"]

    mon = client.get("/monitoring").json()
    assert mon["total_predictions_stored"] == 6
    assert mon["feature_drift_baseline"]["scored_avg_tenure_months"] == 5.0
    assert "delayed actual customer churn outcomes" in mon["accuracy_monitoring_note"]


def test_api_key_authentication(isolated_client, monkeypatch):
    client, _ = isolated_client
    monkeypatch.setenv("API_KEY", "super-secret-key")

    # Health remains public
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["auth_enabled"] is True

    # Protected routes reject missing/wrong key
    assert client.post("/predict", json=VALID_CUSTOMER).status_code == 401
    assert client.get("/analytics", headers={"X-API-Key": "wrong"}).status_code == 401

    # Succeeds with valid X-API-Key
    ok = client.post("/predict", json=VALID_CUSTOMER, headers={"X-API-Key": "super-secret-key"})
    assert ok.status_code == 200
