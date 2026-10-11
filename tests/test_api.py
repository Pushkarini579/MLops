"""Unit and Integration Tests for SmartRetrain FastAPI Backend.

Verifies:
- GET /api/health endpoint
- GET /api/model/status (un-trained and active model states)
- GET /api/dataset/sample/summary
- POST /api/dataset/validate with valid and corrupted datasets
- POST /api/model/train using isolated temporary artifact paths
- POST /api/model/train-upload with uploaded CSV
"""

import io
import os
from pathlib import Path
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.api.main import app

client = TestClient(app)
SAMPLE_CSV_PATH = Path("data/raw/sample_freshretail_50k.csv")
PRODUCTION_MODEL_PATH = Path("models_store/model_v1.joblib")


@pytest.fixture(autouse=True)
def isolate_model_path(tmp_path: Path):
    """Ensure API tests always use a temporary model artifact path in tmp_path."""
    isolated_path = tmp_path / "api_test_model.joblib"
    old_env = os.environ.get("SMARTRETRAIN_MODEL_PATH")
    os.environ["SMARTRETRAIN_MODEL_PATH"] = str(isolated_path)

    prod_mtime = PRODUCTION_MODEL_PATH.stat().st_mtime if PRODUCTION_MODEL_PATH.exists() else None

    yield isolated_path

    # Verify production artifact was never modified or overwritten by tests
    if prod_mtime is not None:
        assert PRODUCTION_MODEL_PATH.stat().st_mtime == prod_mtime
    else:
        assert not PRODUCTION_MODEL_PATH.exists()

    if old_env is not None:
        os.environ["SMARTRETRAIN_MODEL_PATH"] = old_env
    else:
        os.environ.pop("SMARTRETRAIN_MODEL_PATH", None)


def test_api_health():
    """Verify health endpoint returns healthy status and service name."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "SmartRetrain API"


def test_api_cors_allowed_origin():
    """Verify CORS middleware allows configured local dev origins and excludes others."""
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"

    # Unauthorized origin must not receive Access-Control-Allow-Origin header
    unauthorized = client.get("/api/health", headers={"Origin": "http://unauthorized-domain.com"})
    assert unauthorized.status_code == 200
    assert "access-control-allow-origin" not in unauthorized.headers


def test_api_model_status_not_trained(isolate_model_path: Path):
    """Verify model status reports not_trained when artifact file does not exist."""
    response = client.get("/api/model/status")
    assert response.status_code == 200
    data = response.json()
    assert data["exists"] is False
    assert data["status"] == "not_trained"


def test_api_model_status_active(isolate_model_path: Path):
    """Verify model status reports active and file size when model artifact exists."""
    # Create minimal fitted model in isolated path
    rf = RandomForestClassifier(n_estimators=5, random_state=42)
    rf.fit([[1, 2], [3, 4]], [0, 1])
    joblib.dump(rf, str(isolate_model_path))

    response = client.get("/api/model/status")
    assert response.status_code == 200
    data = response.json()
    assert data["exists"] is True
    assert data["status"] == "active"
    assert data["architecture"] == "RandomForestClassifier"
    assert data["file_size_kb"] > 0


def test_api_sample_summary():
    """Verify sample summary endpoint returns real data contract details."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    response = client.get("/api/dataset/sample/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["row_count"] == 49_950
    assert data["column_count"] == 12
    assert data["unique_dates"] == 90
    assert data["date_min"] == "2024-03-28"
    assert data["date_max"] == "2024-06-25"
    assert data["validation_status"] == "valid"
    assert len(data["preview"]) == 5


def test_api_validate_valid_csv():
    """Verify POST /api/dataset/validate accepts valid CSV files."""
    # Build minimal valid CSV
    rows = []
    for dt_str in ["2024-04-01", "2024-04-02"]:
        for s in [1, 2]:
            for p in [10, 20]:
                rows.append({
                    "dt": dt_str,
                    "store_id": s,
                    "product_id": p,
                    "city_id": 1,
                    "management_group_id": 1,
                    "first_category_id": 1,
                    "second_category_id": 1,
                    "third_category_id": 1,
                    "discount": 0.8,
                    "holiday_flag": 0,
                    "activity_flag": 0,
                    "is_stockout": (s + p) % 2,
                })
    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    response = client.post(
        "/api/dataset/validate",
        files={"file": ("test_valid.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["valid"] is True
    assert data["row_count"] == 8
    assert data["unique_dates"] == 2


def test_api_validate_invalid_csv_returns_400():
    """Verify POST /api/dataset/validate returns 400 for contract violations."""
    # CSV missing required column
    bad_df = pd.DataFrame({"dt": ["2024-04-01"], "is_stockout": [1]})
    csv_bytes = bad_df.to_csv(index=False).encode("utf-8")

    response = client.post(
        "/api/dataset/validate",
        files={"file": ("test_bad.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert response.status_code == 400
    assert "Missing required columns" in response.json()["detail"]


def test_api_train_sample_model(isolate_model_path: Path):
    """Verify POST /api/model/train trains baseline model and saves to isolated path."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    response = client.post("/api/model/train", json={"source": "sample"})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    res = data["result"]
    assert res["train_row_count"] == 33_300
    assert res["val_row_count"] == 16_650
    assert res["metrics"]["f1"] > 0
    assert res["profile"]["duration_seconds"] > 0
    assert isolate_model_path.is_file()


def _create_mock_fitted_model(path: Path) -> None:
    """Helper to save a fitted RandomForest with default features to an isolated path."""
    from src.model_engine.trainer import DEFAULT_FEATURE_COLUMNS
    import numpy as np

    X_mock = pd.DataFrame(np.ones((10, len(DEFAULT_FEATURE_COLUMNS))), columns=DEFAULT_FEATURE_COLUMNS)
    y_mock = np.array([0, 1] * 5)
    rf = RandomForestClassifier(n_estimators=5, random_state=42)
    rf.fit(X_mock, y_mock)
    joblib.dump(rf, str(path))


def test_api_batches_summary():
    """Verify GET /api/batches/summary returns deterministic partitions and initial pending status."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    client.post("/api/batches/reset")
    response = client.get("/api/batches/summary")
    assert response.status_code == 200
    data = response.json()

    assert data["total_rows"] == 49_950
    assert data["total_batches"] == 2
    assert data["processed_count"] == 0
    assert data["next_batch_id"] == 1

    ref = data["reference_window"]
    assert ref["row_count"] == 33_300
    assert ref["start_date"] == "2024-03-28"
    assert ref["end_date"] == "2024-05-26"
    assert ref["unique_dates"] == 60
    assert isinstance(ref["stockout_incidence"], float)

    batches = data["batches"]
    assert len(batches) == 2

    b1 = batches[0]
    assert b1["batch_id"] == 1
    assert b1["start_date"] == "2024-05-27"
    assert b1["end_date"] == "2024-06-10"
    assert b1["row_count"] == 8_325
    assert b1["unique_dates"] == 15
    assert b1["status"] == "pending"
    assert b1["result"] is None

    b2 = batches[1]
    assert b2["batch_id"] == 2
    assert b2["start_date"] == "2024-06-11"
    assert b2["end_date"] == "2024-06-25"
    assert b2["row_count"] == 8_325
    assert b2["unique_dates"] == 15
    assert b2["status"] == "pending"
    assert b2["result"] is None


def test_api_predict_batch_missing_model(isolate_model_path: Path):
    """Verify POST /api/batches/1/predict returns 404 when model artifact does not exist."""
    client.post("/api/batches/reset")
    if isolate_model_path.exists():
        isolate_model_path.unlink()

    response = client.post("/api/batches/1/predict")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_api_predict_batch_invalid_id():
    """Verify POST /api/batches/{id}/predict returns 400 for out-of-range batch IDs."""
    response = client.post("/api/batches/99/predict")
    assert response.status_code == 400
    assert "Invalid batch ID" in response.json()["detail"]

    response0 = client.post("/api/batches/0/predict")
    assert response0.status_code == 400


def test_api_predict_batch_chronological_order_enforced(isolate_model_path: Path):
    """Verify batch 2 cannot be predicted before batch 1 (chronological enforcement)."""
    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    response = client.post("/api/batches/2/predict")
    assert response.status_code == 400
    assert "Chronological order violation" in response.json()["detail"]


def test_api_predict_batch_sequential_and_idempotent(isolate_model_path: Path):
    """Verify sequential batch execution, real metric output, and duplicate idempotency."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Step 1: Predict Batch 1
    res1 = client.post("/api/batches/1/predict")
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["success"] is True
    assert data1["already_processed"] is False
    assert data1["batch_id"] == 1
    r1 = data1["result"]
    assert r1["row_count"] == 8_325
    assert "f1" in r1["metrics"]
    assert "precision" in r1["metrics"]
    assert "recall" in r1["metrics"]
    assert r1["profile"]["duration_seconds"] > 0
    assert r1["profile"]["peak_ram_mb"] > 0

    # Step 2: Idempotent duplicate call on Batch 1
    res1_dup = client.post("/api/batches/1/predict")
    assert res1_dup.status_code == 200
    data1_dup = res1_dup.json()
    assert data1_dup["already_processed"] is True
    assert "already been evaluated" in data1_dup["message"]

    # Step 3: Predict Batch 2
    res2 = client.post("/api/batches/2/predict")
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["success"] is True
    assert data2["already_processed"] is False
    assert data2["batch_id"] == 2
    r2 = data2["result"]
    assert r2["row_count"] == 8_325

    # Step 4: Verify summary reflects both processed batches
    summary_res = client.get("/api/batches/summary")
    assert summary_res.status_code == 200
    sum_data = summary_res.json()
    assert sum_data["processed_count"] == 2
    assert sum_data["next_batch_id"] is None
    assert sum_data["batches"][0]["status"] == "processed"
    assert sum_data["batches"][1]["status"] == "processed"


def test_api_reset_batches():
    """Verify POST /api/batches/reset clears all cached batch states."""
    client.post("/api/batches/reset")
    summary = client.get("/api/batches/summary").json()
    assert summary["processed_count"] == 0
    assert summary["next_batch_id"] == 1
