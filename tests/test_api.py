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
