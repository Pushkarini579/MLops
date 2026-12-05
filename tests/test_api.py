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
import hashlib
import json
import os
from pathlib import Path
import shutil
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
    assert res["train_row_count"] == 22_200
    assert res["val_row_count"] == 11_100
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


def _copy_fixture_with_explicit_benchmark(path: Path) -> None:
    """Historical policy experiments opt into a controlled benchmark explicitly.

    These are test inputs, not a runtime fallback or a claim of fresh measurement.
    """
    from src.api.main import get_configured_registry_path
    from src.model_engine.registry import ModelRegistry

    shutil.copy(PRODUCTION_MODEL_PATH, path)
    ModelRegistry(get_configured_registry_path()).ensure_baseline_registered(
        path, baseline_metrics={"f1": 0.6921, "precision": 0.6679, "recall": 0.7182},
    )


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

    # Drift report verification on Batch 1
    assert "drift" in data1
    d1 = data1["drift"]
    assert d1["batch_id"] == 1
    assert d1["overall_status"] == "stable"
    assert d1["is_drift_detected"] is False
    assert d1["monitored_feature_count"] == 3
    assert d1["excluded_feature_count"] == 7
    assert d1["max_monitored_feature_psi"] == pytest.approx(0.0207, abs=1e-3)
    assert d1["feature_results"]["discount"]["status"] == "stable"
    assert d1["feature_results"]["discount"]["psi"] == pytest.approx(0.0207, abs=1e-3)

    # Step 2: Idempotent duplicate call on Batch 1
    res1_dup = client.post("/api/batches/1/predict")
    assert res1_dup.status_code == 200
    data1_dup = res1_dup.json()
    assert data1_dup["already_processed"] is True
    assert "already been evaluated" in data1_dup["message"]
    assert data1_dup["result"] == data1["result"]
    assert data1_dup["drift"] == data1["drift"]
    assert data1_dup["performance"] == data1["performance"]

    # Step 3: Predict Batch 2
    res2 = client.post("/api/batches/2/predict")
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["success"] is True
    assert data2["already_processed"] is False
    assert data2["batch_id"] == 2
    r2 = data2["result"]
    assert r2["row_count"] == 8_325

    # Drift report verification on Batch 2
    assert "drift" in data2
    d2 = data2["drift"]
    assert d2["batch_id"] == 2
    assert d2["overall_status"] == "stable"
    assert d2["is_drift_detected"] is False
    assert d2["max_monitored_feature_psi"] == pytest.approx(0.0570, abs=1e-3)
    assert d2["feature_results"]["discount"]["status"] == "stable"
    assert d2["feature_results"]["discount"]["psi"] == pytest.approx(0.0570, abs=1e-3)

    # Supervised performance verification on Batch 2
    assert "performance" in data2
    p2 = data2["performance"]
    assert p2["labels_available"] is True
    assert p2["f1"] is not None
    assert p2["delta_f1"] is None
    assert p2["baseline_f1"] is None

    # Step 4: Verify summary reflects both processed batches, drift reports, and performance results
    summary_res = client.get("/api/batches/summary")
    assert summary_res.status_code == 200
    sum_data = summary_res.json()
    assert sum_data["processed_count"] == 2
    assert sum_data["next_batch_id"] is None
    assert sum_data["batches"][0]["status"] == "processed"
    assert sum_data["batches"][1]["status"] == "processed"
    assert sum_data["batches"][0]["drift"] == d1
    assert sum_data["batches"][1]["drift"] == d2
    assert sum_data["batches"][0]["performance"] == data1["performance"]
    assert sum_data["batches"][1]["performance"] == data2["performance"]


def test_api_reset_batches():
    """Verify POST /api/batches/reset clears all cached batch states."""
    client.post("/api/batches/reset")
    summary = client.get("/api/batches/summary").json()
    assert summary["processed_count"] == 0
    assert summary["next_batch_id"] == 1
    assert summary["batches"][0]["drift"] is None
    assert summary["batches"][1]["drift"] is None
    assert summary["batches"][0]["performance"] is None
    assert summary["batches"][1]["performance"] is None


def test_api_batches_summary_drift_and_performance_null_when_pending():
    """Verify GET /api/batches/summary reports drift: null and performance: null for pending batches."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    client.post("/api/batches/reset")
    response = client.get("/api/batches/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["reference_window"]["baseline_f1"] is None
    for b in data["batches"]:
        assert b["status"] == "pending"
        assert b["result"] is None
        assert b["drift"] is None
        assert b["performance"] is None


def test_api_predict_batch_drift_json_strict_compliance(isolate_model_path: Path):
    """Verify strict JSON compliance: infinite bin boundaries represented as null, not non-standard Infinity."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    response = client.post("/api/batches/1/predict")
    assert response.status_code == 200

    # 1. Raw response text must not contain non-standard JSON Infinity tokens
    raw_text = response.text
    assert "Infinity" not in raw_text
    assert "-Infinity" not in raw_text
    assert "NaN" not in raw_text

    # 2. Strict standard JSON parser must parse without constants
    strict_parsed = json.loads(raw_text)
    drift = strict_parsed["drift"]

    # 3. Bin edges for continuous discount feature: outer bounds are null, inner thresholds are finite floats
    discount_res = drift["feature_results"]["discount"]
    edges = discount_res["bin_edges"]
    assert isinstance(edges, list)
    assert edges[0] is None, "Lower infinite boundary must be null in JSON"
    assert edges[-1] is None, "Upper infinite boundary must be null in JSON"
    for interior_edge in edges[1:-1]:
        assert isinstance(interior_edge, (int, float))
        assert interior_edge > 0

    # 4. Excluded integer identifier features must have null psi and excluded status
    for col in ["store_id", "product_id", "city_id"]:
        feat = drift["feature_results"][col]
        assert feat["psi"] is None
        assert feat["status"] == "excluded"
        assert feat["is_monitored"] is False
        assert feat["bin_edges"] is None


def test_api_reset_clears_drift_state(isolate_model_path: Path):
    """Verify POST /api/batches/reset clears prediction, drift, and performance cached states."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Predict Batch 1
    res1 = client.post("/api/batches/1/predict")
    assert res1.status_code == 200
    assert res1.json()["drift"] is not None
    assert res1.json()["performance"] is not None

    # Summary confirms Batch 1 has drift report and performance results
    s1 = client.get("/api/batches/summary").json()
    assert s1["batches"][0]["drift"] is not None
    assert s1["batches"][0]["performance"] is not None

    # Reset
    res_reset = client.post("/api/batches/reset")
    assert res_reset.status_code == 200

    # Summary confirms Batch 1 drift and performance are cleared to null
    s2 = client.get("/api/batches/summary").json()
    assert s2["processed_count"] == 0
    assert s2["batches"][0]["drift"] is None
    assert s2["batches"][0]["performance"] is None
    assert s2["batches"][0]["result"] is None
    assert s2["batches"][0]["status"] == "pending"


def test_api_uninformative_and_error_drift_json_serialization():
    """Verify uninformative features and error reports serialize cleanly to strict JSON."""
    from src.monitoring.drift_detector import (
        BatchDriftReport,
        DriftStatus,
        FeatureDriftResult,
        FeatureType,
    )

    uninformative_feat = FeatureDriftResult(
        feature_name="constant_feat",
        feature_type=FeatureType.CONTINUOUS,
        psi=None,
        status=DriftStatus.UNINFORMATIVE,
        message="Feature is constant across reference data.",
        is_monitored=False,
    )
    error_feat = FeatureDriftResult(
        feature_name="corrupted_feat",
        feature_type=FeatureType.CONTINUOUS,
        psi=None,
        status=DriftStatus.ERROR,
        message="Evaluation error: unexpected format.",
        is_monitored=False,
    )

    report = BatchDriftReport(
        batch_id=1,
        max_monitored_feature_psi=None,
        overall_status=DriftStatus.ERROR,
        monitored_feature_count=0,
        excluded_feature_count=0,
        uninformative_feature_count=1,
        error_feature_count=1,
        feature_results={
            "constant_feat": uninformative_feat,
            "corrupted_feat": error_feat,
        },
        stable_threshold=0.10,
        drift_threshold=0.25,
        is_drift_detected=False,
        evaluation_notes="Test report with uninformative and error features.",
    )

    report_dict = report.to_dict()

    # Strict JSON serialization without non-compliant NaN or Infinity
    json_str = json.dumps(report_dict, allow_nan=False)
    assert "NaN" not in json_str
    assert "Infinity" not in json_str

    parsed = json.loads(json_str)
    assert parsed["max_monitored_feature_psi"] is None
    assert parsed["overall_status"] == "error"
    assert parsed["uninformative_feature_count"] == 1
    assert parsed["error_feature_count"] == 1
    assert parsed["feature_results"]["constant_feat"]["psi"] is None
    assert parsed["feature_results"]["constant_feat"]["status"] == "uninformative"
    assert parsed["feature_results"]["corrupted_feat"]["psi"] is None
    assert parsed["feature_results"]["corrupted_feat"]["status"] == "error"


def test_api_predict_batch_atomic_cache_on_drift_failure(
    isolate_model_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify atomic cache update: if drift evaluation fails after prediction,

    neither cache is populated, and retrying after fix succeeds with both results.
    """
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    from src.api.main import PROCESSED_BATCHES, PROCESSED_DRIFT, PROCESSED_PERFORMANCE
    from src.monitoring.drift_detector import FeatureDriftDetector

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Step 1: Simulate drift evaluation failure after model prediction scoring succeeds
    def mock_failing_evaluate_batch(self, df, batch_id=None):
        raise RuntimeError("Simulated transient drift computation error")

    monkeypatch.setattr(
        FeatureDriftDetector,
        "evaluate_batch",
        mock_failing_evaluate_batch,
    )

    # First request: prediction scoring succeeds, but drift evaluation raises exception
    res_fail = client.post("/api/batches/1/predict")
    assert res_fail.status_code == 500
    assert "Drift evaluation failed on Batch 1" in res_fail.json()["detail"]
    assert "Simulated transient drift computation error" in res_fail.json()["detail"]

    # Step 2: Verify neither cache contains a partially committed result for Batch 1
    assert 1 not in PROCESSED_BATCHES
    assert 1 not in PROCESSED_DRIFT
    assert 1 not in PROCESSED_PERFORMANCE

    # Verify summary endpoint shows batch is still pending with no leaked result or drift
    sum_pending = client.get("/api/batches/summary").json()
    assert sum_pending["processed_count"] == 0
    assert sum_pending["next_batch_id"] == 1
    b1_pending = sum_pending["batches"][0]
    assert b1_pending["status"] == "pending"
    assert b1_pending["result"] is None
    assert b1_pending["drift"] is None
    assert b1_pending["performance"] is None

    # Step 3: Verify chronological order contract remains enforced (Batch 2 cannot run)
    res_b2_premature = client.post("/api/batches/2/predict")
    assert res_b2_premature.status_code == 400
    assert "Chronological order violation" in res_b2_premature.json()["detail"]

    # Step 4: Restore normal drift evaluation behavior
    monkeypatch.undo()

    # Step 5: Retry the same batch (Batch 1) — should now succeed fully
    res_retry = client.post("/api/batches/1/predict")
    assert res_retry.status_code == 200
    data_retry = res_retry.json()
    assert data_retry["success"] is True
    assert data_retry["already_processed"] is False
    assert data_retry["batch_id"] == 1

    # Verify response contains valid prediction result, drift report, and performance
    r_retry = data_retry["result"]
    assert r_retry["row_count"] == 8_325
    assert "f1" in r_retry["metrics"]

    d_retry = data_retry["drift"]
    assert d_retry is not None
    assert d_retry["batch_id"] == 1
    assert d_retry["overall_status"] == "stable"
    assert d_retry["is_drift_detected"] is False

    p_retry = data_retry["performance"]
    assert p_retry is not None
    assert p_retry["labels_available"] is True
    assert p_retry["baseline_f1"] is None

    # All three in-memory caches now reflect Batch 1
    assert 1 in PROCESSED_BATCHES
    assert 1 in PROCESSED_DRIFT
    assert 1 in PROCESSED_PERFORMANCE

    # Step 6: Subsequent duplicate request returns cached prediction, drift, and performance consistently
    res_dup = client.post("/api/batches/1/predict")
    assert res_dup.status_code == 200
    data_dup = res_dup.json()
    assert data_dup["success"] is True
    assert data_dup["already_processed"] is True
    assert data_dup["result"] == data_retry["result"]
    assert data_dup["drift"] == data_retry["drift"]
    assert data_dup["performance"] == data_retry["performance"]

    # Step 7: Chronological sequence can now advance to Batch 2
    res_b2 = client.post("/api/batches/2/predict")
    assert res_b2.status_code == 200
    data_b2 = res_b2.json()
    assert data_b2["batch_id"] == 2
    assert data_b2["result"] is not None
    assert data_b2["drift"] is not None
    assert data_b2["performance"] is not None

    # Step 8: Reset contract clears all three caches back to clean state
    res_reset = client.post("/api/batches/reset")
    assert res_reset.status_code == 200
    sum_reset = client.get("/api/batches/summary").json()
    assert sum_reset["processed_count"] == 0
    assert sum_reset["next_batch_id"] == 1
    assert sum_reset["batches"][0]["status"] == "pending"
    assert sum_reset["batches"][0]["result"] is None
    assert sum_reset["batches"][0]["drift"] is None
    assert sum_reset["batches"][0]["performance"] is None


def test_api_predict_batch_ks_and_performance_telemetry(isolate_model_path: Path):
    """Verify POST /api/batches/{id}/predict exposes KS statistics and supervised performance."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    res = client.post("/api/batches/1/predict")
    assert res.status_code == 200
    data = res.json()

    # 1. Feature Drift & KS Telemetry
    drift = data["drift"]
    assert "feature_results" in drift
    discount_res = drift["feature_results"]["discount"]
    assert discount_res["feature_type"] == "continuous"
    assert discount_res["psi"] is not None
    assert discount_res["ks_statistic"] is not None
    assert discount_res["ks_p_value"] is not None
    assert 0.0 <= discount_res["ks_statistic"] <= 1.0
    assert 0.0 <= discount_res["ks_p_value"] <= 1.0

    # Binary flags must have null KS fields
    for bin_feat in ["activity_flag", "holiday_flag"]:
        res_bin = drift["feature_results"][bin_feat]
        assert res_bin["feature_type"] == "binary"
        assert res_bin["psi"] is not None
        assert res_bin["ks_statistic"] is None
        assert res_bin["ks_p_value"] is None

    # Excluded integer identifiers must have null KS fields and null psi
    for excl_feat in ["store_id", "product_id", "city_id"]:
        res_excl = drift["feature_results"][excl_feat]
        assert res_excl["psi"] is None
        assert res_excl["ks_statistic"] is None
        assert res_excl["ks_p_value"] is None
        assert res_excl["status"] == "excluded"

    # 2. Supervised Performance Telemetry
    perf = data["performance"]
    assert perf["labels_available"] is True
    assert perf["f1"] is not None
    assert perf["precision"] is not None
    assert perf["recall"] is not None
    assert perf["stockout_incidence"] is not None
    assert perf["baseline_f1"] is None
    assert perf["delta_f1"] is None
    # Verify delta_f1 sign convention: delta_f1 = baseline_f1 - f1
    assert perf["delta_f1"] is None
    assert perf["performance_status"] == "baseline_unavailable"


def test_api_predict_batch_atomic_cache_on_performance_failure(
    isolate_model_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify atomic cache update: if performance evaluation fails,

    neither prediction, drift, nor performance caches are populated, and summary remains pending.
    """
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    import src.api.main as api_main
    from src.api.main import PROCESSED_BATCHES, PROCESSED_DRIFT, PROCESSED_PERFORMANCE

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Step 1: Simulate performance evaluation failure
    def mock_failing_evaluate_performance(**kwargs):
        raise RuntimeError("Simulated transient performance evaluation error")

    monkeypatch.setattr(
        api_main,
        "evaluate_batch_performance",
        mock_failing_evaluate_performance,
    )

    # First request: prediction and drift succeed, but performance evaluation raises exception
    res_fail = client.post("/api/batches/1/predict")
    assert res_fail.status_code == 500
    assert "Performance evaluation failed on Batch 1" in res_fail.json()["detail"]

    # Step 2: Verify none of the three caches contain a partially committed result for Batch 1
    assert 1 not in PROCESSED_BATCHES
    assert 1 not in PROCESSED_DRIFT
    assert 1 not in PROCESSED_PERFORMANCE

    # Summary shows batch 1 is still pending
    sum_pending = client.get("/api/batches/summary").json()
    assert sum_pending["processed_count"] == 0
    assert sum_pending["batches"][0]["status"] == "pending"
    assert sum_pending["batches"][0]["result"] is None
    assert sum_pending["batches"][0]["drift"] is None
    assert sum_pending["batches"][0]["performance"] is None

    # Step 3: Restore normal performance evaluation behavior
    monkeypatch.undo()

    # Step 4: Retry the same batch (Batch 1) — should now succeed fully
    res_retry = client.post("/api/batches/1/predict")
    assert res_retry.status_code == 200
    assert 1 in PROCESSED_BATCHES
    assert 1 in PROCESSED_DRIFT
    assert 1 in PROCESSED_PERFORMANCE


def test_api_predict_batch_unlabeled_slice_handling(
    isolate_model_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify that batches with missing or unavailable ground-truth labels score safely without error."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    import src.api.main as api_main
    from src.data_engine.batch_generator import generate_chronological_batches, BatchSlice

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Mock batch generator to return an unlabeled BatchSlice for Batch 1
    original_gen = generate_chronological_batches

    def mock_gen_unlabeled(df, **kwargs):
        ref_df, batches = original_gen(df, **kwargs)
        unlabeled_b1 = BatchSlice(
            metadata=batches[0].metadata,
            df=batches[0].df,
            X=batches[0].X,
            y=None,  # No labels available
        )
        return ref_df, [unlabeled_b1, batches[1]]

    monkeypatch.setattr(
        api_main,
        "generate_chronological_batches",
        mock_gen_unlabeled,
    )

    res = client.post("/api/batches/1/predict")
    assert res.status_code == 200
    data = res.json()

    # 1. Prediction result handles missing labels safely
    result = data["result"]
    assert result["labels_available"] is False
    assert result["metrics"]["f1"] is None
    assert result["metrics"]["precision"] is None
    assert result["metrics"]["recall"] is None
    assert result["stockout_incidence"] is None
    assert result["predictions_summary"]["predicted_stockout_count"] > 0

    # 2. Performance engine reports unlabeled status without fabricating metrics
    perf = data["performance"]
    assert perf["labels_available"] is False
    assert perf["f1"] is None
    assert perf["precision"] is None
    assert perf["recall"] is None
    assert perf["stockout_incidence"] is None
    assert perf["delta_f1"] is None
    assert perf["performance_status"] == "unlabeled"

    # 3. Drift detector still functions normally
    drift = data["drift"]
    assert drift["overall_status"] == "stable"
    assert drift["feature_results"]["discount"]["ks_statistic"] is not None


def test_api_strict_json_compliance_for_performance_and_ks(isolate_model_path: Path):
    """Verify strict JSON serialization: all performance and KS fields serialize cleanly without NaN or Infinity."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    response = client.post("/api/batches/1/predict")
    assert response.status_code == 200

    raw_text = response.text
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text
    assert "-Infinity" not in raw_text

    parsed = json.loads(raw_text)
    perf = parsed["performance"]
    assert isinstance(perf, dict)
    assert perf["labels_available"] is True
    assert perf["delta_f1"] is None

    summary_resp = client.get("/api/batches/summary")
    assert summary_resp.status_code == 200
    sum_text = summary_resp.text
    assert "NaN" not in sum_text
    assert "Infinity" not in sum_text


# ==============================================================================
# Iteration 5 Stage 5D: Retraining Policy Gate API Integration Tests
# ==============================================================================


def test_api_batches_summary_and_predict_includes_policy_structure(isolate_model_path: Path):
    """Verify GET /api/batches/summary and POST /api/batches/1/predict return structured policy decision."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Before processing: both batches pending, policy must be None
    summary_initial = client.get("/api/batches/summary").json()
    assert summary_initial["batches"][0]["policy"] is None
    assert summary_initial["batches"][1]["policy"] is None

    # Process Batch 1
    res1 = client.post("/api/batches/1/predict")
    assert res1.status_code == 200
    data1 = res1.json()

    assert "policy" in data1
    policy = data1["policy"]
    assert isinstance(policy, dict)
    assert policy["action"] in ["SKIP", "WAIT", "APPROVE_RETRAINING"]
    assert isinstance(policy["rule_key"], str)
    assert isinstance(policy["reason"], str)
    assert isinstance(policy["signals"], dict)
    assert policy["batch_id"] == 1

    # Verify signals structure
    sig = policy["signals"]
    assert "delta_f1" in sig
    assert "max_monitored_psi" in sig
    assert "drift_status" in sig
    assert "labels_available" in sig
    assert "is_performance_degraded" in sig
    assert "is_drift_detected" in sig
    assert "is_moderate_drift" in sig
    assert isinstance(sig["drifted_features"], list)
    assert isinstance(sig["moderate_features"], list)

    # After processing: batch 1 has policy dict in summary, batch 2 remains None
    summary_after = client.get("/api/batches/summary").json()
    assert summary_after["batches"][0]["policy"] is not None
    assert summary_after["batches"][0]["policy"]["action"] == policy["action"]
    assert summary_after["batches"][1]["policy"] is None


def test_api_batch_predict_policy_silent_concept_drift_on_historical_batch_1(isolate_model_path: Path):
    """Verify runtime evaluation of Historical Batch 1 returns APPROVE_RETRAINING with SILENT_CONCEPT_DRIFT.

    Under default decay_threshold = 0.15, Batch 1 exhibits delta_f1 >= 0.15 with stable features (PSI < 0.10).
    """
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")
    if not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Production model not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    res = client.post("/api/batches/1/predict")
    assert res.status_code == 200
    policy = res.json()["policy"]

    assert policy["action"] == "APPROVE_RETRAINING"
    assert policy["rule_key"] == "SILENT_CONCEPT_DRIFT"
    assert "APPROVE_RETRAINING" in policy["reason"]
    assert policy["signals"]["is_performance_degraded"] is True
    assert policy["signals"]["is_drift_detected"] is False
    assert policy["signals"]["labels_available"] is True


def test_api_batch_predict_policy_custom_decay_threshold_returns_skip(isolate_model_path: Path):
    """Verify configurable decay_threshold parameter: setting threshold above delta_f1 yields SKIP/SYSTEM_HEALTHY."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")
    if not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Production model not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    # Batch 1 delta_f1 is ~0.1930. Setting decay_threshold=0.30 makes performance healthy -> SKIP/SYSTEM_HEALTHY
    res = client.post("/api/batches/1/predict?decay_threshold=0.30")
    assert res.status_code == 200
    policy = res.json()["policy"]

    assert policy["action"] == "SKIP"
    assert policy["rule_key"] == "SYSTEM_HEALTHY"
    assert "System Healthy" in policy["reason"]
    assert policy["signals"]["is_performance_degraded"] is False
    assert policy["signals"]["is_drift_detected"] is False


def test_api_batch_predict_policy_query_validation_errors(isolate_model_path: Path):
    """Verify API validates policy threshold query parameters and rejects invalid values with 400."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Negative decay threshold
    res_neg = client.post("/api/batches/1/predict?decay_threshold=-0.05")
    assert res_neg.status_code == 400
    assert "decay_threshold must be a non-negative" in res_neg.json()["detail"]

    # Negative stable psi threshold
    res_neg_stable = client.post("/api/batches/1/predict?stable_psi_threshold=-0.10")
    assert res_neg_stable.status_code == 400
    assert "stable_psi_threshold must be a non-negative" in res_neg_stable.json()["detail"]

    # Inverted psi thresholds: drift <= stable
    res_inv = client.post("/api/batches/1/predict?drift_psi_threshold=0.08&stable_psi_threshold=0.10")
    assert res_inv.status_code == 400
    assert "must strictly exceed" in res_inv.json()["detail"]


def test_api_batch_reset_clears_policy_cache(isolate_model_path: Path):
    """Verify POST /api/batches/reset clears all cached policy decisions."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Evaluate batch 1
    res1 = client.post("/api/batches/1/predict")
    assert res1.status_code == 200
    assert res1.json()["policy"] is not None

    s1 = client.get("/api/batches/summary").json()
    assert s1["batches"][0]["policy"] is not None

    # Reset
    res_reset = client.post("/api/batches/reset")
    assert res_reset.status_code == 200

    s2 = client.get("/api/batches/summary").json()
    assert s2["batches"][0]["policy"] is None
    assert s2["batches"][1]["policy"] is None


def test_api_batch_idempotent_cached_policy_decision(isolate_model_path: Path):
    """Verify duplicate predict request on already-evaluated batch returns cached policy decision."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    res_first = client.post("/api/batches/1/predict")
    assert res_first.status_code == 200
    first_policy = res_first.json()["policy"]

    res_second = client.post("/api/batches/1/predict")
    assert res_second.status_code == 200
    assert res_second.json()["already_processed"] is True
    second_policy = res_second.json()["policy"]

    assert second_policy == first_policy


def test_api_policy_strict_json_compliance(isolate_model_path: Path):
    """Verify policy decision response serializes without NaN, Infinity, or unhandled types."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    res = client.post("/api/batches/1/predict")
    assert res.status_code == 200

    raw_text = res.text
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text

    data = json.loads(raw_text)
    policy = data["policy"]
    assert isinstance(policy["signals"]["drifted_features"], list)
    assert isinstance(policy["signals"]["moderate_features"], list)


def test_api_policy_threshold_override_on_processed_batch_without_rescoring(isolate_model_path: Path):
    """Verify default evaluation followed by higher decay threshold re-evaluates policy without re-scoring.

    Asserts that score_batch, FeatureDriftDetector.evaluate_batch, and evaluate_batch_performance
    are not rerun when only policy thresholds change.
    """
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    # 1. Initial default evaluation on Batch 1
    res1 = client.post("/api/batches/1/predict")
    assert res1.status_code == 200
    p1 = res1.json()["policy"]
    assert p1["action"] == "APPROVE_RETRAINING"
    assert p1["rule_key"] == "SILENT_CONCEPT_DRIFT"
    assert p1["config"]["decay_threshold"] == 0.15

    # 2. Patch model scoring, drift detection, and performance evaluation to assert they are NOT called
    from unittest.mock import patch
    with patch("src.api.main.score_batch") as mock_score, \
         patch("src.api.main.FeatureDriftDetector.evaluate_batch") as mock_drift, \
         patch("src.api.main.evaluate_batch_performance") as mock_perf:

        # Override decay_threshold to 0.30 on the already-processed batch
        res2 = client.post("/api/batches/1/predict?decay_threshold=0.30")
        assert res2.status_code == 200
        data2 = res2.json()
        assert data2["already_processed"] is True

        p2 = data2["policy"]
        assert p2["action"] == "SKIP"
        assert p2["rule_key"] == "SYSTEM_HEALTHY"
        assert p2["config"]["decay_threshold"] == 0.30
        assert "delta_F1=0.1930 < 0.3000" in p2["reason"]

        assert data2["performance"]["decay_threshold"] == 0.30
        assert data2["performance"]["performance_status"] == "healthy"

        mock_score.assert_not_called()
        mock_drift.assert_not_called()
        mock_perf.assert_not_called()


def test_api_policy_drift_threshold_override_on_processed_batch(isolate_model_path: Path):
    """Verify repeated evaluation with drift threshold overrides updates policy to reflect effective thresholds."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    # Batch 1 max_psi is 0.0207. Under default drift_psi=0.25, drift is False.
    res1 = client.post("/api/batches/1/predict")
    assert res1.status_code == 200
    assert res1.json()["policy"]["signals"]["is_drift_detected"] is False

    # Lower drift threshold so 0.0207 >= 0.0100 detects material drift
    from unittest.mock import patch
    with patch("src.api.main.score_batch") as mock_score:
        res2 = client.post("/api/batches/1/predict?drift_psi_threshold=0.01&stable_psi_threshold=0.005")
        assert res2.status_code == 200
        p2 = res2.json()["policy"]
        assert p2["signals"]["is_drift_detected"] is True
        assert p2["rule_key"] == "PERFORMANCE_DEGRADATION"
        assert p2["config"]["drift_psi_threshold"] == 0.01
        assert p2["config"]["stable_psi_threshold"] == 0.005
        assert "discount" in p2["signals"]["drifted_features"]
        mock_score.assert_not_called()


def test_api_policy_invalid_thresholds_rejected_on_processed_batch(isolate_model_path: Path):
    """Verify invalid thresholds on an already-processed batch still return HTTP 400."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Initial valid evaluation
    res_init = client.post("/api/batches/1/predict")
    assert res_init.status_code == 200

    # Invalid requests on the already processed batch
    res_neg = client.post("/api/batches/1/predict?decay_threshold=-0.1")
    assert res_neg.status_code == 400
    assert "decay_threshold must be a non-negative" in res_neg.json()["detail"]

    res_inv = client.post("/api/batches/1/predict?drift_psi_threshold=0.05&stable_psi_threshold=0.10")
    assert res_inv.status_code == 400
    assert "must strictly exceed" in res_inv.json()["detail"]


def test_api_performance_and_policy_agree_on_decay_threshold(isolate_model_path: Path):
    """Verify performance telemetry and policy decision agree on effective decay threshold."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Initial evaluation with custom threshold 0.20
    res = client.post("/api/batches/1/predict?decay_threshold=0.20")
    assert res.status_code == 200
    data = res.json()
    assert data["performance"]["decay_threshold"] == 0.20
    assert data["policy"]["config"]["decay_threshold"] == 0.20
    assert data["policy"]["applied_config"]["decay_threshold"] == 0.20

    # Reset and test default threshold 0.15
    client.post("/api/batches/reset")
    res_default = client.post("/api/batches/1/predict")
    assert res_default.status_code == 200
    data_def = res_default.json()
    assert data_def["performance"]["decay_threshold"] == 0.15
    assert data_def["policy"]["config"]["decay_threshold"] == 0.15


def test_api_structured_policy_config_response_fields(isolate_model_path: Path):
    """Verify policy response includes structured config and applied_config matching effective thresholds."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    res = client.post("/api/batches/1/predict?decay_threshold=0.18&drift_psi_threshold=0.22&stable_psi_threshold=0.08")
    assert res.status_code == 200
    policy = res.json()["policy"]

    assert "config" in policy
    assert "applied_config" in policy
    expected_cfg = {
        "decay_threshold": 0.18,
        "stable_psi_threshold": 0.08,
        "drift_psi_threshold": 0.22,
    }
    assert policy["config"] == expected_cfg
    assert policy["applied_config"] == expected_cfg

    # Check GET /api/batches/summary also exposes config
    summary = client.get("/api/batches/summary").json()
    b1_pol = summary["batches"][0]["policy"]
    assert b1_pol["config"] == expected_cfg


def test_api_requests_with_no_overrides_retain_default_and_idempotency(isolate_model_path: Path):
    """Verify requests with no overrides retain default thresholds and existing idempotency."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    res1 = client.post("/api/batches/1/predict")
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["already_processed"] is False
    assert data1["policy"]["config"]["decay_threshold"] == 0.15
    assert data1["policy"]["config"]["drift_psi_threshold"] == 0.25
    assert data1["policy"]["config"]["stable_psi_threshold"] == 0.10

    # Repeat with no overrides
    res2 = client.post("/api/batches/1/predict")
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["already_processed"] is True
    assert data2["policy"] == data1["policy"]


def test_api_reset_and_chronological_ordering_with_policy_config(isolate_model_path: Path):
    """Verify reset, chronological ordering, and cache semantics remain correct with policy config."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    # Chronological violation: Batch 2 cannot run before Batch 1
    res_b2_early = client.post("/api/batches/2/predict")
    assert res_b2_early.status_code == 400
    assert "Chronological order violation" in res_b2_early.json()["detail"]

    # Process Batch 1 then Batch 2
    res_b1 = client.post("/api/batches/1/predict?decay_threshold=0.18")
    assert res_b1.status_code == 200

    res_b2 = client.post("/api/batches/2/predict?decay_threshold=0.22")
    assert res_b2.status_code == 200

    sum_res = client.get("/api/batches/summary").json()
    assert sum_res["processed_count"] == 2
    assert sum_res["batches"][0]["policy"]["config"]["decay_threshold"] == 0.18
    assert sum_res["batches"][1]["policy"]["config"]["decay_threshold"] == 0.22

    # Reset clears all
    client.post("/api/batches/reset")
    sum_reset = client.get("/api/batches/summary").json()
    assert sum_reset["processed_count"] == 0
    assert sum_reset["next_batch_id"] == 1
    assert sum_reset["batches"][0]["policy"] is None
    assert sum_reset["batches"][1]["policy"] is None


def test_api_threshold_override_telemetry_consistency_015_then_030(isolate_model_path: Path):
    """Verify performance telemetry and policy decision consistently align when overridden from 0.15 to 0.30 on the same batch.

    Asserts:
    1. Initial evaluation at 0.15: performance.decay_threshold=0.15, status=degraded, policy.config=0.15, action=APPROVE_RETRAINING.
    2. Override at 0.30: performance.decay_threshold=0.30, status=healthy, policy.config=0.30, action=SKIP.
    3. Neither inference nor monitoring is rerun.
    4. Performance fields, policy decision, and config metadata cannot contradict one another.
    """
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    # Step 1: Initial evaluation at default decay_threshold = 0.15
    res_015 = client.post("/api/batches/1/predict")
    assert res_015.status_code == 200
    data_015 = res_015.json()

    perf_015 = data_015["performance"]
    pol_015 = data_015["policy"]

    assert perf_015["decay_threshold"] == 0.15
    assert perf_015["performance_status"] == "degraded"
    assert "exceeds threshold (0.15)" in perf_015["message"]

    assert pol_015["config"]["decay_threshold"] == 0.15
    assert pol_015["applied_config"]["decay_threshold"] == 0.15
    assert pol_015["signals"]["is_performance_degraded"] is True
    assert pol_015["action"] == "APPROVE_RETRAINING"
    assert pol_015["rule_key"] == "SILENT_CONCEPT_DRIFT"

    # Step 2: Override on same processed batch to decay_threshold = 0.30
    from unittest.mock import patch
    with patch("src.api.main.score_batch") as mock_score, \
         patch("src.api.main.FeatureDriftDetector.evaluate_batch") as mock_drift, \
         patch("src.api.main.evaluate_batch_performance") as mock_perf:

        res_030 = client.post("/api/batches/1/predict?decay_threshold=0.30")
        assert res_030.status_code == 200
        data_030 = res_030.json()

        assert data_030["already_processed"] is True

        perf_030 = data_030["performance"]
        pol_030 = data_030["policy"]

        # Performance telemetry updated to 0.30 without re-scoring
        assert perf_030["decay_threshold"] == 0.30
        assert perf_030["performance_status"] == "healthy"
        assert "within threshold (0.3" in perf_030["message"]

        # Policy decision updated to 0.30
        assert pol_030["config"]["decay_threshold"] == 0.30
        assert pol_030["applied_config"]["decay_threshold"] == 0.30
        assert pol_030["signals"]["is_performance_degraded"] is False
        assert pol_030["action"] == "SKIP"
        assert pol_030["rule_key"] == "SYSTEM_HEALTHY"

        # No inference or monitoring rerun
        mock_score.assert_not_called()
        mock_drift.assert_not_called()
        mock_perf.assert_not_called()

        # Step 3: Verify summary endpoint reflects the updated performance and policy state
        summary = client.get("/api/batches/summary").json()
        b1_sum = summary["batches"][0]
        assert b1_sum["performance"]["decay_threshold"] == 0.30
        assert b1_sum["performance"]["performance_status"] == "healthy"
        assert b1_sum["policy"]["config"]["decay_threshold"] == 0.30
        assert b1_sum["policy"]["action"] == "SKIP"


# =============================================================================
# Iteration 6 — Stage 6D: Cost-Aware Decision Engine & Compute Ledger API Tests
# =============================================================================


def test_api_cost_ledger_initial_state():
    """Verify GET /api/cost/ledger returns transparent proxy assumptions before batches run."""
    client.post("/api/batches/reset")
    res = client.get("/api/cost/ledger")
    assert res.status_code == 200
    ledger = res.json()

    assert ledger["processed_batches_count"] == 0
    assert ledger["approved_retrains"] == 0
    assert ledger["avoided_retrains"] == 0
    assert ledger["pricing_assumption"]["instance_type"] == "AWS c5.xlarge"
    assert ledger["pricing_assumption"]["hourly_rate_usd"] == pytest.approx(0.17)
    assert ledger["pricing_assumption"]["is_proxy"] is True
    assert ledger["next_retrain_estimate"]["available"] is True
    assert ledger["next_retrain_estimate"]["status_label"] == "Estimated Proxy"
    assert ledger["scaling_model"]["r_squared"] > 0.9


def test_api_cost_aware_persistence_across_historical_batches(isolate_model_path: Path):
    """Verify cost_aware=true defers Batch 1 (1/2) as WAIT and approves Batch 2 (2/2)."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    # Batch 1 with cost_aware=true -> single degraded batch held on transient watchlist
    res1 = client.post("/api/batches/1/predict?cost_aware=true")
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["policy"]["action"] == "WAIT"
    assert d1["policy"]["rule_key"] == "TRANSIENT_DEGRADATION_WATCHLIST"
    assert d1["policy"]["cost_analysis"]["consecutive_degraded_after"] == 1
    assert d1["policy"]["cost_analysis"]["min_consecutive_degraded"] == 2
    assert d1["policy"]["cost_analysis"]["cumulative_labeled_samples_after"] == 8325
    assert d1["cost_estimate"]["available"] is True
    assert d1["cost_estimate"]["is_proxy"] is True
    assert d1["cost_ledger"]["avoided_retrains"] == 1
    assert d1["cost_ledger"]["approved_retrains"] == 0

    # Batch 2 with cost_aware=true -> 2/2 consecutive degraded confirms persistence -> APPROVE_RETRAINING
    res2 = client.post("/api/batches/2/predict?cost_aware=true")
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["policy"]["action"] == "APPROVE_RETRAINING"
    assert d2["policy"]["rule_key"] == "SILENT_CONCEPT_DRIFT"
    assert d2["policy"]["cost_analysis"]["consecutive_degraded_after"] == 2
    assert d2["policy"]["cost_analysis"]["cumulative_labeled_samples_after"] == 16650
    assert d2["cost_ledger"]["avoided_retrains"] == 1
    assert d2["cost_ledger"]["approved_retrains"] == 1
    assert d2["cost_ledger"]["cost_aware_active_batches"] == 2

    # Summary and dedicated ledger endpoint agree
    ledger = client.get("/api/cost/ledger").json()
    assert ledger["processed_batches_count"] == 2
    assert ledger["approved_retrains"] == 1
    assert ledger["avoided_retrains"] == 1
    assert ledger["current_state"]["consecutive_degraded_batches"] == 2


def test_api_cost_aware_query_validation_errors(isolate_model_path: Path):
    """Verify invalid Iteration 6 query parameters return HTTP 400 before and after caching."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip("Sample CSV not found")

    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    bad_queries = [
        "min_consecutive_degraded=0",
        "cooldown_batches=-1",
        "min_labeled_samples=-5",
        "max_retrain_cost_usd=-0.01",
        "max_retrain_cost_usd=0",
        "max_retrain_cost_usd=nan",
    ]
    for q in bad_queries:
        res = client.post(f"/api/batches/1/predict?{q}")
        assert res.status_code == 400, f"Expected 400 for {q}, got {res.status_code}"

    # Process batch 1 validly, then verify invalid params are still rejected before cache hit
    assert client.post("/api/batches/1/predict").status_code == 200
    for q in bad_queries:
        res = client.post(f"/api/batches/1/predict?{q}")
        assert res.status_code == 400, f"Expected cached 400 for {q}, got {res.status_code}"


def test_api_cached_override_toggles_cost_aware_without_rescoring(isolate_model_path: Path):
    """Verify switching cached Batch 1 from stateless to cost_aware=true re-evaluates without rescoring."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    # Initial stateless evaluation on Batch 1 -> APPROVE_RETRAINING
    res1 = client.post("/api/batches/1/predict")
    assert res1.status_code == 200
    assert res1.json()["policy"]["action"] == "APPROVE_RETRAINING"

    from unittest.mock import patch
    with patch("src.api.main.score_batch") as mock_score, \
         patch("src.api.main.FeatureDriftDetector.evaluate_batch") as mock_drift, \
         patch("src.api.main.evaluate_batch_performance") as mock_perf:

        # Toggle cost_aware=true on cached Batch 1 -> WAIT (TRANSIENT_DEGRADATION_WATCHLIST)
        res_ca = client.post("/api/batches/1/predict?cost_aware=true")
        assert res_ca.status_code == 200
        d_ca = res_ca.json()
        assert d_ca["already_processed"] is True
        assert d_ca["policy"]["action"] == "WAIT"
        assert d_ca["policy"]["rule_key"] == "TRANSIENT_DEGRADATION_WATCHLIST"

        # Toggle back to cost_aware=false -> APPROVE_RETRAINING
        res_st = client.post("/api/batches/1/predict?cost_aware=false")
        assert res_st.status_code == 200
        assert res_st.json()["policy"]["action"] == "APPROVE_RETRAINING"

        mock_score.assert_not_called()
        mock_drift.assert_not_called()
        mock_perf.assert_not_called()


def test_api_cost_cap_guard_skips_when_exceeded(isolate_model_path: Path):
    """Verify tight max_retrain_cost_usd triggers SKIP (COST_BENEFIT_UNJUSTIFIED)."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    res = client.post(
        "/api/batches/1/predict?cost_aware=true&min_consecutive_degraded=1&max_retrain_cost_usd=0.000001"
    )
    assert res.status_code == 200
    pol = res.json()["policy"]
    assert pol["action"] == "SKIP"
    assert pol["rule_key"] == "COST_BENEFIT_UNJUSTIFIED"


def test_api_reset_atomically_clears_cost_ledger(isolate_model_path: Path):
    """Verify POST /api/batches/reset clears Iteration 6 cost ledger and state caches."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    assert client.post("/api/batches/1/predict?cost_aware=true").status_code == 200
    ledger_before = client.get("/api/cost/ledger").json()
    assert ledger_before["processed_batches_count"] == 1
    assert ledger_before["current_state"]["consecutive_degraded_batches"] == 1

    assert client.post("/api/batches/reset").status_code == 200
    ledger_after = client.get("/api/cost/ledger").json()
    assert ledger_after["processed_batches_count"] == 0
    assert ledger_after["avoided_retrains"] == 0
    assert ledger_after["approved_retrains"] == 0
    assert ledger_after["current_state"]["consecutive_degraded_batches"] == 0
    assert ledger_after["current_state"]["cumulative_new_labeled_samples"] == 0


# =============================================================================
# Iteration 7 — Stage 7C: Candidate Training & Quality Gate Arena API Tests
# =============================================================================


def test_api_candidate_evaluate_blocked_without_policy_approval(isolate_model_path: Path):
    """Verify POST /api/candidate/evaluate rejects when no batch or policy is WAIT/SKIP."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    # No batches processed -> 400
    res_empty = client.post("/api/candidate/evaluate")
    assert res_empty.status_code == 400
    assert "No batches have been evaluated" in res_empty.json()["detail"]

    # Process Batch 1 under cost_aware=true -> WAIT (TRANSIENT_DEGRADATION_WATCHLIST)
    res_b1 = client.post("/api/batches/1/predict?cost_aware=true")
    assert res_b1.status_code == 200
    assert res_b1.json()["policy"]["action"] == "WAIT"

    # Candidate evaluation must be blocked because Batch 1 policy is WAIT, not APPROVE_RETRAINING
    res_blocked = client.post("/api/candidate/evaluate?batch_id=1")
    assert res_blocked.status_code == 400
    assert "Candidate training blocked" in res_blocked.json()["detail"]


def test_api_candidate_evaluate_query_validation_errors():
    """Verify invalid quality gate thresholds return HTTP 400."""
    client.post("/api/batches/reset")
    for q in [
        "min_f1_improvement=-0.05",
        "min_f1_improvement=nan",
        "min_recall_floor=-0.1",
        "min_recall_floor=1.2",
        "min_recall_floor=inf",
    ]:
        res = client.post(f"/api/candidate/evaluate?{q}")
        assert res.status_code == 400, f"Expected 400 for {q}, got {res.status_code}"


def test_api_candidate_evaluate_runs_on_approved_batch_and_preserves_champion(
    isolate_model_path: Path, tmp_path: Path
):
    """Verify policy-approved Batch 2 trains isolated candidate, runs quality gate, and preserves champion."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    import hashlib

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    champ_sha_before = hashlib.sha256(isolate_model_path.read_bytes()).hexdigest()
    isolated_cand = tmp_path / "candidate_v2.joblib"
    old_cand_env = os.environ.get("SMARTRETRAIN_CANDIDATE_PATH")
    os.environ["SMARTRETRAIN_CANDIDATE_PATH"] = str(isolated_cand)

    try:
        client.post("/api/batches/reset")
        assert client.post("/api/batches/1/predict?cost_aware=true").status_code == 200
        res_b2 = client.post("/api/batches/2/predict?cost_aware=true")
        assert res_b2.status_code == 200
        assert res_b2.json()["policy"]["action"] == "APPROVE_RETRAINING"

        res_eval = client.post("/api/candidate/evaluate?batch_id=2")
        assert res_eval.status_code == 200
        body = res_eval.json()
        assert body["success"] is True
        assert body["batch_id"] == 2
        assert body["decision"] in ("PROMOTED", "REJECTED")

        gate = body["arena"]["gate_result"]
        assert gate["champion_metrics"]["validation_rows"] == 8325
        assert gate["candidate_metrics"]["validation_rows"] == 8325
        assert gate["training_profile"]["duration_seconds"] > 0.0
        assert gate["training_cost_estimate"]["is_proxy"] is True
        assert Path(gate["candidate_path"]).is_file()

        # Champion artifact on disk MUST remain bit-for-bit identical
        assert hashlib.sha256(isolate_model_path.read_bytes()).hexdigest() == champ_sha_before

        # Status and summary endpoints reflect arena evaluation
        st = client.get("/api/candidate/status").json()
        assert st["has_evaluation"] is True
        assert st["candidate_artifact_exists"] is True
        assert st["latest_evaluation"]["batch_id"] == 2

        summary = client.get("/api/batches/summary").json()
        assert summary["batches"][1]["candidate_arena"] is not None
        assert summary["latest_candidate_evaluation"]["batch_id"] == 2

        # Reset clears arena evaluation state cleanly
        assert client.post("/api/batches/reset").status_code == 200
        st_after = client.get("/api/candidate/status").json()
        assert st_after["has_evaluation"] is False
        assert st_after["latest_evaluation"] is None
    finally:
        if old_cand_env is not None:
            os.environ["SMARTRETRAIN_CANDIDATE_PATH"] = old_cand_env
        else:
            os.environ.pop("SMARTRETRAIN_CANDIDATE_PATH", None)


# =============================================================================
# Iteration 8 — Model Registry, Promotion & Instant Rollback API Tests
# =============================================================================


def test_api_registry_status_initializes_v1_and_blocks_invalid_promote(isolate_model_path: Path):
    """Verify GET /api/registry/status auto-registers v1 and POST /api/registry/promote rejects unvalidated state."""
    _create_mock_fitted_model(isolate_model_path)
    client.post("/api/batches/reset")

    st = client.get("/api/registry/status?measure_latency=true")
    assert st.status_code == 200
    body = st.json()
    assert body["active_version"] == "v1"
    assert body["version_count"] == 1
    assert body["can_rollback"] is False
    assert body["active_deserialization_latency_ms"] >= 0.0

    # Cannot promote without an Arena run
    res_prom = client.post("/api/registry/promote")
    assert res_prom.status_code == 400
    assert "No Candidate Evaluation Arena run" in res_prom.json()["detail"]

    # Cannot rollback when only v1 exists
    res_rb = client.post("/api/registry/rollback")
    assert res_rb.status_code == 400
    assert "at least 2 registered" in res_rb.json()["detail"]


def test_api_registry_full_promote_health_alert_and_instant_rollback(
    isolate_model_path: Path, tmp_path: Path
):
    """Verify full lifecycle: promote validated v2 -> detect critical F1 < 0.50 -> instant rollback to v1."""
    from src.model_engine.quality_gate import (
        ModelBenchmarkMetrics,
        QualityGateConfig,
        QualityGateReasonKey,
        QualityGateResult,
        QualityGateStatus,
    )
    from src.api.main import PROCESSED_GATE_OBJECTS

    _create_mock_fitted_model(isolate_model_path)
    cand_path = tmp_path / "candidate_v2.joblib"
    _create_mock_fitted_model(cand_path)

    client.post("/api/batches/reset")

    # 1. Rejected candidate in arena MUST be blocked from registry promotion
    rejected_gate = QualityGateResult(
        decision=QualityGateStatus.REJECTED,
        reason_key=QualityGateReasonKey.F1_IMPROVEMENT_INSUFFICIENT,
        reason="Insufficient gain",
        champion_metrics=ModelBenchmarkMetrics(0.69, 0.67, 0.72, 1000, 0.45),
        candidate_metrics=ModelBenchmarkMetrics(0.70, 0.68, 0.72, 1000, 0.45),
        f1_delta=0.01,
        precision_delta=0.01,
        recall_delta=0.0,
        f1_gate_passed=False,
        recall_gate_passed=False,
        champion_preserved=True,
        config=QualityGateConfig(),
        candidate_path=str(cand_path),
    )
    PROCESSED_GATE_OBJECTS[1] = rejected_gate
    res_rej = client.post("/api/registry/promote?batch_id=1")
    assert res_rej.status_code == 400
    assert "Cannot promote unvalidated/rejected candidate" in res_rej.json()["detail"]

    # 2. Validated PROMOTED candidate registers as v2 and activates
    promoted_gate = QualityGateResult(
        decision=QualityGateStatus.PROMOTED,
        reason_key=QualityGateReasonKey.CANDIDATE_PROMOTED,
        reason="Candidate beat champion on both gates",
        champion_metrics=ModelBenchmarkMetrics(0.69, 0.67, 0.72, 1000, 0.45),
        candidate_metrics=ModelBenchmarkMetrics(0.78, 0.76, 0.81, 1000, 0.45),
        f1_delta=0.09,
        precision_delta=0.09,
        recall_delta=0.09,
        f1_gate_passed=True,
        recall_gate_passed=True,
        champion_preserved=False,
        config=QualityGateConfig(),
        candidate_path=str(cand_path),
        candidate_sha256=hashlib.sha256(cand_path.read_bytes()).hexdigest(),
        champion_sha256=hashlib.sha256(isolate_model_path.read_bytes()).hexdigest(),
        champion_version="v1",
    )
    PROCESSED_GATE_OBJECTS[2] = promoted_gate
    res_prom = client.post("/api/registry/promote?batch_id=2")
    assert res_prom.status_code == 200
    prom_data = res_prom.json()
    assert prom_data["promoted_version"]["version_id"] == "v2"
    assert prom_data["registry"]["active_version"] == "v2"
    assert prom_data["registry"]["can_rollback"] is True

    # 3. Post-deployment critical health check (F1=0.41 < 0.50) alerts & auto-rolls back to v1
    res_hc = client.post("/api/registry/health-check?observed_f1=0.41&auto_rollback=true")
    assert res_hc.status_code == 200
    hc_data = res_hc.json()
    assert hc_data["health_check"]["alert_triggered"] is True
    assert hc_data["health_check"]["auto_rollback_executed"] is True
    assert hc_data["health_check"]["rollback_result"]["restored_version"] == "v1"
    assert hc_data["health_check"]["rollback_result"]["rollback_recovery_ms"] >= 0.0
    assert hc_data["registry"]["active_version"] == "v1"

    # Both binaries still exist on disk
    assert isolate_model_path.is_file()
    assert cand_path.is_file()

    # Manual rollback back to v2 works cleanly too
    res_rb2 = client.post("/api/registry/rollback?target_version=v2")
    assert res_rb2.status_code == 200
    assert res_rb2.json()["registry"]["active_version"] == "v2"


# ---------------------------------------------------------------------------
# Iteration 9: Demonstration Scenarios & Cumulative Economic Savings Ledger API
# ---------------------------------------------------------------------------


def test_api_scenarios_catalog_and_error_handling(isolate_model_path: Path):
    """Verify GET /api/scenarios lists all 3 scenarios and unknown/invalid params return proper codes."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    res = client.get("/api/scenarios")
    assert res.status_code == 200
    data = res.json()
    assert [s["scenario_id"] for s in data["scenarios"]] == [
        "stable",
        "gradual_drift",
        "abrupt_shock",
    ]
    assert data["executed_count"] == 0
    assert data["cumulative_economic_ledger"]["total_batches"] == 0

    # Unknown scenario returns 404
    res_missing = client.post("/api/scenarios/unknown_scenario/run")
    assert res_missing.status_code == 404

    # Invalid negative cooldown returns 400
    res_bad = client.post("/api/scenarios/stable/run?cooldown_batches=-2")
    assert res_bad.status_code == 400


def test_api_scenarios_run_cumulative_economic_ledger_and_reset(isolate_model_path: Path):
    """Verify running scenarios populates cumulative economic savings ledger and resets cleanly."""
    if not SAMPLE_CSV_PATH.is_file() or not PRODUCTION_MODEL_PATH.is_file():
        pytest.skip("Prerequisites not found")

    _copy_fixture_with_explicit_benchmark(isolate_model_path)
    client.post("/api/batches/reset")

    # 1. Run Stable scenario -> 0 smart retrains vs 6 naive retrains (100% saved)
    res_stable = client.post("/api/scenarios/stable/run")
    assert res_stable.status_code == 200
    d_stable = res_stable.json()
    assert d_stable["success"] is True
    assert d_stable["run"]["economic_ledger"]["naive_retrains"] == 6
    assert d_stable["run"]["economic_ledger"]["smart_retrains"] == 0
    assert d_stable["run"]["economic_ledger"]["retrain_reduction_pct"] == 100.0

    # 2. Run Gradual Drift -> 1 smart retrain vs 6 naive retrains (83.33% saved)
    res_grad = client.post("/api/scenarios/gradual_drift/run")
    assert res_grad.status_code == 200
    d_grad = res_grad.json()
    assert d_grad["run"]["economic_ledger"]["smart_retrains"] == 1
    assert d_grad["run"]["economic_ledger"]["retrains_avoided"] == 5

    # 3. Cumulative economic ledger combines both runs (12 naive, 1 smart, 11 avoided)
    res_ledger = client.get("/api/scenarios/ledger")
    assert res_ledger.status_code == 200
    l_data = res_ledger.json()
    assert l_data["executed_count"] == 2
    cum = l_data["cumulative_economic_ledger"]
    assert cum["total_batches"] == 12
    assert cum["naive_retrains"] == 12
    assert cum["smart_retrains"] == 1
    assert cum["retrains_avoided"] == 11
    assert cum["compute_seconds_saved"] > 0.0
    assert cum["cost_usd_saved"] > 0.0

    # 4. Reset clears scenario cache cleanly
    client.post("/api/batches/reset")
    res_after_reset = client.get("/api/scenarios/ledger")
    assert res_after_reset.status_code == 200
    assert res_after_reset.json()["executed_count"] == 0
    assert res_after_reset.json()["cumulative_economic_ledger"]["total_batches"] == 0
