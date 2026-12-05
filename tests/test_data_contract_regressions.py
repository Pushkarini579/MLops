"""PR4: strict value contracts and consistent conservative incomplete-label handling.

All API/model fixtures are synthetic and isolated; no ignored seed model is needed.
"""

import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from src.api import main as api
from src.data_engine.batch_generator import (
    BatchGenerationError, BatchMetadata, BatchSlice, count_labeled_samples,
    generate_chronological_batches,
)
from src.data_engine.temporal import (
    TemporalValidationError, check_temporal_leakage, verify_chronological_order,
)
from src.data_engine.validator import (
    DEFAULT_FEATURE_COLUMNS, DataQualityError, SchemaValidationError,
    read_dataset_csv, validate_dataset,
)
from src.model_engine.evaluator import ModelEvaluationError, score_batch
from src.model_engine.trainer import train_baseline_model
from src.monitoring.performance import PerformanceEvaluationError, evaluate_batch_performance


@pytest.fixture
def retail():
    rows = []
    for day in pd.date_range("2024-01-01", periods=90):
        for i in range(2):
            row = dict.fromkeys(DEFAULT_FEATURE_COLUMNS, 0)
            row.update(dt=str(day.date()), store_id=i, product_id=i, discount=0.8, is_stockout=i)
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("column", [name for name in DEFAULT_FEATURE_COLUMNS if name.endswith("_id")])
@pytest.mark.parametrize("value", [0.5, np.inf, -np.inf, "1", True, 1 + 2j])
def test_ids_reject_noninteger_nonfinite_and_coerced_values(retail, column, value):
    df = retail.astype({column: object})
    df.loc[0, column] = value
    original = df.copy(deep=True)
    with pytest.raises(DataQualityError, match=column):
        validate_dataset(df)
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("column", ["discount", "holiday_flag", "activity_flag", "is_stockout"])
@pytest.mark.parametrize("value", [np.inf, -np.inf, "1", True, np.bool_(False), 1 + 0j])
def test_feature_and_label_numeric_contracts(retail, column, value):
    df = retail.astype({column: object})
    df.loc[0, column] = value
    with pytest.raises(DataQualityError):
        validate_dataset(df)


@pytest.mark.parametrize("value", ["2023-02-29", "2024-02-30", "2024-04-31", "2024-00-01", "2024-01-01\n", "２０２４-01-01"])
def test_impossible_or_noncanonical_dates_fail_every_boundary(retail, value):
    df = retail.iloc[:2].copy()
    df["dt"] = value
    with pytest.raises(DataQualityError, match="date"):
        validate_dataset(df)
    with pytest.raises(TemporalValidationError):
        verify_chronological_order(df)
    with pytest.raises(TemporalValidationError):
        check_temporal_leakage(df, pd.DataFrame({"dt": ["2025-01-01"]}))


@pytest.mark.parametrize("values", [[0, 1], [pd.Timestamp("2024-01-01"), 1],
    [pd.Timestamp("2024-01-01"), "2024-01-02"],
    [pd.Timestamp("2024-01-01T12:00")], [pd.Timestamp("2024-01-01", tz="UTC")]])
def test_temporal_does_not_infer_epochs_or_depend_on_first_row(values):
    df = pd.DataFrame({"dt": pd.Series(values, dtype=object)})
    for frame in (df, df.iloc[::-1]):
        with pytest.raises(TemporalValidationError):
            verify_chronological_order(frame)
        with pytest.raises(TemporalValidationError):
            check_temporal_leakage(frame, pd.DataFrame({"dt": ["2025-01-01"]}))


def test_leap_day_midnight_datetime_and_integer_valued_float_ids(retail):
    retail.loc[0:1, "dt"] = "2024-01-01"
    retail["store_id"] = retail.store_id.astype(float)
    validate_dataset(retail)
    verify_chronological_order(pd.DataFrame({"dt": ["2024-02-29"]}))
    datetime_frame = retail.assign(dt=pd.to_datetime(retail.dt))
    original = datetime_frame.copy(deep=True)
    reference, batches = generate_chronological_batches(datetime_frame)
    assert batches[0].metadata.start_date == "2024-03-01"
    assert len(reference) + sum(len(batch.df) for batch in batches) == len(retail)
    pd.testing.assert_frame_equal(datetime_frame, original)


def test_duplicate_columns_are_rejected_before_column_access(retail):
    df = pd.concat([retail, retail[["dt"]]], axis=1)
    with pytest.raises(SchemaValidationError, match="Duplicate column"):
        validate_dataset(df)
    with pytest.raises(BatchGenerationError, match="Duplicate column"):
        generate_chronological_batches(df)
    with pytest.raises(TemporalValidationError, match="Duplicate column"):
        verify_chronological_order(df)
    with pytest.raises(TemporalValidationError, match="Duplicate column"):
        check_temporal_leakage(df, retail)


@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf", b"\n"])
def test_duplicate_csv_headers_are_not_silently_renamed(prefix):
    with pytest.raises(SchemaValidationError, match="Duplicate column"):
        read_dataset_csv(io.BytesIO(prefix + b'"dt",store_id,store_id\n2024-01-01,1,2\n'))


@pytest.mark.parametrize("missing", ["absent", "all", "partial"])
def test_monitoring_optin_preserves_rows_but_training_remains_strict(retail, tmp_path, missing):
    if missing == "absent":
        df = retail.drop(columns="is_stockout")
    else:
        df = retail.copy()
        df.loc[df.index if missing == "all" else [125], "is_stockout"] = np.nan
    original = df.copy(deep=True)
    validate_dataset(df, allow_missing_labels=True)
    with pytest.raises((SchemaValidationError, DataQualityError)):
        train_baseline_model(df, tmp_path / "never-written.joblib", n_estimators=1)
    assert not (tmp_path / "never-written.joblib").exists()
    reference, batches = generate_chronological_batches(df)
    assert len(reference) + sum(len(batch.df) for batch in batches) == len(df)
    assert (batches[0].y is None) == (missing == "absent")
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("verify", [True, False])
def test_bad_calendar_dates_fail_even_when_order_check_disabled(retail, verify):
    retail.loc[0, "dt"] = "2024-02-30"
    with pytest.raises(BatchGenerationError, match="calendar"):
        generate_chronological_batches(retail, verify_order=verify)


@pytest.mark.parametrize("value", [2, "1", True, np.inf, 0.2])
def test_bad_observed_labels_never_become_unlabeled_or_count_toward_training(retail, value):
    labels = pd.Series([None, value], dtype=object)
    with pytest.raises(BatchGenerationError):
        count_labeled_samples(labels)
    with pytest.raises(PerformanceEvaluationError):
        evaluate_batch_performance(labels, [0, 1])
    retail["is_stockout"] = retail.is_stockout.astype(object)
    retail.loc[0, "is_stockout"] = value
    with pytest.raises(DataQualityError):
        validate_dataset(retail, allow_missing_labels=True)
    with pytest.raises(BatchGenerationError):
        generate_chronological_batches(retail)


@pytest.mark.parametrize("labels", [None, [], [None, None, None], [0, None, 1]])
def test_evaluator_and_monitoring_share_missing_label_semantics(labels):
    class Predictor:
        def predict(self, X):
            return [0, 1, 1]  # lists are valid estimator outputs too
    X = pd.DataFrame({"f": [1, 2, 3]})
    batch = BatchSlice(BatchMetadata(1, "2024-01-01", "2024-01-01", 3, 1), X, X, labels)
    score = score_batch(Predictor(), batch)
    perf = evaluate_batch_performance(labels, [0, 1, 1], baseline_f1=0.9)
    expected_count = 2 if labels == [0, None, 1] else 0
    for result in (score, perf):
        assert result.labels_available is False
        assert result.labeled_count == expected_count
        assert result.total_count == 3
        assert result.label_coverage == expected_count / 3
        json.dumps(result.to_dict(), allow_nan=False)
    assert score.metrics == {"f1": None, "precision": None, "recall": None}
    assert score.predictions_summary["true_stockout_count"] is None
    assert perf.f1 is None and perf.delta_f1 is None
    updated = api.resolve_performance_with_decay_threshold(perf, 0.3)
    assert updated.label_coverage == perf.label_coverage
    assert updated.labeled_count == perf.labeled_count


@pytest.mark.parametrize("labels", [[None], [0], [[0], [1], [0]], [0, True, 1]])
def test_evaluator_and_monitoring_reject_misaligned_or_malformed_labels(labels):
    class Predictor:
        def predict(self, X):
            return np.array([0, 1, 0])
    X = pd.DataFrame({"f": [1, 2, 3]})
    batch = BatchSlice(BatchMetadata(1, "2024-01-01", "2024-01-01", 3, 1), X, X, labels)
    with pytest.raises(PerformanceEvaluationError):
        evaluate_batch_performance(labels, [0, 1, 0])
    with pytest.raises(ModelEvaluationError):
        score_batch(Predictor(), batch)


@pytest.mark.parametrize("predictions", [[True, False], ["0", "1"], [0, np.inf], [0, np.nan], [[0], [1]], [0, 0.2]])
def test_predictions_are_noncoercing_binary_vectors(predictions):
    with pytest.raises(PerformanceEvaluationError):
        evaluate_batch_performance(None, predictions)


@pytest.fixture
def client_data(retail, tmp_path, monkeypatch):
    csv = tmp_path / "sample.csv"
    retail.to_csv(csv, index=False)
    seed = tmp_path / "baseline.joblib"
    model = DummyClassifier(strategy="constant", constant=0).fit(retail[DEFAULT_FEATURE_COLUMNS], retail.is_stockout)
    joblib.dump(model, seed)
    monkeypatch.setenv("SMARTRETRAIN_MODEL_PATH", str(seed))
    monkeypatch.setenv("SMARTRETRAIN_REGISTRY_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setenv("SMARTRETRAIN_CANDIDATE_PATH", str(tmp_path / "candidate.joblib"))
    monkeypatch.setattr(api, "SAMPLE_PATH", csv)
    monkeypatch.setattr(api, "_FITTED_DRIFT_DETECTOR", None)
    api.reset_batch_simulation()
    with TestClient(api.app) as client:
        yield client, csv, retail
    api.reset_batch_simulation()


@pytest.mark.parametrize("missing", ["absent", "all", "partial"])
def test_api_incomplete_labels_produce_predictions_wait_and_no_training(client_data, missing, monkeypatch):
    client, csv, df = client_data
    if missing == "absent":
        df = df.drop(columns="is_stockout")
    else:
        df = df.copy()
        df.loc[df.index if missing == "all" else [125], "is_stockout"] = np.nan
    df.to_csv(csv, index=False)
    def forbidden(*args, **kwargs):
        pytest.fail("Incomplete labels must not authorize fitting")
    monkeypatch.setattr(api, "train_candidate_model", forbidden)
    summary = client.get("/api/batches/summary")
    assert summary.status_code == 200, summary.text
    response = client.post("/api/batches/1/predict?cost_aware=true&min_consecutive_degraded=1&min_labeled_samples=1")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["policy"]["action"] == "WAIT"
    assert body["result"]["metrics"]["f1"] is None
    assert body["performance"]["labels_available"] is False
    assert body["performance"]["labeled_count"] == (29 if missing == "partial" else 0)
    assert body["performance"]["label_coverage"] == body["result"]["label_coverage"]
    json.dumps(body, allow_nan=False)
    retry = client.post("/api/batches/1/predict?decay_threshold=0.3")
    assert retry.status_code == 200, retry.text
    assert retry.json()["performance"]["label_coverage"] == body["performance"]["label_coverage"]
    denied = client.post("/api/candidate/evaluate?batch_id=1")
    assert denied.status_code == 400, denied.text
    assert not list(csv.parent.glob("candidates/*/*.joblib"))


@pytest.mark.parametrize("column,value", [("dt", "2024-02-30"), ("store_id", 0.5), ("discount", np.inf), ("is_stockout", 2)])
def test_api_invalid_data_is_400_not_500_and_does_not_publish_results(client_data, column, value):
    client, csv, df = client_data
    df = df.astype({column: object})
    df.loc[125, column] = value
    df.to_csv(csv, index=False)
    response = client.post("/api/dataset/validate", files={"file": ("bad.csv", csv.read_bytes(), "text/csv")})
    assert response.status_code == 400, response.text
    response = client.post("/api/batches/1/predict")
    assert response.status_code == 400, response.text
    assert api.PROCESSED_BATCHES == {}


def test_api_duplicate_csv_header_is_400(client_data):
    client, csv, df = client_data
    data = df.to_csv(index=False).replace("store_id,product_id", "store_id,store_id", 1)
    response = client.post("/api/dataset/validate", files={"file": ("bad.csv", data, "text/csv")})
    assert response.status_code == 400
    assert "Duplicate column" in response.json()["detail"]


@pytest.mark.parametrize("missing", ["absent", "partial"])
def test_api_train_upload_rejects_incomplete_labels_before_fit(client_data, missing, monkeypatch):
    client, csv, df = client_data
    # Remove bootstrap seed before the first registry resolution.
    from pathlib import Path
    Path(api.get_configured_model_path()).unlink()
    if missing == "absent":
        df = df.drop(columns="is_stockout")
    else:
        df = df.copy()
        df.loc[0, "is_stockout"] = np.nan
    def forbidden(*args, **kwargs):
        pytest.fail("Training must validate labels before estimator.fit")
    monkeypatch.setattr("sklearn.ensemble.RandomForestClassifier.fit", forbidden)
    response = client.post("/api/model/train-upload", files={"file": ("incomplete.csv", df.to_csv(index=False), "text/csv")})
    assert response.status_code == 400, response.text
    assert api.get_initialized_registry().get_active_version() is None


def test_api_bootstrap_bad_dates_are_client_errors(client_data):
    client, csv, df = client_data
    from pathlib import Path
    Path(api.get_configured_model_path()).unlink()
    df.loc[0, "dt"] = "2024-02-30"
    df.to_csv(csv, index=False)
    response = client.post("/api/model/train", json={"source": "sample"})
    assert response.status_code == 400, response.text
    assert api.get_initialized_registry().get_active_version() is None


def test_score_batch_does_not_emit_nonfinite_probabilities():
    class Predictor:
        classes_ = [0, 1]
        def predict(self, X):
            return [0, 1]
        def predict_proba(self, X):
            return np.array([[0, np.nan], [0, np.inf]])
    X = pd.DataFrame({"f": [1, 2]})
    batch = BatchSlice(BatchMetadata(1, "2024-01-01", "2024-01-01", 2, 1), X, X, [0, 1])
    result = score_batch(Predictor(), batch)
    assert result.predictions_summary["mean_positive_probability"] is None
    assert result.labeled_count == result.total_count == 2
    assert result.label_coverage == 1.0
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("feature", ["dt", "is_stockout"])
def test_batch_features_cannot_leak_dates_or_target(retail, feature):
    with pytest.raises(BatchGenerationError, match="exclude date and target"):
        generate_chronological_batches(retail, feature_cols=DEFAULT_FEATURE_COLUMNS + [feature])


def test_null_dates_never_disappear_with_order_check_disabled(retail):
    retail.loc[0, "dt"] = None
    with pytest.raises(BatchGenerationError, match="null or missing"):
        generate_chronological_batches(retail, verify_order=False)
