"""PR5 regression tests: cache transactions, ownership, bounded work and publication.

Temporary models and datasets only; no ignored production seed is required.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pandas as pd
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api import main as api
from src.api.runtime import RuntimeCoordinator
from src.data_engine.validator import DEFAULT_FEATURE_COLUMNS, DataQualityError, read_dataset_csv
from src.model_engine import trainer
from src.model_engine import limits
from src.model_engine.governance import ExecutionJournal


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    rows = []
    for day, dt in enumerate(pd.date_range("2024-01-01", periods=90)):
        for i in range(4):
            row = dict.fromkeys(DEFAULT_FEATURE_COLUMNS, 0)
            row.update(dt=str(dt.date()), store_id=i, product_id=i, discount=0.5 + 0.1 * i,
                       is_stockout=i % 2 if day < 60 else 1 - i % 2)
            rows.append(row)
    df = pd.DataFrame(rows)
    seed = tmp_path / "baseline.joblib"
    trainer.train_baseline_model(df.iloc[:240], seed, n_estimators=5, n_jobs=1)
    csv = tmp_path / "sample.csv"
    df.to_csv(csv, index=False)
    monkeypatch.setenv("SMARTRETRAIN_MODEL_PATH", str(seed))
    monkeypatch.setenv("SMARTRETRAIN_REGISTRY_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setenv("SMARTRETRAIN_CANDIDATE_PATH", str(tmp_path / "candidate.joblib"))
    monkeypatch.setattr(api, "SAMPLE_PATH", csv)
    api.reset_batch_simulation()
    with TestClient(api.app, raise_server_exceptions=False) as client:
        yield client, df, csv
    api.reset_batch_simulation()


def _predict(client, batch=1):
    response = client.post(f"/api/batches/{batch}/predict?cost_aware=true&min_consecutive_degraded=1&min_labeled_samples=1")
    assert response.status_code == 200, response.text
    return response.json()


def _maps():
    return copy.deepcopy(api._cache_maps())


def test_cascade_failure_leaves_every_batch_policy_unchanged(runtime, monkeypatch):
    client, _, _ = runtime
    _predict(client, 1)
    _predict(client, 2)
    before = _maps()
    original = api.evaluate_retraining_policy
    def fail_second(*args, **kwargs):
        if kwargs.get("batch_id") == 2:
            raise RuntimeError("controlled second-batch failure")
        return original(*args, **kwargs)
    monkeypatch.setattr(api, "evaluate_retraining_policy", fail_second)
    response = client.post("/api/batches/1/predict?decay_threshold=0.4")
    assert response.status_code == 500
    assert _maps() == before


def test_failed_final_ledger_rolls_back_new_batch_and_detector(runtime, monkeypatch):
    client, _, _ = runtime
    before = _maps()
    old_detector = api._FITTED_DRIFT_DETECTOR
    def fail(*args, **kwargs):
        raise RuntimeError("controlled final response failure")
    monkeypatch.setattr(api, "build_cost_ledger_summary", fail)
    response = client.post("/api/batches/1/predict")
    assert response.status_code == 500
    assert _maps() == before
    assert api._FITTED_DRIFT_DETECTOR is old_detector


def test_nonfinite_response_rolls_back_before_fastapi_serializes(runtime, monkeypatch):
    client, _, _ = runtime
    before = _maps()
    monkeypatch.setattr(api, "build_cost_ledger_summary", lambda *args, **kwargs: {"cost": float("nan")})
    response = client.post("/api/batches/1/predict")
    assert response.status_code == 500
    assert _maps() == before


def test_returned_cache_maps_are_detached(runtime):
    client, _, _ = runtime
    _predict(client)
    # Route calls and direct callers must not receive aliases into global state.
    api.PROCESSED_CANDIDATE_ARENA[1] = {"candidate_training": {"model_path": "/missing"}, "nested": {"value": 1}}
    response = api.get_candidate_status()
    response["evaluations_by_batch"][1]["nested"]["value"] = 99
    assert api.PROCESSED_CANDIDATE_ARENA[1]["nested"]["value"] == 1


def test_reset_failure_does_not_clear_any_cache(runtime, monkeypatch):
    client, _, _ = runtime
    _predict(client)
    before = _maps()
    def fail(self):
        raise OSError("controlled journal publication failure")
    with monkeypatch.context() as patch:
        patch.setattr(ExecutionJournal, "reset_run", fail)
        response = client.post("/api/batches/reset")
    assert response.status_code == 500
    assert _maps() == before


def test_external_run_change_cannot_expose_previous_run_cache(runtime):
    client, _, _ = runtime
    _predict(client)
    api.get_execution_journal().reset_run()
    response = client.get("/api/batches/summary")
    assert response.status_code == 200, response.text
    assert response.json()["processed_count"] == 0
    assert api.PROCESSED_BATCHES == {}


def test_dataset_replacement_is_rejected_by_summary_and_prediction(runtime):
    client, df, csv = runtime
    _predict(client)
    before = _maps()
    changed = df.copy()
    changed.loc[0, "discount"] = 0.7
    changed.to_csv(csv, index=False)
    for method, path in [(client.get, "/api/batches/summary"), (client.post, "/api/batches/2/predict")]:
        response = method(path)
        assert response.status_code == 409, response.text
    assert _maps() == before
    client.post("/api/batches/reset")
    assert client.post("/api/batches/1/predict").status_code == 200


def test_busy_runtime_is_bounded_and_health_stays_available(runtime):
    client, _, _ = runtime
    entered, release = threading.Event(), threading.Event()
    def hold():
        with api._GOVERNANCE_LOCK:
            entered.set()
            assert release.wait(10)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(hold)
        assert entered.wait(5)
        try:
            response = client.get("/api/cost/ledger")
            assert response.status_code == 503
            assert response.headers["retry-after"] == "2"
            assert client.get("/api/health").status_code == 200
        finally:
            release.set()
        future.result(timeout=5)


def test_scenario_cache_publication_failure_is_rolled_back(runtime, monkeypatch):
    client, _, _ = runtime
    # Use a real synthetic-data scenario; only fail the aggregate response step.
    original = api.aggregate_economic_ledgers
    def fail_nonempty(runs):
        if runs:
            raise RuntimeError("controlled scenario response failure")
        return original(runs)
    monkeypatch.setattr(api, "aggregate_economic_ledgers", fail_nonempty)
    response = client.post("/api/scenarios/stable/run")
    assert response.status_code == 500, response.text
    assert api.SCENARIO_RUN_CACHE == {}


def _owner_probe(path):
    source = """
import sys
from src.api.runtime import RuntimeCoordinator, RuntimeBusyError
owner = RuntimeCoordinator()
try:
    owner.ensure_owner(sys.argv[1])
except RuntimeBusyError:
    print('BUSY')
else:
    print('ACQUIRED')
finally:
    owner.close()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    completed = subprocess.run([sys.executable, "-c", source, str(path)], capture_output=True, text=True, env=env, timeout=30)
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


def test_second_process_cannot_own_same_registry_and_shutdown_releases_lease(tmp_path):
    owner = RuntimeCoordinator()
    path = tmp_path / "registry.json"
    owner.ensure_owner(path)
    try:
        assert _owner_probe(path) == "BUSY"
        assert _owner_probe(tmp_path / "other.json") == "ACQUIRED"
    finally:
        owner.close()
    assert _owner_probe(path) == "ACQUIRED"


def test_api_second_owner_gets_503_not_an_independent_cache(runtime):
    client, _, _ = runtime
    path = api.get_configured_registry_path()
    assert _owner_probe(path) == "BUSY"
    # The OS lease, not an advisory worker-count environment variable, is checked.
    source = """
from fastapi.testclient import TestClient
from src.api.main import app
with TestClient(app) as client:
    response = client.get('/api/cost/ledger')
    assert response.status_code == 503, response.text
    assert client.get('/api/health').status_code == 200
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("field,value,match", [
    ("max_rows", 2, "row limit"),
    ("max_features", 2, "feature limit"),
    ("max_dataframe_bytes", 2, "byte limit"),
])
def test_training_budget_rejects_before_fit_or_publication(runtime, tmp_path, monkeypatch, field, value, match):
    _, df, _ = runtime
    with monkeypatch.context() as patch:
        patch.setattr(limits, "TRAINING_LIMITS", replace(limits.TRAINING_LIMITS, **{field: value}))
        patch.setattr(trainer.RandomForestClassifier, "fit", lambda *a, **k: pytest.fail("budget must reject before fitting"))
        output = tmp_path / "never-written.joblib"
        with pytest.raises(trainer.ModelTrainingError, match=match):
            trainer.train_baseline_model(df, output, n_estimators=1)
        assert not output.exists()


@pytest.mark.parametrize("estimators,jobs", [(0, 1), (201, 1), (True, 1), (1, 0), (1, 3), (1, True), (1, -2)])
def test_estimator_parallelism_and_tree_count_are_bounded(runtime, tmp_path, estimators, jobs):
    _, df, _ = runtime
    with pytest.raises(trainer.ModelTrainingError):
        trainer.train_baseline_model(df, tmp_path / "absent.joblib", n_estimators=estimators, n_jobs=jobs)
    assert not (tmp_path / "absent.joblib").exists()


def test_all_cpu_sentinel_resolves_to_bounded_estimator_and_evidence(runtime, tmp_path):
    _, df, _ = runtime
    result = trainer.train_baseline_model(df, tmp_path / "bounded.joblib", n_estimators=2, n_jobs=-1)
    assert result.model.n_jobs == limits.TRAINING_LIMITS.max_jobs
    assert result.model.max_depth == limits.TRAINING_LIMITS.max_depth
    assert result.model.max_leaf_nodes == limits.TRAINING_LIMITS.max_leaf_nodes
    config = result.evaluation_metadata["training_config"]
    assert config["n_jobs"] == 2
    assert config["limits"] == limits.TRAINING_LIMITS.to_dict()


def test_training_capacity_rejects_overlap_and_is_released_after_failure(runtime, tmp_path, monkeypatch):
    _, df, _ = runtime
    entered, release = threading.Event(), threading.Event()
    def blocked_fit(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        raise RuntimeError("controlled fit failure")
    with monkeypatch.context() as patch:
        patch.setattr(trainer.RandomForestClassifier, "fit", blocked_fit)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(trainer.train_baseline_model, df, tmp_path / "first.joblib", n_estimators=1)
            assert entered.wait(5)
            try:
                with pytest.raises(limits.TrainingCapacityError):
                    trainer.train_baseline_model(df, tmp_path / "second.joblib", n_estimators=1)
            finally:
                release.set()
            with pytest.raises(RuntimeError, match="controlled fit failure"):
                future.result(timeout=5)
    assert not (tmp_path / "first.joblib").exists()
    assert not (tmp_path / "second.joblib").exists()
    trainer.train_baseline_model(df, tmp_path / "after.joblib", n_estimators=1)
    assert (tmp_path / "after.joblib").exists()


def test_fit_failure_and_dump_failure_do_not_replace_baseline_bytes(runtime, tmp_path, monkeypatch):
    _, df, _ = runtime
    output = tmp_path / "existing.joblib"
    original = b"previous-complete-artifact"
    output.write_bytes(original)
    def failed_dump(model, stream, *args, **kwargs):
        stream.write(b"partial-invalid-artifact")
        raise OSError("controlled disk failure")
    with monkeypatch.context() as patch:
        patch.setattr(trainer.joblib, "dump", failed_dump)
        with pytest.raises(OSError, match="controlled disk failure"):
            trainer.train_baseline_model(df, output, n_estimators=1)
    assert output.read_bytes() == original
    assert not list(tmp_path.glob(".existing.joblib.*.tmp"))


def test_training_slot_rejects_another_process(runtime, tmp_path):
    _, df, _ = runtime
    source = """
from src.model_engine.limits import training_slot, TrainingCapacityError
try:
    with training_slot():
        raise AssertionError('must not acquire')
except TrainingCapacityError:
    print('BUSY')
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    with limits.training_slot():
        result = subprocess.run([sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "BUSY"


def test_csv_reads_and_parses_are_bounded(monkeypatch):
    from src.data_engine import validator
    class RecordingStream(io.BytesIO):
        requested = None
        def read(self, n=-1):
            self.requested = n
            assert n != -1, "unbounded read"
            return super().read(n)
    monkeypatch.setattr(validator, "MAX_CSV_BYTES", 8)
    stream = RecordingStream(b"x\n" + b"1\n" * 20)
    with pytest.raises(DataQualityError, match="byte limit"):
        read_dataset_csv(stream)
    assert stream.requested == 9
    monkeypatch.setattr(validator, "MAX_CSV_BYTES", 1024)
    monkeypatch.setattr(validator, "MAX_DATA_ROWS", 2)
    with pytest.raises(DataQualityError, match="row limit"):
        read_dataset_csv(io.BytesIO(b"x\n1\n2\n3\n"))


def test_api_upload_byte_limit_is_400_before_training(runtime, monkeypatch):
    client, _, _ = runtime
    from src.data_engine import validator
    monkeypatch.setattr(validator, "MAX_CSV_BYTES", 8)
    response = client.post("/api/dataset/validate", files={"file": ("big.csv", b"dt,store_id\n" * 10, "text/csv")})
    assert response.status_code == 400
    assert "byte limit" in response.json()["detail"]


def test_readonly_journal_queries_do_not_republish(runtime, monkeypatch):
    _, _, _ = runtime
    from src.model_engine import governance
    journal = api.get_execution_journal()
    run = journal.current_run()
    def fail(*args, **kwargs):
        pytest.fail("read-only journal query must not write")
    with monkeypatch.context() as patch:
        patch.setattr(governance, "_atomic_write_json", fail)
        assert journal.current_run() == run
        assert journal.successful_batches(run) == {}
        assert journal.list_executions(run) == []



def test_api_training_capacity_error_is_503_and_does_not_publish(runtime, monkeypatch):
    client, _, _ = runtime
    seed = api.get_configured_model_path()
    seed.unlink()  # No champion registered yet; this is a bootstrap request.
    with limits.training_slot():
        response = client.post("/api/model/train", json={"source": "sample"})
    assert response.status_code == 503, response.text
    assert response.headers["retry-after"] == "2"
    assert not seed.exists()
    assert api.get_initialized_registry().get_active_version() is None


def test_reset_waits_for_prediction_transaction_then_clears_all_state(runtime, monkeypatch):
    client, _, _ = runtime
    entered, release = threading.Event(), threading.Event()
    original = api.score_batch
    def pause(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(api, "score_batch", pause)
    old_run = api.get_execution_journal().current_run()
    with ThreadPoolExecutor(max_workers=2) as pool:
        prediction = pool.submit(client.post, "/api/batches/1/predict")
        assert entered.wait(5)
        reset = pool.submit(client.post, "/api/batches/reset")
        release.set()
        assert prediction.result(timeout=10).status_code == 200
        assert reset.result(timeout=10).status_code == 200
    assert api.get_execution_journal().current_run() != old_run
    assert all(not cache for cache in api._cache_maps().values())


def test_registry_mutations_share_the_prediction_lock(runtime, monkeypatch):
    client, _, _ = runtime
    entered, release, mutation = threading.Event(), threading.Event(), threading.Event()
    original = api.score_batch
    def pause(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    # An existing registry mutation must not run while inference uses its active
    # model/provenance snapshot, even though the registry has its own file lock.
    original_rollback = api.ModelRegistry.rollback_model
    def tracked(*args, **kwargs):
        mutation.set()
        return original_rollback(*args, **kwargs)
    monkeypatch.setattr(api, "score_batch", pause)
    monkeypatch.setattr(api.ModelRegistry, "rollback_model", tracked)
    with ThreadPoolExecutor(max_workers=2) as pool:
        prediction = pool.submit(client.post, "/api/batches/1/predict")
        assert entered.wait(5)
        rollback = pool.submit(client.post, "/api/registry/rollback")
        assert not mutation.wait(0.1)
        release.set()
        assert prediction.result(timeout=10).status_code == 200
        # No previous champion exists; validation error after lock acquisition.
        assert rollback.result(timeout=10).status_code == 400
    assert mutation.is_set()



def test_scenario_run_binds_dataset_before_any_prediction(runtime):
    client, df, csv = runtime
    response = client.post("/api/scenarios/stable/run")
    assert response.status_code == 200, response.text
    changed = df.copy()
    changed.loc[0, "discount"] = 0.7
    changed.to_csv(csv, index=False)
    for path in ("/api/scenarios/stable/run", "/api/batches/1/predict"):
        response = client.post(path)
        assert response.status_code == 409, response.text
    assert list(api.SCENARIO_RUN_CACHE) == ["stable"]
