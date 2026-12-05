"""Self-contained integration tests for measured baselines and physical execution state."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api
from src.data_engine.validator import DEFAULT_FEATURE_COLUMNS
from src.model_engine.governance import ExecutionJournal, GovernanceConflict, fingerprint
from src.model_engine.registry import ModelRegistry
from src.model_engine.trainer import train_baseline_model


@pytest.fixture
def governed(tmp_path, monkeypatch):
    rows = []
    for day, dt in enumerate(pd.date_range("2024-01-01", periods=90)):
        for i in range(4):
            row = {column: 0 for column in DEFAULT_FEATURE_COLUMNS}
            row.update(dt=str(dt.date()), store_id=i, product_id=i, discount=0.5 + i * 0.1,
                       is_stockout=i % 2 if day < 60 else 1 - i % 2)
            rows.append(row)
    df = pd.DataFrame(rows)
    seed = tmp_path / "baseline.joblib"
    result = train_baseline_model(df.iloc[:240], model_output_path=seed, n_estimators=5, n_jobs=1)
    assert result.metrics["f1"] == 1.0
    csv = tmp_path / "sample.csv"
    df.to_csv(csv, index=False)
    monkeypatch.setenv("SMARTRETRAIN_MODEL_PATH", str(seed))
    monkeypatch.setenv("SMARTRETRAIN_REGISTRY_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setenv("SMARTRETRAIN_CANDIDATE_PATH", str(tmp_path / "candidate.joblib"))
    monkeypatch.setattr(api, "SAMPLE_PATH", csv)
    monkeypatch.setattr(api, "_FITTED_DRIFT_DETECTOR", None)
    api.reset_batch_simulation()
    with TestClient(api.app) as client:
        yield client, result, df
    api.reset_batch_simulation()


def _approve(client, batch=1):
    response = client.post(f"/api/batches/{batch}/predict?cost_aware=true&min_consecutive_degraded=1&min_labeled_samples=1&cooldown_batches=2")
    assert response.status_code == 200, response.text
    assert response.json()["policy"]["action"] == "APPROVE_RETRAINING", response.text
    return response.json()


def _evaluate(client, query=""):
    response = client.post("/api/candidate/evaluate?batch_id=1" + query)
    assert response.status_code == 200, response.text
    return response.json()


def _count_fits(monkeypatch):
    original = api.train_candidate_model
    calls = []
    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(api, "train_candidate_model", tracked)
    return calls


def _forget_process_caches():
    for name, value in vars(api).items():
        if name.startswith("PROCESSED_") and isinstance(value, dict):
            value.clear()
    api._FITTED_DRIFT_DETECTOR = None


def test_measured_metadata_survives_artifact_and_registry_reload(governed):
    client, result, _ = governed
    model = joblib.load(result.model_path)
    evidence = model.smartretrain_evaluation_
    assert evidence == result.evaluation_metadata
    assert evidence["metrics"] == result.metrics
    assert evidence["train_dates"][1] < evidence["validation_dates"][0]
    assert len(evidence["dataset_sha256"]) == 64
    registry = api.get_initialized_registry()
    active = ModelRegistry(registry.registry_path).get_active_version()
    assert active.metrics == result.metrics
    assert active.evaluation_metadata == evidence
    perf = _approve(client)["performance"]
    assert perf["baseline_f1"] == result.metrics["f1"]
    assert perf["delta_f1"] == pytest.approx(result.metrics["f1"] - perf["f1"])
    assert client.get("/api/model/status").json()["evaluation_metadata"] == evidence


def test_missing_metadata_does_not_fabricate_a_baseline(governed):
    client, result, _ = governed
    model = joblib.load(result.model_path)
    del model.smartretrain_evaluation_
    joblib.dump(model, result.model_path)
    response = client.post("/api/batches/1/predict")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["performance"]["f1"] is not None
    assert body["performance"]["baseline_f1"] is None
    assert body["performance"]["delta_f1"] is None
    assert body["performance"]["performance_status"] == "baseline_unavailable"
    assert body["policy"]["action"] == "WAIT"
    assert api.get_initialized_registry().get_active_version().metrics["f1"] is None


def test_legacy_registry_numbers_without_provenance_are_not_used(governed):
    client, _, _ = governed
    registry = api.get_initialized_registry()
    data = json.loads(registry.registry_path.read_text())
    data["versions"][0].pop("evaluation_metadata")
    data["versions"][0]["metrics"] = {"f1": 0.6921, "precision": 0.6679, "recall": 0.7182}
    registry.registry_path.write_text(json.dumps(data))
    assert client.post("/api/batches/1/predict").json()["performance"]["baseline_f1"] is None


def test_exact_retry_fits_once_and_returns_same_gate(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    calls = _count_fits(monkeypatch)
    first = _evaluate(client)
    second = _evaluate(client)
    assert len(calls) == 1
    assert first["already_trained"] is False
    assert second["already_trained"] is True
    assert first["execution_id"] == second["execution_id"]
    assert first["arena"] == second["arena"]
    assert second["cost_ledger"]["completed_retrains"] == 1


def test_gate_threshold_changes_reuse_training_without_rounding_key_collision(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    calls = _count_fits(monkeypatch)
    first = _evaluate(client, "&min_f1_improvement=0.03")
    second = _evaluate(client, "&min_f1_improvement=0.030000001")
    assert len(calls) == 1
    assert first["execution_id"] == second["execution_id"]
    assert first["arena"]["gate_result"]["candidate_path"] == second["arena"]["gate_result"]["candidate_path"]
    assert first["arena"]["gate_result"]["evaluation_id"] != second["arena"]["gate_result"]["evaluation_id"]
    assert second["arena"]["gate_result"]["config"]["min_f1_improvement"] == 0.030000001


def test_rejected_candidate_still_starts_cooldown_and_consumes_labels(governed):
    client, _, _ = governed
    _approve(client)
    result = _evaluate(client, "&min_f1_improvement=2")
    assert result["decision"] == "REJECTED"
    state = result["cost_ledger"]["current_state"]
    assert state["last_retrain_batch_id"] == 1
    assert state["batches_since_last_retrain"] == 0
    assert state["cumulative_new_labeled_samples"] == 0
    assert state["consecutive_degraded_batches"] == 0
    second = client.post("/api/batches/2/predict?cost_aware=true&min_consecutive_degraded=1&min_labeled_samples=1&cooldown_batches=2").json()
    assert second["policy"]["rule_key"] == "COOLDOWN_ACTIVE"
    assert second["cost_ledger"]["current_state"]["batches_since_last_retrain"] == 1
    assert second["cost_ledger"]["current_state"]["cumulative_new_labeled_samples"] == 60


def test_training_earlier_batch_cascades_later_state_without_erasing_event(governed):
    client, _, _ = governed
    _approve(client, 1)
    _approve(client, 2)
    result = _evaluate(client)
    assert api.PROCESSED_POLICY[2].rule_key.value == "COOLDOWN_ACTIVE"
    assert result["cost_ledger"]["current_state"]["last_retrain_batch_id"] == 1
    override = client.post("/api/batches/1/predict?decay_threshold=2")
    assert override.status_code == 200, override.text
    assert api.PROCESSED_POLICY[1].action.value != "APPROVE_RETRAINING"
    assert api.PROCESSED_POLICY_STATE_AFTER[1].last_retrain_batch_id == 1
    assert api.PROCESSED_POLICY_STATE_AFTER[2].batches_since_last_retrain == 1
    assert client.get("/api/cost/ledger").json()["completed_retrains"] == 1


def test_failed_fit_requires_explicit_retry_and_does_not_start_cooldown(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    original = api.train_candidate_model
    def broken(*args, **kwargs):
        raise RuntimeError("controlled fit failure")
    monkeypatch.setattr(api, "train_candidate_model", broken)
    first = client.post("/api/candidate/evaluate?batch_id=1")
    assert first.status_code == 500
    executions = client.get("/api/candidate/executions").json()["executions"]
    assert executions[0]["status"] == "FAILED"
    assert api.PROCESSED_POLICY_STATE_AFTER[1].last_retrain_batch_id is None
    monkeypatch.setattr(api, "train_candidate_model", original)
    assert client.post("/api/candidate/evaluate?batch_id=1").status_code == 409
    success = _evaluate(client, "&retry_failed=true")
    assert success["already_trained"] is False
    executions = client.get("/api/candidate/executions").json()["executions"]
    assert executions[0]["status"] == "SUCCEEDED"
    assert executions[0]["attempts"] == 2
    job = api.get_execution_journal().get(executions[0]["execution_id"])
    assert job["attempt_history"][0]["status"] == "FAILED"
    assert "controlled fit failure" in job["attempt_history"][0]["error"]


def test_gate_failure_does_not_refit_or_erase_successful_training(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    calls = _count_fits(monkeypatch)
    original = api.evaluate_candidate_quality_gate
    def broken_gate(*args, **kwargs):
        raise RuntimeError("controlled gate failure")
    monkeypatch.setattr(api, "evaluate_candidate_quality_gate", broken_gate)
    assert client.post("/api/candidate/evaluate?batch_id=1").status_code == 500
    assert client.get("/api/candidate/executions").json()["executions"][0]["status"] == "SUCCEEDED"
    assert api.PROCESSED_POLICY_STATE_AFTER[1].last_retrain_batch_id == 1
    monkeypatch.setattr(api, "evaluate_candidate_quality_gate", original)
    assert _evaluate(client)["already_trained"] is True
    assert len(calls) == 1


def test_retry_after_lost_process_caches_uses_durable_checkpoint(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    calls = _count_fits(monkeypatch)
    first = _evaluate(client)
    _forget_process_caches()
    second = _evaluate(client)
    assert first["arena"] == second["arena"]
    assert second["already_trained"] is True
    assert len(calls) == 1
    replay = client.post("/api/batches/1/predict")
    assert replay.status_code == 200, replay.text
    assert api.PROCESSED_POLICY_STATE_AFTER[1].last_retrain_batch_id == 1


def test_reset_starts_new_run_without_deleting_execution_history(governed):
    client, _, _ = governed
    _approve(client)
    first = _evaluate(client)
    journal = api.get_execution_journal()
    old_run = journal.current_run()
    client.post("/api/batches/reset")
    assert journal.current_run() != old_run
    assert journal.get(first["execution_id"])["status"] == "SUCCEEDED"
    assert client.get("/api/cost/ledger").json()["completed_retrains"] == 0
    _approve(client)
    assert _evaluate(client)["execution_id"] != first["execution_id"]


def test_changed_dataset_is_rejected_before_serving_cached_policy(governed):
    client, _, df = governed
    _approve(client)
    changed = df.copy()
    changed.loc[0, "discount"] = 0.99
    changed.to_csv(api.SAMPLE_PATH, index=False)
    assert client.post("/api/batches/1/predict").status_code == 409
    assert client.post("/api/candidate/evaluate?batch_id=1").status_code == 409


def test_concurrent_retries_fit_only_once(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    calls = _count_fits(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: _evaluate(client), range(2)))
    assert len(calls) == 1
    assert sorted(result["already_trained"] for result in results) == [False, True]


def test_reset_during_fit_keeps_result_in_original_run_only(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    journal = api.get_execution_journal()
    old_run = journal.current_run()
    original = api.train_candidate_model
    def resets_elsewhere(*args, **kwargs):
        result = original(*args, **kwargs)
        journal.reset_run()  # Simulate another process resetting while this worker fits.
        return result
    monkeypatch.setattr(api, "train_candidate_model", resets_elsewhere)
    response = client.post("/api/candidate/evaluate?batch_id=1")
    assert response.status_code == 409
    assert 1 in journal.successful_batches(old_run)
    assert journal.successful_batches(journal.current_run()) == {}
    assert not api.PROCESSED_CANDIDATE_ARENA


def test_promoted_model_uses_its_own_zero_f1_baseline_not_old_champion(governed):
    client, _, _ = governed
    _approve(client)
    result = _evaluate(client, "&min_f1_improvement=0&min_recall_floor=0")
    assert result["decision"] == "PROMOTED"
    assert result["arena"]["gate_result"]["candidate_metrics"]["f1"] == 0.0
    promotion = client.post("/api/registry/promote?batch_id=1")
    assert promotion.status_code == 200, promotion.text
    response = client.post("/api/batches/2/predict")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"]["model_version"] == "v2"
    assert body["performance"]["baseline_f1"] == 0.0
    assert body["performance"]["delta_f1"] == 0.0
    assert body["performance"]["performance_status"] == "healthy"


def test_bootstrap_endpoint_registers_evidence_and_refuses_overwrite(governed):
    client, result, _ = governed
    Path(result.model_path).unlink()  # No registered seed yet in this fixture.
    first = client.post("/api/model/train", json={"source": "sample"})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["registered_version"]["metrics"] == body["result"]["metrics"]
    assert body["registered_version"]["evaluation_metadata"] == body["result"]["evaluation_metadata"]
    assert client.post("/api/model/train", json={"source": "sample"}).status_code == 409


def test_corrupted_completed_candidate_is_not_silently_retrained(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    calls = _count_fits(monkeypatch)
    first = _evaluate(client)
    Path(first["arena"]["candidate_training"]["model_path"]).write_bytes(b"broken")
    assert client.post("/api/candidate/evaluate?batch_id=1").status_code == 500
    assert len(calls) == 1
    assert client.get("/api/cost/ledger").json()["completed_retrains"] == 1


def test_interrupted_execution_requires_operator_recovery(tmp_path):
    journal = ExecutionJournal(tmp_path / "governance.json")
    run = journal.current_run("dataset")
    key = fingerprint({"run": run, "batch": 1})
    journal.reserve(key, run, 1, {})
    with pytest.raises(GovernanceConflict, match="RUNNING"):
        journal.reserve(key, run, 1, {}, retry_failed=True)
    with journal.execution_lock(key):
        with pytest.raises(GovernanceConflict, match="already running"):
            journal.recover_interrupted(key, "worker terminated")
    journal.recover_interrupted(key, "worker terminated")
    assert journal.get(key)["status"] == "FAILED"
    journal.reserve(key, run, 1, {}, retry_failed=True)
    assert journal.get(key)["attempts"] == 2


def test_verified_legacy_evaluation_backfill_is_hash_bound_and_audited(governed):
    client, _, _ = governed
    registry = api.get_initialized_registry()
    active = registry.get_active_version()
    recorded = registry.record_verified_evaluation(
        active.version_id, active.sha256, {"f1": 0.81, "precision": 0.8, "recall": 0.82},
        ("2024-02-15", "2024-02-29"), "a" * 64, "Controlled operator-provided evaluation fixture",
    )
    assert recorded.sha256 == active.sha256
    assert recorded.baseline_f1 == 0.81
    assert registry.get_snapshot()["audit_log"][-1]["event"] == "RECORD_VERIFIED_EVALUATION"
    assert client.post("/api/batches/1/predict").json()["performance"]["baseline_f1"] == 0.81
    with pytest.raises(ValueError, match="registered artifact hash"):
        registry.record_verified_evaluation("v1", "b" * 64, recorded.metrics,
                                            ("2024-02-15", "2024-02-29"), "a" * 64, "wrong hash")


def test_changed_training_config_cannot_retrain_an_already_consumed_batch(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    calls = _count_fits(monkeypatch)
    _evaluate(client)
    monkeypatch.setattr(api.sklearn, "__version__", "changed-training-runtime")
    response = client.post("/api/candidate/evaluate?batch_id=1")
    assert response.status_code == 409, response.text
    assert len(calls) == 1


def test_post_fit_checkpoint_error_is_indeterminate_not_auto_retryable(governed, monkeypatch):
    client, _, _ = governed
    _approve(client)
    calls = _count_fits(monkeypatch)
    original = ExecutionJournal.succeed
    def broken_checkpoint(*args, **kwargs):
        raise OSError("controlled checkpoint write failure")
    monkeypatch.setattr(ExecutionJournal, "succeed", broken_checkpoint)
    assert client.post("/api/candidate/evaluate?batch_id=1").status_code == 500
    monkeypatch.setattr(ExecutionJournal, "succeed", original)
    assert client.get("/api/candidate/executions").json()["executions"][0]["status"] == "RUNNING"
    jobs = client.get("/api/candidate/executions").json()["executions"]
    checkpoint = api.get_execution_journal().get(jobs[0]["execution_id"])
    assert Path(checkpoint["context"]["candidate_output_path"]).is_file()
    assert client.post("/api/candidate/evaluate?batch_id=1&retry_failed=true").status_code == 409
    assert len(calls) == 1


def test_upload_bootstrap_persists_measured_evidence(governed):
    client, result, df = governed
    Path(result.model_path).unlink()
    response = client.post("/api/model/train-upload", files={"file": ("training.csv", df.to_csv(index=False).encode(), "text/csv")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["registered_version"]["evaluation_metadata"]["dataset_sha256"] == body["result"]["evaluation_metadata"]["dataset_sha256"]
    assert body["registered_version"]["metrics"] == body["result"]["metrics"]


def test_future_validation_labels_cannot_define_an_earlier_batch_baseline(governed):
    client, _, _ = governed
    registry = api.get_initialized_registry()
    active = registry.get_active_version()
    registry.record_verified_evaluation(
        active.version_id, active.sha256, {"f1": 0.9, "precision": 0.9, "recall": 0.9},
        ("2025-01-01", "2025-01-15"), "a" * 64, "Controlled later evaluation fixture",
    )
    response = client.post("/api/batches/1/predict")
    assert response.status_code == 200, response.text
    assert response.json()["performance"]["baseline_f1"] is None
    assert response.json()["policy"]["action"] == "WAIT"


def test_sample_bootstrap_holdout_ends_before_monitoring_begins(governed):
    client, result, df = governed
    Path(result.model_path).unlink()
    response = client.post("/api/model/train", json={"source": "sample"})
    assert response.status_code == 200, response.text
    evidence = response.json()["result"]["evaluation_metadata"]
    assert evidence["validation_dates"][1] < sorted(df.dt.unique())[60]
    assert response.json()["result"]["train_row_count"] + response.json()["result"]["val_row_count"] == 240
