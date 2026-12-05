"""Regression coverage for artifact identity and registry-backed deployment.

All estimators, datasets, registries and candidates are isolated under tmp_path;
these tests do not depend on a checked-in production model.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from src.api import main as api
from src.data_engine.validator import DEFAULT_FEATURE_COLUMNS
from src.model_engine.quality_gate import (
    QualityGateConfig,
    evaluate_candidate_quality_gate,
)
from src.model_engine.registry import ModelRegistry, RegistryError


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save_model(path: Path, constant: int) -> Path:
    X = pd.DataFrame(np.zeros((4, len(DEFAULT_FEATURE_COLUMNS))), columns=DEFAULT_FEATURE_COLUMNS)
    model = DummyClassifier(strategy="constant", constant=constant).fit(X, [0, 1, 0, 1])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


@pytest.fixture
def artifacts(tmp_path):
    seed = _save_model(tmp_path / "baseline.joblib", 0)
    candidate = _save_model(tmp_path / "candidate.joblib", 1)
    registry = ModelRegistry(tmp_path / "registry.json")
    registry.ensure_baseline_registered(seed)
    return registry, seed, candidate


def _gate(registry, candidate):
    champion, active, _ = registry.load_active_model()
    X = pd.DataFrame(np.zeros((4, len(DEFAULT_FEATURE_COLUMNS))), columns=DEFAULT_FEATURE_COLUMNS)
    return evaluate_candidate_quality_gate(
        champion, joblib.load(candidate), X, np.array([0, 1, 0, 1]),
        config=QualityGateConfig(min_f1_improvement=0.0, min_recall_floor=0.0),
        champion_path=active.artifact_path,
        candidate_path=str(candidate),
        champion_version=active.version_id,
        validation_date_range=("2023-12-01", "2023-12-15"),
    )


def test_baseline_registration_freezes_seed_bytes(artifacts):
    registry, seed, _ = artifacts
    v1 = registry.get_active_version()
    assert Path(v1.artifact_path) != seed
    assert _sha(v1.artifact_path) == v1.sha256 == _sha(seed)
    _save_model(seed, 1)
    model, record, _ = ModelRegistry(registry.registry_path).load_active_model()
    assert record.sha256 == v1.sha256
    assert model.constant == 0


def test_promoted_snapshot_survives_candidate_replacement_and_rollback(artifacts):
    registry, _, candidate = artifacts
    verdict = _gate(registry, candidate)
    assert verdict.is_promoted
    promoted = registry.promote_validated_candidate(verdict)
    assert Path(promoted.artifact_path) != candidate
    _save_model(candidate, 0)
    model, _, _ = registry.load_active_model()
    assert model.constant == 1
    registry.rollback_model("v1")
    registry.rollback_model(promoted.version_id)
    model, record, _ = ModelRegistry(registry.registry_path).load_active_model()
    assert model.constant == 1
    assert _sha(record.artifact_path) == verdict.candidate_sha256


def test_candidate_changed_after_gate_is_rejected_without_registry_mutation(artifacts):
    registry, _, candidate = artifacts
    gate = _gate(registry, candidate)
    before = registry.registry_path.read_bytes()
    _save_model(candidate, 0)
    with pytest.raises(RegistryError, match="SHA-256 mismatch"):
        registry.promote_validated_candidate(gate)
    assert registry.registry_path.read_bytes() == before


def test_override_candidate_path_cannot_bypass_gate_hash(artifacts, tmp_path):
    registry, _, candidate = artifacts
    gate = _gate(registry, candidate)
    other = _save_model(tmp_path / "other.joblib", 0)
    with pytest.raises(RegistryError, match="SHA-256 mismatch"):
        registry.promote_validated_candidate(gate, candidate_artifact_path=other)
    assert registry.get_active_version().version_id == "v1"


def test_old_verdict_is_rejected_after_another_promotion(artifacts):
    registry, _, candidate = artifacts
    first, stale = _gate(registry, candidate), _gate(registry, candidate)
    registry.promote_validated_candidate(first)
    with pytest.raises(RegistryError, match="Champion changed"):
        registry.promote_validated_candidate(stale)
    assert len(registry.list_versions()) == 2


def test_same_bytes_do_not_allow_stale_champion_version(artifacts):
    registry, seed, _ = artifacts
    gate = _gate(registry, seed)
    stale = _gate(registry, seed)
    registry.promote_validated_candidate(gate)
    with pytest.raises(RegistryError, match="Champion changed"):
        registry.promote_validated_candidate(stale)


def test_promotion_cannot_be_replayed_even_after_rollback(artifacts):
    registry, _, candidate = artifacts
    gate = _gate(registry, candidate)
    registry.promote_validated_candidate(gate)
    registry.rollback_model("v1")
    with pytest.raises(RegistryError, match="already been promoted"):
        registry.promote_validated_candidate(gate)
    assert len(registry.list_versions()) == 2


@pytest.mark.parametrize("missing", ["candidate_sha256", "champion_sha256", "champion_version"])
def test_unbound_gate_fails_closed(artifacts, missing):
    registry, _, candidate = artifacts
    gate = replace(_gate(registry, candidate), **{missing: None})
    with pytest.raises(RegistryError, match="not artifact-bound"):
        registry.promote_validated_candidate(gate)
    assert registry.get_active_version().version_id == "v1"


def test_active_corruption_is_rejected_before_deserialization(artifacts, monkeypatch):
    registry, _, _ = artifacts
    active = registry.get_active_version()
    Path(active.artifact_path).write_bytes(b"corrupted pickle")
    def must_not_deserialize(*args, **kwargs):
        pytest.fail("Hash mismatch must be checked before joblib.load")
    monkeypatch.setattr(joblib, "load", must_not_deserialize)
    with pytest.raises(RegistryError, match="SHA-256 mismatch"):
        registry.load_active_model()


def test_corrupt_rollback_target_does_not_mutate_pointer(artifacts):
    registry, _, candidate = artifacts
    v1 = registry.get_active_version()
    registry.promote_validated_candidate(_gate(registry, candidate))
    before = registry.registry_path.read_bytes()
    Path(v1.artifact_path).write_bytes(b"corrupted")
    with pytest.raises(RegistryError, match="SHA-256 mismatch"):
        registry.rollback_model("v1")
    assert registry.registry_path.read_bytes() == before


def test_concurrent_promotions_do_not_replay_or_lose_versions(artifacts):
    registry, _, candidate = artifacts
    gate = _gate(registry, candidate)
    def promote(_):
        try:
            return ModelRegistry(registry.registry_path).promote_validated_candidate(gate).version_id
        except RegistryError:
            return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(promote, range(4)))
    assert results.count("v2") == 1
    assert len(registry.list_versions()) == 2
    assert registry.get_active_version().version_id == "v2"


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    seed = _save_model(tmp_path / "baseline.joblib", 0)
    candidate = _save_model(tmp_path / "candidate.joblib", 1)
    monkeypatch.setenv("SMARTRETRAIN_MODEL_PATH", str(seed))
    monkeypatch.setenv("SMARTRETRAIN_CANDIDATE_PATH", str(tmp_path / "new_candidate.joblib"))
    monkeypatch.setenv("SMARTRETRAIN_REGISTRY_PATH", str(tmp_path / "registry.json"))
    rows = []
    for dt in pd.date_range("2024-01-01", periods=90):
        for i in range(4):
            row = {name: 0 for name in DEFAULT_FEATURE_COLUMNS}
            row.update(dt=str(dt.date()), store_id=i, product_id=i,
                       discount=0.5 + i * 0.1, is_stockout=(i % 2 if dt < pd.Timestamp("2024-03-01") else int(i == 0)))
            rows.append(row)
    df = pd.DataFrame(rows)
    csv = tmp_path / "sample.csv"
    df.to_csv(csv, index=False)
    monkeypatch.setattr(api, "SAMPLE_PATH", csv)
    monkeypatch.setattr(api, "_FITTED_DRIFT_DETECTOR", None)
    api.reset_batch_simulation()
    registry = api.get_initialized_registry()
    with TestClient(api.app) as client:
        yield client, registry, seed, candidate, df
    api.reset_batch_simulation()


def test_promotion_and_rollback_change_served_predictions_and_keep_history(deployment):
    client, registry, seed, candidate, _ = deployment
    first = client.post("/api/batches/1/predict")
    assert first.status_code == 200, first.text
    first_result = first.json()["result"]
    assert first_result["model_version"] == "v1"
    assert first_result["predicted_stockout_rate"] == 0.0
    api.PROCESSED_GATE_OBJECTS[1] = _gate(registry, candidate)
    promotion = client.post("/api/registry/promote?batch_id=1")
    assert promotion.status_code == 200, promotion.text
    # Neither the mutable seed nor candidate source is needed after registration.
    seed.unlink()
    candidate.unlink()
    status = client.get("/api/model/status").json()
    assert status["model_version"] == "v2"
    cached = client.post("/api/batches/1/predict").json()
    assert cached["already_processed"] is True
    assert cached["result"] == first_result
    second = client.post("/api/batches/2/predict")
    assert second.status_code == 200, second.text
    assert second.json()["result"]["model_version"] == "v2"
    assert second.json()["result"]["predicted_stockout_rate"] == 1.0
    assert second.json()["result"]["model_sha256"] == registry.get_active_version().sha256
    response = client.post("/api/registry/rollback?target_version=v1")
    assert response.status_code == 200, response.text
    client.post("/api/batches/reset")
    restored = client.post("/api/batches/1/predict")
    assert restored.status_code == 200, restored.text
    assert restored.json()["result"]["model_version"] == "v1"
    assert restored.json()["result"]["predicted_stockout_rate"] == 0.0


def test_inference_fails_closed_instead_of_falling_back_to_seed(deployment):
    client, registry, _, candidate, _ = deployment
    registry.promote_validated_candidate(_gate(registry, candidate))
    Path(registry.get_active_version().artifact_path).write_bytes(b"bad")
    response = client.post("/api/batches/1/predict")
    assert response.status_code == 500
    assert "SHA-256 mismatch" in response.json()["detail"]
    assert not api.PROCESSED_BATCHES


def test_candidate_arena_compares_current_champion_and_reuses_artifact_on_retry(deployment):
    client, registry, _, candidate, _ = deployment
    registry.promote_validated_candidate(_gate(registry, candidate))
    response = client.post("/api/batches/1/predict?decay_threshold=0.001")
    assert response.status_code == 200, response.text
    assert response.json()["policy"]["action"] == "APPROVE_RETRAINING"
    first = client.post("/api/candidate/evaluate?batch_id=1")
    assert first.status_code == 200, first.text
    gate1 = first.json()["arena"]["gate_result"]
    bytes1 = Path(gate1["candidate_path"]).read_bytes()
    assert gate1["champion_version"] == "v2"
    assert gate1["champion_sha256"] == registry.get_active_version().sha256
    second = client.post("/api/candidate/evaluate?batch_id=1")
    assert second.status_code == 200, second.text
    gate2 = second.json()["arena"]["gate_result"]
    assert gate1["candidate_path"] == gate2["candidate_path"]
    assert Path(gate1["candidate_path"]).read_bytes() == bytes1
    assert gate1["candidate_sha256"] == hashlib.sha256(bytes1).hexdigest()
    assert gate2["candidate_sha256"] == _sha(gate2["candidate_path"])
    assert gate1["evaluation_id"] == gate2["evaluation_id"]


def test_gate_benchmarks_persisted_bytes_not_unrelated_memory_models(artifacts):
    registry, seed, candidate = artifacts
    champion, active, _ = registry.load_active_model()
    X = pd.DataFrame(np.zeros((4, len(DEFAULT_FEATURE_COLUMNS))), columns=DEFAULT_FEATURE_COLUMNS)
    gate = evaluate_candidate_quality_gate(
        joblib.load(candidate), champion, X, [0, 1, 0, 1],
        champion_path=active.artifact_path, candidate_path=str(candidate),
        champion_version=active.version_id,
    )
    assert gate.is_promoted
    assert gate.champion_metrics.f1 == 0.0
    assert gate.candidate_metrics.f1 > 0.6
    assert gate.champion_sha256 == _sha(seed)
    assert gate.candidate_sha256 == _sha(candidate)


def test_legacy_registry_migration_preserves_original_hashes(artifacts):
    registry, seed, _ = artifacts
    legacy = registry.get_snapshot()
    data = json.loads(registry.registry_path.read_text())
    data["versions"][0]["artifact_path"] = str(seed)
    registry.registry_path.write_text(json.dumps(data))
    assert registry.migrate_legacy_artifacts() == 1
    active = registry.get_active_version()
    assert Path(active.artifact_path) != seed
    assert active.sha256 == legacy["active_record"]["sha256"]
    assert registry.migrate_legacy_artifacts() == 0


def test_legacy_registry_migration_rejects_overwritten_bytes(artifacts):
    registry, seed, _ = artifacts
    data = json.loads(registry.registry_path.read_text())
    data["versions"][0]["artifact_path"] = str(seed)
    registry.registry_path.write_text(json.dumps(data))
    before = registry.registry_path.read_bytes()
    _save_model(seed, 1)
    with pytest.raises(RegistryError, match="SHA-256 mismatch"):
        registry.migrate_legacy_artifacts()
    assert registry.registry_path.read_bytes() == before


def test_scenario_http_endpoint_uses_active_champion(deployment):
    client, registry, seed, candidate, _ = deployment
    registry.promote_validated_candidate(_gate(registry, candidate))
    seed.unlink()
    response = client.post("/api/scenarios/stable/run")
    assert response.status_code == 200, response.text
    assert response.json()["model_version"] == "v2"
    assert response.json()["model_sha256"] == registry.get_active_version().sha256
