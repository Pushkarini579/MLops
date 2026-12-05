"""Automated unit tests for SmartRetrain Model Registry & Instant Rollback (Iteration 8).

Verifies:
1. Baseline v1 initialization and JSON persistence across independent ModelRegistry instances.
2. Unvalidated or REJECTED candidates cannot be promoted as active champion.
3. PROMOTED candidates register as v2 and atomically update the active pointer without deleting v1 binary.
4. rollback_model() reverts active pointer back to v1, verifies deserialization, measures latencies (ms),
   and preserves both v1 and v2 binaries on disk.
5. Post-deployment health check passes for F1 >= 0.50, alerts on F1 < 0.50, and auto-rolls back when requested.
6. Corrupted or missing target binaries abort rollback cleanly without mutating active pointer.
"""

import json
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.model_engine.quality_gate import (
    ModelBenchmarkMetrics,
    QualityGateConfig,
    QualityGateReasonKey,
    QualityGateResult,
    QualityGateStatus,
)
from src.model_engine.registry import (
    DEFAULT_CRITICAL_F1_FLOOR,
    ModelRegistry,
    ModelVersionStatus,
    RegistryError,
    rollback_model,
)


def _save_tiny_rf(path: Path, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, 4))
    y = np.array([0, 1] * 20)
    clf = RandomForestClassifier(n_estimators=5, random_state=seed)
    clf.fit(X, y)
    joblib.dump(clf, path)
    return path


def _make_gate_result(decision: QualityGateStatus, candidate_path: Path) -> QualityGateResult:
    is_prom = decision == QualityGateStatus.PROMOTED
    return QualityGateResult(
        decision=decision,
        reason_key=(
            QualityGateReasonKey.CANDIDATE_PROMOTED
            if is_prom
            else QualityGateReasonKey.F1_IMPROVEMENT_INSUFFICIENT
        ),
        reason="Test gate verdict",
        champion_metrics=ModelBenchmarkMetrics(0.69, 0.67, 0.72, 1000, 0.45),
        candidate_metrics=ModelBenchmarkMetrics(0.78 if is_prom else 0.70, 0.76, 0.80 if is_prom else 0.70, 1000, 0.45),
        f1_delta=0.09 if is_prom else 0.01,
        precision_delta=0.09,
        recall_delta=0.08 if is_prom else -0.02,
        f1_gate_passed=is_prom,
        recall_gate_passed=is_prom,
        champion_preserved=not is_prom,
        config=QualityGateConfig(),
        candidate_path=str(candidate_path),
        candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        champion_sha256=hashlib.sha256((candidate_path.parent / "model_v1.joblib").read_bytes()).hexdigest(),
        champion_version="v1",
    )


class TestModelRegistryPersistenceAndPromotion:
    def test_baseline_registration_persists_across_restarts(self, tmp_path: Path):
        v1_bin = _save_tiny_rf(tmp_path / "model_v1.joblib", seed=1)
        reg_file = tmp_path / "registry.json"

        reg = ModelRegistry(reg_file)
        v1 = reg.ensure_baseline_registered(baseline_artifact_path=v1_bin)
        assert v1.version_id == "v1"
        assert v1.status == ModelVersionStatus.ACTIVE_CHAMPION
        assert reg_file.is_file()

        # Reload in fresh instance simulating app restart
        reg_reloaded = ModelRegistry(reg_file)
        active = reg_reloaded.get_active_version()
        assert active is not None
        assert active.version_id == "v1"
        assert active.sha256 == v1.sha256

        model, rec, deser_ms = reg_reloaded.load_active_model()
        assert hasattr(model, "predict")
        assert rec.version_id == "v1"
        assert deser_ms >= 0.0

    def test_unvalidated_or_rejected_candidate_cannot_be_promoted(self, tmp_path: Path):
        v1_bin = _save_tiny_rf(tmp_path / "model_v1.joblib", seed=1)
        v2_bin = _save_tiny_rf(tmp_path / "candidate_v2.joblib", seed=2)
        reg = ModelRegistry(tmp_path / "registry.json")
        reg.ensure_baseline_registered(baseline_artifact_path=v1_bin)

        rejected_gate = _make_gate_result(QualityGateStatus.REJECTED, v2_bin)
        with pytest.raises(RegistryError, match="Cannot promote unvalidated/rejected candidate"):
            reg.promote_validated_candidate(rejected_gate)

        with pytest.raises(RegistryError):
            reg.promote_validated_candidate(None)  # type: ignore[arg-type]

        # Active champion must remain v1
        assert reg.get_active_version().version_id == "v1"
        assert len(reg.list_versions()) == 1

    def test_valid_promotion_switches_pointer_and_preserves_prior_binary(self, tmp_path: Path):
        v1_bin = _save_tiny_rf(tmp_path / "model_v1.joblib", seed=1)
        v2_bin = _save_tiny_rf(tmp_path / "candidate_v2.joblib", seed=2)
        reg = ModelRegistry(tmp_path / "registry.json")
        reg.ensure_baseline_registered(baseline_artifact_path=v1_bin)

        promoted_gate = _make_gate_result(QualityGateStatus.PROMOTED, v2_bin)
        v2 = reg.promote_validated_candidate(promoted_gate)

        assert v2.version_id == "v2"
        assert v2.parent_version == "v1"
        assert v2.status == ModelVersionStatus.ACTIVE_CHAMPION
        assert v1_bin.is_file()
        assert v2_bin.is_file()

        snap = reg.get_snapshot()
        assert snap["active_version"] == "v2"
        assert snap["previous_active_version"] == "v1"
        assert snap["can_rollback"] is True
        assert snap["versions"][0]["status"] == "archived"
        assert snap["versions"][1]["status"] == "active_champion"

        # Strict JSON check
        json.dumps(snap, allow_nan=False)


class TestInstantRollbackAndPostDeploymentHealth:
    def test_rollback_restores_v1_preserves_all_binaries_and_measures_latency(self, tmp_path: Path):
        v1_bin = _save_tiny_rf(tmp_path / "model_v1.joblib", seed=1)
        v2_bin = _save_tiny_rf(tmp_path / "candidate_v2.joblib", seed=2)
        reg_file = tmp_path / "registry.json"
        reg = ModelRegistry(reg_file)
        reg.ensure_baseline_registered(baseline_artifact_path=v1_bin)
        reg.promote_validated_candidate(_make_gate_result(QualityGateStatus.PROMOTED, v2_bin))

        rb = rollback_model(registry_path=reg_file, reason="Simulated post-deployment regression")
        assert rb.previous_version == "v2"
        assert rb.restored_version == "v1"
        assert rb.deserialization_latency_ms >= 0.0
        assert rb.rollback_recovery_ms >= 0.0

        # Both binaries remain preserved on disk
        assert v1_bin.is_file()
        assert v2_bin.is_file()

        # Reloading confirms active pointer reverted to v1 and audit log recorded rollback
        reloaded = ModelRegistry(reg_file)
        assert reloaded.get_active_version().version_id == "v1"
        snap = reloaded.get_snapshot()
        assert snap["versions"][0]["status"] == "active_champion"
        assert snap["versions"][1]["status"] == "rolled_back"
        assert snap["audit_log"][-1]["event"] == "ROLLBACK"

    def test_rollback_aborts_cleanly_if_target_binary_missing(self, tmp_path: Path):
        v1_bin = _save_tiny_rf(tmp_path / "model_v1.joblib", seed=1)
        v2_bin = _save_tiny_rf(tmp_path / "candidate_v2.joblib", seed=2)
        reg = ModelRegistry(tmp_path / "registry.json")
        reg.ensure_baseline_registered(baseline_artifact_path=v1_bin)
        reg.promote_validated_candidate(_make_gate_result(QualityGateStatus.PROMOTED, v2_bin))

        # Remove the registered snapshot, not the mutable baseline seed.
        Path(reg.list_versions()[0].artifact_path).unlink()
        with pytest.raises(RegistryError, match="artifact binary missing"):
            reg.rollback_model(target_version="v1")

        # Active pointer must NOT have been corrupted
        assert reg.get_active_version().version_id == "v2"

    def test_post_deployment_health_check_alert_and_auto_rollback(self, tmp_path: Path):
        v1_bin = _save_tiny_rf(tmp_path / "model_v1.joblib", seed=1)
        v2_bin = _save_tiny_rf(tmp_path / "candidate_v2.joblib", seed=2)
        reg = ModelRegistry(tmp_path / "registry.json")
        reg.ensure_baseline_registered(baseline_artifact_path=v1_bin)
        reg.promote_validated_candidate(_make_gate_result(QualityGateStatus.PROMOTED, v2_bin))

        # Healthy post-deployment F1 >= 0.50 -> no alert
        ok = reg.check_post_deployment_health(observed_f1=0.68, critical_f1_floor=DEFAULT_CRITICAL_F1_FLOOR)
        assert ok.is_healthy is True
        assert ok.alert_triggered is False
        assert ok.auto_rollback_executed is False
        assert reg.get_active_version().version_id == "v2"

        # Critical degradation (F1 = 0.42 < 0.50) without auto-rollback -> alert + recommendation
        alert = reg.check_post_deployment_health(observed_f1=0.42, auto_rollback=False)
        assert alert.is_healthy is False
        assert alert.alert_triggered is True
        assert alert.rollback_recommended is True
        assert alert.auto_rollback_executed is False
        assert reg.get_active_version().version_id == "v2"

        # Critical degradation with auto_rollback=True -> immediately restores v1
        auto_rb = reg.check_post_deployment_health(observed_f1=0.42, auto_rollback=True)
        assert auto_rb.is_healthy is False
        assert auto_rb.alert_triggered is True
        assert auto_rb.auto_rollback_executed is True
        assert auto_rb.rollback_result is not None
        assert auto_rb.rollback_result.restored_version == "v1"
        assert reg.get_active_version().version_id == "v1"

    def test_health_check_and_rollback_edge_validation(self, tmp_path: Path):
        v1_bin = _save_tiny_rf(tmp_path / "model_v1.joblib", seed=1)
        reg = ModelRegistry(tmp_path / "registry.json")
        reg.ensure_baseline_registered(baseline_artifact_path=v1_bin)

        # Cannot rollback when only v1 exists
        with pytest.raises(RegistryError, match="at least 2 registered"):
            reg.rollback_model()

        for bad_f1 in [-0.1, 1.5, float("nan"), float("inf")]:
            with pytest.raises(RegistryError):
                reg.check_post_deployment_health(observed_f1=bad_f1)
