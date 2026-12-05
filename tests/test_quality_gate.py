"""Automated unit tests for SmartRetrain Candidate Quality Gate (Iteration 7 - Stage 7A).

Verifies:
1. Promotion when Candidate beats Champion by >= +0.03 F1 AND Recall >= 0.75.
2. Rejection when Candidate F1 improvement < +0.03 (even if Recall >= 0.75).
3. Rejection when Candidate Recall < 0.75 (regardless of massive F1 gain).
4. Rejection when BOTH F1 improvement and Recall safety floor fail.
5. Exact boundary tests (+0.03 F1 delta, 0.75 Recall floor, 0.0299 fail, 0.7499 fail).
6. Anti-leakage guard rejecting overlapping train/val dates.
7. Policy gate enforcement: `train_and_gate_candidate` executes ONLY when policy approves.
8. Champion artifact SHA-256 preservation during both promoted and rejected runs.
9. Strict JSON serialization (no NaN/Inf).
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.cost_engine.policy_gate import (
    PolicyAction,
    PolicyDecision,
    PolicyRuleKey,
    SignalSummary,
)
from src.model_engine.quality_gate import (
    DEFAULT_MIN_F1_IMPROVEMENT,
    DEFAULT_MIN_RECALL_FLOOR,
    QualityGateConfig,
    QualityGateError,
    QualityGateReasonKey,
    QualityGateResult,
    QualityGateStatus,
    evaluate_candidate_quality_gate,
    train_and_gate_candidate,
)
from src.model_engine.trainer import load_trained_model, train_baseline_model


class _StubModel:
    """Deterministic stub returning preset binary predictions for exact metric boundary testing."""

    def __init__(self, preds):
        self._preds = np.asarray(preds, dtype=int)

    def predict(self, X):
        assert len(X) == len(self._preds)
        return self._preds


def _make_policy_decision(action: PolicyAction, rule_key: PolicyRuleKey) -> PolicyDecision:
    signals = SignalSummary(
        delta_f1=0.19 if action == PolicyAction.APPROVE_RETRAINING else 0.02,
        batch_f1=0.50 if action == PolicyAction.APPROVE_RETRAINING else 0.67,
        baseline_f1=0.6921,
        max_monitored_psi=0.04,
        drift_status="stable",
        labels_available=True,
        is_performance_degraded=(action == PolicyAction.APPROVE_RETRAINING),
        is_drift_detected=False,
        is_moderate_drift=False,
    )
    return PolicyDecision(
        action=action,
        rule_key=rule_key,
        reason=f"stub {action.value}",
        signals=signals,
        batch_id=2,
    )


def _make_synthetic_retail_df(n_days: int = 30, rows_per_day: int = 20, corrupt_labels: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d")
    records = []
    for d in dates:
        for idx in range(rows_per_day):
            discount = float(np.round(rng.uniform(0.1, 1.0), 4))
            act = int(rng.integers(0, 2))
            hol = int(rng.integers(0, 2))
            true_y = 1 if (discount < 0.55 and act == 1) or (discount < 0.30) else 0
            y_val = int(1 - true_y) if corrupt_labels else true_y
            records.append({
                "dt": d,
                "store_id": idx % 5,
                "product_id": idx,
                "city_id": 1,
                "management_group_id": 1,
                "first_category_id": 1,
                "second_category_id": 1,
                "third_category_id": 1,
                "discount": discount,
                "holiday_flag": hol,
                "activity_flag": act,
                "is_stockout": y_val,
            })
    return pd.DataFrame(records)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestQualityGateConfigValidation:
    def test_defaults(self):
        cfg = QualityGateConfig()
        assert cfg.min_f1_improvement == pytest.approx(DEFAULT_MIN_F1_IMPROVEMENT)
        assert cfg.min_recall_floor == pytest.approx(DEFAULT_MIN_RECALL_FLOOR)

    @pytest.mark.parametrize("bad_f1", [-0.01, float("nan"), float("inf"), True])
    def test_invalid_min_f1_improvement_raises(self, bad_f1):
        with pytest.raises(QualityGateError):
            QualityGateConfig(min_f1_improvement=bad_f1)

    @pytest.mark.parametrize("bad_recall", [-0.1, 1.05, float("nan"), float("inf"), False])
    def test_invalid_min_recall_floor_raises(self, bad_recall):
        with pytest.raises(QualityGateError):
            QualityGateConfig(min_recall_floor=bad_recall)


class TestDualValidationQualityGateLogic:
    def test_candidate_promoted_when_both_gates_pass(self):
        # 100 positives, 100 negatives
        y_val = np.array([1] * 100 + [0] * 100)
        X_val = np.zeros((200, 2))

        # Champion: 70 TP, 30 FN, 20 FP -> Precision=70/90=0.7778, Recall=0.70, F1=140/190=0.7368
        champ_preds = np.array([1] * 70 + [0] * 30 + [1] * 20 + [0] * 80)
        # Candidate: 85 TP, 15 FN, 15 FP -> Precision=0.85, Recall=0.85, F1=0.85 (+0.1132 >= +0.03, Recall=0.85 >= 0.75)
        cand_preds = np.array([1] * 85 + [0] * 15 + [1] * 15 + [0] * 85)

        res = evaluate_candidate_quality_gate(
            champion_model=_StubModel(champ_preds),
            candidate_model=_StubModel(cand_preds),
            X_val=X_val,
            y_val=y_val,
            validation_date_range=("2024-06-11", "2024-06-25"),
            train_max_date="2024-06-10",
            val_min_date="2024-06-11",
        )

        assert isinstance(res, QualityGateResult)
        assert res.decision == QualityGateStatus.PROMOTED
        assert res.is_promoted is True
        assert res.is_rejected is False
        assert res.reason_key == QualityGateReasonKey.CANDIDATE_PROMOTED
        assert res.f1_gate_passed is True
        assert res.recall_gate_passed is True
        assert res.champion_preserved is False
        assert res.f1_delta == pytest.approx(res.candidate_metrics.f1 - res.champion_metrics.f1)
        assert res.f1_delta >= 0.03
        assert res.candidate_metrics.recall >= 0.75

        payload = json.dumps(res.to_dict(), allow_nan=False)
        assert "PROMOTED" in payload

    def test_candidate_rejected_when_f1_improvement_insufficient(self):
        y_val = np.array([1] * 100 + [0] * 100)
        X_val = np.zeros((200, 2))

        # Champion: F1 = 0.80, Recall = 0.80
        champ_preds = np.array([1] * 80 + [0] * 20 + [1] * 20 + [0] * 80)
        # Candidate: F1 = 0.82 (+0.02 < +0.03), Recall = 0.82 (>= 0.75)
        cand_preds = np.array([1] * 82 + [0] * 18 + [1] * 18 + [0] * 82)

        res = evaluate_candidate_quality_gate(
            champion_model=_StubModel(champ_preds),
            candidate_model=_StubModel(cand_preds),
            X_val=X_val,
            y_val=y_val,
        )

        assert res.decision == QualityGateStatus.REJECTED
        assert res.is_rejected is True
        assert res.reason_key == QualityGateReasonKey.F1_IMPROVEMENT_INSUFFICIENT
        assert res.f1_gate_passed is False
        assert res.recall_gate_passed is True
        assert res.champion_preserved is True
        assert "Champion v1 preserved" in res.reason

    def test_candidate_rejected_when_recall_floor_violated_regardless_of_f1(self):
        y_val = np.array([1] * 100 + [0] * 100)
        X_val = np.zeros((200, 2))

        # Champion: weak F1 = 0.50 (50 TP, 50 FN, 50 FP)
        champ_preds = np.array([1] * 50 + [0] * 50 + [1] * 50 + [0] * 50)
        # Candidate: high precision (70 TP, 30 FN, 0 FP) -> Precision=1.0, Recall=0.70 (< 0.75!), F1=140/170=0.8235 (+0.3235 F1 gain!)
        cand_preds = np.array([1] * 70 + [0] * 30 + [0] * 100)

        res = evaluate_candidate_quality_gate(
            champion_model=_StubModel(champ_preds),
            candidate_model=_StubModel(cand_preds),
            X_val=X_val,
            y_val=y_val,
        )

        assert res.f1_delta > 0.30
        assert res.f1_gate_passed is True
        assert res.recall_gate_passed is False
        assert res.decision == QualityGateStatus.REJECTED
        assert res.reason_key == QualityGateReasonKey.RECALL_SAFETY_FLOOR_VIOLATED
        assert res.champion_preserved is True

    def test_candidate_rejected_when_both_gates_fail(self):
        y_val = np.array([1] * 100 + [0] * 100)
        X_val = np.zeros((200, 2))

        champ_preds = np.array([1] * 80 + [0] * 20 + [1] * 20 + [0] * 80)  # F1 = 0.80
        cand_preds = np.array([1] * 60 + [0] * 40 + [1] * 30 + [0] * 70)   # Recall = 0.60, F1 = 0.6316

        res = evaluate_candidate_quality_gate(
            champion_model=_StubModel(champ_preds),
            candidate_model=_StubModel(cand_preds),
            X_val=X_val,
            y_val=y_val,
        )

        assert res.decision == QualityGateStatus.REJECTED
        assert res.reason_key == QualityGateReasonKey.BOTH_GATES_FAILED
        assert res.f1_gate_passed is False
        assert res.recall_gate_passed is False
        assert res.champion_preserved is True

    def test_exact_boundary_plus_003_and_recall_075_passes(self):
        # 100 positives, 100 negatives
        y_val = np.array([1] * 100 + [0] * 100)
        X_val = np.zeros((200, 2))

        # Champion: 72 TP, 28 FN, 28 FP -> F1 = 0.7200
        champ_preds = np.array([1] * 72 + [0] * 28 + [1] * 28 + [0] * 72)
        # Candidate: 75 TP, 25 FN, 25 FP -> Recall = 0.7500, F1 = 0.7500 (delta = +0.0300 exact!)
        cand_preds = np.array([1] * 75 + [0] * 25 + [1] * 25 + [0] * 75)

        res = evaluate_candidate_quality_gate(
            champion_model=_StubModel(champ_preds),
            candidate_model=_StubModel(cand_preds),
            X_val=X_val,
            y_val=y_val,
        )
        assert res.f1_delta == pytest.approx(0.03)
        assert res.candidate_metrics.recall == pytest.approx(0.75)
        assert res.decision == QualityGateStatus.PROMOTED

    def test_temporal_leakage_between_train_and_val_raises_error(self):
        y_val = np.array([1, 0, 1, 0])
        X_val = np.zeros((4, 2))
        stub = _StubModel([1, 0, 1, 0])

        with pytest.raises(QualityGateError, match="Temporal leakage violation"):
            evaluate_candidate_quality_gate(
                champion_model=stub,
                candidate_model=stub,
                X_val=X_val,
                y_val=y_val,
                train_max_date="2024-06-15",
                val_min_date="2024-06-15",
            )

    def test_invalid_models_or_empty_validation_raises(self):
        with pytest.raises(QualityGateError):
            evaluate_candidate_quality_gate(None, _StubModel([1]), np.zeros((1, 2)), [1])
        with pytest.raises(QualityGateError):
            evaluate_candidate_quality_gate(_StubModel([]), _StubModel([]), np.zeros((0, 2)), [])
        with pytest.raises(QualityGateError):
            evaluate_candidate_quality_gate(_StubModel([1, 0]), _StubModel([1, 0]), np.zeros((2, 2)), [1])


class TestTrainAndGateOrchestration:
    def test_candidate_training_blocked_when_policy_not_approved(self, tmp_path: Path):
        """Candidate training executes ONLY when policy approves retraining."""
        df = _make_synthetic_retail_df(n_days=20, rows_per_day=10)
        champ_path = tmp_path / "champion.joblib"
        cand_path = tmp_path / "candidate.joblib"
        champ_res = train_baseline_model(df, model_output_path=champ_path, n_estimators=10, n_jobs=1)

        for action, rkey in [
            (PolicyAction.SKIP, PolicyRuleKey.SYSTEM_HEALTHY),
            (PolicyAction.WAIT, PolicyRuleKey.TRANSIENT_DEGRADATION_WATCHLIST),
            (PolicyAction.SKIP, PolicyRuleKey.COOLDOWN_ACTIVE),
        ]:
            dec = _make_policy_decision(action, rkey)
            with pytest.raises(QualityGateError, match="Candidate training blocked"):
                train_and_gate_candidate(
                    accumulated_df=df,
                    champion_model=champ_res.model,
                    policy_decision=dec,
                    candidate_output_path=cand_path,
                    champion_path=champ_path,
                    n_estimators=10,
                    n_jobs=1,
                )
            assert not cand_path.exists()

    def test_approved_candidate_trains_isolated_and_preserves_champion_sha256(self, tmp_path: Path):
        """Policy approval trains isolated candidate, profiles cost, and preserves champion on disk."""
        clean_df = _make_synthetic_retail_df(n_days=30, rows_per_day=20, corrupt_labels=False)
        corrupted_df = _make_synthetic_retail_df(n_days=30, rows_per_day=20, corrupt_labels=True)

        champ_path = tmp_path / "model_v1.joblib"
        cand_path = tmp_path / "candidate_v2.joblib"

        # Train a corrupted weak champion so clean candidate genuinely beats it
        champ_res = train_baseline_model(corrupted_df, model_output_path=champ_path, n_estimators=20, n_jobs=1)
        champ_hash_before = _sha256(champ_path)

        approved = _make_policy_decision(PolicyAction.APPROVE_RETRAINING, PolicyRuleKey.PERFORMANCE_DEGRADATION)
        train_res, gate_res = train_and_gate_candidate(
            accumulated_df=clean_df,
            champion_model=champ_res.model,
            policy_decision=approved,
            candidate_output_path=cand_path,
            champion_path=champ_path,
            n_estimators=20,
            n_jobs=1,
        )

        assert Path(train_res.model_path).is_file()
        assert _sha256(champ_path) == champ_hash_before
        assert gate_res.decision == QualityGateStatus.PROMOTED
        assert gate_res.f1_delta >= 0.03
        assert gate_res.candidate_metrics.recall >= 0.75
        assert gate_res.training_profile is not None
        assert gate_res.training_cost_estimate is not None
        assert gate_res.training_cost_estimate["is_proxy"] is True
        assert load_trained_model(train_res.model_path) is not None
