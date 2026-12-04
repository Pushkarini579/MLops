"""Unit tests for SmartRetrain Retraining Policy Gate (Iteration 5 - Stage 5A).

Tests all branches of the decision matrix and verifies documented precedence:
1. Healthy performance + stable features -> SKIP / SYSTEM_HEALTHY
2. Healthy performance + moderate drift -> WAIT / MODERATE_DRIFT_WATCHLIST
3. Healthy performance + material drift -> SKIP / VIRTUAL_DRIFT
4. Degraded performance + stable features -> APPROVE_RETRAINING / SILENT_CONCEPT_DRIFT
5. Degraded performance + material/moderate drift -> APPROVE_RETRAINING / PERFORMANCE_DEGRADATION
6. Missing labels with stable features -> WAIT / UNLABELED_STABLE
7. Missing labels with drift -> WAIT / UNLABELED_DRIFT
8. Missing labels with moderate drift -> WAIT / UNLABELED_MODERATE_DRIFT
9. Exact degradation and PSI boundary conditions (0.15, 0.1499, 0.10, 0.0999, 0.25, 0.2499)
10. Negative F1 decay (performance improvement) treated as healthy
11. Absent, None, NaN, and infinite metrics safely handled
12. Rule precedence: performance degradation strictly supersedes feature stability
13. Immutability, serialization (to_dict), and custom threshold configuration validation
"""

import math
from typing import Optional
import pytest

from src.cost_engine.policy_gate import (
    DEFAULT_DECAY_THRESHOLD,
    DEFAULT_DRIFT_PSI_THRESHOLD,
    DEFAULT_STABLE_PSI_THRESHOLD,
    PolicyAction,
    PolicyConfig,
    PolicyDecision,
    PolicyGateError,
    PolicyRuleKey,
    SignalSummary,
    evaluate_retraining_policy,
)
from src.monitoring.drift_detector import (
    BatchDriftReport,
    DriftStatus,
    FeatureDriftResult,
    FeatureType,
)
from src.monitoring.performance import (
    DEFAULT_BASELINE_F1,
    BatchPerformanceResult,
    PerformanceStatus,
)


def make_drift_report(
    max_psi: Optional[float] = 0.02,
    status: Optional[DriftStatus] = None,
    batch_id: int = 1,
    feature_psis: Optional[dict[str, float]] = None,
) -> BatchDriftReport:
    """Helper fixture to construct mock BatchDriftReport."""
    if status is None:
        if max_psi is None:
            resolved_status = DriftStatus.UNINFORMATIVE
        elif max_psi >= 0.25:
            resolved_status = DriftStatus.DRIFT_DETECTED
        elif max_psi >= 0.10:
            resolved_status = DriftStatus.MODERATE
        else:
            resolved_status = DriftStatus.STABLE
    else:
        resolved_status = status

    feature_results: dict[str, FeatureDriftResult] = {}
    if feature_psis:
        for fname, psi_val in feature_psis.items():
            if psi_val >= 0.25:
                f_status = DriftStatus.DRIFT_DETECTED
            elif psi_val >= 0.10:
                f_status = DriftStatus.MODERATE
            else:
                f_status = DriftStatus.STABLE

            feature_results[fname] = FeatureDriftResult(
                feature_name=fname,
                feature_type=FeatureType.CONTINUOUS,
                psi=psi_val,
                status=f_status,
                message="test",
                is_monitored=True,
            )

    return BatchDriftReport(
        batch_id=batch_id,
        max_monitored_feature_psi=max_psi,
        overall_status=resolved_status,
        monitored_feature_count=len(feature_results) if feature_results else 3,
        excluded_feature_count=7,
        uninformative_feature_count=0,
        feature_results=feature_results,
        stable_threshold=0.10,
        drift_threshold=0.25,
        is_drift_detected=(max_psi is not None and max_psi >= 0.25),
        evaluation_notes="test evaluation notes",
    )


def make_perf_result(
    delta_f1: Optional[float] = 0.02,
    f1: Optional[float] = 0.67,
    baseline_f1: Optional[float] = DEFAULT_BASELINE_F1,
    labels_available: bool = True,
    status: Optional[PerformanceStatus] = None,
) -> BatchPerformanceResult:
    """Helper fixture to construct mock BatchPerformanceResult."""
    if not labels_available or delta_f1 is None:
        resolved_status = PerformanceStatus.UNLABELED
    elif status is not None:
        resolved_status = status
    elif delta_f1 >= 0.15:
        resolved_status = PerformanceStatus.DEGRADED
    elif delta_f1 >= 0.05:
        resolved_status = PerformanceStatus.MODERATE_DECAY
    else:
        resolved_status = PerformanceStatus.HEALTHY

    return BatchPerformanceResult(
        f1=f1,
        precision=0.70 if labels_available else None,
        recall=0.65 if labels_available else None,
        stockout_incidence=0.45 if labels_available else None,
        labels_available=labels_available,
        delta_f1=delta_f1,
        performance_status=resolved_status,
        baseline_f1=baseline_f1,
        decay_threshold=0.15,
        message="test perf message",
    )


class TestCoreDecisionMatrixBranches:
    """Validate each branch of the 4-way decision matrix and watchlist branch."""

    def test_healthy_performance_and_stable_features_returns_skip_system_healthy(self):
        """Branch 1: No drift, healthy performance -> SKIP / SYSTEM_HEALTHY."""
        drift = make_drift_report(max_psi=0.015, status=DriftStatus.STABLE)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.SKIP
        assert decision.is_skip is True
        assert decision.rule_key == PolicyRuleKey.SYSTEM_HEALTHY
        assert "System Healthy" in decision.reason
        assert "Champion model remains optimal" in decision.reason
        assert decision.signals.is_drift_detected is False
        assert decision.signals.is_performance_degraded is False

    def test_healthy_performance_and_material_drift_returns_skip_virtual_drift(self):
        """Branch 2: Material drift, healthy performance -> SKIP / VIRTUAL_DRIFT (compute saved)."""
        drift = make_drift_report(max_psi=0.385, status=DriftStatus.DRIFT_DETECTED)
        perf = make_perf_result(delta_f1=0.01, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.SKIP
        assert decision.is_skip is True
        assert decision.rule_key == PolicyRuleKey.VIRTUAL_DRIFT
        assert "Virtual Drift" in decision.reason
        assert "retraining compute saved" in decision.reason.lower()
        assert decision.signals.is_drift_detected is True
        assert decision.signals.is_performance_degraded is False

    def test_healthy_performance_and_moderate_drift_returns_wait_watchlist(self):
        """Branch 3: Moderate drift, healthy performance -> WAIT / MODERATE_DRIFT_WATCHLIST."""
        drift = make_drift_report(max_psi=0.180, status=DriftStatus.MODERATE)
        perf = make_perf_result(delta_f1=0.04, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.is_wait is True
        assert decision.rule_key == PolicyRuleKey.MODERATE_DRIFT_WATCHLIST
        assert "Moderate Drift Watchlist" in decision.reason
        assert decision.signals.is_moderate_drift is True
        assert decision.signals.is_drift_detected is False
        assert decision.signals.is_performance_degraded is False

    def test_degraded_performance_and_stable_features_returns_approve_retraining_silent_drift(self):
        """Branch 4: Degraded performance, stable features -> APPROVE_RETRAINING / SILENT_CONCEPT_DRIFT."""
        drift = make_drift_report(max_psi=0.012, status=DriftStatus.STABLE)
        perf = make_perf_result(delta_f1=0.185, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.APPROVE_RETRAINING
        assert decision.is_retraining_approved is True
        assert decision.rule_key == PolicyRuleKey.SILENT_CONCEPT_DRIFT
        assert "Silent Concept Drift" in decision.reason
        assert "Retraining approved" in decision.reason
        assert decision.signals.is_drift_detected is False
        assert decision.signals.is_performance_degraded is True

    def test_degraded_performance_and_material_drift_returns_approve_retraining_performance_degradation(self):
        """Branch 5: Degraded performance, material drift -> APPROVE_RETRAINING / PERFORMANCE_DEGRADATION."""
        drift = make_drift_report(max_psi=0.420, status=DriftStatus.DRIFT_DETECTED)
        perf = make_perf_result(delta_f1=0.220, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.APPROVE_RETRAINING
        assert decision.is_retraining_approved is True
        assert decision.rule_key == PolicyRuleKey.PERFORMANCE_DEGRADATION
        assert "Performance degradation confirmed" in decision.reason
        assert "material feature drift" in decision.reason
        assert decision.signals.is_drift_detected is True
        assert decision.signals.is_performance_degraded is True

    def test_degraded_performance_and_moderate_drift_returns_approve_retraining(self):
        """Branch 6: Degraded performance, moderate drift -> APPROVE_RETRAINING / PERFORMANCE_DEGRADATION."""
        drift = make_drift_report(max_psi=0.165, status=DriftStatus.MODERATE)
        perf = make_perf_result(delta_f1=0.160, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.APPROVE_RETRAINING
        assert decision.is_retraining_approved is True
        assert decision.rule_key == PolicyRuleKey.PERFORMANCE_DEGRADATION
        assert "Performance degradation confirmed" in decision.reason
        assert "moderate feature drift" in decision.reason


class TestMissingLabelsAndEvidence:
    """Validate behavior when labels are missing, delayed, or metrics incomplete."""

    def test_missing_labels_with_stable_features_returns_wait_unlabeled_stable(self):
        """Missing labels + stable features -> WAIT / UNLABELED_STABLE."""
        drift = make_drift_report(max_psi=0.015, status=DriftStatus.STABLE)
        perf = make_perf_result(delta_f1=None, labels_available=False)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.is_wait is True
        assert decision.rule_key == PolicyRuleKey.UNLABELED_STABLE
        assert "Awaiting Ground-Truth Labels" in decision.reason
        assert "Never assume healthy when unlabeled" in decision.reason
        assert decision.signals.labels_available is False

    def test_missing_labels_with_material_drift_returns_wait_unlabeled_drift(self):
        """Missing labels + material drift -> WAIT / UNLABELED_DRIFT."""
        drift = make_drift_report(max_psi=0.350, status=DriftStatus.DRIFT_DETECTED)
        perf = make_perf_result(delta_f1=None, labels_available=False)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.is_wait is True
        assert decision.rule_key == PolicyRuleKey.UNLABELED_DRIFT
        assert "Material feature drift detected" in decision.reason
        assert "Retraining deferred until ground truth confirms degradation" in decision.reason

    def test_missing_labels_with_moderate_drift_returns_wait_unlabeled_moderate(self):
        """Missing labels + moderate drift -> WAIT / UNLABELED_MODERATE_DRIFT."""
        drift = make_drift_report(max_psi=0.150, status=DriftStatus.MODERATE)
        perf = make_perf_result(delta_f1=None, labels_available=False)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.is_wait is True
        assert decision.rule_key == PolicyRuleKey.UNLABELED_MODERATE_DRIFT
        assert "Moderate feature shift observed" in decision.reason

    def test_missing_labels_with_no_drift_report_returns_wait_insufficient_metrics(self):
        """Both performance labels and drift report missing -> WAIT / INSUFFICIENT_METRICS."""
        perf = make_perf_result(delta_f1=None, labels_available=False)

        decision = evaluate_retraining_policy(drift_report=None, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.INSUFFICIENT_METRICS
        assert "Insufficient Evidence" in decision.reason

    def test_both_reports_none_returns_wait_insufficient_metrics(self):
        """evaluate_retraining_policy(None, None) -> WAIT / INSUFFICIENT_METRICS."""
        decision = evaluate_retraining_policy(drift_report=None, performance_result=None)

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.INSUFFICIENT_METRICS
        assert decision.signals.labels_available is False
        assert decision.signals.is_performance_degraded is False


class TestPrecedenceAndConflictingSignals:
    """Validate documented precedence rules."""

    def test_degraded_performance_strictly_overrides_completely_zero_psi(self):
        """Rule 1 precedence: Even with PSI = 0.0000, severe performance degradation forces retrain."""
        drift = make_drift_report(max_psi=0.0000, status=DriftStatus.STABLE)
        perf = make_perf_result(delta_f1=0.2500, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.APPROVE_RETRAINING
        assert decision.rule_key == PolicyRuleKey.SILENT_CONCEPT_DRIFT
        assert decision.is_retraining_approved is True

    def test_degraded_performance_approves_retraining_even_when_drift_report_is_none(self):
        """If ground truth confirms degradation, approve retrain even if drift report was not computed."""
        perf = make_perf_result(delta_f1=0.2000, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=None, performance_result=perf)

        assert decision.action == PolicyAction.APPROVE_RETRAINING
        assert decision.is_retraining_approved is True
        assert decision.rule_key == PolicyRuleKey.PERFORMANCE_DEGRADATION

    def test_healthy_performance_with_none_drift_report_returns_wait(self):
        """If performance is healthy, but drift report is None, we cannot confirm stability -> WAIT."""
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=None, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.INSUFFICIENT_METRICS
        assert "feature drift report is unavailable" in decision.reason

    def test_massive_feature_drift_with_intact_accuracy_never_triggers_retrain(self):
        """Virtual drift rule: even extreme PSI = 2.500 does NOT approve retraining if accuracy is fine."""
        drift = make_drift_report(max_psi=2.500, status=DriftStatus.DRIFT_DETECTED)
        perf = make_perf_result(delta_f1=0.010, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.SKIP
        assert decision.rule_key == PolicyRuleKey.VIRTUAL_DRIFT
        assert decision.is_retraining_approved is False


class TestExactThresholdBoundaries:
    """Validate behavior at exact threshold boundaries."""

    def test_exact_decay_threshold_boundary_0_15_triggers_retraining(self):
        """At exactly delta_f1 == 0.1500 (decay_threshold), retraining is APPROVED (meets or exceeds)."""
        drift = make_drift_report(max_psi=0.05, status=DriftStatus.STABLE)
        perf = make_perf_result(delta_f1=0.1500, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.APPROVE_RETRAINING
        assert decision.rule_key == PolicyRuleKey.SILENT_CONCEPT_DRIFT
        assert decision.signals.is_performance_degraded is True

    def test_just_below_decay_threshold_0_1499_is_healthy(self):
        """At delta_f1 == 0.1499 (< 0.1500), performance is healthy."""
        drift = make_drift_report(max_psi=0.05, status=DriftStatus.STABLE)
        perf = make_perf_result(delta_f1=0.1499, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.SKIP
        assert decision.rule_key == PolicyRuleKey.SYSTEM_HEALTHY
        assert decision.signals.is_performance_degraded is False

    def test_exact_stable_psi_boundary_0_10_is_moderate_watchlist(self):
        """At max_psi == 0.1000, enters moderate bracket [0.10, 0.25) -> WAIT / MODERATE_DRIFT_WATCHLIST."""
        drift = make_drift_report(max_psi=0.1000)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.MODERATE_DRIFT_WATCHLIST
        assert decision.signals.is_moderate_drift is True

    def test_just_below_stable_psi_boundary_0_0999_is_system_healthy(self):
        """At max_psi == 0.0999 (< 0.1000), features are STABLE -> SKIP / SYSTEM_HEALTHY."""
        drift = make_drift_report(max_psi=0.0999)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.SKIP
        assert decision.rule_key == PolicyRuleKey.SYSTEM_HEALTHY
        assert decision.signals.is_moderate_drift is False

    def test_exact_drift_psi_boundary_0_25_is_virtual_drift(self):
        """At max_psi == 0.2500, enters material drift bracket >= 0.25 -> SKIP / VIRTUAL_DRIFT."""
        drift = make_drift_report(max_psi=0.2500)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.SKIP
        assert decision.rule_key == PolicyRuleKey.VIRTUAL_DRIFT
        assert decision.signals.is_drift_detected is True

    def test_just_below_drift_psi_boundary_0_2499_is_moderate_watchlist(self):
        """At max_psi == 0.2499, falls in moderate bracket [0.10, 0.25) -> WAIT / MODERATE_DRIFT_WATCHLIST."""
        drift = make_drift_report(max_psi=0.2499)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.MODERATE_DRIFT_WATCHLIST
        assert decision.signals.is_moderate_drift is True
        assert decision.signals.is_drift_detected is False


class TestNegativeDecayAndEdgeCaseMetrics:
    """Validate handling of negative delta_f1, non-finite numbers, and invalid data."""

    def test_negative_decay_treated_as_healthy_performance(self):
        """When delta_f1 < 0 (e.g. -0.10), model is outperforming baseline -> healthy."""
        drift = make_drift_report(max_psi=0.02)
        perf = make_perf_result(delta_f1=-0.10, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.SKIP
        assert decision.rule_key == PolicyRuleKey.SYSTEM_HEALTHY
        assert decision.signals.is_performance_degraded is False

    def test_negative_decay_with_material_drift_returns_virtual_drift(self):
        """Improved accuracy with feature shift is a prime example of Virtual Drift."""
        drift = make_drift_report(max_psi=0.45)
        perf = make_perf_result(delta_f1=-0.05, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.SKIP
        assert decision.rule_key == PolicyRuleKey.VIRTUAL_DRIFT

    def test_nan_delta_f1_returns_wait_insufficient_metrics(self):
        """NaN delta_f1 cannot be verified -> WAIT / INSUFFICIENT_METRICS."""
        drift = make_drift_report(max_psi=0.02)
        perf = make_perf_result(delta_f1=float("nan"), labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.INSUFFICIENT_METRICS

    def test_infinite_delta_f1_returns_wait_insufficient_metrics(self):
        """Infinite delta_f1 cannot be verified -> WAIT / INSUFFICIENT_METRICS."""
        drift = make_drift_report(max_psi=0.02)
        perf = make_perf_result(delta_f1=float("inf"), labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.INSUFFICIENT_METRICS

    def test_drift_report_with_individual_features_populates_signal_lists(self):
        """Feature-level breakdowns populate drifted_features and moderate_features."""
        feature_psis = {
            "discount": 0.35,        # Material drift
            "activity_flag": 0.15,   # Moderate drift
            "holiday_flag": 0.02,    # Stable
        }
        drift = make_drift_report(max_psi=0.35, feature_psis=feature_psis)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert "discount" in decision.signals.drifted_features
        assert "activity_flag" in decision.signals.moderate_features
        assert "holiday_flag" not in decision.signals.drifted_features
        assert "holiday_flag" not in decision.signals.moderate_features

    def test_signal_summary_feature_collections_are_immutable_tuples(self):
        """SignalSummary feature collections are immutable tuples that cannot be mutated in place."""
        feature_psis = {"discount": 0.35, "activity_flag": 0.15}
        drift = make_drift_report(max_psi=0.35, feature_psis=feature_psis)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert isinstance(decision.signals.drifted_features, tuple)
        assert isinstance(decision.signals.moderate_features, tuple)
        with pytest.raises(AttributeError):
            decision.signals.drifted_features.append("extra")  # type: ignore[attr-defined]


class TestConfigurationAndCustomThresholds:
    """Validate PolicyConfig immutability, boundary validation, and custom overrides."""

    def test_custom_config_object(self):
        """Evaluate with custom PolicyConfig thresholds."""
        custom_cfg = PolicyConfig(
            decay_threshold=0.10,
            stable_psi_threshold=0.05,
            drift_psi_threshold=0.20,
        )
        # max_psi = 0.08 is moderate under custom threshold [0.05, 0.20)
        drift = make_drift_report(max_psi=0.08)
        perf = make_perf_result(delta_f1=0.04, labels_available=True)

        decision = evaluate_retraining_policy(
            drift_report=drift,
            performance_result=perf,
            config=custom_cfg,
        )

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.MODERATE_DRIFT_WATCHLIST

    def test_keyword_arguments_override_config(self):
        """Explicit keyword arguments override default PolicyConfig."""
        drift = make_drift_report(max_psi=0.08)
        perf = make_perf_result(delta_f1=0.08, labels_available=True)

        # Under default decay_threshold=0.15, delta_f1=0.08 is healthy.
        # But with decay_threshold=0.05, delta_f1=0.08 is degraded!
        decision = evaluate_retraining_policy(
            drift_report=drift,
            performance_result=perf,
            decay_threshold=0.05,
        )

        assert decision.action == PolicyAction.APPROVE_RETRAINING

    def test_invalid_negative_decay_threshold_raises_error(self):
        """Negative decay_threshold must raise PolicyGateError."""
        with pytest.raises(PolicyGateError, match="decay_threshold must be non-negative"):
            PolicyConfig(decay_threshold=-0.01)

    def test_invalid_negative_stable_threshold_raises_error(self):
        """Negative stable_psi_threshold must raise PolicyGateError."""
        with pytest.raises(PolicyGateError, match="stable_psi_threshold must be non-negative"):
            PolicyConfig(stable_psi_threshold=-0.05)

    def test_drift_threshold_le_stable_threshold_raises_error(self):
        """drift_psi_threshold <= stable_psi_threshold must raise PolicyGateError."""
        with pytest.raises(PolicyGateError, match="drift_psi_threshold .* must exceed"):
            PolicyConfig(stable_psi_threshold=0.25, drift_psi_threshold=0.10)


class TestDecisionContractAndSerialization:
    """Validate PolicyDecision immutability, batch_id resolution, and serialization."""

    def test_batch_id_propagated_from_drift_report(self):
        """batch_id from drift_report is passed to PolicyDecision if not explicitly given."""
        drift = make_drift_report(max_psi=0.02, batch_id=7)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        assert decision.batch_id == 7

    def test_explicit_batch_id_overrides_drift_report(self):
        """Explicit batch_id keyword overrides drift_report.batch_id."""
        drift = make_drift_report(max_psi=0.02, batch_id=1)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf, batch_id=99)

        assert decision.batch_id == 99

    def test_policy_decision_is_frozen_dataclass(self):
        """PolicyDecision must be immutable."""
        drift = make_drift_report(max_psi=0.02)
        perf = make_perf_result(delta_f1=0.02, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)

        with pytest.raises(Exception):
            decision.action = PolicyAction.APPROVE_RETRAINING  # FrozenInstanceError

    def test_to_dict_serialization(self):
        """to_dict produces clean JSON-serializable representation."""
        drift = make_drift_report(max_psi=0.02, batch_id=2)
        perf = make_perf_result(delta_f1=0.03, labels_available=True)

        decision = evaluate_retraining_policy(drift_report=drift, performance_result=perf)
        d = decision.to_dict()

        assert d["action"] == "SKIP"
        assert d["rule_key"] == "SYSTEM_HEALTHY"
        assert isinstance(d["reason"], str)
        assert len(d["reason"]) > 0
        assert d["batch_id"] == 2
        assert isinstance(d["signals"], dict)
        assert d["signals"]["delta_f1"] == 0.03
        assert d["signals"]["max_monitored_psi"] == 0.02
        assert d["signals"]["labels_available"] is True
        assert d["signals"]["is_performance_degraded"] is False
        assert d["signals"]["is_drift_detected"] is False


class TestIntegrationWithActualMonitoringEngines:
    """End-to-end integration with real FeatureDriftDetector and evaluate_batch_performance."""

    def test_integration_with_actual_engine_outputs_healthy_batch(self):
        """Pass genuine BatchDriftReport and BatchPerformanceResult from monitoring functions."""
        import numpy as np
        import pandas as pd
        from src.monitoring.drift_detector import FeatureDriftDetector
        from src.monitoring.performance import evaluate_batch_performance

        # 1. Fit real drift detector on reference data
        np.random.seed(42)
        ref_df = pd.DataFrame({
            "discount": np.random.uniform(0.0, 1.0, 500),
            "activity_flag": np.random.choice([0, 1], 500),
            "holiday_flag": np.random.choice([0, 1], 500),
            "store_id": np.random.randint(1, 10, 500),
        })
        detector = FeatureDriftDetector()
        detector.fit(ref_df)

        # 2. Evaluate batch with similar distribution
        batch_df = pd.DataFrame({
            "discount": np.random.uniform(0.0, 1.0, 200),
            "activity_flag": np.random.choice([0, 1], 200),
            "holiday_flag": np.random.choice([0, 1], 200),
            "store_id": np.random.randint(1, 10, 200),
        })
        drift_report = detector.evaluate_batch(batch_df, batch_id=1)

        # 3. Evaluate healthy performance (y_pred == y_true)
        y_true = np.random.choice([0, 1], 200)
        y_pred = y_true.copy()
        perf_result = evaluate_batch_performance(y_true, y_pred, baseline_f1=0.6921)

        # 4. Evaluate policy gate
        decision = evaluate_retraining_policy(
            drift_report=drift_report,
            performance_result=perf_result,
        )

        assert decision.action == PolicyAction.SKIP
        assert decision.rule_key == PolicyRuleKey.SYSTEM_HEALTHY
        assert decision.is_skip is True
        assert decision.signals.labels_available is True
        assert decision.signals.is_performance_degraded is False
        assert decision.batch_id == 1

    def test_integration_with_actual_unlabeled_stable_batch(self):
        """Unlabeled batch with stable feature distribution returns UNLABELED_STABLE."""
        import numpy as np
        import pandas as pd
        from src.monitoring.drift_detector import FeatureDriftDetector
        from src.monitoring.performance import evaluate_batch_performance

        np.random.seed(42)
        ref_df = pd.DataFrame({
            "discount": np.random.uniform(0.0, 1.0, 500),
            "activity_flag": np.random.choice([0, 1], 500),
            "holiday_flag": np.random.choice([0, 1], 500),
            "store_id": np.random.randint(1, 10, 500),
        })
        detector = FeatureDriftDetector()
        detector.fit(ref_df)

        # Slice subset of reference data so distribution is identical (PSI ~ 0)
        batch_df = ref_df.iloc[:200].copy()
        drift_report = detector.evaluate_batch(batch_df, batch_id=2)
        perf_result = evaluate_batch_performance(y_true=None, y_pred=[0, 1] * 100)

        decision = evaluate_retraining_policy(
            drift_report=drift_report,
            performance_result=perf_result,
        )

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.UNLABELED_STABLE
        assert decision.signals.labels_available is False
        assert decision.batch_id == 2

    def test_integration_with_actual_unlabeled_drifted_batch(self):
        """Unlabeled batch with shifted feature distribution returns UNLABELED_DRIFT."""
        import numpy as np
        import pandas as pd
        from src.monitoring.drift_detector import FeatureDriftDetector
        from src.monitoring.performance import evaluate_batch_performance

        np.random.seed(42)
        ref_df = pd.DataFrame({
            "discount": np.random.uniform(0.0, 1.0, 500),
            "activity_flag": np.random.choice([0, 1], 500),
            "holiday_flag": np.random.choice([0, 1], 500),
            "store_id": np.random.randint(1, 10, 500),
        })
        detector = FeatureDriftDetector()
        detector.fit(ref_df)

        # Invert activity_flag and shift discount so PSI exceeds 0.25
        batch_df = ref_df.iloc[:200].copy()
        batch_df["activity_flag"] = 1 - batch_df["activity_flag"]
        batch_df["discount"] = 0.999
        drift_report = detector.evaluate_batch(batch_df, batch_id=3)
        perf_result = evaluate_batch_performance(y_true=None, y_pred=[0, 1] * 100)

        decision = evaluate_retraining_policy(
            drift_report=drift_report,
            performance_result=perf_result,
        )

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.UNLABELED_DRIFT
        assert decision.signals.labels_available is False
        assert decision.signals.is_drift_detected is True
        assert decision.batch_id == 3


class TestCostAwareStatefulPolicyGuards:
    """Iteration 6 Stage 6B tests: persistence, cooldown, sample volume, and proxy cost checks."""

    def test_single_batch_degradation_blip_returns_transient_watchlist(self):
        """A single degraded batch with min_consecutive_degraded=2 returns WAIT."""
        from src.cost_engine.policy_gate import (
            CostAwarePolicyConfig,
            PolicyState,
            advance_policy_state,
        )
        from src.cost_engine.pricing_proxy import estimate_proxy_cost

        drift = make_drift_report(max_psi=0.02, batch_id=1)
        perf = make_perf_result(delta_f1=0.19, labels_available=True)
        cost_est = estimate_proxy_cost(6.0)

        state = PolicyState()
        cost_cfg = CostAwarePolicyConfig(min_consecutive_degraded=2, cooldown_batches=3, min_labeled_samples=500)

        decision = evaluate_retraining_policy(
            drift_report=drift,
            performance_result=perf,
            policy_state=state,
            cost_config=cost_cfg,
            batch_labeled_samples=8325,
            cost_estimate=cost_est,
        )

        assert decision.action == PolicyAction.WAIT
        assert decision.rule_key == PolicyRuleKey.TRANSIENT_DEGRADATION_WATCHLIST
        assert "transient" in decision.reason.lower()
        assert decision.cost_analysis is not None
        assert decision.cost_analysis.consecutive_degraded_before == 0
        assert decision.cost_analysis.consecutive_degraded_after == 1
        assert decision.cost_analysis.cost_estimate == cost_est

        # Advance state and verify second consecutive degraded batch approves retraining
        state_after_1 = advance_policy_state(state, decision, batch_labeled_samples=8325)
        assert state_after_1.consecutive_degraded_batches == 1
        assert state_after_1.cumulative_new_labeled_samples == 8325

        drift_2 = make_drift_report(max_psi=0.05, batch_id=2)
        perf_2 = make_perf_result(delta_f1=0.17, labels_available=True)
        decision_2 = evaluate_retraining_policy(
            drift_report=drift_2,
            performance_result=perf_2,
            policy_state=state_after_1,
            cost_config=cost_cfg,
            batch_labeled_samples=8325,
            cost_estimate=cost_est,
        )

        assert decision_2.action == PolicyAction.APPROVE_RETRAINING
        assert decision_2.rule_key == PolicyRuleKey.SILENT_CONCEPT_DRIFT
        assert "Persistence verified (2/2" in decision_2.reason
        assert "$0.0003" in decision_2.reason
        assert decision_2.cost_analysis is not None
        assert decision_2.cost_analysis.consecutive_degraded_after == 2
        assert decision_2.cost_analysis.cumulative_labeled_samples_after == 16650

    def test_healthy_batch_resets_persistence_counter(self):
        """A healthy batch following a degraded blip resets consecutive_degraded_batches to 0."""
        from src.cost_engine.policy_gate import (
            CostAwarePolicyConfig,
            PolicyState,
            advance_policy_state,
        )

        cost_cfg = CostAwarePolicyConfig(min_consecutive_degraded=2)
        state_1 = PolicyState(consecutive_degraded_batches=1, cumulative_new_labeled_samples=1000)

        healthy_decision = evaluate_retraining_policy(
            drift_report=make_drift_report(max_psi=0.02, batch_id=2),
            performance_result=make_perf_result(delta_f1=0.02, labels_available=True),
            policy_state=state_1,
            cost_config=cost_cfg,
            batch_labeled_samples=1000,
        )
        assert healthy_decision.action == PolicyAction.SKIP
        assert healthy_decision.rule_key == PolicyRuleKey.SYSTEM_HEALTHY
        assert healthy_decision.cost_analysis is not None
        assert healthy_decision.cost_analysis.consecutive_degraded_after == 0

        state_2 = advance_policy_state(state_1, healthy_decision, batch_labeled_samples=1000)
        assert state_2.consecutive_degraded_batches == 0

    def test_cooldown_blocks_retraining_until_window_expires(self):
        """Cooldown rule blocks retraining for 3 full batches after retrain execution."""
        from src.cost_engine.policy_gate import (
            CostAwarePolicyConfig,
            PolicyState,
            advance_policy_state,
        )

        cost_cfg = CostAwarePolicyConfig(min_consecutive_degraded=1, cooldown_batches=3, min_labeled_samples=500)
        # Simulate retrain just executed on batch 2 -> batches_since_last_retrain = 0
        state = PolicyState(
            consecutive_degraded_batches=0,
            batches_since_last_retrain=0,
            cumulative_new_labeled_samples=0,
            last_retrain_batch_id=2,
        )

        # Batches 3, 4, 5 must be blocked by cooldown (0, 1, 2 < 3)
        for batch_id, expected_remaining in [(3, 3), (4, 2), (5, 1)]:
            dec = evaluate_retraining_policy(
                drift_report=make_drift_report(max_psi=0.35, batch_id=batch_id),
                performance_result=make_perf_result(delta_f1=0.25, labels_available=True),
                policy_state=state,
                cost_config=cost_cfg,
                batch_labeled_samples=600,
            )
            assert dec.action == PolicyAction.SKIP
            assert dec.rule_key == PolicyRuleKey.COOLDOWN_ACTIVE
            assert dec.cost_analysis is not None
            assert dec.cost_analysis.cooldown_active is True
            assert dec.cost_analysis.cooldown_remaining_batches == expected_remaining
            state = advance_policy_state(state, dec, batch_labeled_samples=600)

        # Batch 6 (batches_since_last_retrain == 3) clears cooldown and approves
        dec_6 = evaluate_retraining_policy(
            drift_report=make_drift_report(max_psi=0.35, batch_id=6),
            performance_result=make_perf_result(delta_f1=0.25, labels_available=True),
            policy_state=state,
            cost_config=cost_cfg,
            batch_labeled_samples=600,
        )
        assert dec_6.action == PolicyAction.APPROVE_RETRAINING
        assert dec_6.cost_analysis is not None
        assert dec_6.cost_analysis.cooldown_active is False
        assert dec_6.cost_analysis.cooldown_remaining_batches == 0

    def test_insufficient_labeled_sample_volume_defers_retraining(self):
        """Persistent degradation with cumulative labeled samples < 500 returns WAIT."""
        from src.cost_engine.policy_gate import CostAwarePolicyConfig, PolicyState

        cost_cfg = CostAwarePolicyConfig(min_consecutive_degraded=2, min_labeled_samples=500)
        state = PolicyState(consecutive_degraded_batches=1, cumulative_new_labeled_samples=200)

        dec_low = evaluate_retraining_policy(
            drift_report=make_drift_report(max_psi=0.30, batch_id=2),
            performance_result=make_perf_result(delta_f1=0.22, labels_available=True),
            policy_state=state,
            cost_config=cost_cfg,
            batch_labeled_samples=250,  # cumulative = 450 < 500
        )
        assert dec_low.action == PolicyAction.WAIT
        assert dec_low.rule_key == PolicyRuleKey.INSUFFICIENT_LABELED_VOLUME
        assert "450" in dec_low.reason and "500" in dec_low.reason

        dec_ok = evaluate_retraining_policy(
            drift_report=make_drift_report(max_psi=0.30, batch_id=2),
            performance_result=make_perf_result(delta_f1=0.22, labels_available=True),
            policy_state=state,
            cost_config=cost_cfg,
            batch_labeled_samples=300,  # cumulative = 500 >= 500
        )
        assert dec_ok.action == PolicyAction.APPROVE_RETRAINING
        assert dec_ok.rule_key == PolicyRuleKey.PERFORMANCE_DEGRADATION

    def test_optional_max_retrain_cost_cap_skips_when_exceeded(self):
        """If max_retrain_cost_usd is set and proxy cost exceeds it, return SKIP."""
        from src.cost_engine.policy_gate import CostAwarePolicyConfig, PolicyState
        from src.cost_engine.pricing_proxy import estimate_proxy_cost

        cost_cfg = CostAwarePolicyConfig(
            min_consecutive_degraded=1,
            min_labeled_samples=100,
            max_retrain_cost_usd=0.0010,
        )
        # 360 seconds at $0.17/hr = $0.0170 > $0.0010 cap
        expensive_est = estimate_proxy_cost(360.0)
        dec = evaluate_retraining_policy(
            drift_report=make_drift_report(max_psi=0.35, batch_id=1),
            performance_result=make_perf_result(delta_f1=0.25, labels_available=True),
            policy_state=PolicyState(),
            cost_config=cost_cfg,
            batch_labeled_samples=500,
            cost_estimate=expensive_est,
        )
        assert dec.action == PolicyAction.SKIP
        assert dec.rule_key == PolicyRuleKey.COST_BENEFIT_UNJUSTIFIED

    def test_missing_cost_estimate_reports_estimate_unavailable(self):
        """Missing pricing estimate reports 'Estimate Unavailable' cleanly without crashing."""
        from src.cost_engine.policy_gate import CostAwarePolicyConfig, PolicyState
        from src.cost_engine.pricing_proxy import ESTIMATE_UNAVAILABLE_LABEL, estimate_proxy_cost

        dec = evaluate_retraining_policy(
            drift_report=make_drift_report(max_psi=0.02, batch_id=2),
            performance_result=make_perf_result(delta_f1=0.20, labels_available=True),
            policy_state=PolicyState(consecutive_degraded_batches=1, cumulative_new_labeled_samples=1000),
            cost_config=CostAwarePolicyConfig(min_consecutive_degraded=2, min_labeled_samples=500),
            batch_labeled_samples=1000,
            cost_estimate=estimate_proxy_cost(None),
        )
        assert dec.action == PolicyAction.APPROVE_RETRAINING
        assert ESTIMATE_UNAVAILABLE_LABEL in dec.reason
        assert dec.cost_analysis is not None
        assert dec.cost_analysis.cost_estimate is not None
        assert dec.cost_analysis.cost_estimate.available is False

    def test_unlabeled_batch_holds_persistence_counter_and_does_not_add_samples(self):
        """Unlabeled batch emits WAIT without incrementing or resetting persistence streak."""
        from src.cost_engine.policy_gate import (
            CostAwarePolicyConfig,
            PolicyState,
            advance_policy_state,
        )

        state = PolicyState(consecutive_degraded_batches=1, cumulative_new_labeled_samples=800)
        dec = evaluate_retraining_policy(
            drift_report=make_drift_report(max_psi=0.35, batch_id=2),
            performance_result=make_perf_result(delta_f1=None, labels_available=False),
            policy_state=state,
            cost_config=CostAwarePolicyConfig(min_consecutive_degraded=2),
            batch_labeled_samples=500,
        )
        assert dec.action == PolicyAction.WAIT
        assert dec.rule_key == PolicyRuleKey.UNLABELED_DRIFT
        assert dec.cost_analysis is not None
        assert dec.cost_analysis.consecutive_degraded_after == 1
        assert dec.cost_analysis.cumulative_labeled_samples_after == 800

        next_state = advance_policy_state(state, dec, batch_labeled_samples=500)
        assert next_state.consecutive_degraded_batches == 1
        assert next_state.cumulative_new_labeled_samples == 800

    def test_advance_policy_state_resets_on_retrain_execution(self):
        """When retrain_executed=True, persistence and sample volume reset and cooldown starts at 0."""
        from src.cost_engine.policy_gate import PolicyState, advance_policy_state

        prev = PolicyState(consecutive_degraded_batches=2, cumulative_new_labeled_samples=16650)
        dec = evaluate_retraining_policy(
            drift_report=make_drift_report(max_psi=0.05, batch_id=2),
            performance_result=make_perf_result(delta_f1=0.17, labels_available=True),
        )
        after = advance_policy_state(prev, dec, batch_labeled_samples=8325, retrain_executed=True)
        assert after.consecutive_degraded_batches == 0
        assert after.batches_since_last_retrain == 0
        assert after.cumulative_new_labeled_samples == 0
        assert after.last_retrain_batch_id == 2

    def test_cost_aware_config_and_state_validation_errors(self):
        """Invalid Iteration 6 configuration or state values raise PolicyGateError."""
        from src.cost_engine.policy_gate import CostAwarePolicyConfig, PolicyState

        with pytest.raises(PolicyGateError):
            CostAwarePolicyConfig(min_consecutive_degraded=0)
        with pytest.raises(PolicyGateError):
            CostAwarePolicyConfig(cooldown_batches=-1)
        with pytest.raises(PolicyGateError):
            CostAwarePolicyConfig(min_labeled_samples=-5)
        with pytest.raises(PolicyGateError):
            CostAwarePolicyConfig(max_retrain_cost_usd=-0.01)
        with pytest.raises(PolicyGateError):
            CostAwarePolicyConfig(max_retrain_cost_usd=float("nan"))
        with pytest.raises(PolicyGateError):
            PolicyState(consecutive_degraded_batches=-1)
        with pytest.raises(PolicyGateError):
            PolicyState(batches_since_last_retrain=-1)
        with pytest.raises(PolicyGateError):
            evaluate_retraining_policy(batch_labeled_samples=-10)
