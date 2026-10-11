"""Unit tests for SmartRetrain supervised performance monitoring engine (Iteration 4).

Validates:
1. Baseline metric defaults (DEFAULT_BASELINE_F1 = 0.6921).
2. Supervised metric calculations: F1, precision, recall with positive_class=1.
3. Delta F1 decay calculation: Delta F1 = baseline - batch.
4. Performance status thresholds: HEALTHY, MODERATE_DECAY, SEVERE_DECAY/DEGRADED.
5. Missing labels (y_true is None, empty, or all-null) returns UNLABELED without raising.
6. Zero-division handling (zero_division=0.0) when no true or predicted positives exist.
7. Validation errors for mismatched lengths, empty predictions, or non-binary labels.
8. Serialization to dictionary via to_dict().
"""

import numpy as np
import pandas as pd
import pytest

from src.monitoring.performance import (
    DEFAULT_BASELINE_F1,
    PROVISIONAL_DECAY_THRESHOLD,
    BatchPerformanceResult,
    PerformanceEvaluationError,
    PerformanceStatus,
    evaluate_batch_performance,
)


class TestSupervisedMetricsCalculation:
    """Mathematical verification of batch performance evaluation against exact ground truth."""

    def test_perfect_predictions(self):
        """When y_true == y_pred, F1, precision, recall are 1.0, and Delta F1 < 0."""
        y_true = [0, 1, 1, 0, 1]
        y_pred = [0, 1, 1, 0, 1]

        res = evaluate_batch_performance(y_true, y_pred, baseline_f1=0.6921)

        assert res.labels_available is True
        assert res.f1 == 1.0
        assert res.precision == 1.0
        assert res.recall == 1.0
        assert res.stockout_incidence == pytest.approx(3 / 5, rel=1e-4)
        assert res.delta_f1 == pytest.approx(0.6921 - 1.0, rel=1e-4)
        assert res.delta_f1 < 0  # Improvement relative to baseline
        assert res.performance_status == PerformanceStatus.HEALTHY

    def test_known_metrics_manual_calculation(self):
        """Verify metrics against exact analytical calculation.

        y_true = [1, 1, 1, 0, 0] (3 true positives)
        y_pred = [1, 1, 0, 1, 0] (3 predicted positives, 2 TP, 1 FP, 1 FN, 1 TN)
        TP = 2, FP = 1, FN = 1
        Precision = 2 / 3 = 0.666667
        Recall = 2 / 3 = 0.666667
        F1 = 2 / 3 = 0.666667
        Stockout incidence = 3 / 5 = 0.60
        """
        y_true = np.array([1, 1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 1, 0])

        res = evaluate_batch_performance(y_true, y_pred, baseline_f1=0.6921)

        assert res.labels_available is True
        assert res.precision == pytest.approx(2 / 3, rel=1e-4)
        assert res.recall == pytest.approx(2 / 3, rel=1e-4)
        assert res.f1 == pytest.approx(2 / 3, rel=1e-4)
        assert res.stockout_incidence == pytest.approx(0.60, rel=1e-4)
        assert res.delta_f1 == pytest.approx(0.6921 - (2 / 3), rel=1e-4)

    def test_zero_division_no_predicted_positives(self):
        """When y_pred is all zeros, precision and recall must not raise zero-division errors."""
        y_true = [1, 1, 0, 0]
        y_pred = [0, 0, 0, 0]

        res = evaluate_batch_performance(y_true, y_pred, baseline_f1=0.6921)

        assert res.labels_available is True
        assert res.precision == 0.0
        assert res.recall == 0.0
        assert res.f1 == 0.0
        assert res.delta_f1 == pytest.approx(0.6921, rel=1e-4)
        assert res.performance_status in [PerformanceStatus.DEGRADED, PerformanceStatus.SEVERE_DECAY]

    def test_zero_division_no_true_positives(self):
        """When y_true is all zeros and y_pred predicts positives, recall is 0.0."""
        y_true = [0, 0, 0, 0]
        y_pred = [1, 0, 0, 0]

        res = evaluate_batch_performance(y_true, y_pred, baseline_f1=0.6921)

        assert res.labels_available is True
        assert res.precision == 0.0
        assert res.recall == 0.0
        assert res.f1 == 0.0
        assert res.stockout_incidence == 0.0


class TestPerformanceDegradationThresholds:
    """Verification of status classification based on Delta F1 thresholds."""

    def test_healthy_status_when_delta_f1_small(self):
        """Small decay (<= moderate_threshold) is classified as HEALTHY."""
        # baseline = 0.70, batch F1 = 0.68 -> delta = +0.02 <= 0.05
        y_true = [1, 1, 1, 1, 0, 0]
        # construct predictions that yield desired F1
        res = evaluate_batch_performance(
            y_true=y_true,
            y_pred=[1, 1, 1, 1, 0, 0],
            baseline_f1=1.0,  # delta = 1.0 - 1.0 = 0.0
            moderate_threshold=0.05,
            decay_threshold=0.15,
        )
        assert res.delta_f1 == 0.0
        assert res.performance_status == PerformanceStatus.HEALTHY

    def test_moderate_decay_status(self):
        """Decay between moderate_threshold (0.05) and decay_threshold (0.15)."""
        # We can test status with controlled inputs:
        # baseline = 0.80, batch F1 = 2/3 ~ 0.6667 -> delta = 0.1333 (between 0.05 and 0.15)
        y_true = [1, 1, 1, 0, 0]
        y_pred = [1, 1, 0, 1, 0]  # F1 = 2/3 ~ 0.66667

        res = evaluate_batch_performance(
            y_true=y_true,
            y_pred=y_pred,
            baseline_f1=0.75,  # delta = 0.75 - 0.6667 = 0.0833
            moderate_threshold=0.05,
            decay_threshold=0.15,
        )
        assert res.delta_f1 == pytest.approx(0.75 - (2 / 3), rel=1e-3)
        assert res.performance_status == PerformanceStatus.MODERATE_DECAY

    def test_severe_decay_status(self):
        """Decay exceeding decay_threshold (0.15) triggers SEVERE_DECAY / DEGRADED."""
        y_true = [1, 1, 1, 0, 0]
        y_pred = [1, 1, 0, 1, 0]  # F1 = 2/3 ~ 0.66667

        res = evaluate_batch_performance(
            y_true=y_true,
            y_pred=y_pred,
            baseline_f1=0.90,  # delta = 0.90 - 0.6667 = 0.2333 > 0.15
            moderate_threshold=0.05,
            decay_threshold=0.15,
        )
        assert res.delta_f1 == pytest.approx(0.90 - (2 / 3), rel=1e-3)
        assert res.performance_status == PerformanceStatus.SEVERE_DECAY


class TestUnlabeledBatchHandling:
    """Verification that unlabeled or delayed batches do not crash evaluation."""

    def test_y_true_none_returns_unlabeled(self):
        """When y_true is None, evaluation returns an UNLABELED result without error."""
        y_pred = [0, 1, 0, 1]
        res = evaluate_batch_performance(y_true=None, y_pred=y_pred)

        assert res.labels_available is False
        assert res.f1 is None
        assert res.precision is None
        assert res.recall is None
        assert res.stockout_incidence is None
        assert res.delta_f1 is None
        assert res.performance_status == PerformanceStatus.UNLABELED

    def test_y_true_empty_returns_unlabeled(self):
        """When y_true is an empty list or Series, result is UNLABELED."""
        res = evaluate_batch_performance(y_true=[], y_pred=[0, 1])
        assert res.labels_available is False
        assert res.performance_status == PerformanceStatus.UNLABELED

        res_series = evaluate_batch_performance(y_true=pd.Series([], dtype=int), y_pred=[0, 1])
        assert res_series.labels_available is False
        assert res_series.performance_status == PerformanceStatus.UNLABELED

    def test_y_true_all_null_returns_unlabeled(self):
        """When y_true contains only NaN / None values, result is UNLABELED."""
        y_true = pd.Series([np.nan, np.nan, np.nan])
        res = evaluate_batch_performance(y_true=y_true, y_pred=[0, 1, 0])

        assert res.labels_available is False
        assert res.performance_status == PerformanceStatus.UNLABELED


class TestValidationAndErrorHandling:
    """Verification that malformed labels or predictions raise PerformanceEvaluationError."""

    def test_mismatched_lengths_raises(self):
        """Mismatched y_true and y_pred lengths raise PerformanceEvaluationError."""
        with pytest.raises(PerformanceEvaluationError, match="Dimension mismatch"):
            evaluate_batch_performance([0, 1], [0, 1, 0])

    def test_empty_y_pred_raises(self):
        """Empty y_pred raises PerformanceEvaluationError."""
        with pytest.raises(PerformanceEvaluationError, match="must be a non-empty 1D array"):
            evaluate_batch_performance([0, 1], [])

    def test_none_y_pred_raises(self):
        """None y_pred raises PerformanceEvaluationError."""
        with pytest.raises(PerformanceEvaluationError, match="cannot be None"):
            evaluate_batch_performance([0, 1], None)

    def test_non_binary_y_true_raises(self):
        """Target values outside {0, 1} raise PerformanceEvaluationError."""
        with pytest.raises(PerformanceEvaluationError, match="must be binary values in {0, 1}"):
            evaluate_batch_performance([0, 2, 1], [0, 1, 1])

        with pytest.raises(PerformanceEvaluationError, match="must be binary values in {0, 1}"):
            evaluate_batch_performance([0.5, 0.2, 0.9], [0, 1, 1])

    def test_non_binary_y_pred_raises(self):
        """Predicted values outside {0, 1} raise PerformanceEvaluationError."""
        with pytest.raises(PerformanceEvaluationError, match="Predictions must contain only binary values in {0, 1}"):
            evaluate_batch_performance([0, 1, 1], [0, 2, 1])


class TestBatchPerformanceResultSerialization:
    """Verification of serialization contracts and defaults."""

    def test_defaults(self):
        """Verify module constants."""
        assert DEFAULT_BASELINE_F1 == pytest.approx(0.6921, rel=1e-4)
        assert PROVISIONAL_DECAY_THRESHOLD == pytest.approx(0.15, rel=1e-4)

    def test_to_dict_labeled(self):
        """Ensure to_dict produces clean serializable dictionary with string enum."""
        res = evaluate_batch_performance([0, 1], [0, 1], baseline_f1=0.6921)
        d = res.to_dict()

        assert d["labels_available"] is True
        assert d["f1"] == 1.0
        assert d["precision"] == 1.0
        assert d["recall"] == 1.0
        assert d["stockout_incidence"] == 0.5
        assert d["performance_status"] == "healthy"
        assert d["baseline_f1"] == 0.6921

    def test_to_dict_unlabeled(self):
        """Ensure to_dict on unlabeled batch serializes safely."""
        res = evaluate_batch_performance(None, [0, 1])
        d = res.to_dict()

        assert d["labels_available"] is False
        assert d["f1"] is None
        assert d["precision"] is None
        assert d["recall"] is None
        assert d["performance_status"] == "unlabeled"
