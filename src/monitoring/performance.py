"""SmartRetrain Monitoring Package: Supervised Model Performance Evaluation (Iteration 4).

Tracks supervised classification metrics (F1, Precision, Recall) and performance degradation (decay)
across sequential chronological batch slices:
- Uses positive class label 1 explicitly.
- Safely handles zero-division via zero_division=0.0.
- Calculates F1 decay: delta_f1 = baseline_f1 - batch_f1 (positive = performance drop).
- Evaluates against an explicit model-specific measured baseline; unknown baselines stay unavailable.
- Supports provisional decay thresholds (default: 0.15 hypothesis for significant decay).
- Handles missing or delayed ground-truth labels gracefully without throwing exceptions.
- Validates binary labels strictly, rejecting malformed, continuous, or out-of-domain targets.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Sequence
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


# Historical experiment benchmark retained for compatibility, not a production fallback.
DEFAULT_BASELINE_F1: float = 0.6921

# Provisional hypothesis threshold: performance drop delta_f1 >= 0.15 signals significant degradation
PROVISIONAL_DECAY_THRESHOLD: float = 0.15


class PerformanceEvaluationError(Exception):
    """Raised when ground truth target validation encounters malformed or non-binary data."""
    pass


class PerformanceStatus(str, Enum):
    """Qualitative status describing model performance relative to baseline."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    MODERATE_DECAY = "moderate_decay"
    SEVERE_DECAY = "severe_decay"
    UNLABELED = "unlabeled"
    BASELINE_UNAVAILABLE = "baseline_unavailable"


@dataclass(frozen=True)
class BatchPerformanceResult:
    """Immutable result contract summarizing supervised model performance on a batch.

    Attributes:
        f1: F1 score for positive class 1, or None if labels are unavailable.
        precision: Precision for positive class 1, or None if labels are unavailable.
        recall: Recall for positive class 1, or None if labels are unavailable.
        stockout_incidence: Ground-truth positive class rate, or None if labels are unavailable.
        labels_available: True if valid ground truth labels are present for this batch.
        delta_f1: Performance decay (baseline_f1 - f1), or None if labels or baseline unavailable.
        performance_status: Qualitative health assessment (healthy, degraded, unlabeled, etc.).
        baseline_f1: Reference baseline F1 score used for decay comparison.
        decay_threshold: Provisional threshold used to evaluate significant decay.
        message: Explanatory summary text describing the evaluation outcome.
    """
    f1: Optional[float]
    precision: Optional[float]
    recall: Optional[float]
    stockout_incidence: Optional[float]
    labels_available: bool
    delta_f1: Optional[float]
    performance_status: PerformanceStatus
    baseline_f1: Optional[float] = None
    decay_threshold: Optional[float] = None
    message: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert result to a clean, JSON-serializable dictionary."""
        return {
            "f1": round(float(self.f1), 4) if self.f1 is not None else None,
            "precision": round(float(self.precision), 4) if self.precision is not None else None,
            "recall": round(float(self.recall), 4) if self.recall is not None else None,
            "stockout_incidence": round(float(self.stockout_incidence), 4) if self.stockout_incidence is not None else None,
            "labels_available": self.labels_available,
            "delta_f1": round(float(self.delta_f1), 4) if self.delta_f1 is not None else None,
            "performance_status": self.performance_status.value,
            "baseline_f1": round(float(self.baseline_f1), 4) if self.baseline_f1 is not None else None,
            "decay_threshold": round(float(self.decay_threshold), 4) if self.decay_threshold is not None else None,
            "message": self.message,
        }


def evaluate_batch_performance(
    y_true: Optional[Sequence[Any] | np.ndarray | pd.Series],
    y_pred: Sequence[Any] | np.ndarray | pd.Series,
    baseline_f1: Optional[float] = None,
    decay_threshold: float = PROVISIONAL_DECAY_THRESHOLD,
    moderate_threshold: Optional[float] = None,
    pos_label: int = 1,
) -> BatchPerformanceResult:
    """Evaluate batch predictions against ground truth labels with decay tracking.

    Args:
        y_true: Ground truth binary target sequence, or None if batch is unlabeled.
        y_pred: Model predictions sequence (binary 0 or 1).
        baseline_f1: Measured model-specific baseline, or None when evidence is unavailable.
        decay_threshold: Hypothesis threshold for significant decay. Defaults to 0.15.
        moderate_threshold: Optional lower threshold for intermediate moderate decay.
        pos_label: Target class considered positive. Defaults to 1 (stockout).

    Returns:
        BatchPerformanceResult containing metrics, decay telemetry, and status.

    Raises:
        PerformanceEvaluationError: If predictions are invalid, lengths mismatch,
            or labels contain malformed non-binary values.
    """
    if y_pred is None:
        raise PerformanceEvaluationError("Predictions y_pred cannot be None.")

    try:
        pred_arr = np.asarray(y_pred, dtype=float)
    except (ValueError, TypeError) as e:
        raise PerformanceEvaluationError(f"Cannot convert predictions to numeric array: {e}") from e

    if pred_arr.ndim != 1 or len(pred_arr) == 0:
        raise PerformanceEvaluationError("Predictions y_pred must be a non-empty 1D array.")

    # Validate predictions binary values
    unique_preds = set(np.unique(pred_arr))
    if not unique_preds.issubset({0, 1, 0.0, 1.0}):
        raise PerformanceEvaluationError(
            f"Predictions must contain only binary values in {{0, 1}}, got {unique_preds}."
        )

    # Handle unlabeled batch case: y_true is None, empty, or all NaN
    if y_true is None:
        return BatchPerformanceResult(
            f1=None,
            precision=None,
            recall=None,
            stockout_incidence=None,
            labels_available=False,
            delta_f1=None,
            performance_status=PerformanceStatus.UNLABELED,
            baseline_f1=baseline_f1,
            decay_threshold=decay_threshold,
            message="Ground-truth labels unavailable for this batch; supervised metrics bypassed.",
        )

    true_series = pd.Series(y_true)
    # Check if empty or all-null
    if len(true_series) == 0 or true_series.dropna().empty:
        return BatchPerformanceResult(
            f1=None,
            precision=None,
            recall=None,
            stockout_incidence=None,
            labels_available=False,
            delta_f1=None,
            performance_status=PerformanceStatus.UNLABELED,
            baseline_f1=baseline_f1,
            decay_threshold=decay_threshold,
            message="Evaluation batch contains 0 labeled rows; supervised metrics bypassed.",
        )

    if len(true_series) != len(pred_arr):
        raise PerformanceEvaluationError(
            f"Dimension mismatch: ground truth labels ({len(true_series)}) != predictions ({len(pred_arr)})."
        )

    if true_series.isna().any():
        raise PerformanceEvaluationError("Ground truth labels contain NaN or missing values.")

    # Validate target labels are strictly binary
    unique_trues = set(true_series.unique())
    if not unique_trues.issubset({0, 1, 0.0, 1.0}):
        raise PerformanceEvaluationError(
            f"Ground truth target labels must be binary values in {{0, 1}}, found: {unique_trues}."
        )

    true_arr = true_series.values.astype(int)
    pred_arr = pred_arr.astype(int)

    # Supervised classification metrics for positive class 1
    f1 = float(f1_score(true_arr, pred_arr, pos_label=pos_label, zero_division=0.0))
    precision = float(precision_score(true_arr, pred_arr, pos_label=pos_label, zero_division=0.0))
    recall = float(recall_score(true_arr, pred_arr, pos_label=pos_label, zero_division=0.0))
    stockout_incidence = float((true_arr == pos_label).mean())

    # F1 decay computation: baseline - batch (positive means performance dropped)
    delta_f1 = float(baseline_f1 - f1) if baseline_f1 is not None else None

    # Performance status resolution
    if delta_f1 is not None:
        if moderate_threshold is not None:
            if delta_f1 >= decay_threshold:
                perf_status = PerformanceStatus.SEVERE_DECAY
                msg = f"Severe performance decay: delta_F1={delta_f1:.4f} exceeds threshold ({decay_threshold})."
            elif delta_f1 >= moderate_threshold:
                perf_status = PerformanceStatus.MODERATE_DECAY
                msg = f"Moderate performance decay: delta_F1={delta_f1:.4f} in [{moderate_threshold}, {decay_threshold})."
            else:
                perf_status = PerformanceStatus.HEALTHY
                msg = f"Model performance healthy: delta_F1={delta_f1:.4f} within threshold ({decay_threshold})."
        else:
            if delta_f1 >= decay_threshold:
                perf_status = PerformanceStatus.DEGRADED
                msg = f"Performance degradation detected: delta_F1={delta_f1:.4f} exceeds threshold ({decay_threshold})."
            else:
                perf_status = PerformanceStatus.HEALTHY
                msg = f"Model performance healthy: delta_F1={delta_f1:.4f} within threshold ({decay_threshold})."
    else:
        perf_status = PerformanceStatus.BASELINE_UNAVAILABLE
        msg = f"Batch F1={f1:.4f}; baseline unavailable, so performance decay cannot be assessed."

    return BatchPerformanceResult(
        f1=f1,
        precision=precision,
        recall=recall,
        stockout_incidence=stockout_incidence,
        labels_available=True,
        delta_f1=delta_f1,
        performance_status=perf_status,
        baseline_f1=baseline_f1,
        decay_threshold=decay_threshold,
        message=msg,
    )
