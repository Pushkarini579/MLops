"""SmartRetrain Model Engine: Batch Inference & Evaluation (Iteration 2).

Evaluates a fixed Champion Model against sequential chronological batch slices:
- Executes batch prediction without calling fit() or retraining.
- Uses positive class label 1 explicitly for probabilities and metrics.
- Computes F1, Precision, Recall, and actual stockout incidence.
- Profiles prediction runtime and RAM consumption via the Cost Engine profiler.
- Generates compact, JSON-serializable evaluation summaries without storing large arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.cost_engine.profiler import ProfileResult, profile_execution

if TYPE_CHECKING:
    from src.data_engine.batch_generator import BatchSlice


class ModelEvaluationError(Exception):
    """Raised when batch inference or evaluation fails."""
    pass


@dataclass(frozen=True)
class BatchPredictionResult:
    """Immutable result contract summarizing predictions on a chronological batch.

    Attributes:
        batch_id: 1-indexed sequential batch identifier.
        start_date: Start date of the batch (YYYY-MM-DD).
        end_date: End date of the batch (YYYY-MM-DD).
        row_count: Total observations in the batch.
        metrics: Dictionary containing 'f1', 'precision', and 'recall'.
        stockout_incidence: Ground-truth positive rate in this batch.
        predicted_stockout_rate: Predicted positive rate by model.
        profile: Dictionary capturing duration_seconds, peak_ram_mb, additional_ram_mb.
        predictions_summary: Summary distribution of predictions without raw arrays.
    """
    batch_id: int
    start_date: str
    end_date: str
    row_count: int
    metrics: dict[str, Optional[float]]
    stockout_incidence: Optional[float]
    predicted_stockout_rate: float
    profile: dict[str, Any]
    predictions_summary: dict[str, Any]
    labels_available: bool = True
    model_version: Optional[str] = None
    model_sha256: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert result to clean, JSON-serializable dictionary."""
        return {
            "batch_id": self.batch_id,
            "model_version": self.model_version,
            "model_sha256": self.model_sha256,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "row_count": self.row_count,
            "metrics": {
                "f1": round(float(self.metrics["f1"]), 4) if self.metrics.get("f1") is not None else None,
                "precision": round(float(self.metrics["precision"]), 4) if self.metrics.get("precision") is not None else None,
                "recall": round(float(self.metrics["recall"]), 4) if self.metrics.get("recall") is not None else None,
            },
            "stockout_incidence": round(float(self.stockout_incidence), 4) if self.stockout_incidence is not None else None,
            "predicted_stockout_rate": round(float(self.predicted_stockout_rate), 4),
            "profile": {
                "duration_seconds": round(float(self.profile["duration_seconds"]), 4),
                "peak_ram_mb": round(float(self.profile["peak_ram_mb"]), 2),
                "additional_ram_mb": round(float(self.profile.get("additional_ram_mb", 0.0)), 2),
            },
            "predictions_summary": self.predictions_summary,
            "labels_available": self.labels_available,
        }


def score_batch(model: Any, batch: BatchSlice) -> BatchPredictionResult:
    """Evaluate a fixed model on a chronological batch slice without retraining.

    Args:
        model: Trained estimator implementing predict (e.g. fitted RandomForestClassifier).
        batch: BatchSlice containing metadata, feature matrix X, and target series y.

    Returns:
        BatchPredictionResult containing metrics, incidence, profiling, and summary.

    Raises:
        ModelEvaluationError: If model cannot predict or batch data is invalid.
    """
    if model is None:
        raise ModelEvaluationError("Model cannot be None.")

    if not hasattr(model, "predict"):
        raise ModelEvaluationError(
            f"Provided model of type {type(model).__name__} does not implement 'predict'."
        )

    if not hasattr(batch, "X") or not hasattr(batch, "metadata"):
        raise ModelEvaluationError(f"Expected BatchSlice with X and metadata; got {type(batch).__name__}.")

    if batch.X.empty:
        raise ModelEvaluationError(f"Batch {batch.metadata.batch_id} feature matrix X is empty.")

    # Profile prediction execution
    try:
        with profile_execution() as prof:
            y_pred = model.predict(batch.X)

            pos_proba = None
            if hasattr(model, "predict_proba"):
                try:
                    proba_matrix = model.predict_proba(batch.X)
                    classes = list(getattr(model, "classes_", []))
                    if 1 in classes:
                        pos_idx = classes.index(1)
                        pos_proba = proba_matrix[:, pos_idx]
                    elif proba_matrix.ndim == 2 and proba_matrix.shape[1] >= 2:
                        pos_proba = proba_matrix[:, 1]
                except Exception:
                    pos_proba = None
        prof_res = prof.result
    except Exception as e:
        raise ModelEvaluationError(f"Inference execution failed on batch {batch.metadata.batch_id}: {e}") from e

    # Check if ground-truth labels are available
    has_labels = hasattr(batch, "y") and batch.y is not None
    if has_labels:
        try:
            y_ser = pd.Series(batch.y)
            if len(y_ser) == 0 or y_ser.dropna().empty:
                has_labels = False
        except Exception:
            has_labels = False

    if has_labels:
        # Calculate supervised evaluation metrics for positive class 1
        y_true = np.asarray(batch.y)
        f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0.0))
        precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0.0))
        recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0.0))
        stockout_incidence = float((y_true == 1).mean()) if len(y_true) > 0 else 0.0
        true_stockout_count = int((y_true == 1).sum())
        true_instock_count = int((y_true == 0).sum())
        metrics_dict: dict[str, Optional[float]] = {"f1": f1, "precision": precision, "recall": recall}
    else:
        metrics_dict = {"f1": None, "precision": None, "recall": None}
        stockout_incidence = None
        true_stockout_count = None
        true_instock_count = None

    # Calculate predicted rate
    predicted_stockout_rate = float((y_pred == 1).mean()) if len(y_pred) > 0 else 0.0

    # Predictions summary without retaining full prediction arrays
    predictions_summary: dict[str, Any] = {
        "predicted_stockout_count": int((y_pred == 1).sum()),
        "predicted_instock_count": int((y_pred == 0).sum()),
        "true_stockout_count": true_stockout_count,
        "true_instock_count": true_instock_count,
        "mean_positive_probability": (
            round(float(pos_proba.mean()), 4) if pos_proba is not None else None
        ),
    }

    return BatchPredictionResult(
        batch_id=batch.metadata.batch_id,
        start_date=batch.metadata.start_date,
        end_date=batch.metadata.end_date,
        row_count=batch.metadata.row_count,
        metrics=metrics_dict,
        stockout_incidence=stockout_incidence,
        predicted_stockout_rate=predicted_stockout_rate,
        profile={
            "duration_seconds": prof_res.duration_seconds,
            "peak_ram_mb": prof_res.peak_ram_mb,
            "additional_ram_mb": prof_res.additional_ram_mb,
        },
        predictions_summary=predictions_summary,
        labels_available=has_labels,
    )


def score_batch_stream(
    model: Any,
    batches: list[BatchSlice],
) -> list[BatchPredictionResult]:
    """Score a sequence of chronological batches using the fixed Champion Model.

    Args:
        model: Trained Champion Model instance.
        batches: Chronological sequence of BatchSlice objects.

    Returns:
        List of BatchPredictionResult objects in sequential batch order.
    """
    results: list[BatchPredictionResult] = []
    for batch in batches:
        res = score_batch(model=model, batch=batch)
        results.append(res)
    return results
