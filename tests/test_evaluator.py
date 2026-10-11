"""Automated Tests for Batch Evaluator Module (Iteration 2).

Tests:
- score_batch and score_batch_stream on fixed model without calling fit().
- Model parameters and instance immutability.
- Positive-class 1 probability extraction.
- F1, precision, recall, and actual stockout incidence calculations.
- Profile measurements (wall-clock time and memory).
- Exception handling for missing models, empty batches, and invalid inputs.
"""

from unittest.mock import MagicMock
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.data_engine.batch_generator import BatchMetadata, BatchSlice
from src.model_engine.evaluator import (
    BatchPredictionResult,
    ModelEvaluationError,
    score_batch,
    score_batch_stream,
)


@pytest.fixture
def mock_batch_slice() -> BatchSlice:
    """Fixture providing a synthetic BatchSlice with known labels and features."""
    X = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "f2": [0.5, 0.8, 0.2, 0.9, 0.1, 0.4],
    })
    y = pd.Series([0, 1, 0, 1, 0, 0], name="is_stockout")
    df = X.copy()
    df["dt"] = "2024-05-27"
    df["is_stockout"] = y

    metadata = BatchMetadata(
        batch_id=1,
        start_date="2024-05-27",
        end_date="2024-05-27",
        row_count=6,
        unique_dates=1,
    )
    return BatchSlice(metadata=metadata, df=df, X=X, y=y)


def test_score_batch_fixed_model_no_retraining(mock_batch_slice: BatchSlice):
    """Verify that score_batch does not call fit() and preserves model parameters."""
    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(mock_batch_slice.X, mock_batch_slice.y)
    initial_params = rf.get_params()

    # Wrap fit in a mock spy to ensure it is never called
    rf.fit = MagicMock(side_effect=RuntimeError("fit() must not be called!"))

    result = score_batch(rf, mock_batch_slice)

    # Assert fit was never called
    rf.fit.assert_not_called()
    assert rf.get_params() == initial_params

    # Assert result structure
    assert isinstance(result, BatchPredictionResult)
    assert result.batch_id == 1
    assert result.row_count == 6
    assert 0.0 <= result.metrics["f1"] <= 1.0
    assert 0.0 <= result.metrics["precision"] <= 1.0
    assert 0.0 <= result.metrics["recall"] <= 1.0
    assert result.stockout_incidence == pytest.approx(2 / 6, rel=1e-3)
    assert result.profile["duration_seconds"] > 0
    assert result.profile["peak_ram_mb"] > 0


def test_score_batch_positive_class_1_probability(mock_batch_slice: BatchSlice):
    """Verify that positive class probability is selected explicitly using class label 1."""
    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(mock_batch_slice.X, mock_batch_slice.y)

    result = score_batch(rf, mock_batch_slice)
    summary = result.predictions_summary

    assert "mean_positive_probability" in summary
    assert summary["mean_positive_probability"] is not None
    assert 0.0 <= summary["mean_positive_probability"] <= 1.0
    assert summary["predicted_stockout_count"] + summary["predicted_instock_count"] == 6


def test_score_batch_model_without_predict_proba():
    """Verify models without predict_proba still compute metrics safely."""
    class DummyPredictor:
        classes_ = [0, 1]

        def predict(self, X):
            return np.array([0, 1, 0, 1, 0, 0])

    X = pd.DataFrame({"f1": [1, 2, 3, 4, 5, 6]})
    y = pd.Series([0, 1, 0, 1, 0, 0])
    batch = BatchSlice(
        metadata=BatchMetadata(1, "2024-05-27", "2024-05-27", 6, 1),
        df=pd.DataFrame(),
        X=X,
        y=y,
    )

    result = score_batch(DummyPredictor(), batch)
    assert result.metrics["f1"] == 1.0
    assert result.predictions_summary["mean_positive_probability"] is None


def test_score_batch_stream_multiple_batches():
    """Verify score_batch_stream evaluates sequential batches in order."""
    rf = RandomForestClassifier(n_estimators=5, random_state=42)
    X = pd.DataFrame({"f1": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 0, 1])
    rf.fit(X, y)

    b1 = BatchSlice(BatchMetadata(1, "2024-05-27", "2024-06-10", 4, 15), pd.DataFrame(), X, y)
    b2 = BatchSlice(BatchMetadata(2, "2024-06-11", "2024-06-25", 4, 15), pd.DataFrame(), X, y)

    results = score_batch_stream(rf, [b1, b2])
    assert len(results) == 2
    assert results[0].batch_id == 1
    assert results[1].batch_id == 2


def test_score_batch_invalid_inputs_raise():
    """Verify that None models or empty feature matrices raise ModelEvaluationError."""
    batch = BatchSlice(BatchMetadata(1, "2024-05-27", "2024-05-27", 0, 1), pd.DataFrame(), pd.DataFrame(), pd.Series())
    with pytest.raises(ModelEvaluationError, match="Model cannot be None"):
        score_batch(None, batch)

    with pytest.raises(ModelEvaluationError, match="feature matrix X is empty"):
        score_batch(MagicMock(predict=lambda x: [0]), batch)


def test_score_batch_unlabeled_batch_slice():
    """Verify that score_batch gracefully handles unlabelled batches (y is None or all-null)."""
    rf = RandomForestClassifier(n_estimators=5, random_state=42)
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0]})
    y_train = pd.Series([0, 1, 0, 1])
    rf.fit(X, y_train)

    # 1. y is explicitly None
    unlabeled_batch = BatchSlice(
        metadata=BatchMetadata(1, "2024-05-27", "2024-06-10", 4, 15),
        df=pd.DataFrame(),
        X=X,
        y=None,
    )
    result = score_batch(rf, unlabeled_batch)

    assert result.labels_available is False
    assert result.metrics["f1"] is None
    assert result.metrics["precision"] is None
    assert result.metrics["recall"] is None
    assert result.stockout_incidence is None
    assert result.predictions_summary["predicted_stockout_count"] + result.predictions_summary["predicted_instock_count"] == 4
    assert result.profile["duration_seconds"] > 0

    # 2. y is all-null Series
    null_y_batch = BatchSlice(
        metadata=BatchMetadata(2, "2024-06-11", "2024-06-25", 4, 15),
        df=pd.DataFrame(),
        X=X,
        y=pd.Series([np.nan, np.nan, np.nan, np.nan]),
    )
    result_null = score_batch(rf, null_y_batch)
    assert result_null.labels_available is False
    assert result_null.metrics["f1"] is None
    assert result_null.stockout_incidence is None

    # 3. Serialization to_dict() contract
    d = result.to_dict()
    assert d["labels_available"] is False
    assert d["metrics"]["f1"] is None
    assert d["stockout_incidence"] is None
