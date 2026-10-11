"""SmartRetrain Model Engine Package.

Provides model training, evaluation, and serialization capabilities.
"""

from src.model_engine.trainer import (
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TARGET_COLUMN,
    DataSplitError,
    ModelEngineError,
    ModelTrainingError,
    TrainResult,
    evaluate_model,
    load_trained_model,
    split_temporal_data,
    train_baseline_model,
)

__all__ = [
    "DEFAULT_DATE_COLUMN",
    "DEFAULT_FEATURE_COLUMNS",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_TARGET_COLUMN",
    "DataSplitError",
    "ModelEngineError",
    "ModelTrainingError",
    "TrainResult",
    "evaluate_model",
    "load_trained_model",
    "split_temporal_data",
    "train_baseline_model",
]
