"""SmartRetrain Model Engine Package.

Provides model training, evaluation, and serialization capabilities.
"""

from src.model_engine.evaluator import (
    BatchPredictionResult,
    ModelEvaluationError,
    score_batch,
    score_batch_stream,
)
from src.model_engine.quality_gate import (
    DEFAULT_MIN_F1_IMPROVEMENT,
    DEFAULT_MIN_RECALL_FLOOR,
    ModelBenchmarkMetrics,
    QualityGateConfig,
    QualityGateError,
    QualityGateReasonKey,
    QualityGateResult,
    QualityGateStatus,
    evaluate_candidate_quality_gate,
    train_and_gate_candidate,
)
from src.model_engine.trainer import (
    DEFAULT_CANDIDATE_MODEL_PATH,
    DEFAULT_CHAMPION_MODEL_PATH,
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TARGET_COLUMN,
    CandidateTrainingError,
    DataSplitError,
    ModelEngineError,
    ModelTrainingError,
    TrainResult,
    evaluate_model,
    load_trained_model,
    split_temporal_data,
    train_baseline_model,
    train_candidate_model,
)

__all__ = [
    "BatchPredictionResult",
    "CandidateTrainingError",
    "DEFAULT_CANDIDATE_MODEL_PATH",
    "DEFAULT_CHAMPION_MODEL_PATH",
    "DEFAULT_DATE_COLUMN",
    "DEFAULT_FEATURE_COLUMNS",
    "DEFAULT_MIN_F1_IMPROVEMENT",
    "DEFAULT_MIN_RECALL_FLOOR",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_TARGET_COLUMN",
    "DataSplitError",
    "ModelBenchmarkMetrics",
    "ModelEngineError",
    "ModelEvaluationError",
    "ModelTrainingError",
    "QualityGateConfig",
    "QualityGateError",
    "QualityGateReasonKey",
    "QualityGateResult",
    "QualityGateStatus",
    "TrainResult",
    "evaluate_candidate_quality_gate",
    "evaluate_model",
    "load_trained_model",
    "score_batch",
    "score_batch_stream",
    "split_temporal_data",
    "train_and_gate_candidate",
    "train_baseline_model",
    "train_candidate_model",
]
