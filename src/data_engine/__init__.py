"""SmartRetrain Data Engine Package."""

from src.data_engine.batch_generator import (
    BatchGenerationError,
    BatchMetadata,
    BatchSlice,
    generate_chronological_batches,
)
from src.data_engine.temporal import (
    TemporalLeakageError,
    TemporalOrderError,
    TemporalValidationError,
    check_temporal_leakage,
    verify_chronological_order,
)
from src.data_engine.validator import (
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_TARGET_COLUMN,
    DataQualityError,
    SchemaValidationError,
    validate_dataset,
)

__all__ = [
    "BatchGenerationError",
    "BatchMetadata",
    "BatchSlice",
    "DEFAULT_DATE_COLUMN",
    "DEFAULT_FEATURE_COLUMNS",
    "DEFAULT_TARGET_COLUMN",
    "DataQualityError",
    "SchemaValidationError",
    "TemporalLeakageError",
    "TemporalOrderError",
    "TemporalValidationError",
    "check_temporal_leakage",
    "generate_chronological_batches",
    "validate_dataset",
    "verify_chronological_order",
]
