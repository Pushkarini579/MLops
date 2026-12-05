"""SmartRetrain Data Engine: Chronological Batch Generator (Iteration 2).

Partitions tabular time-series datasets into a reference training window and
sequential chronological evaluation batches:
- Partitions by distinct calendar dates, preserving all records for each date.
- Guarantees complete row conservation: reference rows + sum(batch rows) == total rows.
- Enforces strict chronological boundaries and zero leakage between partitions.
- Decouples raw DataFrame from model feature matrix X (excluding dt).
- Immutability: Pure slicing without modifying input DataFrame.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional
import pandas as pd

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
)

from src.data_engine.contracts import binary_label_series, parse_calendar_dates

DEFAULT_MIN_LABELED_SAMPLES: int = 500


class BatchGenerationError(ValueError):
    """Raised when data cannot be partitioned into valid chronological batches."""
    pass


@dataclass(frozen=True)
class BatchMetadata:
    """Immutable metadata contract describing a chronological evaluation batch.

    Attributes:
        batch_id: 1-indexed sequential batch identifier (1, 2, ...).
        start_date: First date in batch (ISO YYYY-MM-DD string).
        end_date: Last date in batch (ISO YYYY-MM-DD string).
        row_count: Total observations in this batch.
        unique_dates: Number of distinct calendar dates in this batch.
    """
    batch_id: int
    start_date: str
    end_date: str
    row_count: int
    unique_dates: int

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to JSON-serializable dictionary."""
        return {
            "batch_id": self.batch_id,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "row_count": self.row_count,
            "unique_dates": self.unique_dates,
        }


@dataclass(frozen=True)
class BatchSlice:
    """Immutable contract holding a chronological batch partition and feature matrices.

    Attributes:
        metadata: BatchMetadata describing the temporal bounds and row count.
        df: Unmodified DataFrame partition containing all original columns.
        X: Feature matrix containing only model features (excluding 'dt' and target).
        y: Target series (possibly partial), or None when the target column is absent.
    """
    metadata: BatchMetadata
    df: pd.DataFrame
    X: pd.DataFrame
    y: Optional[pd.Series]


def generate_chronological_batches(
    df: pd.DataFrame,
    ref_days: int = 60,
    batch_days: int = 15,
    date_col: str = DEFAULT_DATE_COLUMN,
    feature_cols: Sequence[str] = DEFAULT_FEATURE_COLUMNS,
    target_col: str = DEFAULT_TARGET_COLUMN,
    verify_order: bool = True,
) -> tuple[pd.DataFrame, list[BatchSlice]]:
    """Partition a tabular dataset into an initial reference window and sequential batches.

    Partitioning is strictly governed by distinct calendar dates. All observations
    for a given date reside entirely within the same partition.

    Args:
        df: Input DataFrame containing tabular time-series records.
        ref_days: Number of distinct initial calendar dates for reference window. Default 60.
        batch_days: Number of distinct calendar dates per evaluation batch. Default 15.
        date_col: Column name containing date values. Default 'dt'.
        feature_cols: Column names to include in feature matrix X. Default 10 features.
        target_col: Column name containing target label. Default 'is_stockout'.
        verify_order: If True, asserts chronological ordering before partitioning.

    Returns:
        tuple of (reference_df, list_of_batch_slices):
            - reference_df: DataFrame containing the first ref_days of records.
            - list_of_batch_slices: List of BatchSlice objects for sequential evaluation.

    Raises:
        BatchGenerationError: If parameters are invalid, dataset has insufficient dates,
            or required columns are missing.
    """
    if not isinstance(df, pd.DataFrame):
        raise BatchGenerationError(f"Expected pandas DataFrame, got {type(df).__name__}.")

    if df.empty:
        raise BatchGenerationError("Input DataFrame is empty; cannot generate batches.")

    if not isinstance(ref_days, int) or isinstance(ref_days, bool) or ref_days <= 0:
        raise BatchGenerationError(f"ref_days must be a positive integer, got {ref_days}.")

    if not isinstance(batch_days, int) or isinstance(batch_days, bool) or batch_days <= 0:
        raise BatchGenerationError(f"batch_days must be a positive integer, got {batch_days}.")

    if date_col not in df.columns:
        raise BatchGenerationError(f"Date column '{date_col}' not found in DataFrame columns.")

    if not df.columns.is_unique:
        raise BatchGenerationError("Duplicate column names are not permitted.")
    if date_col in feature_cols or target_col in feature_cols:
        raise BatchGenerationError("Feature columns must exclude date and target columns.")
    try:
        parsed_dates = parse_calendar_dates(df[date_col])
        binary_label_series(df[target_col] if target_col in df.columns else None)
    except ValueError as exc:
        raise BatchGenerationError(str(exc)) from exc

    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise BatchGenerationError(f"Feature columns missing from DataFrame: {missing_features}.")

    if verify_order:
        try:
            verify_chronological_order(df, date_col=date_col)
        except (TemporalValidationError, TemporalOrderError) as e:
            raise BatchGenerationError(f"Temporal order verification failed: {e}") from e

    # Extract distinct calendar dates preserving chronological order
    unique_dates = list(pd.Series(parsed_dates.unique()).sort_values())
    total_dates = len(unique_dates)

    if total_dates < ref_days + batch_days:
        raise BatchGenerationError(
            f"Insufficient distinct dates in dataset ({total_dates} dates). "
            f"Requires at least {ref_days + batch_days} dates ({ref_days} ref + {batch_days} batch)."
        )

    # 1. Reference window dates (Days 1 to ref_days)
    ref_dates_list = unique_dates[:ref_days]
    ref_dates_set = set(ref_dates_list)
    reference_df = df[parsed_dates.isin(ref_dates_set)].copy()

    # 2. Evaluation batch dates (Subsequent chunks of batch_days)
    eval_dates_list = unique_dates[ref_days:]
    batches: list[BatchSlice] = []

    batch_idx = 1
    for i in range(0, len(eval_dates_list), batch_days):
        batch_date_chunk = eval_dates_list[i : i + batch_days]
        batch_dates_set = set(batch_date_chunk)
        batch_df = df[parsed_dates.isin(batch_dates_set)].copy()

        # Enforce temporal leakage protection
        if batches:
            check_temporal_leakage(batches[-1].df, batch_df, date_col=date_col)
        else:
            check_temporal_leakage(reference_df, batch_df, date_col=date_col)

        metadata = BatchMetadata(
            batch_id=batch_idx,
            start_date=batch_date_chunk[0].strftime("%Y-%m-%d"),
            end_date=batch_date_chunk[-1].strftime("%Y-%m-%d"),
            row_count=len(batch_df),
            unique_dates=len(batch_date_chunk),
        )

        # Feature matrix X excludes dt and target
        X = batch_df[list(feature_cols)].copy()
        y = batch_df[target_col].copy() if target_col in batch_df.columns else None

        batches.append(
            BatchSlice(
                metadata=metadata,
                df=batch_df,
                X=X,
                y=y,
            )
        )
        batch_idx += 1

    # Total row conservation check: reference rows + all batch rows == total rows
    total_partition_rows = len(reference_df) + sum(b.metadata.row_count for b in batches)
    if total_partition_rows != len(df):
        raise BatchGenerationError(
            f"Row conservation violation: partitions sum to {total_partition_rows} rows, "
            f"but original dataset has {len(df)} rows."
        )

    return reference_df, batches


def count_labeled_samples(y: Optional[pd.Series]) -> int:
    """Count valid non-null ground-truth labels in a batch target series.

    Args:
        y: Target pandas Series (or sequence/None) containing ground-truth labels.

    Returns:
        Count of valid observed binary labels (0 when y is None or empty).
        Malformed observed values raise BatchGenerationError; they are never counted.
    """
    try:
        return int(binary_label_series(y).notna().sum())
    except ValueError as exc:
        raise BatchGenerationError(str(exc)) from exc


def compute_cumulative_labeled_samples(
    batches: Sequence[BatchSlice],
    last_retrain_batch_id: Optional[int] = None,
    up_to_batch_id: Optional[int] = None,
) -> int:
    """Compute cumulative new labeled samples accumulated since the last retraining event.

    Counts non-null ground-truth labels strictly after `last_retrain_batch_id` (if given)
    and up to and including `up_to_batch_id` (if given).

    Args:
        batches: Sequence of chronological BatchSlice objects.
        last_retrain_batch_id: Batch ID of the most recent retraining event, or None if never retrained.
        up_to_batch_id: Optional upper inclusive batch ID bound.

    Returns:
        Total count of new labeled observations accumulated in the window.
    """
    if last_retrain_batch_id is not None:
        if not isinstance(last_retrain_batch_id, int) or isinstance(last_retrain_batch_id, bool) or last_retrain_batch_id < 0:
            raise BatchGenerationError(
                f"last_retrain_batch_id must be a non-negative integer or None, got {last_retrain_batch_id}."
            )
    if up_to_batch_id is not None:
        if not isinstance(up_to_batch_id, int) or isinstance(up_to_batch_id, bool) or up_to_batch_id < 0:
            raise BatchGenerationError(
                f"up_to_batch_id must be a non-negative integer or None, got {up_to_batch_id}."
            )

    total_labeled = 0
    for batch in batches:
        b_id = batch.metadata.batch_id
        if last_retrain_batch_id is not None and b_id <= last_retrain_batch_id:
            continue
        if up_to_batch_id is not None and b_id > up_to_batch_id:
            continue
        total_labeled += count_labeled_samples(getattr(batch, "y", None))
    return total_labeled


def is_sample_volume_sufficient(
    cumulative_labeled_samples: int,
    min_labeled_samples: int = DEFAULT_MIN_LABELED_SAMPLES,
) -> bool:
    """Return True if accumulated labeled sample count meets or exceeds minimum retraining volume."""
    if not isinstance(min_labeled_samples, int) or isinstance(min_labeled_samples, bool) or min_labeled_samples < 0:
        raise BatchGenerationError(
            f"min_labeled_samples must be a non-negative integer, got {min_labeled_samples}."
        )
    if not isinstance(cumulative_labeled_samples, int) or isinstance(cumulative_labeled_samples, bool) or cumulative_labeled_samples < 0:
        raise BatchGenerationError(
            f"cumulative_labeled_samples must be a non-negative integer, got {cumulative_labeled_samples}."
        )
    return cumulative_labeled_samples >= min_labeled_samples
