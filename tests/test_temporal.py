"""Automated Tests for Temporal Validation Module (Iteration 2).

Tests:
- verify_chronological_order with sorted, unsorted, malformed, null, and empty inputs.
- check_temporal_leakage with valid separation, boundary collisions, inversions, and overlaps.
- Immutability guarantees (inputs are never sorted in-place or mutated).
"""

import pandas as pd
import pytest

from src.data_engine.temporal import (
    TemporalLeakageError,
    TemporalOrderError,
    TemporalValidationError,
    check_temporal_leakage,
    verify_chronological_order,
)


@pytest.fixture
def valid_sorted_df() -> pd.DataFrame:
    """Fixture providing a valid chronologically sorted DataFrame."""
    return pd.DataFrame({
        "dt": ["2024-03-28", "2024-03-28", "2024-03-29", "2024-03-30", "2024-04-01"],
        "store_id": [1, 2, 1, 1, 2],
        "sales": [10, 20, 15, 30, 25],
    })


def test_verify_chronological_order_valid(valid_sorted_df: pd.DataFrame):
    """Verify that correctly ordered chronological data passes without error."""
    verify_chronological_order(valid_sorted_df, date_col="dt")


def test_verify_chronological_order_unsorted_raises():
    """Verify that unsorted rows trigger TemporalOrderError with row index context."""
    unsorted_df = pd.DataFrame({
        "dt": ["2024-03-28", "2024-03-30", "2024-03-29"],
        "sales": [10, 20, 15],
    })
    with pytest.raises(TemporalOrderError, match="not in chronological order"):
        verify_chronological_order(unsorted_df, date_col="dt")


def test_verify_chronological_order_empty_raises():
    """Verify that empty DataFrames are rejected with TemporalValidationError."""
    with pytest.raises(TemporalValidationError, match="empty"):
        verify_chronological_order(pd.DataFrame(), date_col="dt")


def test_verify_chronological_order_non_dataframe_raises():
    """Verify that non-DataFrame types raise TemporalValidationError."""
    with pytest.raises(TemporalValidationError, match="Expected pandas DataFrame"):
        verify_chronological_order([{"dt": "2024-03-28"}], date_col="dt")  # type: ignore


def test_verify_chronological_order_missing_date_column_raises():
    """Verify that missing date column raises TemporalValidationError."""
    df = pd.DataFrame({"timestamp": ["2024-03-28"], "val": [1]})
    with pytest.raises(TemporalValidationError, match="not found"):
        verify_chronological_order(df, date_col="dt")


def test_verify_chronological_order_null_date_raises():
    """Verify that null/missing dates are rejected with TemporalValidationError."""
    df = pd.DataFrame({
        "dt": ["2024-03-28", None, "2024-03-30"],
        "val": [1, 2, 3],
    })
    with pytest.raises(TemporalValidationError, match="null or missing"):
        verify_chronological_order(df, date_col="dt")


@pytest.mark.parametrize("bad_date", [
    "2024/03/28",
    "28-03-2024",
    "invalid-date",
    "2024-3-28",
])
def test_verify_chronological_order_malformed_date_format_raises(bad_date: str):
    """Verify that malformed date strings are rejected."""
    df = pd.DataFrame({"dt": [bad_date], "val": [1]})
    with pytest.raises(TemporalValidationError, match="malformed date"):
        verify_chronological_order(df, date_col="dt")


def test_verify_chronological_order_immutability(valid_sorted_df: pd.DataFrame):
    """Verify that input DataFrame is not modified in-place or mutated."""
    original_copy = valid_sorted_df.copy(deep=True)
    verify_chronological_order(valid_sorted_df, date_col="dt")
    pd.testing.assert_frame_equal(valid_sorted_df, original_copy)


def test_check_temporal_leakage_valid():
    """Verify strict temporal separation passes when max(ref) < min(batch)."""
    ref_df = pd.DataFrame({"dt": ["2024-03-28", "2024-05-26"], "val": [1, 2]})
    batch_df = pd.DataFrame({"dt": ["2024-05-27", "2024-06-10"], "val": [3, 4]})
    check_temporal_leakage(ref_df, batch_df, date_col="dt")


def test_check_temporal_leakage_boundary_equality_raises():
    """Verify that equal boundary dates (max(ref) == min(batch)) raise TemporalLeakageError."""
    ref_df = pd.DataFrame({"dt": ["2024-03-28", "2024-05-27"], "val": [1, 2]})
    batch_df = pd.DataFrame({"dt": ["2024-05-27", "2024-06-10"], "val": [3, 4]})
    with pytest.raises(TemporalLeakageError, match="Temporal leakage detected"):
        check_temporal_leakage(ref_df, batch_df, date_col="dt")


def test_check_temporal_leakage_inverted_order_raises():
    """Verify that future reference dates raise TemporalLeakageError."""
    ref_df = pd.DataFrame({"dt": ["2024-06-01"], "val": [1]})
    batch_df = pd.DataFrame({"dt": ["2024-05-27"], "val": [2]})
    with pytest.raises(TemporalLeakageError, match="Temporal leakage detected"):
        check_temporal_leakage(ref_df, batch_df, date_col="dt")


def test_check_temporal_leakage_empty_inputs_raises():
    """Verify that empty inputs to leakage check raise TemporalValidationError."""
    df = pd.DataFrame({"dt": ["2024-05-27"], "val": [1]})
    with pytest.raises(TemporalValidationError, match="empty"):
        check_temporal_leakage(pd.DataFrame(), df, date_col="dt")
    with pytest.raises(TemporalValidationError, match="empty"):
        check_temporal_leakage(df, pd.DataFrame(), date_col="dt")
