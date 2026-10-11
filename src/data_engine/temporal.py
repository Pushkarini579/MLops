"""SmartRetrain Data Engine: Temporal Validation Module (Iteration 2).

Provides temporal ordering verification and future lookahead leakage checks:
- Verifies that records are strictly ordered chronologically.
- Validates date column format and non-null guarantees.
- Enforces strict chronological separation: max(reference_date) < min(batch_date).
- Guarantees immutability (pure verification without sorting or mutating inputs).
"""

import re
import pandas as pd


class TemporalValidationError(ValueError):
    """Base exception for temporal validation errors."""
    pass


class TemporalOrderError(TemporalValidationError):
    """Raised when DataFrame records are not in non-decreasing chronological order."""
    pass


class TemporalLeakageError(TemporalValidationError):
    """Raised when reference and batch partitions overlap or violate chronological order."""
    pass


DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def verify_chronological_order(df: pd.DataFrame, date_col: str = "dt") -> None:
    """Verify that a DataFrame's records are ordered chronologically by date_col.

    Args:
        df: Input pandas DataFrame to verify.
        date_col: Name of the date column. Defaults to 'dt'.

    Raises:
        TemporalValidationError: If df is not a DataFrame, is empty, date_col is missing,
            or date_col contains null or malformed date strings.
        TemporalOrderError: If records are not monotonically non-decreasing.
    """
    if not isinstance(df, pd.DataFrame):
        raise TemporalValidationError(f"Expected pandas DataFrame, got {type(df).__name__}.")

    if df.empty:
        raise TemporalValidationError("DataFrame is empty; cannot verify chronological order.")

    if date_col not in df.columns:
        raise TemporalValidationError(
            f"Date column '{date_col}' not found in DataFrame columns: {list(df.columns)}."
        )

    date_series = df[date_col]

    if date_series.isna().any():
        null_count = int(date_series.isna().sum())
        raise TemporalValidationError(
            f"Date column '{date_col}' contains {null_count} null or missing values."
        )

    # Validate date format (YYYY-MM-DD strings or timestamps)
    sample_val = date_series.iloc[0]
    if isinstance(sample_val, str):
        # Check string date formats
        malformed = date_series[~date_series.astype(str).str.match(DATE_REGEX)]
        if not malformed.empty:
            raise TemporalValidationError(
                f"Date column '{date_col}' contains {len(malformed)} malformed date strings. "
                f"Expected YYYY-MM-DD, found examples: {list(malformed.head(3))}."
            )
        try:
            parsed_dates = pd.to_datetime(date_series, format="%Y-%m-%d", errors="raise")
        except Exception as e:
            raise TemporalValidationError(
                f"Failed to parse dates in column '{date_col}' into calendar dates: {e}."
            ) from e
    else:
        try:
            parsed_dates = pd.to_datetime(date_series, errors="raise")
        except Exception as e:
            raise TemporalValidationError(
                f"Column '{date_col}' values cannot be parsed as datetime: {e}."
            ) from e

    # Assert monotonic non-decreasing order (do not mutate or sort)
    if not parsed_dates.is_monotonic_increasing:
        # Find first out-of-order occurrence for clear error reporting
        diffs = parsed_dates.diff()
        bad_indices = diffs[diffs < pd.Timedelta(0)].index
        first_bad = bad_indices[0] if len(bad_indices) > 0 else "unknown"
        raise TemporalOrderError(
            f"DataFrame is not in chronological order on '{date_col}'. "
            f"Violation detected at row index {first_bad}."
        )


def check_temporal_leakage(
    reference_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    date_col: str = "dt",
) -> None:
    """Enforce strict temporal separation between reference and evaluation partitions.

    Guarantees that:
        max(reference_dates) < min(batch_dates)
    with zero overlapping dates or inverted ordering.

    Args:
        reference_df: Historical reference / training partition.
        batch_df: Subsequent evaluation batch partition.
        date_col: Name of the date column. Defaults to 'dt'.

    Raises:
        TemporalValidationError: If inputs are invalid, empty, or date_col is missing.
        TemporalLeakageError: If any reference date is greater than or equal to any batch date.
    """
    if not isinstance(reference_df, pd.DataFrame) or not isinstance(batch_df, pd.DataFrame):
        raise TemporalValidationError("Both reference_df and batch_df must be pandas DataFrames.")

    if reference_df.empty:
        raise TemporalValidationError("Reference DataFrame is empty.")

    if batch_df.empty:
        raise TemporalValidationError("Batch DataFrame is empty.")

    if date_col not in reference_df.columns:
        raise TemporalValidationError(
            f"Date column '{date_col}' not found in reference DataFrame."
        )

    if date_col not in batch_df.columns:
        raise TemporalValidationError(
            f"Date column '{date_col}' not found in batch DataFrame."
        )

    if reference_df[date_col].isna().any():
        raise TemporalValidationError(f"Reference DataFrame contains null values in '{date_col}'.")

    if batch_df[date_col].isna().any():
        raise TemporalValidationError(f"Batch DataFrame contains null values in '{date_col}'.")

    try:
        ref_dates = pd.to_datetime(reference_df[date_col])
        batch_dates = pd.to_datetime(batch_df[date_col])
    except Exception as e:
        raise TemporalValidationError(f"Failed to parse dates for leakage check: {e}") from e

    max_ref_date = ref_dates.max()
    min_batch_date = batch_dates.min()

    if max_ref_date >= min_batch_date:
        max_ref_str = max_ref_date.strftime("%Y-%m-%d")
        min_batch_str = min_batch_date.strftime("%Y-%m-%d")
        overlap_dates = set(ref_dates.dt.strftime("%Y-%m-%d")).intersection(
            set(batch_dates.dt.strftime("%Y-%m-%d"))
        )
        overlap_msg = f", overlapping dates: {sorted(overlap_dates)[:3]}" if overlap_dates else ""
        raise TemporalLeakageError(
            f"Temporal leakage detected: max reference date ({max_ref_str}) is not strictly "
            f"less than min batch date ({min_batch_str}){overlap_msg}."
        )
