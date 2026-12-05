"""Shared, non-coercing value contracts for ingestion and monitoring."""

from datetime import date, datetime
from numbers import Real
import re

import numpy as np
import pandas as pd


MAX_CSV_BYTES = 16 * 1024 * 1024
MAX_DATA_ROWS = 100_000

ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def is_finite_number(value) -> bool:
    """Numeric strings, booleans, complex numbers and infinities are not numbers here."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return False
    # Integers are finite without a lossy float conversion (including large IDs).
    return isinstance(value, (int, np.integer)) or bool(np.isfinite(value))


def is_binary_label(value) -> bool:
    return is_finite_number(value) and value in (0, 1)


def binary_label_series(values, *, expected_length=None) -> pd.Series:
    """Validate a 1D label vector, allowing nulls but never invalid observed labels.

    None/empty vectors are the legacy sentinel for unavailable labels. Nonempty
    vectors must align with predictions, even when every label is null.
    """
    if values is None:
        return pd.Series([], dtype=float)
    try:
        array = np.asarray(values, dtype=object)
        if array.ndim != 1:
            raise ValueError("Ground truth labels must be a 1D array.")
        series = pd.Series(array)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ground truth labels: {exc}") from exc
    if expected_length is not None and len(series) not in (0, expected_length):
        raise ValueError(
            f"Dimension mismatch: ground truth labels ({len(series)}) != predictions ({expected_length})."
        )
    if not series.dropna().map(is_binary_label).all():
        raise ValueError("Ground truth target labels must be binary values in {0, 1}; booleans and strings are not labels.")
    return series


def parse_calendar_dates(series: pd.Series, *, allow_datetime: bool = True) -> pd.Series:
    """Parse real ISO calendar dates, or homogeneous naive midnight date objects.

    No epoch-number inference, timezone conversion, mixed representations, or
    within-day timestamps: partition boundaries refer to calendar days.
    """
    if series.isna().any():
        raise ValueError("Date column contains null or missing values.")
    strings = series.map(lambda value: isinstance(value, str))
    if strings.all():
        if not series.map(lambda value: ISO_DATE.fullmatch(value) is not None).all():
            raise ValueError("malformed date strings; expected ISO format 'YYYY-MM-DD'.")
        try:
            # date.fromisoformat checks the calendar (including leap years).
            series.map(date.fromisoformat)
            return pd.to_datetime(series, format="%Y-%m-%d", errors="raise")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid calendar dates: {exc}") from exc
    if not allow_datetime or strings.any() or not series.map(
        lambda value: isinstance(value, (date, datetime, pd.Timestamp, np.datetime64))
    ).all():
        raise ValueError("malformed date values; expected homogeneous YYYY-MM-DD strings or date objects, not numeric epochs.")
    try:
        parsed = pd.to_datetime(series, errors="raise")
        if parsed.dt.tz is not None or not parsed.eq(parsed.dt.normalize()).all():
            raise ValueError("Date objects must be timezone-naive and at midnight.")
        return parsed
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Invalid calendar dates: {exc}") from exc
