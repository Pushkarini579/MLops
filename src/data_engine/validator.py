"""SmartRetrain Data Engine: Validator Module (Iteration 1 - Person A).

Enforces data contract for the FreshRetailNet-50K model-ready tabular dataset:
- Schema integrity & required column verification
- Non-empty DataFrame checks
- Target integrity (binary values in {0, 1})
- Null / missing value audit (zero tolerance)
- Domain range validation (discount in (0, 1], binary flags in {0, 1}, non-negative IDs)
- Real calendar date verification (strict YYYY-MM-DD strings)
- Business key uniqueness on (dt, store_id, product_id)

Design Principles:
1. Contract before code: Enforces explicit contract boundaries.
2. Fail clearly: Meaningful exceptions identifying failing columns, counts, and values.
3. Immutability: Pure inspection—never mutates input or drops rows.
"""

from collections.abc import Sequence
import csv
import io
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_engine.contracts import is_finite_number, is_binary_label, parse_calendar_dates, binary_label_series, MAX_CSV_BYTES, MAX_DATA_ROWS


class SchemaValidationError(ValueError):
    """Raised when input structure, types, or required columns are invalid."""
    pass


class DataQualityError(ValueError):
    """Raised when data values violate domain constraints, contain nulls, or duplicate keys."""
    pass


REQUIRED_COLUMNS: list[str] = [
    "dt",
    "store_id",
    "product_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "discount",
    "holiday_flag",
    "activity_flag",
    "is_stockout",
]

DEFAULT_DATE_COLUMN: str = "dt"
DEFAULT_TARGET_COLUMN: str = "is_stockout"
DEFAULT_FEATURE_COLUMNS: list[str] = [
    "store_id",
    "product_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "discount",
    "holiday_flag",
    "activity_flag",
]

BUSINESS_KEY_COLUMNS: list[str] = ["dt", "store_id", "product_id"]

def read_dataset_csv(source) -> pd.DataFrame:
    """Read a CSV without allowing pandas to silently rename duplicate headers."""
    if hasattr(source, "read"):
        payload = source.read(MAX_CSV_BYTES + 1)
    else:
        with Path(source).open("rb") as stream:
            payload = stream.read(MAX_CSV_BYTES + 1)
    if len(payload) > MAX_CSV_BYTES or (isinstance(payload, str) and len(payload.encode("utf-8")) > MAX_CSV_BYTES):
        raise DataQualityError(f"CSV byte limit exceeded ({MAX_CSV_BYTES}).")
    text = payload.decode("utf-8-sig") if isinstance(payload, bytes) else payload
    text = text.removeprefix("\ufeff")
    header = next((row for row in csv.reader(io.StringIO(text)) if row), [])
    if len(header) != len(set(header)):
        raise SchemaValidationError("Duplicate column names in CSV header are not permitted.")
    df = pd.read_csv(io.StringIO(text), nrows=MAX_DATA_ROWS + 1)
    if len(df) > MAX_DATA_ROWS:
        raise DataQualityError(f"Dataset row limit exceeded ({MAX_DATA_ROWS}).")
    return df


def validate_schema(
    df: pd.DataFrame,
    required_columns: Sequence[str] = REQUIRED_COLUMNS,
    target_col: str = "is_stockout",
    require_target: bool = True,
) -> None:
    """Validate input format, non-emptiness, and required column presence.

    Raises SchemaValidationError on failure.
    """
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(
            f"Input must be a pandas DataFrame, got {type(df).__name__}."
        )

    if not df.columns.is_unique:
        raise SchemaValidationError("Duplicate column names are not permitted.")

    if df.empty:
        raise SchemaValidationError(
            "DataFrame is empty (0 rows). At least 1 row is required."
        )

    if require_target and target_col not in df.columns:
        raise SchemaValidationError(
            f"Target column '{target_col}' not found in DataFrame columns."
        )

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise SchemaValidationError(
            f"Missing required columns ({len(missing_columns)}): {missing_columns}."
        )


def validate_target(
    df: pd.DataFrame,
    target_col: str = "is_stockout",
) -> None:
    """Validate target column integrity.

    Must contain only binary values in {0, 1} and no nulls.
    Permits single-class binary subsets (e.g. all 0s or all 1s).
    Rejects non-binary values and boolean dtypes.

    Raises DataQualityError on failure.
    """
    target_series = df[target_col]

    null_count = int(target_series.isna().sum())
    if null_count > 0:
        raise DataQualityError(
            f"Target column '{target_col}' contains {null_count} null values."
        )

    # Reject boolean dtypes (must be integer {0, 1})
    if pd.api.types.is_bool_dtype(target_series):
        raise DataQualityError(
            f"Target column '{target_col}' has boolean dtype. Only {{0, 1}} integers are permitted."
        )

    # Check for boolean objects in object-dtype columns
    if target_series.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in target_series):
        raise DataQualityError(
            f"Target column '{target_col}' contains boolean values. Only {{0, 1}} integers are permitted."
        )

    if not target_series.map(is_binary_label).all():
        raise DataQualityError(
            f"Target column '{target_col}' contains non-binary values. "
            "Only {0, 1} integers are permitted."
        )


def validate_nulls(
    df: pd.DataFrame,
    columns: Sequence[str] = REQUIRED_COLUMNS,
) -> None:
    """Verify that no required columns contain null/missing values.

    Raises DataQualityError on failure.
    """
    null_counts = {col: int(df[col].isna().sum()) for col in columns if col in df.columns}
    cols_with_nulls = {col: cnt for col, cnt in null_counts.items() if cnt > 0}

    if cols_with_nulls:
        details = ", ".join(f"'{col}': {cnt} nulls" for col, cnt in cols_with_nulls.items())
        raise DataQualityError(
            f"Missing values detected in required columns: {details}."
        )


def validate_ranges(
    df: pd.DataFrame,
) -> None:
    """Validate domain ranges and constraints for features.

    - Non-negative integer IDs: store_id, product_id, city_id, management_group_id,
      first_category_id, second_category_id, third_category_id >= 0
    - discount: (0.0, 1.0]
    - binary flags: holiday_flag, activity_flag in {0, 1}
    - dt: real calendar date in strict YYYY-MM-DD string format

    Raises DataQualityError on failure.
    """
    # 1. Non-negative IDs
    id_cols = [
        "store_id", "product_id", "city_id", "management_group_id",
        "first_category_id", "second_category_id", "third_category_id"
    ]
    for col in id_cols:
        if col in df.columns:
            if not df[col].map(is_finite_number).all():
                raise DataQualityError(f"Column '{col}' must contain finite numeric non-negative integer IDs; booleans and strings are invalid.")
            if not df[col].map(lambda value: value == int(value)).all():
                raise DataQualityError(f"Column '{col}' must contain non-negative integer IDs, not fractional values.")
            negative_mask = df[col] < 0
            if negative_mask.any():
                neg_count = int(negative_mask.sum())
                min_val = df[col].min()
                raise DataQualityError(
                    f"Column '{col}' contains {neg_count} negative values (min: {min_val}). "
                    f"Expected non-negative integer IDs (>= 0)."
                )

    # 2. discount in (0.0, 1.0]
    if "discount" in df.columns:
        if not df["discount"].map(is_finite_number).all():
            raise DataQualityError("Column 'discount' must contain finite numeric values, not booleans or strings.")
        invalid_discount = (df["discount"] <= 0.0) | (df["discount"] > 1.0)
        if invalid_discount.any():
            count = int(invalid_discount.sum())
            min_v = df["discount"].min()
            max_v = df["discount"].max()
            raise DataQualityError(
                f"Column 'discount' contains {count} out-of-range values "
                f"(min: {min_v}, max: {max_v}). Expected discount in (0.0, 1.0]."
            )

    # 3. Binary flags in {0, 1}
    for flag_col in ["holiday_flag", "activity_flag"]:
        if flag_col in df.columns:
            if not df[flag_col].map(is_binary_label).all():
                raise DataQualityError(
                    f"Column '{flag_col}' contains invalid flag values. Expected binary values in {{0, 1}}."
                )

    if "dt" in df.columns:
        try:
            parse_calendar_dates(df["dt"], allow_datetime=False)
        except ValueError as exc:
            invalid_count = 0
            for value in df["dt"]:
                try:
                    parse_calendar_dates(pd.Series([value]), allow_datetime=False)
                except ValueError:
                    invalid_count += 1
            raise DataQualityError(f"Column 'dt' contains {invalid_count} invalid date strings: {exc}") from exc


def validate_duplicate_keys(
    df: pd.DataFrame,
    key_cols: Sequence[str] = BUSINESS_KEY_COLUMNS,
) -> None:
    """Verify that composite business key has no duplicates.

    Raises DataQualityError on failure.
    """
    missing_keys = [k for k in key_cols if k not in df.columns]
    if missing_keys:
        return

    dup_mask = df.duplicated(subset=list(key_cols), keep=False)
    if dup_mask.any():
        dup_count = int(df.duplicated(subset=list(key_cols)).sum())
        sample_dups = df[dup_mask][list(key_cols)].head(2).to_dict(orient="records")
        raise DataQualityError(
            f"Duplicate business keys detected on {list(key_cols)}: {dup_count} duplicate rows found. "
            f"Sample duplicates: {sample_dups}."
        )


def validate_dataset(
    df: pd.DataFrame,
    required_columns: Sequence[str] = REQUIRED_COLUMNS,
    target_col: str = "is_stockout",
    key_cols: Sequence[str] = BUSINESS_KEY_COLUMNS,
    allow_missing_labels: bool = False,
) -> None:
    """Orchestrate full data contract validation on the input DataFrame.

    Training is strict by default. Monitoring may opt into absent/partial labels;
    observed labels must still be binary. Features always remain mandatory.
    Pure inspection: does not mutate df, drop rows, or coerce values.
    Raises SchemaValidationError or DataQualityError on contract violation.
    """
    columns = [col for col in required_columns if not (allow_missing_labels and col == target_col)]
    validate_schema(df, required_columns=columns, target_col=target_col, require_target=not allow_missing_labels)
    if allow_missing_labels:
        if target_col in df.columns:
            try:
                binary_label_series(df[target_col])
            except ValueError as exc:
                raise DataQualityError(str(exc)) from exc
    else:
        validate_target(df, target_col=target_col)
    validate_nulls(df, columns=columns)
    validate_ranges(df)
    validate_duplicate_keys(df, key_cols=key_cols)
