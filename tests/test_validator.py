"""Unit and integration test suite for Data Validator (Iteration 1).

Tests behavior, domain contracts, error modes, immutability,
and integration with the committed development sample.
"""

import os
import sys
from pathlib import Path

# Ensure repository root is on sys.path for test discovery
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pytest

from src.data_engine.validator import (
    DataQualityError,
    REQUIRED_COLUMNS,
    SchemaValidationError,
    validate_dataset,
    validate_duplicate_keys,
    validate_nulls,
    validate_ranges,
    validate_schema,
    validate_target,
)


@pytest.fixture
def valid_small_df() -> pd.DataFrame:
    """Fixture providing a minimal valid 3-row DataFrame adhering to the contract."""
    return pd.DataFrame({
        "dt": ["2024-03-28", "2024-03-29", "2024-03-30"],
        "store_id": [0, 0, 1],
        "product_id": [38, 38, 50],
        "city_id": [0, 0, 0],
        "management_group_id": [1, 1, 2],
        "first_category_id": [10, 10, 12],
        "second_category_id": [20, 20, 25],
        "third_category_id": [100, 100, 105],
        "discount": [1.0, 0.85, 0.9],
        "holiday_flag": [0, 1, 0],
        "activity_flag": [1, 0, 0],
        "is_stockout": [0, 1, 0],
    })


# ==============================================================================
# 1. Schema Validation Tests
# ==============================================================================


def test_valid_small_input_passes(valid_small_df: pd.DataFrame) -> None:
    """A valid DataFrame adhering to the contract must pass without error."""
    validate_dataset(valid_small_df)


@pytest.mark.parametrize("invalid_input", [None, "not_a_df", [1, 2, 3], {"a": 1}])
def test_non_dataframe_input_raises_schema_error(invalid_input) -> None:
    """Passing a non-DataFrame object must fail with SchemaValidationError."""
    with pytest.raises(SchemaValidationError, match="Input must be a pandas DataFrame"):
        validate_schema(invalid_input)


def test_empty_dataframe_raises_schema_error() -> None:
    """An empty DataFrame must raise SchemaValidationError."""
    empty_df = pd.DataFrame()
    with pytest.raises(SchemaValidationError, match="DataFrame is empty"):
        validate_schema(empty_df)

    empty_with_cols = pd.DataFrame(columns=REQUIRED_COLUMNS)
    with pytest.raises(SchemaValidationError, match="DataFrame is empty"):
        validate_schema(empty_with_cols)


def test_missing_required_column_raises_schema_error(valid_small_df: pd.DataFrame) -> None:
    """Missing required feature column must fail with SchemaValidationError."""
    df_missing = valid_small_df.drop(columns=["store_id"])
    with pytest.raises(SchemaValidationError, match="Missing required columns.*store_id"):
        validate_schema(df_missing)


def test_missing_target_column_raises_schema_error(valid_small_df: pd.DataFrame) -> None:
    """Missing target column must fail with SchemaValidationError."""
    df_missing_target = valid_small_df.drop(columns=["is_stockout"])
    with pytest.raises(SchemaValidationError, match="Target column 'is_stockout' not found"):
        validate_schema(df_missing_target)


# ==============================================================================
# 2. Target Integrity Tests
# ==============================================================================


def test_null_target_raises_data_quality_error(valid_small_df: pd.DataFrame) -> None:
    """Null values in the target column must raise DataQualityError."""
    df_null_target = valid_small_df.copy()
    df_null_target.loc[0, "is_stockout"] = np.nan
    with pytest.raises(DataQualityError, match="Target column 'is_stockout' contains 1 null values"):
        validate_target(df_null_target)


@pytest.mark.parametrize("bad_target_values", [
    [0, 1, 2],
    [-1, 0, 1],
    [0.5, 1.0, 0.0],
    ["0", "1", "0"],
])
def test_non_binary_target_raises_data_quality_error(
    valid_small_df: pd.DataFrame, bad_target_values: list
) -> None:
    """Target containing values outside {0, 1} must raise DataQualityError."""
    df_bad_target = valid_small_df.copy()
    df_bad_target["is_stockout"] = bad_target_values
    with pytest.raises(DataQualityError, match="Target column 'is_stockout' contains non-binary values"):
        validate_target(df_bad_target)


def test_boolean_target_raises_data_quality_error(valid_small_df: pd.DataFrame) -> None:
    """Boolean types in target must be rejected (integers required)."""
    df_bool_target = valid_small_df.copy()
    df_bool_target["is_stockout"] = [True, False, True]
    with pytest.raises(DataQualityError, match="boolean dtype.*Only {0, 1} integers are permitted"):
        validate_target(df_bool_target)


def test_single_class_binary_target_passes(valid_small_df: pd.DataFrame) -> None:
    """A single-class binary target (all 0s or all 1s) must pass validation."""
    df_all_zeros = valid_small_df.copy()
    df_all_zeros["is_stockout"] = 0
    validate_target(df_all_zeros)

    df_all_ones = valid_small_df.copy()
    df_all_ones["is_stockout"] = 1
    validate_target(df_all_ones)


# ==============================================================================
# 3. Missing Values (Null) Tests
# ==============================================================================


def test_null_feature_value_raises_data_quality_error(valid_small_df: pd.DataFrame) -> None:
    """Missing values in any required feature must raise DataQualityError."""
    df_null_feature = valid_small_df.copy()
    df_null_feature.loc[1, "discount"] = np.nan
    with pytest.raises(DataQualityError, match="Missing values detected in required columns: 'discount': 1 nulls"):
        validate_nulls(df_null_feature)


# ==============================================================================
# 4. Domain Range & Format Tests
# ==============================================================================


@pytest.mark.parametrize("bad_discount", [0.0, -0.1, 1.05, 2.0])
def test_out_of_range_discount_raises_data_quality_error(
    valid_small_df: pd.DataFrame, bad_discount: float
) -> None:
    """Discount values outside (0.0, 1.0] must raise DataQualityError."""
    df_bad = valid_small_df.copy()
    df_bad.loc[0, "discount"] = bad_discount
    with pytest.raises(DataQualityError, match="Column 'discount' contains 1 out-of-range values"):
        validate_ranges(df_bad)


@pytest.mark.parametrize("col, bad_val", [
    ("store_id", -1),
    ("product_id", -5),
    ("city_id", -2),
    ("management_group_id", -1),
])
def test_negative_identifiers_raise_data_quality_error(
    valid_small_df: pd.DataFrame, col: str, bad_val: int
) -> None:
    """Negative entity identifier IDs must raise DataQualityError."""
    df_bad = valid_small_df.copy()
    df_bad.loc[0, col] = bad_val
    with pytest.raises(DataQualityError, match=f"Column '{col}' contains 1 negative values"):
        validate_ranges(df_bad)


@pytest.mark.parametrize("flag_col", ["holiday_flag", "activity_flag"])
def test_invalid_binary_flag_raises_data_quality_error(
    valid_small_df: pd.DataFrame, flag_col: str
) -> None:
    """Flags taking values outside {0, 1} must raise DataQualityError."""
    df_bad = valid_small_df.copy()
    df_bad.loc[0, flag_col] = 2
    with pytest.raises(DataQualityError, match=f"Column '{flag_col}' contains invalid flag values"):
        validate_ranges(df_bad)


@pytest.mark.parametrize("bad_date", ["2024/03/28", "28-03-2024", "invalid-date", "2024-3-28"])
def test_invalid_date_format_raises_data_quality_error(
    valid_small_df: pd.DataFrame, bad_date: str
) -> None:
    """Dates not adhering to 'YYYY-MM-DD' must raise DataQualityError."""
    df_bad = valid_small_df.copy()
    df_bad.loc[0, "dt"] = bad_date
    with pytest.raises(DataQualityError, match="Column 'dt' contains 1 invalid date strings"):
        validate_ranges(df_bad)


# ==============================================================================
# 5. Duplicate Business Key Tests
# ==============================================================================


def test_duplicate_business_keys_raises_data_quality_error(valid_small_df: pd.DataFrame) -> None:
    """Duplicate (dt, store_id, product_id) tuples must raise DataQualityError."""
    df_dup = pd.concat([valid_small_df, valid_small_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataQualityError, match="Duplicate business keys detected"):
        validate_duplicate_keys(df_dup)


# ==============================================================================
# 6. Immutability Test
# ==============================================================================


def test_validation_does_not_mutate_input(valid_small_df: pd.DataFrame) -> None:
    """Validation must purely inspect without altering values, rows, or types."""
    df_before = valid_small_df.copy(deep=True)
    validate_dataset(valid_small_df)
    pd.testing.assert_frame_equal(valid_small_df, df_before)


# ==============================================================================
# 7. Integration Test: Actual Committed Sample
# ==============================================================================


def test_integration_committed_sample_passes() -> None:
    """The committed development sample must pass full contract validation."""
    sample_path = "data/raw/sample_freshretail_50k.csv"
    assert os.path.exists(sample_path), f"Committed sample missing: {sample_path}"

    df_sample = pd.read_csv(sample_path)
    assert len(df_sample) == 49950, f"Expected 49,950 rows, got {len(df_sample)}"

    # Full contract validation must execute cleanly without raising any exception
    validate_dataset(df_sample)
