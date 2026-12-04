"""Automated Tests for Chronological Batch Generator (Iteration 2).

Tests:
- Exact 60/15/15-day partitioning on the committed 50K sample.
- Total row conservation: len(reference) + sum(len(batches)) == len(dataset).
- Disjoint partitions with zero record or index overlap.
- Date integrity: All records sharing a date reside in the exact same partition.
- Feature matrix X excludes 'dt' and matches DEFAULT_FEATURE_COLUMNS.
- Target series y matches DEFAULT_TARGET_COLUMN.
- Parameter validation, edge cases, and immutability.
"""

from pathlib import Path
import pandas as pd
import pytest

from src.data_engine.batch_generator import (
    BatchGenerationError,
    BatchMetadata,
    BatchSlice,
    generate_chronological_batches,
)
from src.data_engine.validator import (
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_TARGET_COLUMN,
)

SAMPLE_PATH = Path("data/raw/sample_freshretail_50k.csv")


@pytest.fixture(scope="module")
def committed_sample_df() -> pd.DataFrame:
    """Load the committed development sample once for module tests."""
    if not SAMPLE_PATH.is_file():
        pytest.skip(f"Committed sample not found at {SAMPLE_PATH}.")
    return pd.read_csv(SAMPLE_PATH)


def test_batch_generator_committed_sample_exact_boundaries(committed_sample_df: pd.DataFrame):
    """Verify exact reference and batch boundaries on the 50K development sample."""
    ref_df, batches = generate_chronological_batches(
        committed_sample_df,
        ref_days=60,
        batch_days=15,
    )

    # 1. Reference partition checks
    assert len(ref_df) == 33_300
    assert ref_df[DEFAULT_DATE_COLUMN].min() == "2024-03-28"
    assert ref_df[DEFAULT_DATE_COLUMN].max() == "2024-05-26"
    assert ref_df[DEFAULT_DATE_COLUMN].nunique() == 60

    # 2. Batch count check
    assert len(batches) == 2

    # 3. Batch 1 checks (Days 61-75)
    b1 = batches[0]
    assert b1.metadata.batch_id == 1
    assert b1.metadata.start_date == "2024-05-27"
    assert b1.metadata.end_date == "2024-06-10"
    assert b1.metadata.row_count == 8_325
    assert b1.metadata.unique_dates == 15
    assert len(b1.df) == 8_325
    assert len(b1.X) == 8_325
    assert len(b1.y) == 8_325

    # 4. Batch 2 checks (Days 76-90)
    b2 = batches[1]
    assert b2.metadata.batch_id == 2
    assert b2.metadata.start_date == "2024-06-11"
    assert b2.metadata.end_date == "2024-06-25"
    assert b2.metadata.row_count == 8_325
    assert b2.metadata.unique_dates == 15
    assert len(b2.df) == 8_325

    # 5. Row conservation
    assert len(ref_df) + len(b1.df) + len(b2.df) == len(committed_sample_df)
    assert len(ref_df) + len(b1.df) + len(b2.df) == 49_950


def test_batch_generator_zero_record_overlap(committed_sample_df: pd.DataFrame):
    """Verify that indices across reference and batches are strictly disjoint."""
    ref_df, batches = generate_chronological_batches(
        committed_sample_df,
        ref_days=60,
        batch_days=15,
    )
    ref_idx = set(ref_df.index)
    b1_idx = set(batches[0].df.index)
    b2_idx = set(batches[1].df.index)

    assert len(ref_idx.intersection(b1_idx)) == 0
    assert len(ref_idx.intersection(b2_idx)) == 0
    assert len(b1_idx.intersection(b2_idx)) == 0


def test_batch_generator_features_and_target_decoupling(committed_sample_df: pd.DataFrame):
    """Verify that feature matrix X excludes 'dt' and contains exactly 10 features."""
    _, batches = generate_chronological_batches(committed_sample_df, ref_days=60, batch_days=15)
    for b in batches:
        assert list(b.X.columns) == DEFAULT_FEATURE_COLUMNS
        assert DEFAULT_DATE_COLUMN not in b.X.columns
        assert DEFAULT_TARGET_COLUMN not in b.X.columns
        assert b.y.name == DEFAULT_TARGET_COLUMN
        assert DEFAULT_DATE_COLUMN in b.df.columns  # preserved in df


def test_batch_generator_deterministic(committed_sample_df: pd.DataFrame):
    """Verify that repeated partitioning produces identical results."""
    ref_1, b_1 = generate_chronological_batches(committed_sample_df, ref_days=60, batch_days=15)
    ref_2, b_2 = generate_chronological_batches(committed_sample_df, ref_days=60, batch_days=15)

    pd.testing.assert_frame_equal(ref_1, ref_2)
    assert len(b_1) == len(b_2)
    for slice_1, slice_2 in zip(b_1, b_2):
        pd.testing.assert_frame_equal(slice_1.df, slice_2.df)
        assert slice_1.metadata == slice_2.metadata


def test_batch_generator_synthetic_smaller_dataset():
    """Verify partitioning on a synthetic dataset with custom window sizes."""
    # 30 unique dates, 10 rows per date
    dates = pd.date_range("2024-01-01", periods=30, freq="D").strftime("%Y-%m-%d")
    rows = []
    for d in dates:
        for s in range(5):
            rows.append({
                "dt": d,
                "store_id": s,
                "product_id": 1,
                "city_id": 1,
                "management_group_id": 1,
                "first_category_id": 1,
                "second_category_id": 1,
                "third_category_id": 1,
                "discount": 1.0,
                "holiday_flag": 0,
                "activity_flag": 0,
                "is_stockout": 0,
            })
    df = pd.DataFrame(rows)

    # 20 days reference, 5 days per batch -> 2 batches
    ref_df, batches = generate_chronological_batches(df, ref_days=20, batch_days=5)
    assert len(ref_df) == 20 * 5
    assert len(batches) == 2
    assert batches[0].metadata.row_count == 5 * 5
    assert batches[1].metadata.row_count == 5 * 5
    assert len(ref_df) + sum(len(b.df) for b in batches) == len(df)


@pytest.mark.parametrize("bad_ref,bad_batch", [
    (0, 15),
    (-5, 15),
    (60, 0),
    (60, -10),
    (True, 15),
    (60, "15"),
])
def test_batch_generator_invalid_window_parameters_raise(committed_sample_df: pd.DataFrame, bad_ref, bad_batch):
    """Verify that non-positive or non-integer window sizes are rejected."""
    with pytest.raises(BatchGenerationError, match="must be a positive integer"):
        generate_chronological_batches(committed_sample_df, ref_days=bad_ref, batch_days=bad_batch)


def test_batch_generator_insufficient_dates_raises(committed_sample_df: pd.DataFrame):
    """Verify that requesting windows exceeding available dates raises BatchGenerationError."""
    # Sample has 90 dates. Requesting 80 ref + 15 batch = 95 dates.
    with pytest.raises(BatchGenerationError, match="Insufficient distinct dates"):
        generate_chronological_batches(committed_sample_df, ref_days=80, batch_days=15)


def test_batch_generator_immutability(committed_sample_df: pd.DataFrame):
    """Verify that generate_chronological_batches does not mutate input DataFrame."""
    sample_copy = committed_sample_df.copy(deep=True)
    generate_chronological_batches(committed_sample_df, ref_days=60, batch_days=15)
    pd.testing.assert_frame_equal(committed_sample_df, sample_copy)


def test_fresh_process_import_isolation():
    """Regression test: verify fresh-process imports succeed without circular import errors."""
    import subprocess
    import sys

    # 1. Fresh import of model_engine.trainer
    cmd1 = [
        sys.executable,
        "-c",
        "from src.model_engine.trainer import DEFAULT_FEATURE_COLUMNS; assert len(DEFAULT_FEATURE_COLUMNS) == 10",
    ]
    res1 = subprocess.run(cmd1, capture_output=True, text=True)
    assert res1.returncode == 0, f"model_engine.trainer fresh import failed: {res1.stderr}"

    # 2. Fresh import of data_engine.batch_generator
    cmd2 = [
        sys.executable,
        "-c",
        "from src.data_engine.batch_generator import generate_chronological_batches; assert callable(generate_chronological_batches)",
    ]
    res2 = subprocess.run(cmd2, capture_output=True, text=True)
    assert res2.returncode == 0, f"data_engine.batch_generator fresh import failed: {res2.stderr}"

    # 3. Fresh import of top-level model_engine
    cmd3 = [
        sys.executable,
        "-c",
        "import src.model_engine; assert hasattr(src.model_engine, 'DEFAULT_FEATURE_COLUMNS')",
    ]
    res3 = subprocess.run(cmd3, capture_output=True, text=True)
    assert res3.returncode == 0, f"src.model_engine top-level fresh import failed: {res3.stderr}"

    # 4. Fresh import of top-level data_engine
    cmd4 = [
        sys.executable,
        "-c",
        "import src.data_engine; assert hasattr(src.data_engine, 'DEFAULT_FEATURE_COLUMNS')",
    ]
    res4 = subprocess.run(cmd4, capture_output=True, text=True)
    assert res4.returncode == 0, f"src.data_engine top-level fresh import failed: {res4.stderr}"


def test_count_labeled_samples_handles_nulls_and_none():
    """Verify count_labeled_samples counts non-null labels accurately."""
    from src.data_engine.batch_generator import count_labeled_samples

    assert count_labeled_samples(None) == 0
    assert count_labeled_samples(pd.Series([], dtype="float64")) == 0
    assert count_labeled_samples(pd.Series([1, 0, None, 1, float("nan")])) == 3
    assert count_labeled_samples([0, 1, 1, None]) == 3


def test_compute_cumulative_labeled_samples_and_volume_check(committed_sample_df: pd.DataFrame):
    """Verify cumulative labeled sample tracking across historical batches and retrain boundaries."""
    from src.data_engine.batch_generator import (
        DEFAULT_MIN_LABELED_SAMPLES,
        compute_cumulative_labeled_samples,
        is_sample_volume_sufficient,
    )

    _, batches = generate_chronological_batches(committed_sample_df, ref_days=60, batch_days=15)

    assert DEFAULT_MIN_LABELED_SAMPLES == 500
    assert compute_cumulative_labeled_samples(batches) == 16_650
    assert compute_cumulative_labeled_samples(batches, up_to_batch_id=1) == 8_325
    assert compute_cumulative_labeled_samples(batches, last_retrain_batch_id=1) == 8_325
    assert compute_cumulative_labeled_samples(batches, last_retrain_batch_id=2) == 0

    assert is_sample_volume_sufficient(500) is True
    assert is_sample_volume_sufficient(499) is False
    assert is_sample_volume_sufficient(8_325, min_labeled_samples=500) is True

    with pytest.raises(BatchGenerationError):
        compute_cumulative_labeled_samples(batches, last_retrain_batch_id=-1)
    with pytest.raises(BatchGenerationError):
        is_sample_volume_sufficient(-1)
