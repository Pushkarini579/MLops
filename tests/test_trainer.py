"""Unit and Integration Tests for Baseline Model Trainer (Step 5).

Verifies:
- Strict chronological splitting (ordering, date boundaries, row conservation).
- Development sample 60-day / 30-day split preservation (33,300 train / 16,650 val).
- Edge cases: insufficient dates, invalid split ratios, empty partitions, single-class training sets.
- Metric calculations and zero-division safety.
- Model determinism under fixed random seed.
- Model serialization, loading, and file validation using pytest tmp_path.
- TrainResult.to_dict() JSON-compatibility (strictly excluding model object).
- Integration with validate_dataset() and profile_execution().
- Integration test on committed FreshRetailNet development sample.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.data_engine.validator import DataQualityError, SchemaValidationError
from src.model_engine.trainer import (
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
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

SAMPLE_CSV_PATH = Path("data/raw/sample_freshretail_50k.csv")


@pytest.fixture
def small_valid_df() -> pd.DataFrame:
    """Fixture providing a minimal, schema-valid FreshRetailNet DataFrame.

    Contains 4 distinct dates with 4 rows each (16 rows total), 2 stores, 2 products.
    Both classes {0, 1} are represented across dates.
    """
    rows = []
    dates = ["2024-04-01", "2024-04-02", "2024-04-03", "2024-04-04"]
    for d_idx, dt_str in enumerate(dates):
        for s_id in [101, 102]:
            for p_id in [201, 202]:
                # Alternate target label so both classes are present across partitions
                label = 1 if (d_idx + s_id + p_id) % 2 == 0 else 0
                rows.append({
                    "dt": dt_str,
                    "store_id": s_id,
                    "product_id": p_id,
                    "city_id": 1,
                    "management_group_id": 10,
                    "first_category_id": 20,
                    "second_category_id": 30,
                    "third_category_id": 40,
                    "discount": 0.85,
                    "holiday_flag": 0,
                    "activity_flag": 1,
                    "is_stockout": label,
                })
    return pd.DataFrame(rows)


# ==============================================================================
# Chronological Splitting Tests
# ==============================================================================

def test_split_temporal_data_strict_chronological_ordering(small_valid_df: pd.DataFrame):
    """Verify that split_temporal_data guarantees max(train) < min(val)."""
    train_df, val_df = split_temporal_data(small_valid_df, val_ratio=0.5)

    assert not train_df.empty
    assert not val_df.empty
    assert len(train_df) + len(val_df) == len(small_valid_df)

    max_train_date = train_df["dt"].max()
    min_val_date = val_df["dt"].min()
    assert max_train_date < min_val_date

    # 4 dates split in half -> 2 train dates, 2 val dates
    assert set(train_df["dt"].unique()) == {"2024-04-01", "2024-04-02"}
    assert set(val_df["dt"].unique()) == {"2024-04-03", "2024-04-04"}


def test_split_temporal_data_development_sample_60_30_days():
    """Verify that default split preserves 60 train days and 30 val days on the 90-day sample."""
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip(f"Committed sample CSV not found at {SAMPLE_CSV_PATH}")

    df = pd.read_csv(SAMPLE_CSV_PATH)
    train_df, val_df = split_temporal_data(df, val_ratio=0.33)

    assert len(train_df) == 33_300
    assert len(val_df) == 16_650
    assert len(train_df) + len(val_df) == 49_950

    train_dates = sorted(train_df["dt"].unique())
    val_dates = sorted(val_df["dt"].unique())

    assert len(train_dates) == 60
    assert len(val_dates) == 30
    assert train_dates[0] == "2024-03-28"
    assert train_dates[-1] == "2024-05-26"
    assert val_dates[0] == "2024-05-27"
    assert val_dates[-1] == "2024-06-25"
    assert max(train_dates) < min(val_dates)


@pytest.mark.parametrize("invalid_ratio", [-0.5, 0.0, 1.0, 1.5, "not_a_float", None, True, False])
def test_split_temporal_data_invalid_val_ratio_raises(small_valid_df: pd.DataFrame, invalid_ratio):
    """Verify that invalid val_ratio values raise clear ValueError."""
    with pytest.raises(ValueError):
        split_temporal_data(small_valid_df, val_ratio=invalid_ratio)


def test_split_temporal_data_insufficient_dates_raises(small_valid_df: pd.DataFrame):
    """Verify that dataset with only 1 unique date raises DataSplitError."""
    single_date_df = small_valid_df[small_valid_df["dt"] == "2024-04-01"].copy()
    with pytest.raises(DataSplitError, match="requires at least 2 distinct dates"):
        split_temporal_data(single_date_df, val_ratio=0.33)


def test_split_temporal_data_empty_partition_raises(small_valid_df: pd.DataFrame):
    """Verify that split ratio creating an empty partition raises DataSplitError."""
    # 2 dates with extreme ratio producing 0 train dates
    two_dates_df = small_valid_df[small_valid_df["dt"].isin(["2024-04-01", "2024-04-02"])].copy()
    with pytest.raises(DataSplitError, match="produces an empty partition"):
        split_temporal_data(two_dates_df, val_ratio=0.99)


def test_split_temporal_data_empty_dataframe_raises():
    """Verify that empty DataFrame raises DataSplitError."""
    empty_df = pd.DataFrame(columns=DEFAULT_FEATURE_COLUMNS + ["dt", "is_stockout"])
    with pytest.raises(DataSplitError, match="empty DataFrame"):
        split_temporal_data(empty_df, val_ratio=0.33)


def test_split_temporal_data_missing_date_column(small_valid_df: pd.DataFrame):
    """Verify that missing date column raises DataSplitError."""
    df_no_dt = small_valid_df.drop(columns=["dt"])
    with pytest.raises(DataSplitError, match="Date column 'dt' not found"):
        split_temporal_data(df_no_dt, val_ratio=0.33, date_col="dt")


# ==============================================================================
# Model Evaluation & Zero-Division Safety Tests
# ==============================================================================

class DummyEstimator:
    """Mock classifier that always predicts a constant value."""
    def __init__(self, constant_pred: int):
        self.constant_pred = constant_pred

    def predict(self, X):
        return np.full(shape=(len(X),), fill_value=self.constant_pred, dtype=int)


def test_evaluate_model_metrics_keys_and_values():
    """Verify evaluate_model returns standard dictionary with f1, precision, recall."""
    y_true = pd.Series([1, 0, 1, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 0])

    class MockModel:
        def predict(self, X):
            return y_pred

    metrics = evaluate_model(MockModel(), X_val=pd.DataFrame({"x": [1, 2, 3, 4, 5]}), y_val=y_true)
    assert set(metrics.keys()) == {"f1", "precision", "recall"}
    assert metrics["precision"] == 1.0  # 2 TP, 0 FP
    assert round(metrics["recall"], 4) == round(2 / 3, 4)  # 2 TP, 1 FN
    assert metrics["f1"] > 0.0


def test_evaluate_model_zero_division_safety():
    """Verify evaluate_model returns 0.0 without warnings when model predicts all zeros."""
    y_true = pd.Series([0, 0, 0, 0])
    dummy = DummyEstimator(constant_pred=0)
    metrics = evaluate_model(dummy, X_val=pd.DataFrame({"x": [1, 2, 3, 4]}), y_val=y_true)

    assert metrics == {"f1": 0.0, "precision": 0.0, "recall": 0.0}


# ==============================================================================
# Model Training & Determinism Tests
# ==============================================================================

def test_train_baseline_model_synthetic_success(small_valid_df: pd.DataFrame, tmp_path: Path):
    """Verify successful baseline model training on small valid synthetic data."""
    output_model_path = tmp_path / "model_synthetic.joblib"

    result = train_baseline_model(
        df=small_valid_df,
        model_output_path=output_model_path,
        val_ratio=0.5,
        random_state=42,
        n_estimators=10,
        n_jobs=1,
    )

    assert isinstance(result, TrainResult)
    assert isinstance(result.model, RandomForestClassifier)
    assert output_model_path.is_file()
    assert output_model_path.stat().st_size > 0

    # Verify metrics structure
    assert set(result.metrics.keys()) == {"f1", "precision", "recall"}
    for k, v in result.metrics.items():
        assert 0.0 <= v <= 1.0

    # Verify telemetry
    assert result.profile.duration_seconds > 0.0
    assert result.profile.peak_ram_mb > 0.0
    assert result.feature_names == DEFAULT_FEATURE_COLUMNS
    assert result.target_column == DEFAULT_TARGET_COLUMN
    assert result.train_row_count == 8
    assert result.val_row_count == 8
    assert result.train_dates == ("2024-04-01", "2024-04-02")
    assert result.val_dates == ("2024-04-03", "2024-04-04")


def test_train_result_to_dict_pure_json_compatibility(small_valid_df: pd.DataFrame, tmp_path: Path):
    """Verify that TrainResult.to_dict() contains only JSON-serializable primitives and excludes the model."""
    output_model_path = tmp_path / "model_json.joblib"

    result = train_baseline_model(
        df=small_valid_df,
        model_output_path=output_model_path,
        val_ratio=0.5,
        n_estimators=10,
        n_jobs=1,
    )

    d = result.to_dict()
    assert isinstance(d, dict)

    # Strictly verify the fitted model object is excluded from the dict
    assert "model" not in d

    # Verify that json.dumps executes cleanly without TypeError
    json_bytes = json.dumps(d)
    assert isinstance(json_bytes, str)

    parsed = json.loads(json_bytes)
    assert parsed["model_path"] == str(output_model_path)
    assert "f1" in parsed["metrics"]
    assert "duration_seconds" in parsed["profile"]
    assert parsed["train_row_count"] == 8


def test_deterministic_training_under_fixed_random_state(small_valid_df: pd.DataFrame, tmp_path: Path):
    """Verify that two training runs with the same random_state produce identical predictions."""
    path1 = tmp_path / "model_seed_1.joblib"
    path2 = tmp_path / "model_seed_2.joblib"

    res1 = train_baseline_model(
        df=small_valid_df,
        model_output_path=path1,
        val_ratio=0.5,
        random_state=42,
        n_estimators=10,
        n_jobs=1,
    )
    res2 = train_baseline_model(
        df=small_valid_df,
        model_output_path=path2,
        val_ratio=0.5,
        random_state=42,
        n_estimators=10,
        n_jobs=1,
    )

    assert res1.metrics == res2.metrics

    X_test = small_valid_df[DEFAULT_FEATURE_COLUMNS]
    preds1 = res1.model.predict(X_test)
    preds2 = res2.model.predict(X_test)
    np.testing.assert_array_equal(preds1, preds2)


def test_single_class_training_set_raises_model_training_error(small_valid_df: pd.DataFrame, tmp_path: Path):
    """Verify that training set with only one target class raises ModelTrainingError."""
    # Force all training rows to have is_stockout = 0
    degenerate_df = small_valid_df.copy()
    degenerate_df.loc[degenerate_df["dt"].isin(["2024-04-01", "2024-04-02"]), "is_stockout"] = 0

    with pytest.raises(ModelTrainingError, match="Training partition contains only a single class"):
        train_baseline_model(
            df=degenerate_df,
            model_output_path=tmp_path / "degenerate.joblib",
            val_ratio=0.5,
            n_estimators=10,
            n_jobs=1,
        )


# ==============================================================================
# Model Serialization & Deserialization Tests
# ==============================================================================

def test_load_trained_model_success(small_valid_df: pd.DataFrame, tmp_path: Path):
    """Verify that load_trained_model restores the fitted model accurately."""
    model_path = tmp_path / "saved_model.joblib"
    res = train_baseline_model(
        df=small_valid_df,
        model_output_path=model_path,
        val_ratio=0.5,
        n_estimators=10,
        n_jobs=1,
    )

    loaded = load_trained_model(model_path)
    assert hasattr(loaded, "predict")

    X_test = small_valid_df[DEFAULT_FEATURE_COLUMNS]
    np.testing.assert_array_equal(res.model.predict(X_test), loaded.predict(X_test))


def test_load_trained_model_missing_file_raises(tmp_path: Path):
    """Verify that load_trained_model on a nonexistent file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_trained_model(tmp_path / "nonexistent.joblib")


def test_load_trained_model_invalid_object_raises(tmp_path: Path):
    """Verify that loading an object without predict() raises ModelEngineError."""
    corrupted_path = tmp_path / "not_a_model.joblib"
    joblib.dump({"some_key": "some_value"}, str(corrupted_path))

    with pytest.raises(ModelEngineError, match="not a valid model"):
        load_trained_model(corrupted_path)


# ==============================================================================
# Validator & Profiler Integration Tests
# ==============================================================================

def test_validator_integration_rejects_corrupted_dataset(small_valid_df: pd.DataFrame, tmp_path: Path):
    """Verify that validate_dataset() catches data contract violations before training."""
    corrupted_df = small_valid_df.copy()
    corrupted_df.loc[0, "discount"] = 2.5  # Out of range (0, 1]

    with pytest.raises(DataQualityError):
        train_baseline_model(
            df=corrupted_df,
            model_output_path=tmp_path / "bad.joblib",
            val_ratio=0.5,
        )


def test_validator_integration_rejects_missing_column(small_valid_df: pd.DataFrame, tmp_path: Path):
    """Verify that missing required column raises SchemaValidationError before training."""
    broken_df = small_valid_df.drop(columns=["store_id"])

    with pytest.raises(SchemaValidationError):
        train_baseline_model(
            df=broken_df,
            model_output_path=tmp_path / "broken.joblib",
            val_ratio=0.5,
        )


# ==============================================================================
# Integration Test on Committed FreshRetailNet Development Sample
# ==============================================================================

def test_integration_committed_sample_trains_successfully(tmp_path: Path):
    """End-to-end integration test training on the actual 49,950-row development sample.

    Note: Saves to tmp_path to strictly avoid overwriting models_store/model_v1.joblib.
    """
    if not SAMPLE_CSV_PATH.is_file():
        pytest.skip(f"Committed sample CSV not found at {SAMPLE_CSV_PATH}")

    df = pd.read_csv(SAMPLE_CSV_PATH)
    sample_model_path = tmp_path / "sample_model_v1.joblib"

    result = train_baseline_model(
        df=df,
        model_output_path=sample_model_path,
        val_ratio=0.33,
        random_state=42,
        n_estimators=100,
        n_jobs=-1,
    )

    # 1. Verify split counts match the 60/30 day panel specification
    assert result.train_row_count == 33_300
    assert result.val_row_count == 16_650
    assert result.train_dates == ("2024-03-28", "2024-05-26")
    assert result.val_dates == ("2024-05-27", "2024-06-25")

    # 2. Verify metrics are measured and positive
    assert result.metrics["f1"] > 0.0
    assert result.metrics["precision"] > 0.0
    assert result.metrics["recall"] > 0.0

    # 3. Verify profiling telemetry is captured
    assert result.profile.duration_seconds > 0.0
    assert result.profile.peak_ram_mb > 0.0

    # 4. Verify artifact persistence in tmp_path
    assert sample_model_path.is_file()
    assert sample_model_path.stat().st_size > 100_000  # RF with 100 trees is multiple MBs

    # 5. Verify deserialization and inference capability
    loaded_model = load_trained_model(sample_model_path)
    X_sample = df.loc[:4, DEFAULT_FEATURE_COLUMNS]
    preds = loaded_model.predict(X_sample)
    assert len(preds) == 5
    assert set(preds).issubset({0, 1})
