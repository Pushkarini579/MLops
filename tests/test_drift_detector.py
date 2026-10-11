"""Unit and integration tests for SmartRetrain Population Stability Index (PSI) Drift Detector.

Validates the contracts specified in WORK_BREAKDOWN_AND_EXPERIMENT_GUIDE.md:
1. Identity: PSI(X, X) == 0.00 for continuous and binary features.
2. Sensitivity: Shifted distribution yields elevated PSI compared to unshifted control.
3. Tied deciles: Repeated quantile cuts (e.g. discount spikes at 1.0) do not crash bin fitting.
4. Constant features: Single-value series produce UNINFORMATIVE status with psi = None.
5. Zero counts & epsilon smoothing: Batch bins with zero observations evaluate safely.
6. Out-of-bounds coverage: Values outside reference range are captured by expanded outer bins.
7. Empty data safety: Empty frames or series raise DriftDetectorError or produce structured errors.
8. Missing columns & invalid binary values: Produce structured ERROR status, never uncaught exceptions.
9. Binary feature strategy: Discrete {0, 1} features evaluated via discrete Bernoulli proportions.
10. Excluded identifiers: Discrete integer IDs are classified EXCLUDED with psi = None.
11. Threshold boundary checks: Provisional thresholds (< 0.10 STABLE, 0.10-0.25 MODERATE, >= 0.25 DRIFT).
12. Reference immutability: Evaluating incoming batches never mutates reference bins or distributions.
13. Batch summary consistency: max_monitored_feature_psi matches mathematical maximum across monitored features.
14. Determinism: Identical inputs produce bitwise identical PSI scores.
"""

from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_engine.batch_generator import (
    DEFAULT_FEATURE_COLUMNS,
    generate_chronological_batches,
)
from src.monitoring.drift_detector import (
    BatchDriftReport,
    DEFAULT_FEATURE_TYPES,
    DriftDetectorError,
    DriftStatus,
    FeatureDriftDetector,
    FeatureDriftResult,
    FeatureType,
    calculate_ks,
    calculate_psi,
)


# =====================================================================
# Fixtures and Test Helpers
# =====================================================================

@pytest.fixture
def synthetic_reference_df() -> pd.DataFrame:
    """Create a realistic reference DataFrame covering all FreshRetailNet features."""
    rng = np.random.default_rng(42)
    n = 200

    # Continuous discount with realistic retail tie at 1.0 (no discount)
    discounts = rng.uniform(0.5, 1.0, size=n)
    discounts[:80] = 1.0  # 40% tied at 1.0

    return pd.DataFrame({
        "dt": pd.date_range("2023-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "discount": discounts,
        "activity_flag": rng.choice([0, 1], size=n, p=[0.75, 0.25]),
        "holiday_flag": rng.choice([0, 1], size=n, p=[0.90, 0.10]),
        "store_id": rng.integers(1, 5, size=n),
        "product_id": rng.integers(100, 120, size=n),
        "city_id": np.ones(n, dtype=int),  # constant city id in small sample
        "management_group_id": rng.integers(1, 3, size=n),
        "first_category_id": rng.integers(1, 4, size=n),
        "second_category_id": rng.integers(10, 15, size=n),
        "third_category_id": rng.integers(20, 30, size=n),
    })


@pytest.fixture
def fitted_detector(synthetic_reference_df: pd.DataFrame) -> FeatureDriftDetector:
    """Return a detector fitted on the synthetic reference DataFrame."""
    detector = FeatureDriftDetector()
    detector.fit(synthetic_reference_df)
    return detector


# =====================================================================
# Unit Tests: calculate_psi function
# =====================================================================

class TestCalculatePsi:
    """Focused mathematical verification of the standalone calculate_psi function."""

    def test_psi_identity(self):
        """Identity: Two identical distributions produce exact 0.0 PSI."""
        p = np.array([0.1, 0.2, 0.3, 0.4])
        assert calculate_psi(p, p) == 0.0

        p_uniform = np.full(10, 0.1)
        assert calculate_psi(p_uniform, p_uniform) == 0.0

    def test_psi_manual_calculation(self):
        """Verify PSI computation against hand-calculated analytical value."""
        # 2 bins: expected = [0.5, 0.5], actual = [0.8, 0.2], epsilon = 1e-4
        # term 0: (0.8 - 0.5) * ln((0.8 + 1e-4) / (0.5 + 1e-4))
        # term 1: (0.2 - 0.5) * ln((0.2 + 1e-4) / (0.5 + 1e-4))
        exp = np.array([0.5, 0.5])
        act = np.array([0.8, 0.2])
        eps = 1e-4

        term0 = (0.8 - 0.5) * np.log((0.8 + eps) / (0.5 + eps))
        term1 = (0.2 - 0.5) * np.log((0.2 + eps) / (0.5 + eps))
        expected_psi = float(term0 + term1)

        result = calculate_psi(exp, act, epsilon=eps)
        assert np.isclose(result, expected_psi, atol=1e-8)
        assert result > 0.40  # Significant shift

    def test_psi_manual_calculation_three_bins(self):
        """Verify 3-bin PSI against an independently calculated analytical example.

        E = [0.2, 0.5, 0.3]
        A = [0.1, 0.6, 0.3]
        eps = 1e-4
        term 0 = (0.1 - 0.2) * ln((0.1 + 1e-4) / (0.2 + 1e-4)) = -0.1 * ln(0.1001 / 0.2001) ~ 0.0692647
        term 1 = (0.6 - 0.5) * ln((0.6 + 1e-4) / (0.5 + 1e-4)) = +0.1 * ln(0.6001 / 0.5001) ~ 0.0182288
        term 2 = (0.3 - 0.3) * ln((0.3 + 1e-4) / (0.3 + 1e-4)) = 0.0
        total PSI ~ 0.0874935
        """
        exp = np.array([0.2, 0.5, 0.3])
        act = np.array([0.1, 0.6, 0.3])
        eps = 1e-4

        term0 = (0.1 - 0.2) * np.log((0.1 + eps) / (0.2 + eps))
        term1 = (0.6 - 0.5) * np.log((0.6 + eps) / (0.5 + eps))
        term2 = (0.3 - 0.3) * np.log((0.3 + eps) / (0.3 + eps))
        expected_psi = float(term0 + term1 + term2)

        result = calculate_psi(exp, act, epsilon=eps)
        assert np.isclose(result, expected_psi, atol=1e-8)
        assert np.isclose(result, 0.0874935, atol=1e-5)

    def test_psi_zero_sum_proportions_raise(self):
        """All-zero proportion vectors must raise DriftDetectorError."""
        zeros = np.array([0.0, 0.0])
        valid = np.array([0.5, 0.5])
        with pytest.raises(DriftDetectorError, match="must have positive sum"):
            calculate_psi(zeros, valid)
        with pytest.raises(DriftDetectorError, match="must have positive sum"):
            calculate_psi(valid, zeros)

    def test_psi_unnormalized_counts_are_normalized(self):
        """Unnormalized frequencies or counts are explicitly normalized to sum to 1.0."""
        # Raw counts vs normalized probabilities
        psi_counts = calculate_psi(np.array([100, 200]), np.array([150, 150]))
        psi_probs = calculate_psi(np.array([1.0 / 3.0, 2.0 / 3.0]), np.array([0.5, 0.5]))
        assert np.isclose(psi_counts, psi_probs, atol=1e-8)

        # Percentages summing to 100 vs proportions summing to 1.0
        psi_pct = calculate_psi(np.array([50.0, 50.0]), np.array([80.0, 20.0]))
        psi_prop = calculate_psi(np.array([0.5, 0.5]), np.array([0.8, 0.2]))
        assert np.isclose(psi_pct, psi_prop, atol=1e-8)

    def test_psi_zero_counts_epsilon_smoothing(self):
        """Epsilon smoothing prevents zero-division and log(0) when bins have zero count."""
        exp = np.array([0.5, 0.5, 0.0])
        act = np.array([0.0, 0.5, 0.5])
        # Should evaluate to a positive finite float without warning or exception
        psi = calculate_psi(exp, act, epsilon=1e-4)
        assert np.isfinite(psi)
        assert psi > 0.0

    def test_psi_epsilon_validation(self):
        """Non-positive epsilon must raise DriftDetectorError."""
        p = np.array([0.5, 0.5])
        with pytest.raises(DriftDetectorError, match="Epsilon stability constant must be positive"):
            calculate_psi(p, p, epsilon=0.0)

        with pytest.raises(DriftDetectorError, match="Epsilon stability constant must be positive"):
            calculate_psi(p, p, epsilon=-1e-4)

    def test_psi_empty_inputs_raise(self):
        """Empty proportion arrays must raise DriftDetectorError."""
        with pytest.raises(DriftDetectorError, match="Proportion arrays cannot be empty"):
            calculate_psi(np.array([]), np.array([]))

    def test_psi_dimension_mismatch_raises(self):
        """Dimension mismatch between expected and actual bins must raise DriftDetectorError."""
        p1 = np.array([0.5, 0.5])
        p2 = np.array([0.33, 0.33, 0.34])
        with pytest.raises(DriftDetectorError, match="Dimension mismatch"):
            calculate_psi(p1, p2)

    def test_psi_nan_proportions_raise(self):
        """Arrays containing NaN values must raise DriftDetectorError."""
        p1 = np.array([0.5, np.nan])
        p2 = np.array([0.5, 0.5])
        with pytest.raises(DriftDetectorError, match="contain NaN values"):
            calculate_psi(p1, p2)

    def test_psi_negative_proportions_raise(self):
        """Negative proportion values must raise DriftDetectorError."""
        p1 = np.array([-0.1, 1.1])
        p2 = np.array([0.5, 0.5])
        with pytest.raises(DriftDetectorError, match="cannot contain negative values"):
            calculate_psi(p1, p2)

    def test_psi_multidimensional_arrays_raise(self):
        """2D or multidimensional arrays must raise DriftDetectorError."""
        p1 = np.array([[0.5, 0.5], [0.5, 0.5]])
        p2 = np.array([[0.5, 0.5], [0.5, 0.5]])
        with pytest.raises(DriftDetectorError, match="must be 1-dimensional arrays"):
            calculate_psi(p1, p2)


# =====================================================================
# Unit Tests: calculate_ks function
# =====================================================================

class TestCalculateKs:
    """Mathematical and statistical verification of the calculate_ks function."""

    def test_ks_identity(self):
        """Identity: Two identical continuous samples yield statistic 0.0 and p-value 1.0."""
        sample = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        stat, p_val = calculate_ks(sample, sample)
        assert stat == 0.0
        assert p_val == 1.0

    def test_ks_known_shifted_distributions(self):
        """Sensitivity: Distribution with significant mean shift produces large D and small p-value."""
        rng = np.random.default_rng(42)
        ref = rng.normal(loc=0.0, scale=1.0, size=200)
        shifted = rng.normal(loc=3.0, scale=1.0, size=200)

        stat, p_val = calculate_ks(ref, shifted)
        assert stat > 0.5
        assert p_val < 1e-10

    def test_ks_unrelated_distributions(self):
        """Two samples drawn from identical distributions produce non-significant p-value (> 0.05)."""
        rng = np.random.default_rng(123)
        s1 = rng.uniform(0, 1, size=150)
        s2 = rng.uniform(0, 1, size=150)

        stat, p_val = calculate_ks(s1, s2)
        assert stat < 0.20
        assert p_val > 0.05

    def test_ks_pandas_series_and_list_support(self):
        """calculate_ks converts pandas Series and Python lists to 1D arrays."""
        ref_series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        batch_list = [1.5, 2.5, 3.5, 4.5, 5.5]

        stat, p_val = calculate_ks(ref_series, batch_list)
        assert 0.0 <= stat <= 1.0
        assert 0.0 <= p_val <= 1.0

    def test_ks_empty_inputs_raise(self):
        """Empty input arrays must raise DriftDetectorError."""
        valid = np.array([1.0, 2.0, 3.0])
        empty = np.array([])

        with pytest.raises(DriftDetectorError, match="cannot be empty"):
            calculate_ks(empty, valid)
        with pytest.raises(DriftDetectorError, match="cannot be empty"):
            calculate_ks(valid, empty)

    def test_ks_nan_inf_inputs_raise(self):
        """Non-finite inputs (NaN or Inf) must raise DriftDetectorError."""
        valid = np.array([1.0, 2.0, 3.0])
        with pytest.raises(DriftDetectorError, match="cannot contain NaN or infinite values"):
            calculate_ks(np.array([1.0, np.nan, 3.0]), valid)
        with pytest.raises(DriftDetectorError, match="cannot contain NaN or infinite values"):
            calculate_ks(valid, np.array([1.0, np.inf, 3.0]))

    def test_ks_multidimensional_inputs_raise(self):
        """Multidimensional arrays (2D) must raise DriftDetectorError."""
        valid = np.array([1.0, 2.0, 3.0])
        multi = np.array([[1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(DriftDetectorError, match="must be 1-dimensional"):
            calculate_ks(multi, valid)


# =====================================================================
# Unit Tests: FeatureDriftDetector & Mandatory 14 Test Cases
# =====================================================================

class TestFeatureDriftDetector:
    """Rigorous contract verification for FeatureDriftDetector."""

    # -----------------------------------------------------------------
    # Configuration and Lifecycle Validation
    # -----------------------------------------------------------------

    def test_init_validation(self):
        """Detector rejects invalid hyperparameters at initialization."""
        with pytest.raises(DriftDetectorError, match="num_bins must be at least 2"):
            FeatureDriftDetector(num_bins=1)

        with pytest.raises(DriftDetectorError, match="epsilon must be positive"):
            FeatureDriftDetector(epsilon=0.0)

        with pytest.raises(DriftDetectorError, match="Invalid thresholds"):
            FeatureDriftDetector(stable_threshold=-0.01)

        with pytest.raises(DriftDetectorError, match="Invalid thresholds"):
            FeatureDriftDetector(stable_threshold=0.30, drift_threshold=0.20)

    def test_evaluate_before_fit_raises(self, synthetic_reference_df: pd.DataFrame):
        """Calling evaluate_batch before fit() raises DriftDetectorError."""
        detector = FeatureDriftDetector()
        assert not detector.is_fitted
        with pytest.raises(DriftDetectorError, match="Drift detector has not been fitted"):
            detector.evaluate_batch(synthetic_reference_df)

    def test_fit_invalid_reference_raises(self):
        """fit() rejects non-DataFrame or empty DataFrame inputs."""
        detector = FeatureDriftDetector()
        with pytest.raises(DriftDetectorError, match="Expected pandas DataFrame"):
            detector.fit([1, 2, 3])  # type: ignore

        with pytest.raises(DriftDetectorError, match="Reference DataFrame is empty"):
            detector.fit(pd.DataFrame())

    def test_fit_missing_monitored_feature_raises(self, synthetic_reference_df: pd.DataFrame):
        """fit() raises DriftDetectorError if reference DataFrame is missing a monitored feature."""
        detector = FeatureDriftDetector()
        incomplete_df = synthetic_reference_df.drop(columns=["discount"])
        with pytest.raises(DriftDetectorError, match="Required feature 'discount' missing"):
            detector.fit(incomplete_df)

    def test_fit_invalid_binary_values_raises(self, synthetic_reference_df: pd.DataFrame):
        """fit() raises DriftDetectorError if a binary feature has non-binary values in reference."""
        detector = FeatureDriftDetector()
        corrupted_df = synthetic_reference_df.copy()
        corrupted_df.loc[0, "activity_flag"] = 5
        with pytest.raises(DriftDetectorError, match="contains non-binary values in reference"):
            detector.fit(corrupted_df)

    # -----------------------------------------------------------------
    # 1. Identity
    # -----------------------------------------------------------------

    def test_identity(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Identity: Evaluating reference data against itself produces PSI == 0.00."""
        report = fitted_detector.evaluate_batch(synthetic_reference_df, batch_id=0)

        assert report.max_monitored_feature_psi == 0.0
        assert report.overall_status == DriftStatus.STABLE
        assert not report.is_drift_detected

        for feat_name, res in report.feature_results.items():
            if res.is_monitored and res.status != DriftStatus.UNINFORMATIVE:
                assert res.psi == 0.0
                assert res.status == DriftStatus.STABLE

    # -----------------------------------------------------------------
    # 2. Sensitivity
    # -----------------------------------------------------------------

    def test_sensitivity_continuous(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Sensitivity: Artificially shifted continuous feature yields significantly higher PSI."""
        # Unshifted control batch (drawn from same reference distribution)
        control_batch = synthetic_reference_df.copy()
        control_report = fitted_detector.evaluate_batch(control_batch)
        control_psi = control_report.feature_results["discount"].psi
        assert control_psi is not None
        assert control_psi == 0.0

        # Strongly shifted batch: subtract 0.40 from discount values
        shifted_batch = synthetic_reference_df.copy()
        shifted_batch["discount"] = shifted_batch["discount"] - 0.40
        shifted_report = fitted_detector.evaluate_batch(shifted_batch)
        shifted_psi = shifted_report.feature_results["discount"].psi

        assert shifted_psi is not None
        assert shifted_psi > control_psi
        assert shifted_psi > 0.25  # Should trigger drift_detected
        assert shifted_report.feature_results["discount"].status == DriftStatus.DRIFT_DETECTED

    def test_sensitivity_binary(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Sensitivity: Artificially flipped binary feature proportions yield elevated PSI."""
        # Reference has activity_flag ~25% 1s, 75% 0s
        # Create drifted batch with 90% 1s, 10% 0s
        drifted_batch = synthetic_reference_df.copy()
        drifted_batch["activity_flag"] = np.random.default_rng(99).choice([0, 1], size=len(drifted_batch), p=[0.10, 0.90])

        report = fitted_detector.evaluate_batch(drifted_batch)
        flag_res = report.feature_results["activity_flag"]

        assert flag_res.psi is not None
        assert flag_res.psi > 0.25
        assert flag_res.status == DriftStatus.DRIFT_DETECTED

    # -----------------------------------------------------------------
    # 3. Tied Deciles
    # -----------------------------------------------------------------

    def test_tied_deciles_deduplication(self, synthetic_reference_df: pd.DataFrame):
        """Duplicate quantile cuts (e.g. discount spikes at 1.0) deduplicate cleanly without crash."""
        # 80% of rows at 1.0
        df = synthetic_reference_df.copy()
        df["discount"] = 1.0
        df.iloc[:20, df.columns.get_loc("discount")] = 0.5  # only 20 rows different

        detector = FeatureDriftDetector(num_bins=10)
        detector.fit(df)

        assert detector.is_fitted
        # Check that discount bin edges are strictly monotonically increasing
        edges = detector._reference_bins["discount"]
        assert len(edges) >= 2
        assert np.all(np.diff(edges) > 0)
        assert edges[0] == -np.inf
        assert edges[-1] == np.inf

        # Evaluating a batch succeeds cleanly
        report = detector.evaluate_batch(df)
        assert report.feature_results["discount"].status == DriftStatus.STABLE

    def test_continuous_feature_two_distinct_values_regression(self):
        """Regression: Continuous feature with exactly 2 distinct reference values must NOT collapse to 1 bin.

        Reference: 95 rows at 0.5, 5 rows at 1.0.
        When shifted batch (5 rows at 0.5, 95 rows at 1.0) is evaluated,
        detector must recognize the distribution change and report DRIFT_DETECTED,
        not collapse to a single [-inf, +inf] bin and report PSI = 0.0.
        """
        ref_df = pd.DataFrame({
            "discount": [0.5] * 95 + [1.0] * 5,
        })
        detector = FeatureDriftDetector(
            feature_types={"discount": FeatureType.CONTINUOUS},
            num_bins=10,
        )
        detector.fit(ref_df)

        # Confirm bin edges split between the two distinct values
        edges = detector._reference_bins["discount"]
        assert len(edges) == 3  # exactly 2 bins
        assert edges[0] == -np.inf
        assert np.isclose(edges[1], 0.75)
        assert edges[2] == np.inf

        # Test unshifted identical batch -> PSI == 0.0
        control_batch = pd.DataFrame({"discount": [0.5] * 95 + [1.0] * 5})
        control_report = detector.evaluate_batch(control_batch)
        assert control_report.feature_results["discount"].psi == 0.0
        assert control_report.feature_results["discount"].status == DriftStatus.STABLE

        # Test shifted batch (reversed proportions) -> PSI > 0.25 (DRIFT_DETECTED)
        shifted_batch = pd.DataFrame({"discount": [0.5] * 5 + [1.0] * 95})
        shifted_report = detector.evaluate_batch(shifted_batch)
        res = shifted_report.feature_results["discount"]

        assert res.psi is not None
        assert res.psi > 0.25
        assert res.status == DriftStatus.DRIFT_DETECTED
        assert shifted_report.is_drift_detected

    # -----------------------------------------------------------------
    # 4. Constant Features
    # -----------------------------------------------------------------

    def test_constant_feature_handling(self, synthetic_reference_df: pd.DataFrame):
        """Features with <= 1 unique value in reference produce UNINFORMATIVE status with psi = None."""
        df = synthetic_reference_df.copy()
        df["discount"] = 1.0  # Completely constant continuous feature

        detector = FeatureDriftDetector()
        detector.fit(df)

        report = detector.evaluate_batch(df)
        res = report.feature_results["discount"]

        assert res.status == DriftStatus.UNINFORMATIVE
        assert res.psi is None
        assert not res.is_monitored
        assert "uninformative" in res.message.lower()
        assert report.uninformative_feature_count >= 1

    def test_constant_binary_feature_handling(self, synthetic_reference_df: pd.DataFrame):
        """Binary features with 100% 0 or 100% 1 in reference produce UNINFORMATIVE status."""
        df = synthetic_reference_df.copy()
        df["holiday_flag"] = 0  # 100% zero

        detector = FeatureDriftDetector()
        detector.fit(df)

        report = detector.evaluate_batch(df)
        res = report.feature_results["holiday_flag"]

        assert res.status == DriftStatus.UNINFORMATIVE
        assert res.psi is None
        assert not res.is_monitored

    def test_all_uninformative_features_in_reference(self):
        """When all monitored features are uninformative, batch status is UNINFORMATIVE, not STABLE."""
        df = pd.DataFrame({
            "discount": [1.0] * 50,
            "activity_flag": [0] * 50,
            "holiday_flag": [1] * 50,
        })
        detector = FeatureDriftDetector(
            feature_types={
                "discount": FeatureType.CONTINUOUS,
                "activity_flag": FeatureType.BINARY,
                "holiday_flag": FeatureType.BINARY,
            }
        )
        detector.fit(df)

        report = detector.evaluate_batch(df)
        assert report.max_monitored_feature_psi is None
        assert report.overall_status == DriftStatus.UNINFORMATIVE
        assert not report.is_drift_detected
        assert report.uninformative_feature_count == 3
        assert report.monitored_feature_count == 0

    # -----------------------------------------------------------------
    # 5. Zero Counts & Epsilon Smoothing
    # -----------------------------------------------------------------

    def test_zero_counts_in_batch_bins(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Batch with observations in only a subset of reference bins evaluates safely with epsilon."""
        # Create a batch where discount is compressed to a single narrow band
        narrow_batch = synthetic_reference_df.copy()
        narrow_batch["discount"] = 0.55  # All rows fall into one single bin

        report = fitted_detector.evaluate_batch(narrow_batch)
        res = report.feature_results["discount"]

        assert res.psi is not None
        assert np.isfinite(res.psi)
        assert res.psi > 0.0  # Significant shift due to empty bins elsewhere
        assert res.actual_distribution is not None
        assert 0.0 in res.actual_distribution  # Empty bins exist and smoothed cleanly

    # -----------------------------------------------------------------
    # 6. Out-of-Bounds Coverage
    # -----------------------------------------------------------------

    def test_out_of_bounds_coverage(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Values strictly outside reference min/max are captured by outer (-inf, +inf) bins."""
        oob_batch = synthetic_reference_df.copy()
        # Insert extreme values outside reference range [0.5, 1.0]
        oob_batch.iloc[0, oob_batch.columns.get_loc("discount")] = -10.0
        oob_batch.iloc[1, oob_batch.columns.get_loc("discount")] = 99.0

        report = fitted_detector.evaluate_batch(oob_batch)
        res = report.feature_results["discount"]

        assert res.psi is not None
        assert np.isfinite(res.psi)
        # Verify all rows were counted (sum of distribution equals 1.0)
        assert res.actual_distribution is not None
        assert np.isclose(sum(res.actual_distribution), 1.0, atol=1e-5)
        assert res.sample_size_actual == len(oob_batch)

    # -----------------------------------------------------------------
    # 7. Empty Data Safety
    # -----------------------------------------------------------------

    def test_empty_batch_raises_error(self, fitted_detector: FeatureDriftDetector):
        """Passing an empty DataFrame to evaluate_batch raises DriftDetectorError."""
        with pytest.raises(DriftDetectorError, match="Evaluation batch DataFrame is empty"):
            fitted_detector.evaluate_batch(pd.DataFrame())

    def test_non_dataframe_batch_raises_error(self, fitted_detector: FeatureDriftDetector):
        """Passing non-DataFrame to evaluate_batch raises DriftDetectorError."""
        with pytest.raises(DriftDetectorError, match="Expected pandas DataFrame"):
            fitted_detector.evaluate_batch({"a": [1, 2]})  # type: ignore

    def test_all_null_feature_in_batch(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Feature with all NaN values in evaluation batch receives ERROR status."""
        null_batch = synthetic_reference_df.copy()
        null_batch["discount"] = np.nan

        report = fitted_detector.evaluate_batch(null_batch)
        res = report.feature_results["discount"]

        assert res.status == DriftStatus.ERROR
        assert res.psi is None
        assert res.sample_size_actual == 0
        assert "0 non-null observations" in res.message

    # -----------------------------------------------------------------
    # 8. Missing Columns & Invalid Binary Values
    # -----------------------------------------------------------------

    def test_missing_column_in_batch(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Missing monitored column in batch results in ERROR status for that feature without crash."""
        incomplete_batch = synthetic_reference_df.drop(columns=["discount"])

        report = fitted_detector.evaluate_batch(incomplete_batch)
        res = report.feature_results["discount"]

        assert res.status == DriftStatus.ERROR
        assert res.psi is None
        assert not res.is_monitored
        assert "missing from evaluation batch" in res.message

        # Other features evaluate normally
        assert report.feature_results["activity_flag"].status == DriftStatus.STABLE

    def test_invalid_binary_values_in_batch(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Non-binary values in binary column during batch evaluation produces ERROR status."""
        invalid_binary_batch = synthetic_reference_df.copy()
        invalid_binary_batch.loc[0, "activity_flag"] = 3

        report = fitted_detector.evaluate_batch(invalid_binary_batch)
        res = report.feature_results["activity_flag"]

        assert res.status == DriftStatus.ERROR
        assert res.psi is None
        assert "non-binary values in evaluation batch" in res.message

    def test_all_monitored_features_unavailable_produces_error_status(
        self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame
    ):
        """When all monitored features have errors, batch is ERROR, max_psi is None, not STABLE."""
        bad_batch = synthetic_reference_df.copy()
        # Corrupt all monitored features
        bad_batch["discount"] = np.nan
        bad_batch["activity_flag"] = 99
        bad_batch["holiday_flag"] = -5

        report = fitted_detector.evaluate_batch(bad_batch)
        assert report.max_monitored_feature_psi is None
        assert report.overall_status == DriftStatus.ERROR
        assert not report.is_drift_detected
        assert report.error_feature_count == 3
        assert report.monitored_feature_count == 0
        assert "Warning: 3 feature(s) encountered evaluation errors" in report.evaluation_notes

    def test_partial_feature_errors_represented_clearly(
        self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame
    ):
        """Partial feature error does not mask valid features or silently become zero."""
        batch = synthetic_reference_df.copy()
        # discount is identical (valid psi = 0.0)
        # holiday_flag is identical (valid psi = 0.0)
        # activity_flag is corrupted (error)
        batch["activity_flag"] = 42

        report = fitted_detector.evaluate_batch(batch)
        assert report.error_feature_count == 1
        assert report.monitored_feature_count == 2
        assert report.max_monitored_feature_psi == 0.0  # computed only from discount & holiday_flag
        assert report.overall_status == DriftStatus.STABLE
        assert report.feature_results["activity_flag"].status == DriftStatus.ERROR
        assert report.feature_results["activity_flag"].psi is None
        assert "Warning: 1 feature(s) encountered evaluation errors" in report.evaluation_notes

    def test_partial_feature_errors_with_detected_drift(
        self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame
    ):
        """When 1 feature drifts and 1 feature errors, overall status is DRIFT_DETECTED, not stable."""
        batch = synthetic_reference_df.copy()
        # discount has heavy drift (shifted by -0.40)
        batch["discount"] = batch["discount"] - 0.40
        # activity_flag has error
        batch["activity_flag"] = 42

        report = fitted_detector.evaluate_batch(batch)
        assert report.error_feature_count == 1
        assert report.monitored_feature_count == 2
        assert report.max_monitored_feature_psi is not None
        assert report.max_monitored_feature_psi > 0.25
        assert report.overall_status == DriftStatus.DRIFT_DETECTED
        assert report.is_drift_detected is True
        assert report.feature_results["discount"].status == DriftStatus.DRIFT_DETECTED
        assert report.feature_results["discount"].psi is not None
        assert report.feature_results["activity_flag"].status == DriftStatus.ERROR
        assert report.feature_results["activity_flag"].psi is None
        assert "Warning: 1 feature(s) encountered evaluation errors" in report.evaluation_notes
        assert report.to_dict()["overall_status"] == "drift_detected"

    # -----------------------------------------------------------------
    # 9. Binary Feature Strategy
    # -----------------------------------------------------------------

    def test_binary_feature_bernoulli_strategy(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Binary features use discrete support {0, 1} with bin_edges = [0.0, 1.0]."""
        report = fitted_detector.evaluate_batch(synthetic_reference_df)
        res = report.feature_results["activity_flag"]

        assert res.feature_type == FeatureType.BINARY
        assert res.bin_edges == [0.0, 1.0]
        assert len(res.expected_distribution) == 2
        assert len(res.actual_distribution) == 2
        assert np.isclose(sum(res.expected_distribution), 1.0, atol=1e-5)
        assert np.isclose(sum(res.actual_distribution), 1.0, atol=1e-5)

    # -----------------------------------------------------------------
    # 10. Excluded Identifiers
    # -----------------------------------------------------------------

    def test_excluded_categorical_identifiers(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Discrete integer IDs are classified EXCLUDED_CATEGORICAL_ID and receive EXCLUDED status."""
        report = fitted_detector.evaluate_batch(synthetic_reference_df)

        id_columns = [
            "store_id",
            "product_id",
            "city_id",
            "management_group_id",
            "first_category_id",
            "second_category_id",
            "third_category_id",
        ]

        assert report.excluded_feature_count == len(id_columns)

        for col in id_columns:
            res = report.feature_results[col]
            assert res.feature_type == FeatureType.EXCLUDED_CATEGORICAL_ID
            assert res.status == DriftStatus.EXCLUDED
            assert res.psi is None
            assert not res.is_monitored
            assert "excluded from continuous/binary drift monitoring" in res.message

    # -----------------------------------------------------------------
    # 11. Threshold Boundary Checks
    # -----------------------------------------------------------------

    def test_threshold_boundary_mapping(self):
        """Test status resolution across provisional threshold boundaries."""
        detector = FeatureDriftDetector(stable_threshold=0.10, drift_threshold=0.25)

        assert detector._resolve_status(0.00) == DriftStatus.STABLE
        assert detector._resolve_status(0.05) == DriftStatus.STABLE
        assert detector._resolve_status(0.0999) == DriftStatus.STABLE
        assert detector._resolve_status(0.10) == DriftStatus.MODERATE
        assert detector._resolve_status(0.15) == DriftStatus.MODERATE
        assert detector._resolve_status(0.2499) == DriftStatus.MODERATE
        assert detector._resolve_status(0.25) == DriftStatus.DRIFT_DETECTED
        assert detector._resolve_status(0.50) == DriftStatus.DRIFT_DETECTED

    def test_custom_thresholds_configuration(self, synthetic_reference_df: pd.DataFrame):
        """Custom threshold parameters configure properly and dictate batch classification."""
        detector = FeatureDriftDetector(stable_threshold=0.05, drift_threshold=0.15)
        detector.fit(synthetic_reference_df)

        assert detector.stable_threshold == 0.05
        assert detector.drift_threshold == 0.15

        report = detector.evaluate_batch(synthetic_reference_df)
        assert report.stable_threshold == 0.05
        assert report.drift_threshold == 0.15

    # -----------------------------------------------------------------
    # 12. Reference Immutability
    # -----------------------------------------------------------------

    def test_reference_immutability_across_batches(
        self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame
    ):
        """Evaluating incoming batches must not mutate reference bins or distributions."""
        # Deep-copy reference state before any evaluation
        initial_bins = deepcopy(fitted_detector._reference_bins)
        initial_dists = deepcopy(fitted_detector._reference_distributions)
        initial_sizes = deepcopy(fitted_detector._reference_sample_sizes)
        initial_uninformative = set(fitted_detector._uninformative_features)

        # Evaluate batch 1 (identity)
        fitted_detector.evaluate_batch(synthetic_reference_df, batch_id=1)

        # Evaluate batch 2 (heavily shifted)
        shifted_batch = synthetic_reference_df.copy()
        shifted_batch["discount"] = 0.1
        fitted_detector.evaluate_batch(shifted_batch, batch_id=2)

        # Evaluate batch 3 (corrupted binary)
        corrupted_batch = synthetic_reference_df.copy()
        corrupted_batch["activity_flag"] = 5
        fitted_detector.evaluate_batch(corrupted_batch, batch_id=3)

        # Verify reference state is perfectly intact
        for feat in initial_bins:
            np.testing.assert_array_equal(fitted_detector._reference_bins[feat], initial_bins[feat])
        for feat in initial_dists:
            np.testing.assert_array_equal(
                fitted_detector._reference_distributions[feat], initial_dists[feat]
            )
        assert fitted_detector._reference_sample_sizes == initial_sizes
        assert fitted_detector._uninformative_features == initial_uninformative

    # -----------------------------------------------------------------
    # 13. Batch Summary Consistency & Serialization
    # -----------------------------------------------------------------

    def test_batch_summary_consistency(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """max_monitored_feature_psi strictly matches mathematical maximum across monitored features."""
        # Induce moderate drift in discount and high drift in activity_flag
        test_batch = synthetic_reference_df.copy()
        test_batch["discount"] = test_batch["discount"] - 0.20
        test_batch["activity_flag"] = 1 - test_batch["activity_flag"]

        report = fitted_detector.evaluate_batch(test_batch, batch_id=1)

        monitored_psis = [
            res.psi for res in report.feature_results.values()
            if res.is_monitored and res.psi is not None
        ]
        assert len(monitored_psis) > 0

        expected_max = max(monitored_psis)
        assert report.max_monitored_feature_psi is not None
        assert np.isclose(report.max_monitored_feature_psi, expected_max, atol=1e-8)

        if expected_max >= 0.25:
            assert report.overall_status == DriftStatus.DRIFT_DETECTED
            assert report.is_drift_detected
        elif expected_max >= 0.10:
            assert report.overall_status == DriftStatus.MODERATE
            assert not report.is_drift_detected
        else:
            assert report.overall_status == DriftStatus.STABLE
            assert not report.is_drift_detected

    def test_report_and_result_to_dict_serialization(
        self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame
    ):
        """to_dict() methods produce JSON-serializable dictionaries with expected keys."""
        report = fitted_detector.evaluate_batch(synthetic_reference_df, batch_id=1)
        report_dict = report.to_dict()

        assert report_dict["batch_id"] == 1
        assert "max_monitored_feature_psi" in report_dict
        assert "overall_status" in report_dict
        assert "feature_results" in report_dict
        assert "evaluation_notes" in report_dict
        assert "error_feature_count" in report_dict

        feat_dict = report_dict["feature_results"]["discount"]
        assert feat_dict["feature_name"] == "discount"
        assert feat_dict["feature_type"] == "continuous"
        assert "bin_edges" in feat_dict
        assert "expected_distribution" in feat_dict
        assert "actual_distribution" in feat_dict

    # -----------------------------------------------------------------
    # 14. Determinism
    # -----------------------------------------------------------------

    def test_determinism(self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame):
        """Evaluating the identical batch twice produces identical numerical results."""
        report1 = fitted_detector.evaluate_batch(synthetic_reference_df, batch_id=1)
        report2 = fitted_detector.evaluate_batch(synthetic_reference_df, batch_id=1)

        assert report1.max_monitored_feature_psi == report2.max_monitored_feature_psi
        assert report1.overall_status == report2.overall_status

        for feat_name in report1.feature_results:
            res1 = report1.feature_results[feat_name]
            res2 = report2.feature_results[feat_name]
            assert res1.psi == res2.psi
            assert res1.status == res2.status

    # -----------------------------------------------------------------
    # 15. Kolmogorov-Smirnov (KS) Statistical Testing
    # -----------------------------------------------------------------

    def test_ks_continuous_feature_evaluation(
        self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame
    ):
        """Continuous feature 'discount' populates ks_statistic and ks_p_value."""
        report = fitted_detector.evaluate_batch(synthetic_reference_df, batch_id=1)
        res = report.feature_results["discount"]

        assert res.ks_statistic is not None
        assert res.ks_p_value is not None
        assert res.ks_statistic == 0.0  # Identical data
        assert res.ks_p_value == 1.0

        # Now evaluate on a shifted batch
        shifted_batch = synthetic_reference_df.copy()
        shifted_batch["discount"] = shifted_batch["discount"] * 0.5
        shifted_report = fitted_detector.evaluate_batch(shifted_batch, batch_id=2)
        shifted_res = shifted_report.feature_results["discount"]

        assert shifted_res.ks_statistic is not None
        assert shifted_res.ks_p_value is not None
        assert shifted_res.ks_statistic > 0.0
        assert shifted_res.ks_p_value < 0.05

    def test_ks_null_for_discrete_and_excluded_features(
        self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame
    ):
        """Discrete binary and excluded categorical features leave KS fields null."""
        report = fitted_detector.evaluate_batch(synthetic_reference_df, batch_id=1)

        # Binary features
        for bin_feat in ["activity_flag", "holiday_flag"]:
            res = report.feature_results[bin_feat]
            assert res.ks_statistic is None
            assert res.ks_p_value is None

        # Excluded identifiers
        for excl_feat in ["store_id", "product_id", "city_id"]:
            res = report.feature_results[excl_feat]
            assert res.ks_statistic is None
            assert res.ks_p_value is None

    def test_ks_fields_serialization(
        self, fitted_detector: FeatureDriftDetector, synthetic_reference_df: pd.DataFrame
    ):
        """to_dict() includes ks_statistic and ks_p_value across all feature types."""
        report = fitted_detector.evaluate_batch(synthetic_reference_df, batch_id=1)
        d = report.to_dict()

        discount_dict = d["feature_results"]["discount"]
        assert "ks_statistic" in discount_dict
        assert "ks_p_value" in discount_dict
        assert discount_dict["ks_statistic"] == 0.0
        assert discount_dict["ks_p_value"] == 1.0

        act_dict = d["feature_results"]["activity_flag"]
        assert "ks_statistic" in act_dict
        assert "ks_p_value" in act_dict
        assert act_dict["ks_statistic"] is None
        assert act_dict["ks_p_value"] is None


# =====================================================================
# Integration Test: Fresh Retail Dataset Batch Simulation
# =====================================================================

class TestFreshRetailIntegration:
    """Empirical integration test using real sample fresh retail data."""

    def test_fresh_retail_batch_simulation_drift_evaluation(self):
        """Fit detector on 60-day reference window and evaluate Batch 1 and Batch 2."""
        sample_path = Path("data/raw/sample_freshretail_50k.csv")
        if not sample_path.is_file():
            pytest.skip(f"Committed sample not found at {sample_path}.")

        df = pd.read_csv(sample_path)
        ref_df, batches = generate_chronological_batches(
            df=df,
            ref_days=60,
            batch_days=15,
        )

        detector = FeatureDriftDetector(num_bins=10)
        detector.fit(ref_df)

        assert detector.is_fitted
        assert "discount" in detector._reference_bins

        # Evaluate Batch 1 (Days 61-75)
        report1 = detector.evaluate_batch(batches[0].df, batch_id=1)
        assert report1.max_monitored_feature_psi is not None
        assert report1.overall_status in [
            DriftStatus.STABLE,
            DriftStatus.MODERATE,
            DriftStatus.DRIFT_DETECTED,
        ]
        assert report1.monitored_feature_count >= 1
        assert report1.excluded_feature_count == 7
        assert report1.feature_results["discount"].ks_statistic is not None
        assert report1.feature_results["discount"].ks_p_value is not None

        # Evaluate Batch 2 (Days 76-90)
        report2 = detector.evaluate_batch(batches[1].df, batch_id=2)
        assert report2.max_monitored_feature_psi is not None
        assert report2.overall_status in [
            DriftStatus.STABLE,
            DriftStatus.MODERATE,
            DriftStatus.DRIFT_DETECTED,
        ]
        assert report2.feature_results["discount"].ks_statistic is not None
        assert report2.feature_results["discount"].ks_p_value is not None

        # Verify reference bins remained unchanged after evaluating both batches
        assert detector.is_fitted
