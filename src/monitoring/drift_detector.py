"""SmartRetrain Monitoring Engine: Population Stability Index (PSI) Feature Drift Detector.

Implements numerically safe, contract-driven statistical data-drift monitoring:
- Computes reference quantile bins using reference baseline data ONLY.
- Treats continuous measurements (e.g. discount) and binary flags (e.g. promotions)
  using specialized distribution strategies.
- Excludes discrete categorical integer identifiers (e.g. store_id, product_id)
  from continuous quantile binning.
- Protects against duplicate quantile cuts, empty bins, constant features, and out-of-range values.
- Evaluates incoming batches against locked reference bins without refitting.
- Labels the batch aggregate as maximum monitored-feature PSI.
- Treats alerting thresholds (< 0.10 stable, 0.10–0.25 moderate, >= 0.25 drift detected)
  as provisional engineering hypotheses subject to notebook validation.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Sequence
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_engine.validator import (
    DEFAULT_FEATURE_COLUMNS,
)


class DriftDetectorError(Exception):
    """Base exception for drift detection failures and configuration errors."""
    pass


class FeatureType(str, Enum):
    """Classification of tabular features for distribution drift monitoring."""
    CONTINUOUS = "continuous"
    BINARY = "binary"
    EXCLUDED_CATEGORICAL_ID = "excluded_categorical_id"


class DriftStatus(str, Enum):
    """Categorical assessment of distribution stability under provisional thresholds."""
    STABLE = "stable"
    MODERATE = "moderate"
    DRIFT_DETECTED = "drift_detected"
    UNINFORMATIVE = "uninformative"
    EXCLUDED = "excluded"
    ERROR = "error"


# Canonical feature type mapping for FreshRetailNet model features.
# Integer identifiers are explicitly excluded from continuous quantile binning.
DEFAULT_FEATURE_TYPES: dict[str, FeatureType] = {
    "discount": FeatureType.CONTINUOUS,
    "activity_flag": FeatureType.BINARY,
    "holiday_flag": FeatureType.BINARY,
    "store_id": FeatureType.EXCLUDED_CATEGORICAL_ID,
    "product_id": FeatureType.EXCLUDED_CATEGORICAL_ID,
    "city_id": FeatureType.EXCLUDED_CATEGORICAL_ID,
    "management_group_id": FeatureType.EXCLUDED_CATEGORICAL_ID,
    "first_category_id": FeatureType.EXCLUDED_CATEGORICAL_ID,
    "second_category_id": FeatureType.EXCLUDED_CATEGORICAL_ID,
    "third_category_id": FeatureType.EXCLUDED_CATEGORICAL_ID,
}


def calculate_psi(
    expected_proportions: np.ndarray,
    actual_proportions: np.ndarray,
    epsilon: float = 1e-4,
) -> float:
    """Calculate Population Stability Index (PSI) between two discrete probability vectors.

    Formula:
        PSI = sum_{i=1}^k (Actual_i - Expected_i) * ln((Actual_i + epsilon) / (Expected_i + epsilon))

    Args:
        expected_proportions: 1D array of reference/expected probabilities or counts.
            Validated (non-empty, non-negative, positive sum) and explicitly normalized to sum to 1.0.
        actual_proportions: 1D array of observed/actual probabilities or counts.
            Validated (non-empty, non-negative, positive sum) and explicitly normalized to sum to 1.0.
        epsilon: Positive numerical stability guard preventing zero-division and ln(0). Default 1e-4.

    Returns:
        Non-negative float PSI value. Returns 0.0 when expected and actual are identically equal.

    Raises:
        DriftDetectorError: If input dimensions differ, are empty, contain NaNs, non-positive sum, or epsilon <= 0.
    """
    if epsilon <= 0:
        raise DriftDetectorError(f"Epsilon stability constant must be positive, got {epsilon}.")

    exp_arr = np.asarray(expected_proportions, dtype=float)
    act_arr = np.asarray(actual_proportions, dtype=float)

    if exp_arr.ndim != 1 or act_arr.ndim != 1:
        raise DriftDetectorError("Expected and actual proportions must be 1-dimensional arrays.")

    if len(exp_arr) == 0 or len(act_arr) == 0:
        raise DriftDetectorError("Proportion arrays cannot be empty.")

    if len(exp_arr) != len(act_arr):
        raise DriftDetectorError(
            f"Dimension mismatch between expected ({len(exp_arr)}) and actual ({len(act_arr)}) bins."
        )

    if np.isnan(exp_arr).any() or np.isnan(act_arr).any():
        raise DriftDetectorError("Proportion arrays contain NaN values.")

    if (exp_arr < 0).any() or (act_arr < 0).any():
        raise DriftDetectorError("Proportions cannot contain negative values.")

    exp_sum = float(np.sum(exp_arr))
    act_sum = float(np.sum(act_arr))
    if exp_sum <= 0 or act_sum <= 0:
        raise DriftDetectorError("Proportion arrays must have positive sum.")

    # Explicit normalization ensures probability totals sum to 1.0
    exp_arr = exp_arr / exp_sum
    act_arr = act_arr / act_sum

    # Mathematical identity: identical distributions produce exact zero
    if np.array_equal(exp_arr, act_arr):
        return 0.0

    # Vectorized PSI computation with documented epsilon smoothing
    numerator = act_arr + epsilon
    denominator = exp_arr + epsilon
    log_ratio = np.log(numerator / denominator)
    psi_terms = (act_arr - exp_arr) * log_ratio
    total_psi = float(np.sum(psi_terms))

    # Numerical guard against microscopic negative floating point artifacts
    return max(0.0, total_psi)


def calculate_ks(
    reference_data: Any,
    batch_data: Any,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Calculate two-sample Kolmogorov-Smirnov test statistic D and p-value.

    Formula:
        D = sup_x |F_ref(x) - F_batch(x)|

    The two-sample KS test compares empirical cumulative distribution functions (ECDFs)
    to test whether two underlying one-dimensional continuous distributions differ.

    Args:
        reference_data: Observations from the reference distribution (1D array, Series, or list).
        batch_data: Observations from the evaluation batch distribution (1D array, Series, or list).
        alternative: Alternative hypothesis for scipy.stats.ks_2samp. Defaults to 'two-sided'.

    Returns:
        tuple of (ks_statistic, p_value) as standard Python floats.

    Raises:
        DriftDetectorError: If either sample is None, empty, multidimensional, or contains
            non-finite values (NaN, positive or negative infinity).
    """
    if reference_data is None or batch_data is None:
        raise DriftDetectorError("Reference and batch data cannot be None.")

    try:
        ref_arr = np.asarray(reference_data, dtype=float)
        batch_arr = np.asarray(batch_data, dtype=float)
    except (ValueError, TypeError) as e:
        raise DriftDetectorError(f"Cannot convert samples to numeric float arrays: {e}") from e

    if ref_arr.ndim != 1 or batch_arr.ndim != 1:
        raise DriftDetectorError("Reference and batch data must be 1-dimensional arrays.")

    if len(ref_arr) == 0 or len(batch_arr) == 0:
        raise DriftDetectorError("Reference and batch samples cannot be empty.")

    if not np.all(np.isfinite(ref_arr)) or not np.all(np.isfinite(batch_arr)):
        raise DriftDetectorError("Reference and batch samples cannot contain NaN or infinite values.")

    # Mathematical identity: identical distributions produce exact zero statistic and p-value 1.0
    if len(ref_arr) == len(batch_arr) and np.array_equal(ref_arr, batch_arr):
        return 0.0, 1.0

    res = ks_2samp(ref_arr, batch_arr, alternative=alternative)
    return float(res.statistic), float(res.pvalue)


@dataclass(frozen=True)
class FeatureDriftResult:
    """Immutable result contract summarizing drift evaluation for a single feature.

    Attributes:
        feature_name: Name of the evaluated feature column.
        feature_type: Classification (continuous, binary, or excluded_categorical_id).
        psi: Calculated PSI score, or None if feature cannot be monitored.
        status: Qualitative stability assessment (stable, moderate, drift_detected, etc.).
        message: Descriptive explanation of evaluation outcome.
        is_monitored: True if feature is actively monitored for statistical drift.
        bin_edges: List of bin boundary thresholds (for continuous features).
        expected_distribution: Reference probability distribution across bins.
        actual_distribution: Observed batch probability distribution across bins.
        sample_size_ref: Count of non-null observations in reference partition.
        sample_size_actual: Count of non-null observations in evaluation batch.
    """
    feature_name: str
    feature_type: FeatureType
    psi: Optional[float]
    status: DriftStatus
    message: str
    is_monitored: bool
    bin_edges: Optional[list[float]] = None
    expected_distribution: Optional[list[float]] = None
    actual_distribution: Optional[list[float]] = None
    sample_size_ref: Optional[int] = None
    sample_size_actual: Optional[int] = None
    ks_statistic: Optional[float] = None
    ks_p_value: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert feature result to a clean, JSON-serializable dictionary."""
        return {
            "feature_name": self.feature_name,
            "feature_type": self.feature_type.value,
            "psi": round(self.psi, 4) if self.psi is not None else None,
            "status": self.status.value,
            "message": self.message,
            "is_monitored": self.is_monitored,
            "bin_edges": (
                [
                    round(float(b), 4) if np.isfinite(b) else None
                    for b in self.bin_edges
                ]
                if self.bin_edges is not None
                else None
            ),
            "expected_distribution": (
                [round(float(p), 4) for p in self.expected_distribution]
                if self.expected_distribution is not None
                else None
            ),
            "actual_distribution": (
                [round(float(p), 4) for p in self.actual_distribution]
                if self.actual_distribution is not None
                else None
            ),
            "sample_size_ref": self.sample_size_ref,
            "sample_size_actual": self.sample_size_actual,
            "ks_statistic": (
                round(float(self.ks_statistic), 4)
                if self.ks_statistic is not None
                else None
            ),
            "ks_p_value": (
                round(float(self.ks_p_value), 4)
                if self.ks_p_value is not None
                else None
            ),
        }


@dataclass(frozen=True)
class BatchDriftReport:
    """Immutable report contract summarizing feature drift across a batch slice.

    Attributes:
        batch_id: Optional 1-indexed sequential batch identifier.
        max_monitored_feature_psi: Maximum PSI across all successfully monitored features.
        overall_status: Overall batch health status based on maximum monitored-feature PSI.
        monitored_feature_count: Number of features actively monitored.
        excluded_feature_count: Number of features explicitly excluded from monitoring.
        uninformative_feature_count: Number of features that are constant/uninformative.
        feature_results: Mapping of feature names to individual FeatureDriftResult objects.
        stable_threshold: Hypothesized upper boundary for stable distributions (< 0.10).
        drift_threshold: Hypothesized boundary indicating drift detection (>= 0.25).
        is_drift_detected: True if maximum monitored-feature PSI >= drift_threshold.
        evaluation_notes: Documentation clarifying threshold status and limitations.
    """
    batch_id: Optional[int]
    max_monitored_feature_psi: Optional[float]
    overall_status: DriftStatus
    monitored_feature_count: int
    excluded_feature_count: int
    uninformative_feature_count: int
    feature_results: dict[str, FeatureDriftResult]
    stable_threshold: float
    drift_threshold: float
    is_drift_detected: bool
    evaluation_notes: str
    error_feature_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert batch report to a clean, JSON-serializable dictionary."""
        return {
            "batch_id": self.batch_id,
            "max_monitored_feature_psi": (
                round(self.max_monitored_feature_psi, 4)
                if self.max_monitored_feature_psi is not None
                else None
            ),
            "overall_status": self.overall_status.value,
            "monitored_feature_count": self.monitored_feature_count,
            "excluded_feature_count": self.excluded_feature_count,
            "uninformative_feature_count": self.uninformative_feature_count,
            "error_feature_count": self.error_feature_count,
            "feature_results": {k: v.to_dict() for k, v in self.feature_results.items()},
            "stable_threshold": self.stable_threshold,
            "drift_threshold": self.drift_threshold,
            "is_drift_detected": self.is_drift_detected,
            "evaluation_notes": self.evaluation_notes,
        }


class FeatureDriftDetector:
    """Monitors incoming batch feature distributions against fixed baseline reference data.

    Design Guarantees:
    - Fits reference binning boundaries on historical baseline data once and locks them.
    - Evaluates subsequent batches without modifying fitted reference state.
    - Handles repeated quantile values (e.g. retail discount spikes at 1.0) via unique edge cuts.
    - Accounts for values outside reference range by expanding outer bins to (-inf, +inf).
    - Distinguishes valid PSI = 0 from empty, missing, or constant/uninformative inputs.
    - Labels batch aggregate strictly as maximum monitored-feature PSI.
    - Configurable, provisional thresholds: stable < 0.10, moderate in [0.10, 0.25), drift >= 0.25.
    """

    def __init__(
        self,
        feature_types: Optional[dict[str, FeatureType]] = None,
        num_bins: int = 10,
        epsilon: float = 1e-4,
        stable_threshold: float = 0.10,
        drift_threshold: float = 0.25,
    ) -> None:
        """Initialize detector configuration.

        Args:
            feature_types: Mapping of feature names to FeatureType. Defaults to DEFAULT_FEATURE_TYPES.
            num_bins: Target number of decile bins for continuous features. Default 10.
            epsilon: Numerical smoothing constant for empty bins. Default 1e-4.
            stable_threshold: Provisional threshold for stable status. Default 0.10.
            drift_threshold: Provisional threshold for drift detection. Default 0.25.
        """
        if num_bins < 2:
            raise DriftDetectorError(f"num_bins must be at least 2, got {num_bins}.")
        if epsilon <= 0:
            raise DriftDetectorError(f"epsilon must be positive, got {epsilon}.")
        if stable_threshold < 0 or drift_threshold <= stable_threshold:
            raise DriftDetectorError(
                f"Invalid thresholds: require 0 <= stable_threshold ({stable_threshold}) "
                f"< drift_threshold ({drift_threshold})."
            )

        self.feature_types: dict[str, FeatureType] = (
            dict(feature_types) if feature_types is not None else dict(DEFAULT_FEATURE_TYPES)
        )
        self.num_bins = num_bins
        self.epsilon = epsilon
        self.stable_threshold = stable_threshold
        self.drift_threshold = drift_threshold

        # Fitted reference configuration (locked after fit())
        self._is_fitted: bool = False
        self._reference_bins: dict[str, np.ndarray] = {}
        self._reference_distributions: dict[str, np.ndarray] = {}
        self._reference_sample_sizes: dict[str, int] = {}
        self._reference_continuous_samples: dict[str, np.ndarray] = {}
        self._uninformative_features: set[str] = set()

    @property
    def is_fitted(self) -> bool:
        """Indicates whether reference boundaries have been fitted and locked."""
        return self._is_fitted

    def fit(self, reference_df: pd.DataFrame) -> "FeatureDriftDetector":
        """Fit and lock reference distribution bin edges using historical training data only.

        Args:
            reference_df: Reference partition DataFrame (e.g. Days 1–60 historical data).

        Returns:
            Fitted FeatureDriftDetector instance.

        Raises:
            DriftDetectorError: If reference_df is empty or not a DataFrame.
        """
        if not isinstance(reference_df, pd.DataFrame):
            raise DriftDetectorError(
                f"Expected pandas DataFrame for reference, got {type(reference_df).__name__}."
            )
        if reference_df.empty:
            raise DriftDetectorError("Reference DataFrame is empty; cannot fit drift detector.")

        self._reference_bins.clear()
        self._reference_distributions.clear()
        self._reference_sample_sizes.clear()
        self._reference_continuous_samples.clear()
        self._uninformative_features.clear()

        for feat_name, feat_type in self.feature_types.items():
            if feat_type == FeatureType.EXCLUDED_CATEGORICAL_ID:
                continue

            if feat_name not in reference_df.columns:
                raise DriftDetectorError(
                    f"Required feature '{feat_name}' missing from reference DataFrame columns: "
                    f"{list(reference_df.columns)}."
                )

            ref_series = reference_df[feat_name].dropna()
            sample_size = len(ref_series)
            self._reference_sample_sizes[feat_name] = sample_size

            if sample_size == 0:
                self._uninformative_features.add(feat_name)
                continue

            if feat_type == FeatureType.CONTINUOUS:
                self._fit_continuous_feature(feat_name, ref_series)
            elif feat_type == FeatureType.BINARY:
                self._fit_binary_feature(feat_name, ref_series)

        self._is_fitted = True
        return self

    def _fit_continuous_feature(self, feat_name: str, ref_series: pd.Series) -> None:
        """Compute and lock quantile boundaries for a continuous measurement."""
        # Check constant/degenerate distribution
        if ref_series.nunique() <= 1:
            self._uninformative_features.add(feat_name)
            return

        if ref_series.nunique() == 2:
            # When continuous series has exactly two distinct values in reference,
            # split at their midpoint to guarantee 2 non-degenerate bins [-inf, midpoint)
            # and [midpoint, +inf], preventing collapse to a single bin [-inf, +inf].
            vals = np.sort(ref_series.unique()).astype(float)
            midpoint = float((vals[0] + vals[1]) / 2.0)
            unique_edges = np.array([-np.inf, midpoint, np.inf], dtype=float)
        else:
            # Compute quantiles on reference data only
            quantiles = np.linspace(0, 1, self.num_bins + 1)
            raw_edges = np.quantile(ref_series, quantiles)

            # Deduplicate repeated boundaries (e.g. discount ties at 1.0)
            unique_edges = np.unique(raw_edges).astype(float)

            if len(unique_edges) < 2:
                self._uninformative_features.add(feat_name)
                return

            if len(unique_edges) == 2:
                # Deduplication collapsed to min and max only; split at midpoint
                midpoint = float((unique_edges[0] + unique_edges[1]) / 2.0)
                unique_edges = np.array([-np.inf, midpoint, np.inf], dtype=float)
            else:
                # Expand outer edges to (-inf, +inf) so all future observations fall into bins
                unique_edges[0] = -np.inf
                unique_edges[-1] = np.inf

        # Calculate reference expected proportions across locked bins
        counts, _ = np.histogram(ref_series, bins=unique_edges)
        total_counts = len(ref_series)
        expected_props = counts / total_counts if total_counts > 0 else np.zeros_like(counts)

        self._reference_bins[feat_name] = unique_edges
        self._reference_distributions[feat_name] = expected_props
        self._reference_continuous_samples[feat_name] = np.asarray(ref_series.values, dtype=float)

    def _fit_binary_feature(self, feat_name: str, ref_series: pd.Series) -> None:
        """Fit discrete probability vector for a binary flag feature."""
        unique_vals = set(ref_series.unique())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            raise DriftDetectorError(
                f"Binary feature '{feat_name}' contains non-binary values in reference: {unique_vals}."
            )

        p0 = float((ref_series == 0).mean())
        p1 = float((ref_series == 1).mean())

        # If reference feature is strictly 100% 0 or 100% 1, it cannot provide a two-class signal
        if p0 == 1.0 or p1 == 1.0:
            self._uninformative_features.add(feat_name)
            return

        self._reference_distributions[feat_name] = np.array([p0, p1], dtype=float)

    def evaluate_batch(
        self,
        batch_df: pd.DataFrame,
        batch_id: Optional[int] = None,
    ) -> BatchDriftReport:
        """Evaluate an incoming batch slice against fixed, locked reference distributions.

        Guarantees that reference distributions and bin boundaries are never mutated.

        Args:
            batch_df: Incoming chronological batch slice DataFrame.
            batch_id: Optional batch index identifier (e.g. 1 or 2).

        Returns:
            BatchDriftReport containing feature-level results and maximum monitored-feature PSI.

        Raises:
            DriftDetectorError: If detector is not fitted, batch_df is empty or not a DataFrame.
        """
        if not self._is_fitted:
            raise DriftDetectorError("Drift detector has not been fitted. Call fit() before evaluate_batch().")

        if not isinstance(batch_df, pd.DataFrame):
            raise DriftDetectorError(
                f"Expected pandas DataFrame for evaluation, got {type(batch_df).__name__}."
            )
        if batch_df.empty:
            raise DriftDetectorError("Evaluation batch DataFrame is empty; cannot evaluate drift.")

        feature_results: dict[str, FeatureDriftResult] = {}
        monitored_psis: list[float] = []
        monitored_count = 0
        excluded_count = 0
        uninformative_count = 0
        error_count = 0

        for feat_name, feat_type in self.feature_types.items():
            # 1. Categorical Identifiers (Explicitly Excluded)
            if feat_type == FeatureType.EXCLUDED_CATEGORICAL_ID:
                excluded_count += 1
                feature_results[feat_name] = FeatureDriftResult(
                    feature_name=feat_name,
                    feature_type=feat_type,
                    psi=None,
                    status=DriftStatus.EXCLUDED,
                    message="Discrete integer identifier; excluded from continuous/binary drift monitoring.",
                    is_monitored=False,
                )
                continue

            # 2. Missing Feature Check
            if feat_name not in batch_df.columns:
                error_count += 1
                feature_results[feat_name] = FeatureDriftResult(
                    feature_name=feat_name,
                    feature_type=feat_type,
                    psi=None,
                    status=DriftStatus.ERROR,
                    message=f"Required feature '{feat_name}' missing from evaluation batch DataFrame.",
                    is_monitored=False,
                )
                continue

            # 3. Uninformative in Reference Check
            if feat_name in self._uninformative_features:
                uninformative_count += 1
                feature_results[feat_name] = FeatureDriftResult(
                    feature_name=feat_name,
                    feature_type=feat_type,
                    psi=None,
                    status=DriftStatus.UNINFORMATIVE,
                    message="Feature was constant or uninformative in reference data; cannot produce reliable PSI.",
                    is_monitored=False,
                    sample_size_ref=self._reference_sample_sizes.get(feat_name),
                    sample_size_actual=len(batch_df[feat_name].dropna()),
                )
                continue

            batch_series = batch_df[feat_name].dropna()
            sample_size_actual = len(batch_series)

            if sample_size_actual == 0:
                error_count += 1
                feature_results[feat_name] = FeatureDriftResult(
                    feature_name=feat_name,
                    feature_type=feat_type,
                    psi=None,
                    status=DriftStatus.ERROR,
                    message="Evaluation batch contains 0 non-null observations for this feature.",
                    is_monitored=True,
                    sample_size_ref=self._reference_sample_sizes.get(feat_name),
                    sample_size_actual=0,
                )
                continue

            # 4. Continuous Feature Evaluation
            if feat_type == FeatureType.CONTINUOUS:
                res = self._evaluate_continuous_feature(
                    feat_name=feat_name,
                    batch_series=batch_series,
                    sample_size_actual=sample_size_actual,
                )
                feature_results[feat_name] = res
                if res.status == DriftStatus.ERROR:
                    error_count += 1
                elif res.psi is not None:
                    monitored_count += 1
                    monitored_psis.append(res.psi)

            # 5. Binary Feature Evaluation
            elif feat_type == FeatureType.BINARY:
                res = self._evaluate_binary_feature(
                    feat_name=feat_name,
                    batch_series=batch_series,
                    sample_size_actual=sample_size_actual,
                )
                feature_results[feat_name] = res
                if res.status == DriftStatus.ERROR:
                    error_count += 1
                elif res.psi is not None:
                    monitored_count += 1
                    monitored_psis.append(res.psi)

        # Batch-level aggregation labeled strictly as maximum monitored-feature PSI
        if monitored_psis:
            max_psi = float(max(monitored_psis))
            if max_psi >= self.drift_threshold:
                overall_status = DriftStatus.DRIFT_DETECTED
                is_drift_detected = True
            elif max_psi >= self.stable_threshold:
                overall_status = DriftStatus.MODERATE
                is_drift_detected = False
            else:
                overall_status = DriftStatus.STABLE
                is_drift_detected = False
        else:
            max_psi = None
            is_drift_detected = False
            if error_count > 0:
                overall_status = DriftStatus.ERROR
            elif uninformative_count > 0:
                overall_status = DriftStatus.UNINFORMATIVE
            else:
                overall_status = DriftStatus.ERROR

        notes_parts = [
            f"Provisional thresholds: stable < {self.stable_threshold}, "
            f"moderate in [{self.stable_threshold}, {self.drift_threshold}), "
            f"drift_detected >= {self.drift_threshold}. Starting hypotheses subject to empirical validation."
        ]
        if error_count > 0:
            notes_parts.append(f"Warning: {error_count} feature(s) encountered evaluation errors.")
        if uninformative_count > 0:
            notes_parts.append(f"{uninformative_count} feature(s) were uninformative in reference baseline.")
        notes = " ".join(notes_parts)

        return BatchDriftReport(
            batch_id=batch_id,
            max_monitored_feature_psi=max_psi,
            overall_status=overall_status,
            monitored_feature_count=monitored_count,
            excluded_feature_count=excluded_count,
            uninformative_feature_count=uninformative_count,
            feature_results=feature_results,
            stable_threshold=self.stable_threshold,
            drift_threshold=self.drift_threshold,
            is_drift_detected=is_drift_detected,
            evaluation_notes=notes,
            error_feature_count=error_count,
        )

    def _evaluate_continuous_feature(
        self,
        feat_name: str,
        batch_series: pd.Series,
        sample_size_actual: int,
    ) -> FeatureDriftResult:
        """Evaluate continuous feature using locked reference quantile edges."""
        # Safe read-only access to locked edges
        locked_edges = self._reference_bins[feat_name]
        expected_props = self._reference_distributions[feat_name]

        counts, _ = np.histogram(batch_series, bins=locked_edges)
        actual_props = counts / sample_size_actual

        psi = calculate_psi(expected_props, actual_props, epsilon=self.epsilon)
        status = self._resolve_status(psi)

        # KS two-sample test (applied to continuous 'discount' feature only)
        ks_stat: Optional[float] = None
        ks_p: Optional[float] = None
        if feat_name == "discount" and feat_name in self._reference_continuous_samples:
            try:
                ref_samples = self._reference_continuous_samples[feat_name]
                batch_samples = np.asarray(batch_series.values, dtype=float)
                if np.all(np.isfinite(batch_samples)) and np.all(np.isfinite(ref_samples)):
                    ks_stat, ks_p = calculate_ks(ref_samples, batch_samples)
            except Exception:
                ks_stat, ks_p = None, None

        if ks_stat is not None and ks_p is not None:
            msg = (
                f"PSI: {psi:.4f} across {len(locked_edges) - 1} locked quantile bins (status: {status.value}). "
                f"KS test: D={ks_stat:.4f}, p={ks_p:.4f}."
            )
        else:
            msg = f"PSI: {psi:.4f} across {len(locked_edges) - 1} locked quantile bins (status: {status.value})."

        return FeatureDriftResult(
            feature_name=feat_name,
            feature_type=FeatureType.CONTINUOUS,
            psi=psi,
            status=status,
            message=msg,
            is_monitored=True,
            bin_edges=list(locked_edges),
            expected_distribution=list(expected_props),
            actual_distribution=list(actual_props),
            sample_size_ref=self._reference_sample_sizes.get(feat_name),
            sample_size_actual=sample_size_actual,
            ks_statistic=ks_stat,
            ks_p_value=ks_p,
        )

    def _evaluate_binary_feature(
        self,
        feat_name: str,
        batch_series: pd.Series,
        sample_size_actual: int,
    ) -> FeatureDriftResult:
        """Evaluate binary feature using discrete 2-bin probability distribution."""
        unique_vals = set(batch_series.unique())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            return FeatureDriftResult(
                feature_name=feat_name,
                feature_type=FeatureType.BINARY,
                psi=None,
                status=DriftStatus.ERROR,
                message=f"Binary feature contains non-binary values in evaluation batch: {unique_vals}.",
                is_monitored=True,
                sample_size_ref=self._reference_sample_sizes.get(feat_name),
                sample_size_actual=sample_size_actual,
            )

        expected_props = self._reference_distributions[feat_name]
        p0 = float((batch_series == 0).mean())
        p1 = float((batch_series == 1).mean())
        actual_props = np.array([p0, p1], dtype=float)

        psi = calculate_psi(expected_props, actual_props, epsilon=self.epsilon)
        status = self._resolve_status(psi)
        msg = f"PSI: {psi:.4f} on discrete binary distribution [0, 1] (status: {status.value})."

        return FeatureDriftResult(
            feature_name=feat_name,
            feature_type=FeatureType.BINARY,
            psi=psi,
            status=status,
            message=msg,
            is_monitored=True,
            bin_edges=[0.0, 1.0],
            expected_distribution=list(expected_props),
            actual_distribution=list(actual_props),
            sample_size_ref=self._reference_sample_sizes.get(feat_name),
            sample_size_actual=sample_size_actual,
        )

    def _resolve_status(self, psi: float) -> DriftStatus:
        """Map calculated PSI to provisional status category."""
        if psi >= self.drift_threshold:
            return DriftStatus.DRIFT_DETECTED
        elif psi >= self.stable_threshold:
            return DriftStatus.MODERATE
        return DriftStatus.STABLE
