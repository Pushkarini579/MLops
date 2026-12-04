"""SmartRetrain Cost Engine: Cloud Compute Pricing Proxy Module (Iteration 6 - Stage 6A).

Converts measured or estimated training runtimes (wall-clock seconds) into transparent,
estimated cloud compute proxy costs using an explicit reference hourly rate assumption:
- Default Reference Instance: AWS c5.xlarge ($0.170 / hour)
- Formula: Cost Proxy ($) = (T_est / 3600.0) * hourly_rate_usd
- Runtime Scaling Model: T_est(N) = max(0, a * N * log2(N) + b)

Design Principles & Scientific Integrity:
- Strict Separation: Physical runtime (measured via profiler.py) is kept explicitly
  separate from cloud price-rate assumptions.
- Proxy Honesty: Monetary figures are always labeled as estimated cloud proxies,
  never actual cloud invoices.
- Graceful Degradation: Missing, negative, or non-finite runtime parameters return
  an explicit "Estimate Unavailable" state with strictly JSON-safe fields (no NaN/Inf).
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Optional
import numpy as np

from src.cost_engine.profiler import ProfileResult


DEFAULT_INSTANCE_TYPE: str = "AWS c5.xlarge"
DEFAULT_HOURLY_RATE_USD: float = 0.170
SECONDS_PER_HOUR: float = 3600.0
ESTIMATED_PROXY_LABEL: str = "Estimated Proxy"
ESTIMATE_UNAVAILABLE_LABEL: str = "Estimate Unavailable"


class PricingProxyError(ValueError):
    """Raised when pricing assumptions or runtime scaling calibration inputs are invalid."""
    pass


def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding booleans)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def format_proxy_cost_usd(cost_usd: Optional[float]) -> str:
    """Format an estimated USD proxy cost for human-readable display.

    Uses 4 decimal places for standard small costs (>= $0.0001) and 6 decimal places
    for sub-hundredth-cent non-zero costs so non-zero estimates are never rounded
    misleadingly to $0.0000.
    """
    if not _is_valid_number(cost_usd) or float(cost_usd) < 0.0:
        return ESTIMATE_UNAVAILABLE_LABEL
    val = float(cost_usd)
    if val == 0.0:
        return "$0.0000"
    if val < 0.0001:
        return f"${val:.6f}"
    return f"${val:.4f}"


@dataclass(frozen=True)
class PricingAssumption:
    """Explicit cloud pricing rate assumption separated from physical runtime measurements.

    Attributes:
        instance_type: Reference cloud compute instance identifier (default: AWS c5.xlarge).
        hourly_rate_usd: Assumed on-demand hourly price in USD (default: 0.170).
        currency: Currency code (always USD).
        is_proxy: Explicitly flags that monetary values are estimated proxies, not invoices.
        disclaimer: Human-readable transparency note for audit logs and dashboards.
    """
    instance_type: str = DEFAULT_INSTANCE_TYPE
    hourly_rate_usd: float = DEFAULT_HOURLY_RATE_USD
    currency: str = "USD"
    is_proxy: bool = True
    disclaimer: str = (
        "Estimated cloud compute proxy derived from local runtime and reference hourly rate "
        "assumption; not an actual cloud provider invoice."
    )

    def __post_init__(self) -> None:
        if not isinstance(self.instance_type, str) or not self.instance_type.strip():
            raise PricingProxyError("instance_type must be a non-empty string.")
        if not _is_valid_number(self.hourly_rate_usd) or float(self.hourly_rate_usd) <= 0.0:
            raise PricingProxyError(
                f"hourly_rate_usd must be a positive finite number, got {self.hourly_rate_usd}."
            )
        object.__setattr__(self, "hourly_rate_usd", float(self.hourly_rate_usd))

    def to_dict(self) -> dict[str, Any]:
        """Convert pricing assumption to a JSON-serializable dictionary."""
        return {
            "instance_type": self.instance_type,
            "hourly_rate_usd": round(self.hourly_rate_usd, 6),
            "currency": self.currency,
            "is_proxy": self.is_proxy,
            "disclaimer": self.disclaimer,
        }


@dataclass(frozen=True)
class RuntimeScalingModel:
    """Empirically fitted O(N log N) runtime scaling estimator for model retraining.

    Models expected wall-clock training seconds as:
        T_est(N) = max(0.0, slope_a * (N * log2(N)) + intercept_b)

    Attributes:
        slope_a: Fitted linear slope on N * log2(N).
        intercept_b: Fitted baseline overhead intercept in seconds.
        r_squared: Coefficient of determination on calibration points, if defined.
        mae_seconds: Mean absolute error in seconds across calibration points.
        calibrated_sample_sizes: Row counts used to fit the scaling curve.
        calibrated_runtimes_seconds: Measured wall-clock runtimes at calibration row counts.
        formula: Human-readable formula description.
    """
    slope_a: float
    intercept_b: float
    r_squared: Optional[float] = None
    mae_seconds: Optional[float] = None
    calibrated_sample_sizes: tuple[int, ...] = ()
    calibrated_runtimes_seconds: tuple[float, ...] = ()
    formula: str = "T_est(N) = max(0, a * N * log2(N) + b)"

    def __post_init__(self) -> None:
        if not _is_valid_number(self.slope_a):
            raise PricingProxyError(f"slope_a must be finite, got {self.slope_a}.")
        if not _is_valid_number(self.intercept_b):
            raise PricingProxyError(f"intercept_b must be finite, got {self.intercept_b}.")
        if self.r_squared is not None and not _is_valid_number(self.r_squared):
            raise PricingProxyError(f"r_squared must be finite or None, got {self.r_squared}.")
        if self.mae_seconds is not None and (not _is_valid_number(self.mae_seconds) or float(self.mae_seconds) < 0.0):
            raise PricingProxyError(f"mae_seconds must be non-negative finite or None, got {self.mae_seconds}.")
        object.__setattr__(self, "slope_a", float(self.slope_a))
        object.__setattr__(self, "intercept_b", float(self.intercept_b))
        if not isinstance(self.calibrated_sample_sizes, tuple):
            object.__setattr__(self, "calibrated_sample_sizes", tuple(int(n) for n in self.calibrated_sample_sizes))
        if not isinstance(self.calibrated_runtimes_seconds, tuple):
            object.__setattr__(self, "calibrated_runtimes_seconds", tuple(float(t) for t in self.calibrated_runtimes_seconds))

    def predict_seconds(self, row_count: int) -> float:
        """Predict wall-clock training seconds for a given sample row count N >= 2."""
        if not isinstance(row_count, int) or isinstance(row_count, bool) or row_count < 2:
            raise PricingProxyError(f"row_count must be an integer >= 2, got {row_count}.")
        n_log_n = float(row_count) * math.log2(float(row_count))
        return max(0.0, self.slope_a * n_log_n + self.intercept_b)

    def to_dict(self) -> dict[str, Any]:
        """Convert scaling model parameters to a JSON-serializable dictionary."""
        return {
            "formula": self.formula,
            "slope_a": round(self.slope_a, 10),
            "intercept_b": round(self.intercept_b, 6),
            "r_squared": round(float(self.r_squared), 6) if self.r_squared is not None else None,
            "mae_seconds": round(float(self.mae_seconds), 6) if self.mae_seconds is not None else None,
            "calibrated_sample_sizes": list(self.calibrated_sample_sizes),
            "calibrated_runtimes_seconds": [round(float(t), 4) for t in self.calibrated_runtimes_seconds],
        }


@dataclass(frozen=True)
class ComputeCostEstimate:
    """Immutable cloud compute proxy cost estimate with full provenance metadata.

    Attributes:
        available: True if a valid proxy estimate could be computed.
        status_label: "Estimated Proxy" when available, or "Estimate Unavailable".
        estimated_runtime_seconds: Wall-clock runtime input/estimate in seconds, or None.
        estimated_cost_usd: Proxy dollar cost in USD, or None when unavailable.
        formatted_cost: Human-readable formatted USD string or "Estimate Unavailable".
        source: Provenance of runtime ("measured_profile", "scaling_estimate",
            "manual_runtime", or "unavailable").
        assumption: PricingAssumption recording instance type, rate, and proxy disclaimer.
        reason: Optional explanation when estimate is unavailable or noteworthy.
    """
    available: bool
    status_label: str
    estimated_runtime_seconds: Optional[float]
    estimated_cost_usd: Optional[float]
    formatted_cost: str
    source: str
    assumption: PricingAssumption
    reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize estimate to a strictly JSON-safe dictionary (zero NaN/Inf)."""
        return {
            "available": self.available,
            "status_label": self.status_label,
            "is_proxy": self.assumption.is_proxy,
            "estimated_runtime_seconds": (
                round(float(self.estimated_runtime_seconds), 4)
                if self.estimated_runtime_seconds is not None
                else None
            ),
            "estimated_cost_usd": (
                round(float(self.estimated_cost_usd), 6)
                if self.estimated_cost_usd is not None
                else None
            ),
            "formatted_cost": self.formatted_cost,
            "source": self.source,
            "assumption": self.assumption.to_dict(),
            "reason": self.reason,
        }


def estimate_proxy_cost(
    runtime_seconds: Optional[float],
    hourly_rate_usd: Optional[float] = DEFAULT_HOURLY_RATE_USD,
    instance_type: str = DEFAULT_INSTANCE_TYPE,
    source: str = "manual_runtime",
) -> ComputeCostEstimate:
    """Compute estimated cloud proxy cost from wall-clock training seconds.

    Formula:
        proxy_cost_usd = (runtime_seconds / 3600.0) * hourly_rate_usd

    Missing, negative, or non-finite runtime parameters degrade gracefully to
    "Estimate Unavailable" without raising. Missing hourly_rate_usd (None) also
    returns "Estimate Unavailable". Invalid numeric rate values (<= 0 or non-finite)
    raise PricingProxyError.

    Args:
        runtime_seconds: Measured or estimated wall-clock seconds, or None.
        hourly_rate_usd: Reference hourly price rate in USD (default: 0.170), or None.
        instance_type: Reference cloud instance label (default: "AWS c5.xlarge").
        source: Provenance label for the runtime value.

    Returns:
        Immutable ComputeCostEstimate with separated physical runtime and rate metadata.

    Raises:
        PricingProxyError: If hourly_rate_usd is explicitly provided but invalid (<= 0 or non-finite)
            or if instance_type is empty.
    """
    if hourly_rate_usd is None:
        default_assumption = PricingAssumption(
            instance_type=instance_type,
            hourly_rate_usd=DEFAULT_HOURLY_RATE_USD,
        )
        return ComputeCostEstimate(
            available=False,
            status_label=ESTIMATE_UNAVAILABLE_LABEL,
            estimated_runtime_seconds=None,
            estimated_cost_usd=None,
            formatted_cost=ESTIMATE_UNAVAILABLE_LABEL,
            source="unavailable",
            assumption=default_assumption,
            reason="Pricing hourly rate assumption is missing.",
        )

    assumption = PricingAssumption(
        instance_type=instance_type,
        hourly_rate_usd=hourly_rate_usd,
    )

    if runtime_seconds is None:
        return ComputeCostEstimate(
            available=False,
            status_label=ESTIMATE_UNAVAILABLE_LABEL,
            estimated_runtime_seconds=None,
            estimated_cost_usd=None,
            formatted_cost=ESTIMATE_UNAVAILABLE_LABEL,
            source="unavailable",
            assumption=assumption,
            reason="Runtime seconds not provided.",
        )

    if not _is_valid_number(runtime_seconds) or float(runtime_seconds) < 0.0:
        return ComputeCostEstimate(
            available=False,
            status_label=ESTIMATE_UNAVAILABLE_LABEL,
            estimated_runtime_seconds=None,
            estimated_cost_usd=None,
            formatted_cost=ESTIMATE_UNAVAILABLE_LABEL,
            source="unavailable",
            assumption=assumption,
            reason=f"Invalid runtime_seconds ({runtime_seconds}); must be a non-negative finite number.",
        )

    clean_seconds = float(runtime_seconds)
    proxy_cost = (clean_seconds / SECONDS_PER_HOUR) * assumption.hourly_rate_usd

    return ComputeCostEstimate(
        available=True,
        status_label=ESTIMATED_PROXY_LABEL,
        estimated_runtime_seconds=clean_seconds,
        estimated_cost_usd=proxy_cost,
        formatted_cost=format_proxy_cost_usd(proxy_cost),
        source=source,
        assumption=assumption,
        reason=None,
    )


def estimate_cost_from_profile(
    profile: Optional[ProfileResult],
    hourly_rate_usd: Optional[float] = DEFAULT_HOURLY_RATE_USD,
    instance_type: str = DEFAULT_INSTANCE_TYPE,
) -> ComputeCostEstimate:
    """Estimate cloud compute proxy cost directly from a ProfileResult."""
    if profile is None:
        return estimate_proxy_cost(
            runtime_seconds=None,
            hourly_rate_usd=hourly_rate_usd,
            instance_type=instance_type,
            source="unavailable",
        )
    return estimate_proxy_cost(
        runtime_seconds=profile.duration_seconds,
        hourly_rate_usd=hourly_rate_usd,
        instance_type=instance_type,
        source="measured_profile",
    )


def fit_runtime_scaling_model(
    sample_sizes: Sequence[int],
    runtimes_seconds: Sequence[float],
) -> RuntimeScalingModel:
    """Fit an O(N log N) linear least-squares runtime scaling model from benchmark data.

    Fits T(N) = a * (N * log2(N)) + b across paired (sample_size, measured_seconds).

    Args:
        sample_sizes: Sequence of training row counts (each integer >= 2, at least 2 distinct values).
        runtimes_seconds: Matching sequence of non-negative finite wall-clock runtimes in seconds.

    Returns:
        Fitted RuntimeScalingModel with slope_a, intercept_b, r_squared, and mae_seconds.

    Raises:
        PricingProxyError: If inputs have mismatched lengths, fewer than 2 distinct sizes,
            or invalid/non-finite numeric values.
    """
    if len(sample_sizes) != len(runtimes_seconds):
        raise PricingProxyError(
            f"sample_sizes ({len(sample_sizes)}) and runtimes_seconds ({len(runtimes_seconds)}) "
            f"must have identical lengths."
        )
    if len(sample_sizes) < 2:
        raise PricingProxyError("At least 2 calibration observations are required to fit scaling model.")

    clean_n: list[int] = []
    clean_t: list[float] = []
    for n, t in zip(sample_sizes, runtimes_seconds):
        if not isinstance(n, int) or isinstance(n, bool) or n < 2:
            raise PricingProxyError(f"Each sample size must be an integer >= 2, got {n}.")
        if not _is_valid_number(t) or float(t) < 0.0:
            raise PricingProxyError(f"Each runtime must be a non-negative finite number, got {t}.")
        clean_n.append(n)
        clean_t.append(float(t))

    if len(set(clean_n)) < 2:
        raise PricingProxyError("At least 2 distinct sample sizes are required to fit scaling slope.")

    n_arr = np.asarray(clean_n, dtype=float)
    x_arr = n_arr * np.log2(n_arr)
    y_arr = np.asarray(clean_t, dtype=float)

    design = np.column_stack([x_arr, np.ones_like(x_arr)])
    coeffs, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
    slope_a = float(coeffs[0])
    intercept_b = float(coeffs[1])

    preds = np.maximum(0.0, slope_a * x_arr + intercept_b)
    mae = float(np.mean(np.abs(y_arr - preds)))
    ss_res = float(np.sum((y_arr - preds) ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else None

    return RuntimeScalingModel(
        slope_a=slope_a,
        intercept_b=intercept_b,
        r_squared=r_squared,
        mae_seconds=mae,
        calibrated_sample_sizes=tuple(clean_n),
        calibrated_runtimes_seconds=tuple(clean_t),
    )


def estimate_runtime_for_rows(
    row_count: Optional[int],
    scaling_model: Optional[RuntimeScalingModel],
) -> Optional[float]:
    """Predict expected retraining runtime in seconds for row_count, or None if unavailable."""
    if scaling_model is None or row_count is None:
        return None
    if not isinstance(row_count, int) or isinstance(row_count, bool) or row_count < 2:
        return None
    return scaling_model.predict_seconds(row_count)


def estimate_cost_for_rows(
    row_count: Optional[int],
    scaling_model: Optional[RuntimeScalingModel],
    hourly_rate_usd: Optional[float] = DEFAULT_HOURLY_RATE_USD,
    instance_type: str = DEFAULT_INSTANCE_TYPE,
) -> ComputeCostEstimate:
    """Estimate cloud compute proxy cost from row_count via a fitted RuntimeScalingModel."""
    est_seconds = estimate_runtime_for_rows(row_count=row_count, scaling_model=scaling_model)
    if est_seconds is None:
        return estimate_proxy_cost(
            runtime_seconds=None,
            hourly_rate_usd=hourly_rate_usd,
            instance_type=instance_type,
            source="unavailable",
        )
    return estimate_proxy_cost(
        runtime_seconds=est_seconds,
        hourly_rate_usd=hourly_rate_usd,
        instance_type=instance_type,
        source="scaling_estimate",
    )
