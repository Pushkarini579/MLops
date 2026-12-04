"""Automated unit tests for SmartRetrain Cloud Compute Pricing Proxy (Iteration 6 - Stage 6A)."""

import json
import math
import pytest

from src.cost_engine.pricing_proxy import (
    DEFAULT_HOURLY_RATE_USD,
    DEFAULT_INSTANCE_TYPE,
    ESTIMATED_PROXY_LABEL,
    ESTIMATE_UNAVAILABLE_LABEL,
    SECONDS_PER_HOUR,
    ComputeCostEstimate,
    PricingAssumption,
    PricingProxyError,
    RuntimeScalingModel,
    estimate_cost_for_rows,
    estimate_cost_from_profile,
    estimate_proxy_cost,
    estimate_runtime_for_rows,
    fit_runtime_scaling_model,
    format_proxy_cost_usd,
)
from src.cost_engine.profiler import ProfileResult


class TestPricingAssumption:
    def test_defaults_and_proxy_metadata(self):
        assumption = PricingAssumption()
        assert assumption.instance_type == DEFAULT_INSTANCE_TYPE
        assert assumption.hourly_rate_usd == pytest.approx(0.170)
        assert assumption.currency == "USD"
        assert assumption.is_proxy is True
        assert "proxy" in assumption.disclaimer.lower()
        assert "invoice" in assumption.disclaimer.lower()

        serialized = assumption.to_dict()
        assert serialized["is_proxy"] is True
        assert serialized["hourly_rate_usd"] == pytest.approx(0.170)

    @pytest.mark.parametrize("bad_rate", [0.0, -0.17, float("nan"), float("inf"), float("-inf"), True])
    def test_invalid_hourly_rate_raises(self, bad_rate):
        with pytest.raises(PricingProxyError):
            PricingAssumption(hourly_rate_usd=bad_rate)

    @pytest.mark.parametrize("bad_instance", ["", "   "])
    def test_empty_instance_type_raises(self, bad_instance):
        with pytest.raises(PricingProxyError):
            PricingAssumption(instance_type=bad_instance)


class TestEstimateProxyCost:
    def test_exact_analytical_values(self):
        # 1 hour at $0.170/hr -> $0.1700
        est_1h = estimate_proxy_cost(3600.0)
        assert est_1h.available is True
        assert est_1h.status_label == ESTIMATED_PROXY_LABEL
        assert est_1h.estimated_runtime_seconds == pytest.approx(3600.0)
        assert est_1h.estimated_cost_usd == pytest.approx(0.170)
        assert est_1h.formatted_cost == "$0.1700"
        assert est_1h.assumption.is_proxy is True

        # 30 seconds at $0.170/hr -> 30/3600 * 0.170 = 0.001416666...
        est_30s = estimate_proxy_cost(30.0)
        assert est_30s.available is True
        assert est_30s.estimated_cost_usd == pytest.approx((30.0 / SECONDS_PER_HOUR) * DEFAULT_HOURLY_RATE_USD)
        assert est_30s.formatted_cost == "$0.0014"

        # 0 seconds -> $0.0000
        est_0s = estimate_proxy_cost(0.0)
        assert est_0s.available is True
        assert est_0s.estimated_cost_usd == pytest.approx(0.0)
        assert est_0s.formatted_cost == "$0.0000"

    def test_small_non_zero_cost_preserves_precision(self):
        # 1.0 second at $0.170/hr -> $0.000047222...
        est = estimate_proxy_cost(1.0)
        assert est.available is True
        assert est.formatted_cost == "$0.000047"
        assert format_proxy_cost_usd(est.estimated_cost_usd) == "$0.000047"

    def test_custom_hourly_rate_and_instance(self):
        est = estimate_proxy_cost(1800.0, hourly_rate_usd=0.50, instance_type="AWS m5.2xlarge")
        assert est.available is True
        assert est.estimated_cost_usd == pytest.approx(0.25)
        assert est.assumption.instance_type == "AWS m5.2xlarge"
        assert est.assumption.hourly_rate_usd == pytest.approx(0.50)

    @pytest.mark.parametrize(
        "invalid_runtime",
        [None, -1.0, -0.001, float("nan"), float("inf"), float("-inf"), True, "10.0"],
    )
    def test_missing_or_invalid_runtime_returns_unavailable(self, invalid_runtime):
        est = estimate_proxy_cost(invalid_runtime)
        assert isinstance(est, ComputeCostEstimate)
        assert est.available is False
        assert est.status_label == ESTIMATE_UNAVAILABLE_LABEL
        assert est.estimated_runtime_seconds is None
        assert est.estimated_cost_usd is None
        assert est.formatted_cost == ESTIMATE_UNAVAILABLE_LABEL
        assert est.source == "unavailable"
        assert est.reason is not None

        # Must serialize cleanly to strict JSON (allow_nan=False)
        payload = json.dumps(est.to_dict(), allow_nan=False)
        assert ESTIMATE_UNAVAILABLE_LABEL in payload

    def test_missing_hourly_rate_returns_unavailable(self):
        est = estimate_proxy_cost(10.0, hourly_rate_usd=None)
        assert est.available is False
        assert est.status_label == ESTIMATE_UNAVAILABLE_LABEL
        assert est.estimated_cost_usd is None

    def test_invalid_numeric_hourly_rate_raises(self):
        with pytest.raises(PricingProxyError):
            estimate_proxy_cost(10.0, hourly_rate_usd=-0.5)

    def test_estimate_cost_from_profile_integration(self):
        prof = ProfileResult(
            duration_seconds=12.5,
            baseline_ram_mb=150.0,
            peak_ram_mb=210.0,
            additional_ram_mb=60.0,
        )
        est = estimate_cost_from_profile(prof)
        assert est.available is True
        assert est.source == "measured_profile"
        assert est.estimated_runtime_seconds == pytest.approx(12.5)
        assert est.estimated_cost_usd == pytest.approx((12.5 / 3600.0) * 0.170)

        est_none = estimate_cost_from_profile(None)
        assert est_none.available is False
        assert est_none.status_label == ESTIMATE_UNAVAILABLE_LABEL


class TestRuntimeScalingModel:
    def test_fit_recovers_exact_n_log_n_coefficients(self):
        sizes = [1_000, 5_000, 10_000, 20_000]
        true_a = 1.2e-5
        true_b = 0.08
        runtimes = [true_a * (n * math.log2(n)) + true_b for n in sizes]

        model = fit_runtime_scaling_model(sizes, runtimes)
        assert isinstance(model, RuntimeScalingModel)
        assert model.slope_a == pytest.approx(true_a, rel=1e-6)
        assert model.intercept_b == pytest.approx(true_b, rel=1e-6)
        assert model.r_squared == pytest.approx(1.0, abs=1e-9)
        assert model.mae_seconds == pytest.approx(0.0, abs=1e-9)

        # Extrapolate to 33,300 rows
        expected_33k = true_a * (33_300 * math.log2(33_300)) + true_b
        assert model.predict_seconds(33_300) == pytest.approx(expected_33k, rel=1e-6)
        assert estimate_runtime_for_rows(33_300, model) == pytest.approx(expected_33k, rel=1e-6)

        # End-to-end cost estimate from rows
        cost_est = estimate_cost_for_rows(33_300, model)
        assert cost_est.available is True
        assert cost_est.source == "scaling_estimate"
        assert cost_est.estimated_cost_usd == pytest.approx((expected_33k / 3600.0) * 0.170, rel=1e-6)

        # Strict JSON serialization
        serialized = json.dumps(model.to_dict(), allow_nan=False)
        assert "slope_a" in serialized

    def test_negative_prediction_floored_at_zero(self):
        model = RuntimeScalingModel(slope_a=1e-7, intercept_b=-5.0)
        assert model.predict_seconds(100) == 0.0

    def test_unavailable_row_estimation_degrades_gracefully(self):
        model = RuntimeScalingModel(slope_a=1e-5, intercept_b=0.1)
        assert estimate_runtime_for_rows(None, model) is None
        assert estimate_runtime_for_rows(1000, None) is None
        assert estimate_runtime_for_rows(1, model) is None
        assert estimate_runtime_for_rows(-10, model) is None

        est = estimate_cost_for_rows(None, model)
        assert est.available is False
        assert est.status_label == ESTIMATE_UNAVAILABLE_LABEL

    def test_fit_validation_errors(self):
        with pytest.raises(PricingProxyError):
            fit_runtime_scaling_model([1000], [0.2])
        with pytest.raises(PricingProxyError):
            fit_runtime_scaling_model([1000, 2000], [0.2])
        with pytest.raises(PricingProxyError):
            fit_runtime_scaling_model([1000, 1000], [0.2, 0.3])
        with pytest.raises(PricingProxyError):
            fit_runtime_scaling_model([1, 1000], [0.1, 0.2])
        with pytest.raises(PricingProxyError):
            fit_runtime_scaling_model([1000, 2000], [0.1, -0.2])
        with pytest.raises(PricingProxyError):
            fit_runtime_scaling_model([1000, 2000], [0.1, float("nan")])
