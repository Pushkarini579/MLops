"""Unit test suite for Cost Profiler (Iteration 1 - Person B).

Verifies wall-clock timing, process RSS memory monitoring, transient peak capture,
thread cleanup, exception propagation, and serialization.
"""

from pathlib import Path
import sys
import mmap
import time
import pytest

# Ensure repository root is on sys.path for test discovery
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cost_engine.profiler import (
    ProfileResult,
    profile_callable,
    profile_execution,
)


def test_short_operation_timing() -> None:
    """Fast operation must report positive duration with sub-millisecond precision."""
    with profile_execution() as prof:
        total = sum(i * i for i in range(10_000))
    assert total > 0
    assert isinstance(prof.duration_seconds, float)
    assert prof.duration_seconds > 0.0
    assert prof.duration_seconds < 1.0


def test_longer_operation_timing() -> None:
    """Operation with known duration must fall within expected bounds."""
    target_sleep = 0.05  # 50 ms
    with profile_execution() as prof:
        time.sleep(target_sleep)

    # Allow generous tolerance for OS timer scheduling jitter
    assert prof.duration_seconds >= 0.045
    assert prof.duration_seconds <= 0.30


def test_memory_values_and_units() -> None:
    """Baseline and peak memory must be positive and follow peak >= baseline."""
    with profile_execution() as prof:
        time.sleep(0.01)

    assert prof.baseline_ram_mb > 0.0
    assert prof.peak_ram_mb >= prof.baseline_ram_mb
    assert prof.additional_ram_mb >= 0.0
    assert prof.additional_ram_mb == pytest.approx(
        max(0.0, prof.peak_ram_mb - prof.baseline_ram_mb), rel=1e-5
    )


def test_controlled_memory_allocation() -> None:
    """Sustained memory allocation must be observed by the background sampler."""
    allocation_mb = 25
    bytes_to_allocate = allocation_mb * 1024 * 1024

    with profile_execution(sampling_interval_seconds=0.005) as prof:
        # A Python bytearray can reuse heap pages already resident from earlier
        # tests, correctly adding zero RSS. A fresh anonymous mapping tests RSS
        # growth rather than Python allocator behavior, even in a warmed process.
        with mmap.mmap(-1, bytes_to_allocate) as buf:
            for i in range(0, bytes_to_allocate, 4096):
                buf[i] = 1
            # Hold committed pages across several sampling cycles.
            time.sleep(0.03)
            _ = len(buf)

    assert prof.peak_ram_mb >= prof.baseline_ram_mb
    # Additional memory should be recorded
    assert prof.additional_ram_mb > 0.0
    assert prof.peak_ram_mb > prof.baseline_ram_mb


def test_exception_propagation_and_sampler_cleanup() -> None:
    """Exceptions raised in profiled block must propagate and sampler thread must terminate."""
    profiler_ref = None
    with pytest.raises(ZeroDivisionError, match="division by zero"):
        with profile_execution() as prof:
            profiler_ref = prof
            time.sleep(0.01)
            _ = 1 / 0

    # Ensure background sampling thread was cleanly joined
    assert profiler_ref is not None
    assert profiler_ref._sampler_thread is not None
    assert not profiler_ref._sampler_thread.is_alive()

    # Result metrics up to failure point must still be accessible
    assert profiler_ref.result.duration_seconds > 0.0
    assert profiler_ref.result.baseline_ram_mb > 0.0
    assert profiler_ref.result.peak_ram_mb >= profiler_ref.result.baseline_ram_mb


def test_callable_wrapper() -> None:
    """profile_callable must return function output and ProfileResult."""
    def sample_func(a: int, b: int) -> int:
        time.sleep(0.02)
        return a + b

    result, prof = profile_callable(sample_func, 10, 20)
    assert result == 30
    assert isinstance(prof, ProfileResult)
    assert prof.duration_seconds >= 0.015
    assert prof.baseline_ram_mb > 0.0
    assert prof.peak_ram_mb >= prof.baseline_ram_mb


def test_profile_result_immutability_and_serialization() -> None:
    """ProfileResult must be immutable and serialize to dictionary matching schema."""
    with profile_execution() as prof:
        pass

    res = prof.result
    # Test immutability
    with pytest.raises((AttributeError, TypeError)):
        res.duration_seconds = 999.0  # type: ignore

    # Test serialization
    data = res.to_dict()
    assert set(data.keys()) == {
        "duration_seconds",
        "baseline_ram_mb",
        "peak_ram_mb",
        "additional_ram_mb",
    }
    for val in data.values():
        assert isinstance(val, float)


def test_accessing_result_before_completion_raises() -> None:
    """Accessing .result before context manager exits must raise RuntimeError."""
    prof = profile_execution()
    with pytest.raises(RuntimeError, match="Profiler has not completed execution yet"):
        _ = prof.result
