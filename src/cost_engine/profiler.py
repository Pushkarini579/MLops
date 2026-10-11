"""SmartRetrain Cost Engine: Profiler Module (Iteration 1 - Person B).

Measures computational cost of operations using empirical execution profiling:
- High-resolution wall-clock duration via time.perf_counter()
- Process Resident Set Size (RSS) memory profiling via psutil
- Background polling thread for transient peak memory detection

Design Principles & Constraints:
- Units: Duration is measured in seconds (float). Memory is measured in binary
  megabytes (1 MB = 1,048,576 bytes = 1024^2 bytes).
- Separation of Concerns: Measures strictly physical runtime and RAM. Monetary
  cost models (e.g. cloud price proxies) are strictly deferred to Iteration 6.
- Robustness: Always cleans up background threads and re-raises exceptions.
- Sampling Limitation: Sampling at periodic intervals (default 5 ms) catches
  sustained allocations (such as model training or batch array operations),
  but cannot guarantee detection of ultra-brief transient spikes (< 5 ms).
"""

from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Callable, Optional
import psutil

BYTES_PER_MB = 1024 * 1024  # Binary megabyte (MiB = 1,048,576 bytes)


@dataclass(frozen=True)
class ProfileResult:
    """Structured telemetry for an execution profile.

    Attributes:
        duration_seconds: Elapsed wall-clock time in seconds.
        baseline_ram_mb: Process RSS memory at the start of profiling in MB.
        peak_ram_mb: Maximum observed process RSS memory during execution in MB.
        additional_ram_mb: Peak memory minus baseline memory in MB (floor at 0.0).
    """
    duration_seconds: float
    baseline_ram_mb: float
    peak_ram_mb: float
    additional_ram_mb: float

    def to_dict(self) -> dict[str, float]:
        """Return standardized metric dictionary for logging and metric reporting."""
        return {
            "duration_seconds": self.duration_seconds,
            "baseline_ram_mb": self.baseline_ram_mb,
            "peak_ram_mb": self.peak_ram_mb,
            "additional_ram_mb": self.additional_ram_mb,
        }


class _ExecutionProfiler:
    """Context manager implementation for execution profiling.

    Tracks wall-clock duration and process RSS memory with a background sampler.
    """

    def __init__(self, sampling_interval_seconds: float = 0.005) -> None:
        self.sampling_interval = sampling_interval_seconds
        self.process = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._sampler_thread: Optional[threading.Thread] = None
        self._start_time: float = 0.0
        self._baseline_rss_bytes: int = 0
        self._peak_rss_bytes: int = 0
        self._result: Optional[ProfileResult] = None

    def _sample_memory(self) -> None:
        """Background worker periodically sampling process RSS."""
        while not self._stop_event.is_set():
            try:
                current_rss = self.process.memory_info().rss
                if current_rss > self._peak_rss_bytes:
                    self._peak_rss_bytes = current_rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            self._stop_event.wait(self.sampling_interval)

    def __enter__(self) -> "_ExecutionProfiler":
        self._baseline_rss_bytes = self.process.memory_info().rss
        self._peak_rss_bytes = self._baseline_rss_bytes
        self._stop_event.clear()
        self._sampler_thread = threading.Thread(
            target=self._sample_memory,
            name="profiler-memory-sampler",
            daemon=True,
        )
        self._sampler_thread.start()
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        elapsed = time.perf_counter() - self._start_time
        self._stop_event.set()
        if self._sampler_thread is not None and self._sampler_thread.is_alive():
            self._sampler_thread.join(timeout=1.0)

        # Final check of RSS at termination
        try:
            final_rss = self.process.memory_info().rss
            if final_rss > self._peak_rss_bytes:
                self._peak_rss_bytes = final_rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        baseline_mb = self._baseline_rss_bytes / BYTES_PER_MB
        peak_mb = self._peak_rss_bytes / BYTES_PER_MB
        additional_mb = max(0.0, peak_mb - baseline_mb)

        self._result = ProfileResult(
            duration_seconds=elapsed,
            baseline_ram_mb=baseline_mb,
            peak_ram_mb=peak_mb,
            additional_ram_mb=additional_mb,
        )

        # Always re-raise any exception raised inside the block
        return False

    @property
    def result(self) -> ProfileResult:
        """Access the final ProfileResult after context exit."""
        if self._result is None:
            raise RuntimeError("Profiler has not completed execution yet.")
        return self._result

    @property
    def duration_seconds(self) -> float:
        return self.result.duration_seconds

    @property
    def baseline_ram_mb(self) -> float:
        return self.result.baseline_ram_mb

    @property
    def peak_ram_mb(self) -> float:
        return self.result.peak_ram_mb

    @property
    def additional_ram_mb(self) -> float:
        return self.result.additional_ram_mb

    def to_dict(self) -> dict[str, float]:
        return self.result.to_dict()


def profile_execution(sampling_interval_seconds: float = 0.005) -> _ExecutionProfiler:
    """Context manager to measure wall-clock duration and process RSS memory.

    Usage:
        with profile_execution() as prof:
            model.fit(X, y)
        print(prof.duration_seconds, prof.peak_ram_mb)

    Args:
        sampling_interval_seconds: Polling interval for transient peak detection (default 5ms).

    Returns:
        _ExecutionProfiler context manager providing `.result` and metric properties upon exit.
    """
    return _ExecutionProfiler(sampling_interval_seconds=sampling_interval_seconds)


def profile_callable(
    func: Callable[..., Any],
    *args: Any,
    sampling_interval_seconds: float = 0.005,
    **kwargs: Any,
) -> tuple[Any, ProfileResult]:
    """Execute and profile a callable without duplicating profiling logic.

    Usage:
        result, profile_data = profile_callable(model.fit, X, y)

    Returns:
        Tuple of (function_return_value, ProfileResult).
    """
    with profile_execution(sampling_interval_seconds=sampling_interval_seconds) as prof:
        return_value = func(*args, **kwargs)
    return return_value, prof.result
