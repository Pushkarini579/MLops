"""Explicit admission/resource bounds for local Random Forest training.

These limits bound admitted data and estimator complexity; they are not an OS
memory quota or a hard wall-clock timeout. Use a managed job worker for those.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from filelock import FileLock, Timeout
from src.data_engine.contracts import MAX_CSV_BYTES, MAX_DATA_ROWS


@dataclass(frozen=True)
class TrainingLimits:
    max_rows: int = MAX_DATA_ROWS
    max_features: int = 64
    max_dataframe_bytes: int = 64 * 1024 * 1024
    max_csv_bytes: int = MAX_CSV_BYTES
    max_estimators: int = 200
    max_jobs: int = 2
    max_depth: int = 20
    max_leaf_nodes: int = 1024

    def to_dict(self):
        return asdict(self)


TRAINING_LIMITS = TrainingLimits()
# One fit/evaluation/publication at a time per checkout, including direct callers
# and separate API processes with different registry paths in this installation.
TRAINING_LOCK_PATH = Path(__file__).resolve().parents[2] / "models_store" / ".training.lock"


class TrainingResourceError(ValueError):
    pass


class TrainingCapacityError(RuntimeError):
    pass


def resolve_training_jobs(n_jobs):
    if n_jobs is None:
        return 1
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
        raise TrainingResourceError("n_jobs must be None, -1, or a positive bounded integer.")
    if n_jobs == -1:
        return TRAINING_LIMITS.max_jobs
    if not 1 <= n_jobs <= TRAINING_LIMITS.max_jobs:
        raise TrainingResourceError(f"n_jobs exceeds bounded range 1..{TRAINING_LIMITS.max_jobs}.")
    return n_jobs


def validate_training_budget(df, features, n_estimators, n_jobs):
    limits = TRAINING_LIMITS
    if len(df) > limits.max_rows:
        raise TrainingResourceError(f"Training row limit exceeded ({limits.max_rows}).")
    if len(features) > limits.max_features:
        raise TrainingResourceError(f"Training feature limit exceeded ({limits.max_features}).")
    if int(df.memory_usage(index=True, deep=True).sum()) > limits.max_dataframe_bytes:
        raise TrainingResourceError(f"Training DataFrame byte limit exceeded ({limits.max_dataframe_bytes}).")
    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or not 1 <= n_estimators <= limits.max_estimators:
        raise TrainingResourceError(f"n_estimators must be an integer in 1..{limits.max_estimators}.")
    return resolve_training_jobs(n_jobs)


@contextmanager
def training_slot():
    TRAINING_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(TRAINING_LOCK_PATH, timeout=0)
    try:
        lock.acquire()
    except Timeout as exc:
        raise TrainingCapacityError("Training capacity is busy; retry after the active training completes.") from exc
    try:
        yield
    finally:
        lock.release()
