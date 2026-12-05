"""Small durable execution journal; batch prediction caches remain process-local.

One journal per registry. JSON replacements and a file lock make state transitions
atomic on a shared local filesystem. This is not a distributed task queue.
"""

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from filelock import FileLock, Timeout

from src.model_engine.registry import _atomic_write_json


class GovernanceConflict(ValueError):
    """An operation conflicts with a run, execution, or dataset identity."""


def fingerprint(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


class ExecutionJournal:
    def __init__(self, path):
        self.path = Path(path).resolve()

    @contextmanager
    def _transaction(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.path) + ".lock", timeout=30):
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if data.get("schema_version") != 1:
                    raise GovernanceConflict("Unsupported execution journal schema.")
            else:
                run = uuid4().hex
                data = {"schema_version": 1, "active_run": run,
                        "runs": {run: {"dataset_sha256": None}}, "executions": {}}
            original = deepcopy(data) if self.path.exists() else None
            yield data
            if data != original:
                _atomic_write_json(self.path, data)

    def current_run(self, dataset_sha256=None):
        with self._transaction() as data:
            run = data["active_run"]
            stored = data["runs"][run]["dataset_sha256"]
            if dataset_sha256 is not None:
                if stored is not None and stored != dataset_sha256:
                    raise GovernanceConflict("Dataset changed within this simulation run; reset before continuing.")
                data["runs"][run]["dataset_sha256"] = dataset_sha256
            return run

    def reset_run(self):
        with self._transaction() as data:
            run = uuid4().hex
            data["active_run"] = run
            data["runs"][run] = {"dataset_sha256": None}
            return run

    @contextmanager
    def execution_lock(self, key):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(self.path) + f".{key}.lock", timeout=0):
                yield
        except Timeout as exc:
            raise GovernanceConflict("This training execution is already running.") from exc

    def get(self, key):
        with self._transaction() as data:
            return data["executions"].get(key)

    def successful_batches(self, run):
        with self._transaction() as data:
            return {job["batch_id"]: job for job in data["executions"].values()
                    if job["run_id"] == run and job["status"] == "SUCCEEDED"}

    def list_executions(self, run):
        with self._transaction() as data:
            fields = ("execution_id", "run_id", "batch_id", "status", "attempts", "started_at", "completed_at")
            return [{field: job.get(field) for field in fields}
                    for job in data["executions"].values() if job["run_id"] == run]

    def reserve(self, key, run, batch_id, context, retry_failed=False):
        with self._transaction() as data:
            if data["active_run"] != run:
                raise GovernanceConflict("Simulation was reset; start a request in the new run.")
            old = data["executions"].get(key)
            if old is not None:
                if old["status"] == "SUCCEEDED":
                    return old
                if old["status"] == "RUNNING":
                    raise GovernanceConflict("Execution is RUNNING; recover interrupted work explicitly before retrying.")
                if not retry_failed:
                    raise GovernanceConflict("Previous training failed; retry_failed=true is required to retry.")
            for other_key, job in data["executions"].items():
                if (other_key != key and job["run_id"] == run and job["batch_id"] == batch_id
                        and job["status"] in ("RUNNING", "SUCCEEDED")):
                    raise GovernanceConflict("This batch already has running or completed training; use a later batch.")
            history = list(old.get("attempt_history", [])) if old else []
            if old:
                history.append({field: old.get(field) for field in (
                    "attempts", "status", "context", "started_at", "completed_at", "error")})
            job = {"execution_id": key, "run_id": run, "batch_id": batch_id,
                   "status": "RUNNING", "attempts": old["attempts"] + 1 if old else 1,
                   "context": context, "started_at": _now(), "evaluations": {},
                   "attempt_history": history}
            data["executions"][key] = job
            return job

    def succeed(self, key, training):
        with self._transaction() as data:
            job = data["executions"][key]
            if job["status"] != "RUNNING":
                raise GovernanceConflict("Only RUNNING training can succeed.")
            job.update(status="SUCCEEDED", completed_at=_now(), training=training)

    def fail(self, key, error):
        with self._transaction() as data:
            job = data["executions"].get(key)
            # A gate failure must never erase completed fitting or reset its cost/cooldown.
            if job is not None and job["status"] == "RUNNING":
                job.update(status="FAILED", completed_at=_now(), error=str(error))

    def save_evaluation(self, key, config_key, payload):
        with self._transaction() as data:
            job = data["executions"][key]
            if job["status"] != "SUCCEEDED":
                raise GovernanceConflict("Candidate training is not complete.")
            job["evaluations"][config_key] = payload

    def recover_interrupted(self, key, reason):
        """Operator-only recovery: a live execution lock prevents abandoning a running job."""
        if not reason:
            raise GovernanceConflict("An operator recovery reason is required.")
        with self.execution_lock(key):
            with self._transaction() as data:
                job = data["executions"][key]
                if job["status"] != "RUNNING":
                    raise GovernanceConflict("Only interrupted RUNNING executions can be recovered.")
                job.update(status="FAILED", completed_at=_now(), error=f"Operator recovery: {reason}")
