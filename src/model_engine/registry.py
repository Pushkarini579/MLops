"""SmartRetrain Model Engine: Persistent Model Registry & Instant Rollback (Iteration 8).

Provides safe, atomic model lifecycle governance:
- Persistent JSON registry (`models_store/registry.json`) tracking model versions,
  artifact paths, SHA-256 digests, training timestamps, validation metrics, and active
  champion pointer across application restarts.
- Strict Quality Gate Promotion Guard: Unvalidated or REJECTED candidates cannot be
  registered or promoted as the active champion.
- Artifact Preservation: Promotion and rollback NEVER delete prior `.joblib` binaries.
- Instant Rollback (`rollback_model()`): Atomically reverts the active champion pointer
  to the previous known-good (or specified) version, verifies artifact deserialization
  integrity, and reports exact deserialization latency (ms) and recovery time (ms).
- Post-Deployment Health Check: Flags critical post-deployment degradation (`F1 < 0.50`
  default) and supports automated rollback recovery.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from functools import wraps
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Optional

from filelock import FileLock

from src.model_engine.artifacts import (
    ArtifactIntegrityError, persist_snapshot, read_model_artifact,
)
from src.model_engine.quality_gate import QualityGateResult
from src.model_engine.trainer import (
    DEFAULT_MODEL_PATH,
    ModelEngineError,
)


DEFAULT_REGISTRY_PATH: str = "models_store/registry.json"
DEFAULT_CRITICAL_F1_FLOOR: float = 0.50


class RegistryError(ModelEngineError, ValueError):
    """Raised when registry operations violate safety invariants or persistence contracts."""
    pass


class ModelVersionStatus(str, Enum):
    """Lifecycle status for a registered model version."""
    ACTIVE_CHAMPION = "active_champion"
    ARCHIVED = "archived"
    ROLLED_BACK = "rolled_back"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Publish complete JSON using a unique same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _locked_mutation(method):
    """Serialize registry read/verify/update cycles across threads and processes."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.registry_path) + ".lock", timeout=30):
            return method(self, *args, **kwargs)
    return wrapped


@dataclass(frozen=True)
class ModelVersionRecord:
    """Immutable lineage metadata record for a persisted model version."""
    version_id: str
    artifact_path: str
    sha256: str
    created_at: str
    status: ModelVersionStatus
    metrics: dict[str, Optional[float]]
    parent_version: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "artifact_path": self.artifact_path,
            "sha256": self.sha256,
            "created_at": self.created_at,
            "status": self.status.value,
            "metrics": dict(self.metrics),
            "parent_version": self.parent_version,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelVersionRecord":
        return cls(
            version_id=str(data["version_id"]),
            artifact_path=str(data["artifact_path"]),
            sha256=str(data["sha256"]),
            created_at=str(data["created_at"]),
            status=ModelVersionStatus(data["status"]),
            metrics=dict(data.get("metrics", {})),
            parent_version=data.get("parent_version"),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class RollbackResult:
    """Audit record returned after an instant rollback operation."""
    previous_version: str
    restored_version: str
    restored_artifact_path: str
    deserialization_latency_ms: float
    rollback_recovery_ms: float
    reason: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_version": self.previous_version,
            "restored_version": self.restored_version,
            "restored_artifact_path": self.restored_artifact_path,
            "deserialization_latency_ms": round(self.deserialization_latency_ms, 3),
            "rollback_recovery_ms": round(self.rollback_recovery_ms, 3),
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class PostDeploymentHealthResult:
    """Result of a post-deployment health check on the active model version."""
    active_version: str
    observed_f1: float
    critical_f1_floor: float
    is_healthy: bool
    alert_triggered: bool
    rollback_recommended: bool
    auto_rollback_executed: bool
    message: str
    rollback_result: Optional[RollbackResult] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version,
            "observed_f1": round(float(self.observed_f1), 4),
            "critical_f1_floor": round(float(self.critical_f1_floor), 4),
            "is_healthy": self.is_healthy,
            "alert_triggered": self.alert_triggered,
            "rollback_recommended": self.rollback_recommended,
            "auto_rollback_executed": self.auto_rollback_executed,
            "message": self.message,
            "rollback_result": self.rollback_result.to_dict() if self.rollback_result is not None else None,
        }


class ModelRegistry:
    """Persistent, atomic JSON model registry managing champion lineage and rollback."""

    def __init__(self, registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> None:
        self.registry_path = Path(registry_path).resolve()

    def _load_raw(self) -> dict[str, Any]:
        if not self.registry_path.is_file():
            return {
                "schema_version": 1,
                "active_version": None,
                "previous_active_version": None,
                "updated_at": None,
                "versions": [],
                "audit_log": [],
            }
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise RegistryError(f"Failed to parse model registry at {self.registry_path}: {e}") from e
        if not isinstance(data, dict) or "versions" not in data:
            raise RegistryError(f"Corrupted registry format at {self.registry_path}: missing 'versions'.")
        return data

    def _save_raw(self, data: dict[str, Any]) -> None:
        data["updated_at"] = _utc_now_iso()
        _atomic_write_json(self.registry_path, data)

    @_locked_mutation
    def ensure_baseline_registered(
        self,
        baseline_artifact_path: str | Path = DEFAULT_MODEL_PATH,
        baseline_metrics: Optional[dict[str, Optional[float]]] = None,
    ) -> ModelVersionRecord:
        """Ensure Champion v1 is registered in the persistent registry if registry is empty."""
        data = self._load_raw()
        if data["versions"]:
            active_id = data.get("active_version")
            for entry in data["versions"]:
                if entry["version_id"] == active_id:
                    return ModelVersionRecord.from_dict(entry)
            return ModelVersionRecord.from_dict(data["versions"][0])

        artifact = Path(baseline_artifact_path)
        if not artifact.is_file():
            raise RegistryError(
                f"Cannot initialize registry: baseline model artifact not found at '{artifact}'."
            )

        try:
            _, sha, payload = read_model_artifact(artifact)
            artifact, _ = persist_snapshot(payload, self.registry_path.parent / "artifacts")
        except ArtifactIntegrityError as exc:
            raise RegistryError(str(exc)) from exc
        now = _utc_now_iso()
        metrics = baseline_metrics if baseline_metrics is not None else {
            "f1": 0.6921,
            "precision": 0.6679,
            "recall": 0.7182,
        }
        v1 = ModelVersionRecord(
            version_id="v1",
            artifact_path=str(artifact).replace("\\", "/"),
            sha256=sha,
            created_at=now,
            status=ModelVersionStatus.ACTIVE_CHAMPION,
            metrics=metrics,
            parent_version=None,
            notes="Initial chronological baseline champion model (Days 1-60 reference window).",
        )
        data["active_version"] = "v1"
        data["previous_active_version"] = None
        data["versions"] = [v1.to_dict()]
        data["audit_log"].append({
            "timestamp": now,
            "event": "REGISTER_BASELINE",
            "version_id": "v1",
            "detail": f"Registered initial Champion v1 from {v1.artifact_path}.",
        })
        self._save_raw(data)
        return v1

    @_locked_mutation
    def migrate_legacy_artifacts(self) -> int:
        """Freeze legacy mutable paths only when their original SHA-256 still matches.

        Explicit rollout operation: never bless overwritten legacy bytes by replacing
        recorded hashes. No registry JSON is changed if any source fails verification.
        """
        data = self._load_raw()
        migrated = 0
        directory = self.registry_path.parent / "artifacts"
        for entry in data["versions"]:
            expected_path = directory / f"{entry['sha256']}.joblib"
            if Path(entry["artifact_path"]).resolve() == expected_path.resolve():
                continue
            try:
                _, _, payload = read_model_artifact(entry["artifact_path"], entry["sha256"])
                frozen_path, _ = persist_snapshot(payload, directory)
            except ArtifactIntegrityError as exc:
                raise RegistryError(str(exc)) from exc
            entry["artifact_path"] = str(frozen_path)
            migrated += 1
        if migrated:
            data["audit_log"].append({
                "timestamp": _utc_now_iso(), "event": "FREEZE_LEGACY_ARTIFACTS",
                "detail": f"Migrated {migrated} verified artifacts to content-addressed storage.",
            })
            self._save_raw(data)
        return migrated

    def get_active_version(self) -> Optional[ModelVersionRecord]:
        """Return the currently active ModelVersionRecord, or None if registry is empty."""
        data = self._load_raw()
        active_id = data.get("active_version")
        if active_id is None:
            return None
        for entry in data["versions"]:
            if entry["version_id"] == active_id:
                return ModelVersionRecord.from_dict(entry)
        raise RegistryError(
            f"Registry integrity error: active_version '{active_id}' not found in versions list."
        )

    def list_versions(self) -> list[ModelVersionRecord]:
        """Return all registered model versions in registration order."""
        data = self._load_raw()
        return [ModelVersionRecord.from_dict(v) for v in data["versions"]]

    def get_snapshot(self) -> dict[str, Any]:
        """Return full JSON-serializable registry status, lineage table, and audit log."""
        data = self._load_raw()
        active_id = data.get("active_version")
        active_record = None
        for v in data["versions"]:
            if v["version_id"] == active_id:
                active_record = v
                break
        can_rollback = (
            active_id is not None
            and len(data["versions"]) >= 2
            and any(v["version_id"] != active_id for v in data["versions"])
        )
        return {
            "registry_path": str(self.registry_path).replace("\\", "/"),
            "active_version": active_id,
            "previous_active_version": data.get("previous_active_version"),
            "active_record": active_record,
            "version_count": len(data["versions"]),
            "can_rollback": can_rollback,
            "updated_at": data.get("updated_at"),
            "versions": list(data["versions"]),
            "audit_log": list(data.get("audit_log", [])),
        }

    def load_active_model(self) -> tuple[Any, ModelVersionRecord, float]:
        """Load the active model artifact from disk and measure deserialization latency in ms."""
        active = self.get_active_version()
        if active is None:
            raise RegistryError("Cannot load active model: registry has no active version.")
        artifact = Path(active.artifact_path)
        if not artifact.is_file():
            raise RegistryError(
                f"Active model '{active.version_id}' artifact missing on disk at '{artifact}'."
            )
        t0 = time.perf_counter()
        try:
            model, _, _ = read_model_artifact(artifact, active.sha256)
        except ArtifactIntegrityError as exc:
            raise RegistryError(str(exc)) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return model, active, latency_ms

    @_locked_mutation
    def promote_validated_candidate(
        self,
        gate_result: QualityGateResult,
        candidate_artifact_path: Optional[str | Path] = None,
        notes: Optional[str] = None,
    ) -> ModelVersionRecord:
        """Register a Quality-Gate-PROMOTED candidate as the next version and activate it.

        Enforces strict governance:
        - Rejects unvalidated or REJECTED candidates (raises RegistryError).
        - Verifies candidate `.joblib` exists and deserializes cleanly before updating pointer.
        - Preserves all prior model binaries on disk (never deletes previous versions).
        """
        if gate_result is None or not isinstance(gate_result, QualityGateResult):
            raise RegistryError("A valid QualityGateResult is required to promote a candidate.")
        if not gate_result.is_promoted:
            raise RegistryError(
                f"Cannot promote unvalidated/rejected candidate: quality gate verdict is "
                f"'{gate_result.decision.value}' ({gate_result.reason_key.value})."
            )

        resolved_cand = candidate_artifact_path or gate_result.candidate_path
        if not resolved_cand:
            raise RegistryError("Candidate artifact path is required for registry promotion.")
        cand_path = Path(resolved_cand)
        if not cand_path.is_file():
            raise RegistryError(f"Candidate artifact file not found on disk at '{cand_path}'.")

        # Legacy/unbound verdicts are not promotable. Hash the exact bytes we load.
        if not all((gate_result.candidate_sha256, gate_result.champion_sha256,
                    gate_result.champion_version, gate_result.evaluation_id)):
            raise RegistryError("Quality gate is not artifact-bound; re-evaluate the candidate before promotion.")
        data = self._load_raw()
        prev_active_id = data.get("active_version")
        active = next((v for v in data["versions"] if v["version_id"] == prev_active_id), None)
        if active is None:
            raise RegistryError("Cannot promote without a registered active champion.")
        if (
            gate_result.champion_sha256 != active["sha256"]
            or gate_result.champion_version != prev_active_id
        ):
            raise RegistryError("Champion changed since evaluation; re-evaluate the candidate.")
        try:
            read_model_artifact(active["artifact_path"], active["sha256"])
            _, candidate_sha, payload = read_model_artifact(cand_path, gate_result.candidate_sha256)
            # A verdict cannot be replayed into multiple model versions, even after rollback.
            if any(v.get("promotion_id") == gate_result.evaluation_id for v in data["versions"]):
                raise RegistryError("This quality-gate evaluation has already been promoted.")
            cand_path, _ = persist_snapshot(payload, self.registry_path.parent / "artifacts")
        except ArtifactIntegrityError as exc:
            raise RegistryError(str(exc)) from exc

        # Archive current active champion without deleting its binary
        for entry in data["versions"]:
            if entry["version_id"] == prev_active_id:
                entry["status"] = ModelVersionStatus.ARCHIVED.value

        next_num = len(data["versions"]) + 1
        existing_ids = {v["version_id"] for v in data["versions"]}
        while f"v{next_num}" in existing_ids:
            next_num += 1
        new_version_id = f"v{next_num}"

        now = _utc_now_iso()
        new_record = ModelVersionRecord(
            version_id=new_version_id,
            artifact_path=str(cand_path).replace("\\", "/"),
            sha256=candidate_sha,
            created_at=now,
            status=ModelVersionStatus.ACTIVE_CHAMPION,
            metrics={
                "f1": round(float(gate_result.candidate_metrics.f1), 4),
                "precision": round(float(gate_result.candidate_metrics.precision), 4),
                "recall": round(float(gate_result.candidate_metrics.recall), 4),
                "f1_delta_vs_champion": round(float(gate_result.f1_delta), 4),
            },
            parent_version=prev_active_id,
            notes=notes or gate_result.reason,
        )

        version_entry = new_record.to_dict()
        version_entry["promotion_id"] = gate_result.evaluation_id
        data["versions"].append(version_entry)
        data["previous_active_version"] = prev_active_id
        data["active_version"] = new_version_id
        data["audit_log"].append({
            "timestamp": now,
            "event": "PROMOTE_CANDIDATE",
            "version_id": new_version_id,
            "previous_version": prev_active_id,
            "detail": f"Promoted validated candidate as {new_version_id} (F1={gate_result.candidate_metrics.f1:.4f}, delta={gate_result.f1_delta:+.4f}).",
        })
        self._save_raw(data)
        return new_record

    @_locked_mutation
    def rollback_model(
        self,
        target_version: Optional[str] = None,
        reason: str = "Manual one-click rollback to prior known-good champion.",
    ) -> RollbackResult:
        """Atomically revert active champion pointer to the prior known-good (or target) version.

        Verifies target artifact exists and deserializes cleanly before updating `registry.json`.
        Never deletes the rolled-back model binary so forensic inspection remains possible.
        """
        t_start = time.perf_counter()
        data = self._load_raw()
        current_active_id = data.get("active_version")
        if not current_active_id or len(data["versions"]) < 2:
            raise RegistryError(
                "Rollback unavailable: at least 2 registered model versions are required."
            )

        versions_by_id = {v["version_id"]: v for v in data["versions"]}

        # Resolve rollback target: explicit target -> previous_active_version -> parent_version -> latest prior
        resolved_target = target_version
        if resolved_target is None:
            prev_ptr = data.get("previous_active_version")
            if prev_ptr and prev_ptr != current_active_id and prev_ptr in versions_by_id:
                resolved_target = prev_ptr
            else:
                curr_rec = versions_by_id.get(current_active_id, {})
                parent_id = curr_rec.get("parent_version")
                if parent_id and parent_id != current_active_id and parent_id in versions_by_id:
                    resolved_target = parent_id
                else:
                    prior_candidates = [
                        v["version_id"] for v in data["versions"] if v["version_id"] != current_active_id
                    ]
                    if not prior_candidates:
                        raise RegistryError("No prior model version available for rollback.")
                    resolved_target = prior_candidates[-1]

        if resolved_target == current_active_id:
            raise RegistryError(f"Target version '{resolved_target}' is already the active champion.")
        if resolved_target not in versions_by_id:
            raise RegistryError(f"Target rollback version '{resolved_target}' not found in registry.")

        target_entry = versions_by_id[resolved_target]
        target_artifact = Path(target_entry["artifact_path"])
        if not target_artifact.is_file():
            raise RegistryError(
                f"Cannot rollback to '{resolved_target}': artifact binary missing at '{target_artifact}'."
            )

        # Verify target binary deserializes cleanly and time deserialization latency
        t_deser_start = time.perf_counter()
        try:
            read_model_artifact(target_artifact, target_entry["sha256"])
        except Exception as e:
            raise RegistryError(
                f"Cannot rollback to '{resolved_target}': artifact deserialization failed: {e}"
            ) from e
        deser_ms = (time.perf_counter() - t_deser_start) * 1000.0

        # Atomically switch statuses & pointer without deleting any model files
        for entry in data["versions"]:
            if entry["version_id"] == current_active_id:
                entry["status"] = ModelVersionStatus.ROLLED_BACK.value
            elif entry["version_id"] == resolved_target:
                entry["status"] = ModelVersionStatus.ACTIVE_CHAMPION.value

        now = _utc_now_iso()
        data["previous_active_version"] = current_active_id
        data["active_version"] = resolved_target
        recovery_ms = (time.perf_counter() - t_start) * 1000.0
        data["audit_log"].append({
            "timestamp": now,
            "event": "ROLLBACK",
            "version_id": resolved_target,
            "previous_version": current_active_id,
            "deserialization_latency_ms": round(deser_ms, 3),
            "rollback_recovery_ms": round(recovery_ms, 3),
            "detail": reason,
        })
        self._save_raw(data)

        return RollbackResult(
            previous_version=current_active_id,
            restored_version=resolved_target,
            restored_artifact_path=str(target_artifact).replace("\\", "/"),
            deserialization_latency_ms=deser_ms,
            rollback_recovery_ms=recovery_ms,
            reason=reason,
            timestamp=now,
        )

    def check_post_deployment_health(
        self,
        observed_f1: float,
        critical_f1_floor: float = DEFAULT_CRITICAL_F1_FLOOR,
        auto_rollback: bool = False,
    ) -> PostDeploymentHealthResult:
        """Evaluate post-deployment batch F1 against critical failure floor (default F1 < 0.50).

        If critical degradation is detected (`observed_f1 < critical_f1_floor`), raises a health
        alert recommending rollback; when `auto_rollback=True` and a prior version exists,
        immediately invokes `rollback_model()`.
        """
        if (
            isinstance(observed_f1, bool)
            or not isinstance(observed_f1, (int, float))
            or not math.isfinite(float(observed_f1))
            or float(observed_f1) < 0.0
            or float(observed_f1) > 1.0
        ):
            raise RegistryError(f"observed_f1 must be a finite number in [0.0, 1.0], got {observed_f1}.")
        if (
            isinstance(critical_f1_floor, bool)
            or not isinstance(critical_f1_floor, (int, float))
            or not math.isfinite(float(critical_f1_floor))
            or float(critical_f1_floor) < 0.0
            or float(critical_f1_floor) > 1.0
        ):
            raise RegistryError(
                f"critical_f1_floor must be a finite number in [0.0, 1.0], got {critical_f1_floor}."
            )

        active = self.get_active_version()
        if active is None:
            raise RegistryError("Cannot run post-deployment health check: no active model registered.")

        f1_val = float(observed_f1)
        floor_val = float(critical_f1_floor)
        is_healthy = f1_val >= floor_val

        if is_healthy:
            return PostDeploymentHealthResult(
                active_version=active.version_id,
                observed_f1=f1_val,
                critical_f1_floor=floor_val,
                is_healthy=True,
                alert_triggered=False,
                rollback_recommended=False,
                auto_rollback_executed=False,
                message=(
                    f"Post-deployment health check PASSED for {active.version_id}: "
                    f"observed F1={f1_val:.4f} >= critical floor ({floor_val:.2f})."
                ),
            )

        snapshot = self.get_snapshot()
        can_rb = bool(snapshot["can_rollback"])
        rb_res: Optional[RollbackResult] = None
        executed = False

        if auto_rollback and can_rb:
            rb_res = self.rollback_model(
                reason=(
                    f"Automated post-deployment rollback: {active.version_id} suffered critical "
                    f"degradation (F1={f1_val:.4f} < {floor_val:.2f})."
                )
            )
            executed = True
            msg = (
                f"CRITICAL HEALTH ALERT: {active.version_id} dropped to F1={f1_val:.4f} "
                f"(< {floor_val:.2f}). Auto-rollback restored {rb_res.restored_version} "
                f"in {rb_res.rollback_recovery_ms:.2f} ms."
            )
        elif can_rb:
            msg = (
                f"CRITICAL HEALTH ALERT: {active.version_id} dropped to F1={f1_val:.4f} "
                f"(< {floor_val:.2f}). Immediate rollback to prior champion recommended."
            )
        else:
            msg = (
                f"CRITICAL HEALTH ALERT: {active.version_id} dropped to F1={f1_val:.4f} "
                f"(< {floor_val:.2f}). No prior version available in registry for rollback."
            )

        return PostDeploymentHealthResult(
            active_version=active.version_id,
            observed_f1=f1_val,
            critical_f1_floor=floor_val,
            is_healthy=False,
            alert_triggered=True,
            rollback_recommended=can_rb,
            auto_rollback_executed=executed,
            message=msg,
            rollback_result=rb_res,
        )


def rollback_model(
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    target_version: Optional[str] = None,
    reason: str = "One-click rollback to prior known-good champion.",
) -> RollbackResult:
    """Module-level convenience function to atomically rollback the active champion pointer."""
    return ModelRegistry(registry_path=registry_path).rollback_model(
        target_version=target_version,
        reason=reason,
    )
