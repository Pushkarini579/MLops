"""SmartRetrain FastAPI Backend Application.

Exposes REST API endpoints for:
- Health checks
- Model artifact status inspection
- Development sample dataset inspection & validation
- Custom CSV upload validation
- Chronological baseline model training with runtime and RAM profiling
"""

import io
import hashlib
from functools import wraps
import copy
import json
import logging
from contextlib import asynccontextmanager
from uuid import uuid4
import sklearn
from dataclasses import replace
import math
import os
from pathlib import Path
from typing import Any, Optional
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.encoders import jsonable_encoder

from src.api.runtime import RuntimeCoordinator, RuntimeBusyError
from src.model_engine.limits import TRAINING_LIMITS, TrainingCapacityError
from src.data_engine.contracts import MAX_CSV_BYTES
import pandas as pd
from pydantic import BaseModel, Field

from src.data_engine.validator import (
    DataQualityError,
    SchemaValidationError,
    validate_dataset,
    read_dataset_csv,
)
from src.data_engine.batch_generator import (
    DEFAULT_MIN_LABELED_SAMPLES,
    BatchGenerationError,
    BatchMetadata,
    BatchSlice,
    count_labeled_samples,
    generate_chronological_batches,
)
from src.data_engine.temporal import (
    TemporalLeakageError,
    TemporalOrderError,
    TemporalValidationError,
)
from src.model_engine.evaluator import (
    BatchPredictionResult,
    ModelEvaluationError,
    score_batch,
)
from src.monitoring.drift_detector import (
    BatchDriftReport,
    FeatureDriftDetector,
)
from src.monitoring.performance import (
    PROVISIONAL_DECAY_THRESHOLD,
    BatchPerformanceResult,
    PerformanceEvaluationError,
    PerformanceStatus,
    evaluate_batch_performance,
)
from src.cost_engine.policy_gate import (
    DEFAULT_COOLDOWN_BATCHES,
    DEFAULT_DECAY_THRESHOLD,
    DEFAULT_DRIFT_PSI_THRESHOLD,
    DEFAULT_MIN_CONSECUTIVE_DEGRADED,
    DEFAULT_STABLE_PSI_THRESHOLD,
    CostAwarePolicyConfig,
    PolicyAction,
    PolicyConfig,
    PolicyDecision,
    PolicyGateError,
    PolicyRuleKey,
    PolicyState,
    advance_policy_state,
    evaluate_retraining_policy,
)
from src.cost_engine.pricing_proxy import (
    DEFAULT_HOURLY_RATE_USD,
    DEFAULT_INSTANCE_TYPE,
    ComputeCostEstimate,
    PricingAssumption,
    RuntimeScalingModel,
    estimate_cost_for_rows,
    format_proxy_cost_usd,
)
from src.model_engine.quality_gate import (
    DEFAULT_MIN_F1_IMPROVEMENT,
    DEFAULT_MIN_RECALL_FLOOR,
    QualityGateConfig,
    QualityGateError,
    QualityGateResult,
    evaluate_candidate_quality_gate,
    QualityGateStatus,
    QualityGateReasonKey,
    ModelBenchmarkMetrics,
)
from src.model_engine.registry import (
    DEFAULT_CRITICAL_F1_FLOOR,
    DEFAULT_REGISTRY_PATH,
    ModelRegistry,
    RegistryError,
)
from src.simulation.scenario_manager import (
    ScenarioManagerError,
    ScenarioRunResult,
    aggregate_economic_ledgers,
    list_scenarios,
    run_scenario,
)
from src.model_engine.trainer import (
    DEFAULT_CANDIDATE_MODEL_PATH,
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TARGET_COLUMN,
    CandidateTrainingError,
    DataSplitError,
    ModelEngineError,
    ModelTrainingError,
    load_trained_model,
    train_baseline_model,
    train_candidate_model,
    split_temporal_data,
)

from src.cost_engine.pricing_proxy import estimate_cost_from_profile
from src.model_engine.artifacts import read_model_artifact
from src.model_engine.governance import ExecutionJournal, GovernanceConflict, fingerprint
from src.model_engine.metadata import dataframe_fingerprint


_RUNTIME = RuntimeCoordinator()
_GOVERNANCE_LOCK = _RUNTIME.lock
_RUNTIME_SCOPE = None


def _cache_maps():
    return {name: value for name, value in globals().items()
            if (name.startswith("PROCESSED_") or name == "SCENARIO_RUN_CACHE") and isinstance(value, dict)}


def _clear_runtime_caches():
    global _FITTED_DRIFT_DETECTOR, _FITTED_DRIFT_DATASET_SHA
    for cache in _cache_maps().values():
        cache.clear()
    _FITTED_DRIFT_DETECTOR = None
    _FITTED_DRIFT_DATASET_SHA = None


def _governed(method):
    """Publish detached JSON only after a complete, rollback-safe cache update.

    Registry, journal and artifact writes have their own durable transactions;
    a later response failure must never erase completed physical training work.
    """
    @wraps(method)
    def wrapped(*args, **kwargs):
        global _RUNTIME_SCOPE, _FITTED_DRIFT_DETECTOR, _FITTED_DRIFT_DATASET_SHA
        if not _GOVERNANCE_LOCK.acquire(timeout=2.0):
            raise HTTPException(status_code=503, detail="Runtime is busy; retry after the active operation.", headers={"Retry-After": "2"})
        try:
            try:
                path = get_configured_registry_path().resolve()
                _RUNTIME.ensure_owner(path)
                journal = get_execution_journal()
                scope = (str(path), journal.current_run())
                if _RUNTIME_SCOPE != scope:
                    _clear_runtime_caches()
                    _RUNTIME_SCOPE = scope
                completed_before = set(journal.successful_batches(scope[1]))
                snapshots = copy.deepcopy(_cache_maps())
                detector = (_FITTED_DRIFT_DETECTOR, _FITTED_DRIFT_DATASET_SHA)
                try:
                    result = jsonable_encoder(method(*args, **kwargs))
                    # FastAPI serializes after returning from the endpoint. Validate
                    # here while rollback is still possible; detach mutable maps too.
                    json.dumps(result, allow_nan=False)
                    return result
                except Exception:
                    for name, snapshot in snapshots.items():
                        cache = globals()[name]
                        cache.clear()
                        cache.update(snapshot)
                    _FITTED_DRIFT_DETECTOR, _FITTED_DRIFT_DATASET_SHA = detector
                    # Physical training is a separate durable commit boundary.
                    # Restore completed-work cooldown even if the later gate or
                    # response failed; never roll back the execution journal.
                    try:
                        if journal.current_run() == scope[1]:
                            new_completions = set(journal.successful_batches(scope[1])) - completed_before
                            if new_completions:
                                _refresh_execution_state(min(new_completions))
                        else:
                            _clear_runtime_caches()
                    except Exception:
                        logging.getLogger(__name__).exception("Runtime checkpoint reconciliation deferred; durable execution retained")
                    raise
            except (RuntimeBusyError, TrainingCapacityError) as exc:
                raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "2"}) from exc
        finally:
            _GOVERNANCE_LOCK.release()
    return wrapped


@asynccontextmanager
async def _lifespan(app):
    # No data/model is required for health or OpenAPI startup. Ownership is lazy
    # on the first stateful route and held until shutdown (or process exit).
    try:
        yield
    finally:
        global _RUNTIME_SCOPE
        with _GOVERNANCE_LOCK:
            _RUNTIME.close()
            _clear_runtime_caches()
            _RUNTIME_SCOPE = None


def get_execution_journal() -> ExecutionJournal:
    return ExecutionJournal(get_configured_registry_path().with_suffix(".governance.json"))


def _sample_snapshot():
    with SAMPLE_PATH.open("rb") as stream:
        payload = stream.read(MAX_CSV_BYTES + 1)
    try:
        df = read_dataset_csv(io.BytesIO(payload))
        validate_dataset(df, allow_missing_labels=True)
        digest = hashlib.sha256(payload).hexdigest()
        get_execution_journal().current_run(digest)
        return df, digest
    except GovernanceConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (SchemaValidationError, DataQualityError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Data contract validation failed: {exc}") from exc


SAMPLE_PATH = Path("data/raw/sample_freshretail_50k.csv")
REFERENCE_ROW_COUNT_DEFAULT = 33_300

# Empirically calibrated O(N log2 N) Random Forest runtime scaling model from experiments.ipynb (Experiment 9.1)
CALIBRATED_SCALING_MODEL = RuntimeScalingModel(
    slope_a=6.237458e-07,
    intercept_b=0.2454,
    r_squared=0.9459,
    mae_seconds=0.0246,
    calibrated_sample_sizes=(1_000, 5_000, 10_000, 20_000, 33_300),
    calibrated_runtimes_seconds=(0.2092, 0.2991, 0.3555, 0.4425, 0.5383),
)

app = FastAPI(
    lifespan=_lifespan,
    title="SmartRetrain API",
    version="1.0.0",
    description="Backend API for SmartRetrain Cost-Aware Retraining Pipeline (Iteration 9)",
)

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# Enable CORS for local frontend development (Vite React development origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_configured_model_path() -> Path:
    """Resolve model artifact path, allowing test isolation override."""
    return Path(os.environ.get("SMARTRETRAIN_MODEL_PATH", DEFAULT_MODEL_PATH))


def get_configured_candidate_path() -> Path:
    """Resolve isolated candidate artifact path, allowing test isolation override."""
    return Path(os.environ.get("SMARTRETRAIN_CANDIDATE_PATH", DEFAULT_CANDIDATE_MODEL_PATH))


def get_configured_registry_path() -> Path:
    """Resolve persistent registry JSON path, auto-isolating alongside test model overrides."""
    explicit_reg = os.environ.get("SMARTRETRAIN_REGISTRY_PATH")
    if explicit_reg:
        return Path(explicit_reg)
    explicit_model = os.environ.get("SMARTRETRAIN_MODEL_PATH")
    if explicit_model:
        return Path(explicit_model).parent / "registry.json"
    return Path(DEFAULT_REGISTRY_PATH)


def get_initialized_registry() -> ModelRegistry:
    """Return ModelRegistry, auto-registering baseline Champion v1 if artifact exists."""
    registry = ModelRegistry(registry_path=get_configured_registry_path())
    model_path = get_configured_model_path()
    if model_path.is_file():
        registry.ensure_baseline_registered(baseline_artifact_path=model_path)
    return registry


# In-memory batch execution storage (batch_id -> BatchPredictionResult)
# Preserves chronological batch inference states in memory without requiring a database.
PROCESSED_BATCHES: dict[int, BatchPredictionResult] = {}
PROCESSED_DRIFT: dict[int, BatchDriftReport] = {}
PROCESSED_PERFORMANCE: dict[int, BatchPerformanceResult] = {}
PROCESSED_POLICY: dict[int, PolicyDecision] = {}
PROCESSED_POLICY_CONFIG: dict[int, PolicyConfig] = {}

# Iteration 6 stateful cost-aware ledger caches (atomically reset in /api/batches/reset)
PROCESSED_COST_CONFIG: dict[int, Optional[CostAwarePolicyConfig]] = {}
PROCESSED_COST_ESTIMATE: dict[int, ComputeCostEstimate] = {}
PROCESSED_LABELED_COUNTS: dict[int, int] = {}
PROCESSED_POLICY_STATE_BEFORE: dict[int, PolicyState] = {}
PROCESSED_POLICY_STATE_AFTER: dict[int, PolicyState] = {}

# Iteration 7/8 Candidate Evaluation Arena & Gate Object caches
PROCESSED_CANDIDATE_ARENA: dict[int, dict[str, Any]] = {}
PROCESSED_GATE_OBJECTS: dict[int, QualityGateResult] = {}

# Iteration 9 Demonstration Scenario run cache (cleared on /api/batches/reset)
SCENARIO_RUN_CACHE: dict[str, ScenarioRunResult] = {}


def serialize_policy_with_config(
    policy_decision: Optional[PolicyDecision],
    policy_config: Optional[PolicyConfig],
    cost_config: Optional[CostAwarePolicyConfig] = None,
) -> Optional[dict[str, Any]]:
    """Serialize a PolicyDecision and attach the applied configuration dictionary."""
    if policy_decision is None:
        return None
    data = policy_decision.to_dict()
    if policy_config is not None:
        cfg_dict = {
            "decay_threshold": round(float(policy_config.decay_threshold), 4),
            "stable_psi_threshold": round(float(policy_config.stable_psi_threshold), 4),
            "drift_psi_threshold": round(float(policy_config.drift_psi_threshold), 4),
        }
        data["config"] = cfg_dict
        data["applied_config"] = cfg_dict
    if cost_config is not None:
        data["cost_config"] = cost_config.to_dict()
    return data


def build_cost_ledger_summary(reference_row_count: int = REFERENCE_ROW_COUNT_DEFAULT) -> dict[str, Any]:
    """Assemble cumulative Iteration 6 cost-aware governance and compute proxy ledger."""
    sorted_ids = sorted(PROCESSED_BATCHES.keys())
    approved_retrains = 0
    avoided_retrains = 0
    cost_aware_batches = 0
    approved_cost_usd = 0.0
    avoided_cost_usd = 0.0
    accumulated_rows = reference_row_count

    batch_ledger_entries: list[dict[str, Any]] = []
    latest_state = PolicyState()

    for b_id in sorted_ids:
        eval_res = PROCESSED_BATCHES[b_id]
        accumulated_rows += eval_res.row_count
        decision = PROCESSED_POLICY.get(b_id)
        cost_est = PROCESSED_COST_ESTIMATE.get(b_id)
        cost_cfg = PROCESSED_COST_CONFIG.get(b_id)
        if cost_cfg is not None:
            cost_aware_batches += 1

        unit_cost = (
            float(cost_est.estimated_cost_usd)
            if (cost_est is not None and cost_est.available and cost_est.estimated_cost_usd is not None)
            else 0.0
        )

        if decision is not None:
            if decision.is_retraining_approved:
                approved_retrains += 1
                approved_cost_usd += unit_cost
            else:
                avoided_retrains += 1
                avoided_cost_usd += unit_cost

        if b_id in PROCESSED_POLICY_STATE_AFTER:
            latest_state = PROCESSED_POLICY_STATE_AFTER[b_id]

        batch_ledger_entries.append({
            "batch_id": b_id,
            "action": decision.action.value if decision is not None else None,
            "rule_key": decision.rule_key.value if decision is not None else None,
            "cost_aware_enabled": cost_cfg is not None,
            "labeled_samples": PROCESSED_LABELED_COUNTS.get(b_id, 0),
            "cost_estimate": cost_est.to_dict() if cost_est is not None else None,
        })

    next_estimate = estimate_cost_for_rows(accumulated_rows, CALIBRATED_SCALING_MODEL)
    assumption = PricingAssumption(
        instance_type=DEFAULT_INSTANCE_TYPE,
        hourly_rate_usd=DEFAULT_HOURLY_RATE_USD,
    )

    journal = get_execution_journal()
    run_id = journal.current_run()
    completed = journal.successful_batches(run_id)
    executed_seconds = sum(job["training"]["profile"]["duration_seconds"] for job in completed.values())
    executed_proxy = sum(job["training"]["training_cost_estimate"].get("estimated_cost_usd", 0.0) or 0.0
                         for job in completed.values())

    return {
        "run_id": run_id,
        "completed_retrains": len(completed),
        "measured_training_seconds": executed_seconds,
        "executed_training_proxy_cost_usd": executed_proxy,
        "processed_batches_count": len(sorted_ids),
        "cost_aware_active_batches": cost_aware_batches,
        "approved_retrains": approved_retrains,
        "avoided_retrains": avoided_retrains,
        "estimated_proxy_cost_approved_usd": round(approved_cost_usd, 6),
        "formatted_approved_cost": format_proxy_cost_usd(approved_cost_usd),
        "estimated_proxy_cost_avoided_usd": round(avoided_cost_usd, 6),
        "formatted_avoided_cost": format_proxy_cost_usd(avoided_cost_usd),
        "current_state": latest_state.to_dict(),
        "accumulated_training_rows": accumulated_rows,
        "next_retrain_estimate": next_estimate.to_dict(),
        "scaling_model": CALIBRATED_SCALING_MODEL.to_dict(),
        "pricing_assumption": assumption.to_dict(),
        "entries": batch_ledger_entries,
    }


def _recompute_batch_policy_and_cascade(
    start_batch_id: int,
    new_policy_config: PolicyConfig,
    new_cost_config: Optional[CostAwarePolicyConfig],
    new_decay_threshold: float,
) -> tuple[Optional[BatchPerformanceResult], Optional[PolicyDecision]]:
    """Re-evaluate cached batch policy under updated thresholds/guards and cascade PolicyState forward."""
    sorted_ids = sorted(PROCESSED_BATCHES.keys())
    journal = get_execution_journal()
    completed_batches = journal.successful_batches(journal.current_run())
    staged = {name: dict(cache) for name, cache in _cache_maps().items()}
    updated_target_perf: Optional[BatchPerformanceResult] = None
    updated_target_decision: Optional[PolicyDecision] = None

    for b_id in sorted_ids:
        if b_id < start_batch_id:
            continue

        prev_state = (
            staged["PROCESSED_POLICY_STATE_AFTER"].get(b_id - 1, PolicyState())
            if b_id > 1
            else PolicyState()
        )
        cached_drift = PROCESSED_DRIFT.get(b_id)
        cached_perf = PROCESSED_PERFORMANCE.get(b_id)
        labeled_cnt = PROCESSED_LABELED_COUNTS.get(b_id, 0)
        cost_est = PROCESSED_COST_ESTIMATE.get(b_id)

        if b_id == start_batch_id:
            eff_policy_cfg = new_policy_config
            eff_cost_cfg = new_cost_config
            eff_perf = resolve_performance_with_decay_threshold(cached_perf, new_decay_threshold)
        else:
            eff_policy_cfg = PROCESSED_POLICY_CONFIG.get(b_id, new_policy_config)
            eff_cost_cfg = PROCESSED_COST_CONFIG.get(b_id)
            eff_perf = cached_perf

        if eff_cost_cfg is not None:
            decision = evaluate_retraining_policy(
                drift_report=cached_drift,
                performance_result=eff_perf,
                batch_id=b_id,
                config=eff_policy_cfg,
                policy_state=prev_state,
                cost_config=eff_cost_cfg,
                batch_labeled_samples=labeled_cnt,
                cost_estimate=cost_est,
            )
        else:
            decision = evaluate_retraining_policy(
                drift_report=cached_drift,
                performance_result=eff_perf,
                batch_id=b_id,
                config=eff_policy_cfg,
                cost_estimate=cost_est,
            )

        next_state = advance_policy_state(
            prev_state,
            decision,
            batch_labeled_samples=labeled_cnt,
            retrain_executed=b_id in completed_batches,
        )

        if eff_perf is not None:
            staged["PROCESSED_PERFORMANCE"][b_id] = eff_perf
        staged["PROCESSED_POLICY"][b_id] = decision
        staged["PROCESSED_POLICY_CONFIG"][b_id] = eff_policy_cfg
        staged["PROCESSED_COST_CONFIG"][b_id] = eff_cost_cfg
        staged["PROCESSED_POLICY_STATE_BEFORE"][b_id] = prev_state
        staged["PROCESSED_POLICY_STATE_AFTER"][b_id] = next_state

        if b_id == start_batch_id:
            updated_target_perf = eff_perf
            updated_target_decision = decision

    for name, cache in staged.items():
        globals()[name].clear()
        globals()[name].update(cache)
    return updated_target_perf, updated_target_decision


def resolve_performance_with_decay_threshold(
    perf: Optional[BatchPerformanceResult],
    decay_threshold: float,
) -> Optional[BatchPerformanceResult]:
    """Derive updated performance metadata using effective decay threshold without re-evaluating metrics."""
    if perf is None:
        return None
    if not perf.labels_available or perf.delta_f1 is None:
        return BatchPerformanceResult(
            f1=perf.f1,
            precision=perf.precision,
            recall=perf.recall,
            stockout_incidence=perf.stockout_incidence,
            labels_available=perf.labels_available,
            delta_f1=perf.delta_f1,
            performance_status=perf.performance_status,
            baseline_f1=perf.baseline_f1,
            decay_threshold=decay_threshold,
            message=perf.message,
            labeled_count=perf.labeled_count, total_count=perf.total_count, label_coverage=perf.label_coverage,
        )

    delta_f1 = perf.delta_f1
    if delta_f1 >= decay_threshold:
        perf_status = PerformanceStatus.DEGRADED
        msg = f"Performance degradation detected: delta_F1={delta_f1:.4f} exceeds threshold ({decay_threshold})."
    else:
        perf_status = PerformanceStatus.HEALTHY
        msg = f"Model performance healthy: delta_F1={delta_f1:.4f} within threshold ({decay_threshold})."

    return BatchPerformanceResult(
        f1=perf.f1,
        precision=perf.precision,
        recall=perf.recall,
        stockout_incidence=perf.stockout_incidence,
        labels_available=True,
        delta_f1=delta_f1,
        performance_status=perf_status,
        baseline_f1=perf.baseline_f1,
        decay_threshold=decay_threshold,
        message=msg,
        labeled_count=perf.labeled_count, total_count=perf.total_count, label_coverage=perf.label_coverage,
    )

# Cached fitted FeatureDriftDetector instance locked on chronological reference window
_FITTED_DRIFT_DETECTOR: Optional[FeatureDriftDetector] = None
_FITTED_DRIFT_DATASET_SHA: Optional[str] = None


def get_fitted_drift_detector() -> FeatureDriftDetector:
    """Resolve or initialize the drift detector fitted on the reference baseline window."""
    global _FITTED_DRIFT_DETECTOR, _FITTED_DRIFT_DATASET_SHA
    df, dataset_sha = _sample_snapshot()
    get_execution_journal().current_run(dataset_sha)
    if _FITTED_DRIFT_DETECTOR is None or _FITTED_DRIFT_DATASET_SHA != dataset_sha:
        if not SAMPLE_PATH.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Sample dataset file not found at {SAMPLE_PATH}.",
            )
        try:
            ref_df, _ = generate_chronological_batches(df)
            detector = FeatureDriftDetector(num_bins=10, epsilon=1e-4)
            detector.fit(ref_df)
            _FITTED_DRIFT_DETECTOR = detector
            _FITTED_DRIFT_DATASET_SHA = dataset_sha
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to fit drift detector on reference baseline: {e}",
            )
    return _FITTED_DRIFT_DETECTOR


class TrainRequest(BaseModel):
    source: str = Field(default="sample", description="Dataset source: 'sample' or 'upload'")


@app.get("/api/health")
def get_health() -> dict[str, str]:
    """Health check endpoint confirming API service readiness."""
    return {
        "status": "healthy",
        "service": "SmartRetrain API",
        "version": "1.0.0",
    }


@app.get("/api/model/status")
@_governed
def get_model_status() -> dict[str, Any]:
    """Report the same registry-selected artifact used by batch inference."""
    model_path = get_configured_model_path()
    try:
        registry = get_initialized_registry()
        active = registry.get_active_version()
        if active is None:
            return {
                "exists": False, "model_path": str(model_path), "status": "not_trained",
                "message": "No baseline model artifact saved yet.",
                "file_size_kb": None, "architecture": None,
            }
        model_path = Path(active.artifact_path)
        model, active, _ = registry.load_active_model()
        model_path = Path(active.artifact_path)
        return {
            "exists": True, "model_path": active.artifact_path, "status": "active",
            "message": f"Champion {active.version_id} is persisted and operational.",
            "model_version": active.version_id, "model_sha256": active.sha256,
            "evaluation_metadata": active.evaluation_metadata,
            "baseline_f1": active.baseline_f1,
            "file_size_kb": round(model_path.stat().st_size / 1024, 2),
            "architecture": type(model).__name__,
        }
    except Exception as exc:
        return {
            "exists": model_path.is_file(), "model_path": str(model_path),
            "status": "corrupted", "message": f"Active artifact could not be loaded: {exc}",
            "file_size_kb": None, "architecture": None,
        }


@app.get("/api/dataset/sample/summary")
@_governed
def get_sample_dataset_summary() -> dict[str, Any]:
    """Load and inspect the committed FreshRetailNet-50K development sample."""
    if not SAMPLE_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample dataset file not found at {SAMPLE_PATH}.",
        )

    try:
        df = read_dataset_csv(SAMPLE_PATH)
        validate_dataset(df)

        class_balance = {str(k): int(v) for k, v in df[DEFAULT_TARGET_COLUMN].value_counts().items()}
        date_series = df[DEFAULT_DATE_COLUMN].dropna()

        # Compute null counts dictionary
        null_counts = {col: int(df[col].isna().sum()) for col in df.columns}

        return {
            "source": "Development Sample (FreshRetailNet-50K)",
            "file_path": str(SAMPLE_PATH),
            "row_count": len(df),
            "column_count": len(df.columns),
            "columns": list(df.columns),
            "features": DEFAULT_FEATURE_COLUMNS,
            "target_column": DEFAULT_TARGET_COLUMN,
            "date_column": DEFAULT_DATE_COLUMN,
            "date_min": str(date_series.min()),
            "date_max": str(date_series.max()),
            "unique_dates": int(date_series.nunique()),
            "class_balance": class_balance,
            "null_counts": null_counts,
            "validation_status": "valid",
            "validation_message": "Dataset satisfies FreshRetailNet contract (0 nulls, binary target, valid domain ranges).",
            "preview": df.head(5).to_dict(orient="records"),
        }
    except (SchemaValidationError, DataQualityError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Development sample failed validation: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error reading sample dataset: {e}",
        )


@app.post("/api/dataset/validate")
async def validate_uploaded_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate an uploaded custom CSV against the FreshRetailNet data contract."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV files are supported (.csv extension required).",
        )

    try:
        content = await file.read(MAX_CSV_BYTES + 1)
        df = read_dataset_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse uploaded CSV: {e}",
        )

    try:
        validate_dataset(df)
        class_balance = (
            {str(k): int(v) for k, v in df[DEFAULT_TARGET_COLUMN].value_counts().items()}
            if DEFAULT_TARGET_COLUMN in df.columns else {}
        )
        date_series = df[DEFAULT_DATE_COLUMN].dropna() if DEFAULT_DATE_COLUMN in df.columns else None

        return {
            "valid": True,
            "filename": file.filename,
            "message": "Dataset successfully validated according to contract (0 nulls, binary target, valid domain ranges).",
            "row_count": len(df),
            "column_count": len(df.columns),
            "columns": list(df.columns),
            "date_min": str(date_series.min()) if date_series is not None and not date_series.empty else None,
            "date_max": str(date_series.max()) if date_series is not None and not date_series.empty else None,
            "unique_dates": int(date_series.nunique()) if date_series is not None else 0,
            "class_balance": class_balance,
            "null_counts": {col: int(df[col].isna().sum()) for col in df.columns},
            "preview": df.head(5).to_dict(orient="records"),
        }
    except (SchemaValidationError, DataQualityError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@app.post("/api/model/train")
@_governed
def train_model_from_sample(request: TrainRequest) -> dict[str, Any]:
    """Train the baseline Random Forest model using the development sample dataset."""
    if request.source != "sample":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="To train on custom datasets, use the /api/model/train-upload endpoint.",
        )

    if not SAMPLE_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Development sample not found at {SAMPLE_PATH}.",
        )

    if get_initialized_registry().get_active_version() is not None:
        raise HTTPException(status_code=409, detail="A champion is already registered; use candidate evaluation and promotion.")

    try:
        source_df = read_dataset_csv(SAMPLE_PATH)
        validate_dataset(source_df, allow_missing_labels=True)
        # Keep baseline validation wholly before the monitoring stream.
        df, _ = generate_chronological_batches(source_df)
        model_output_path = get_configured_model_path()
        result = train_baseline_model(
            df=df,
            model_output_path=model_output_path,
            val_ratio=0.33,
            random_state=42,
            n_estimators=100,
            n_jobs=TRAINING_LIMITS.max_jobs,
            validate_input=True,
        )
        return {
            "success": True,
            "message": f"Champion Model v1 trained and registered from {result.model_path}",
            "registered_version": get_initialized_registry().get_active_version().to_dict(),
            "result": result.to_dict(),
        }
    except (SchemaValidationError, DataQualityError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Data contract validation failed: {e}",
        )
    except (DataSplitError, BatchGenerationError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Chronological splitting failed: {e}",
        )
    except TrainingCapacityError:
        raise
    except ModelTrainingError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Model training failed: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error during training: {e}",
        )


@app.post("/api/model/train-upload")
@_governed
def train_model_from_uploaded_file(file: UploadFile = File(...)) -> dict[str, Any]:
    """Train the baseline model using an uploaded CSV file."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV files are supported.",
        )

    if get_initialized_registry().get_active_version() is not None:
        raise HTTPException(status_code=409, detail="A champion is already registered; use candidate evaluation and promotion.")

    try:
        content = file.file.read(MAX_CSV_BYTES + 1)
        df = read_dataset_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse uploaded CSV: {e}",
        )

    try:
        model_output_path = get_configured_model_path()
        result = train_baseline_model(
            df=df,
            model_output_path=model_output_path,
            val_ratio=0.33,
            random_state=42,
            n_estimators=100,
            n_jobs=TRAINING_LIMITS.max_jobs,
            validate_input=True,
        )
        return {
            "success": True,
            "message": f"Champion Model v1 trained and registered from {result.model_path}",
            "registered_version": get_initialized_registry().get_active_version().to_dict(),
            "result": result.to_dict(),
        }
    except (SchemaValidationError, DataQualityError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Validation failed: {e}",
        )
    except (DataSplitError, BatchGenerationError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Splitting failed: {e}",
        )
    except TrainingCapacityError:
        raise
    except ModelTrainingError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Training failed: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected training error: {e}",
        )


@app.get("/api/batches/summary")
@_governed
def get_batches_summary() -> dict[str, Any]:
    """Inspect reference training window and sequential evaluation batches.

    Returns deterministic partition bounds without marking any pending batches as completed.
    """
    if not SAMPLE_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample dataset file not found at {SAMPLE_PATH}.",
        )

    try:
        df, dataset_sha = _sample_snapshot()
        get_execution_journal().current_run(dataset_sha)
        ref_df, batches = generate_chronological_batches(df)

        ref_date_series = ref_df[DEFAULT_DATE_COLUMN]
        ref_stockout_rate = (
            float(ref_df[DEFAULT_TARGET_COLUMN].mean())
            if DEFAULT_TARGET_COLUMN in ref_df.columns and ref_df[DEFAULT_TARGET_COLUMN].notna().all()
            else None
        )

        active_record = get_initialized_registry().get_active_version()
        reference_window = {
            "row_count": len(ref_df),
            "start_date": str(ref_date_series.min()),
            "end_date": str(ref_date_series.max()),
            "unique_dates": int(ref_date_series.nunique()),
            "stockout_incidence": round(ref_stockout_rate, 4) if ref_stockout_rate is not None else None,
            "baseline_f1": active_record.baseline_f1 if active_record else None,
            "evaluation_metadata": active_record.evaluation_metadata if active_record else None,
        }

        batch_list = []
        next_batch_id = None
        for b in batches:
            b_id = b.metadata.batch_id
            is_processed = b_id in PROCESSED_BATCHES
            if not is_processed and next_batch_id is None:
                next_batch_id = b_id

            b_dict = {
                "batch_id": b_id,
                "start_date": b.metadata.start_date,
                "end_date": b.metadata.end_date,
                "row_count": b.metadata.row_count,
                "unique_dates": b.metadata.unique_dates,
                "status": "processed" if is_processed else "pending",
                "result": PROCESSED_BATCHES[b_id].to_dict() if is_processed else None,
                "drift": PROCESSED_DRIFT[b_id].to_dict() if is_processed and b_id in PROCESSED_DRIFT else None,
                "performance": PROCESSED_PERFORMANCE[b_id].to_dict() if is_processed and b_id in PROCESSED_PERFORMANCE else None,
                "policy": (
                    serialize_policy_with_config(
                        PROCESSED_POLICY.get(b_id),
                        PROCESSED_POLICY_CONFIG.get(b_id),
                        PROCESSED_COST_CONFIG.get(b_id),
                    )
                    if is_processed
                    else None
                ),
                "cost_estimate": (
                    PROCESSED_COST_ESTIMATE[b_id].to_dict()
                    if is_processed and b_id in PROCESSED_COST_ESTIMATE
                    else None
                ),
                "candidate_arena": (
                    PROCESSED_CANDIDATE_ARENA.get(b_id)
                    if is_processed
                    else None
                ),
            }
            batch_list.append(b_dict)

        active = get_initialized_registry().get_active_version()
        model_ready = active is not None and Path(active.artifact_path).is_file()
        latest_arena = (
            PROCESSED_CANDIDATE_ARENA[max(PROCESSED_CANDIDATE_ARENA.keys())]
            if PROCESSED_CANDIDATE_ARENA
            else None
        )

        return {
            "dataset_source": "Development Sample (FreshRetailNet-50K)",
            "total_rows": len(df),
            "reference_window": reference_window,
            "batches": batch_list,
            "total_batches": len(batches),
            "processed_count": len(PROCESSED_BATCHES),
            "next_batch_id": next_batch_id,
            "model_ready": model_ready,
            "cost_ledger": build_cost_ledger_summary(reference_row_count=len(ref_df)),
            "latest_candidate_evaluation": latest_arena,
            "registry": get_initialized_registry().get_snapshot(),
        }
    except HTTPException:
        raise
    except GovernanceConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (SchemaValidationError, DataQualityError, TemporalValidationError, BatchGenerationError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch generation failed: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate batch summary: {e}",
        )


@app.get("/api/cost/ledger")
@_governed
def get_cost_ledger() -> dict[str, Any]:
    """Return cumulative Iteration 6 cost-aware decision ledger and cloud proxy estimates."""
    return build_cost_ledger_summary()


@app.post("/api/batches/{batch_id}/predict")
@_governed
def predict_batch(
    batch_id: int,
    decay_threshold: Optional[float] = None,
    drift_psi_threshold: Optional[float] = None,
    stable_psi_threshold: Optional[float] = None,
    cost_aware: Optional[bool] = None,
    min_consecutive_degraded: Optional[int] = None,
    cooldown_batches: Optional[int] = None,
    min_labeled_samples: Optional[int] = None,
    max_retrain_cost_usd: Optional[float] = None,
) -> dict[str, Any]:
    """Score incoming chronological batch slice using the fixed Champion baseline model.

    Enforces strict chronological sequence: Batch 1 must be processed before Batch 2.
    Safe against repeated requests (idempotent duplicate detection) and supports
    cache-aware threshold and Iteration 6 cost-aware guard re-evaluation without re-scoring.
    """
    if batch_id < 1 or batch_id > 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid batch ID {batch_id}. Expected batch 1 or 2.",
        )

    # Validate optional Iteration 5 policy threshold query parameters
    if decay_threshold is not None:
        if not math.isfinite(decay_threshold) or decay_threshold < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"decay_threshold must be a non-negative finite number, got {decay_threshold}.",
            )
    if stable_psi_threshold is not None:
        if not math.isfinite(stable_psi_threshold) or stable_psi_threshold < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"stable_psi_threshold must be a non-negative finite number, got {stable_psi_threshold}.",
            )
    if drift_psi_threshold is not None:
        if not math.isfinite(drift_psi_threshold) or drift_psi_threshold < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"drift_psi_threshold must be a non-negative finite number, got {drift_psi_threshold}.",
            )
    resolved_stable = stable_psi_threshold if stable_psi_threshold is not None else DEFAULT_STABLE_PSI_THRESHOLD
    resolved_drift = drift_psi_threshold if drift_psi_threshold is not None else DEFAULT_DRIFT_PSI_THRESHOLD
    if resolved_drift <= resolved_stable:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"drift_psi_threshold ({resolved_drift}) must strictly exceed stable_psi_threshold ({resolved_stable}).",
        )

    # Validate optional Iteration 6 cost-aware guard query parameters BEFORE cache access
    if min_consecutive_degraded is not None and min_consecutive_degraded < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"min_consecutive_degraded must be an integer >= 1, got {min_consecutive_degraded}.",
        )
    if cooldown_batches is not None and cooldown_batches < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"cooldown_batches must be a non-negative integer, got {cooldown_batches}.",
        )
    if min_labeled_samples is not None and min_labeled_samples < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"min_labeled_samples must be a non-negative integer, got {min_labeled_samples}.",
        )
    if max_retrain_cost_usd is not None:
        if not math.isfinite(max_retrain_cost_usd) or max_retrain_cost_usd <= 0.0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"max_retrain_cost_usd must be a positive finite number, got {max_retrain_cost_usd}.",
            )

    effective_decay = decay_threshold if decay_threshold is not None else DEFAULT_DECAY_THRESHOLD
    effective_config = PolicyConfig(
        decay_threshold=effective_decay,
        stable_psi_threshold=resolved_stable,
        drift_psi_threshold=resolved_drift,
    )
    has_override = any(arg is not None for arg in (decay_threshold, drift_psi_threshold, stable_psi_threshold))
    has_cost_guard_params = any(
        arg is not None
        for arg in (min_consecutive_degraded, cooldown_batches, min_labeled_samples, max_retrain_cost_usd)
    )
    has_cost_override = (cost_aware is not None) or has_cost_guard_params

    if cost_aware is False:
        effective_cost_config: Optional[CostAwarePolicyConfig] = None
    elif cost_aware is True or has_cost_guard_params:
        effective_cost_config = CostAwarePolicyConfig(
            min_consecutive_degraded=(
                min_consecutive_degraded
                if min_consecutive_degraded is not None
                else DEFAULT_MIN_CONSECUTIVE_DEGRADED
            ),
            cooldown_batches=(
                cooldown_batches
                if cooldown_batches is not None
                else DEFAULT_COOLDOWN_BATCHES
            ),
            min_labeled_samples=(
                min_labeled_samples
                if min_labeled_samples is not None
                else DEFAULT_MIN_LABELED_SAMPLES
            ),
            max_retrain_cost_usd=max_retrain_cost_usd,
        )
    else:
        effective_cost_config = None

    # The configured baseline seeds an empty registry only. Once initialized,
    # the active registry pointer is authoritative, even if the seed is removed.
    try:
        registry = get_initialized_registry()
        active = registry.get_active_version()
    except RegistryError as exc:
        raise HTTPException(status_code=500, detail=f"Registry resolution failed: {exc}") from exc
    if active is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Champion baseline model not found. Train baseline model before processing batches.",
        )

    if not SAMPLE_PATH.is_file():
        raise HTTPException(status_code=404, detail=f"Sample dataset file not found at {SAMPLE_PATH}.")
    try:
        df, dataset_sha = _sample_snapshot()
        journal = get_execution_journal()
        run_id = journal.current_run(dataset_sha)
    except GovernanceConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # Enforce strict chronological order
    if batch_id > 1 and (batch_id - 1) not in PROCESSED_BATCHES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Chronological order violation: Batch {batch_id - 1} must be evaluated before Batch {batch_id}.",
        )

    # Idempotent response if already processed
    if batch_id in PROCESSED_BATCHES:
        cached_result = PROCESSED_BATCHES[batch_id]
        cached_drift = PROCESSED_DRIFT.get(batch_id)
        cached_perf = PROCESSED_PERFORMANCE.get(batch_id)
        cached_config = PROCESSED_POLICY_CONFIG.get(batch_id)
        cached_cost_config = PROCESSED_COST_CONFIG.get(batch_id)
        cached_cost_est = PROCESSED_COST_ESTIMATE.get(batch_id)

        # If valid threshold or Iteration 6 cost-aware overrides are provided, reuse cached drift &
        # performance telemetry and cascade updated policy state forward without re-running inference.
        if has_override or has_cost_override:
            target_policy_cfg = (
                effective_config
                if has_override
                else (cached_config if cached_config is not None else effective_config)
            )
            target_decay = (
                effective_decay
                if decay_threshold is not None
                else target_policy_cfg.decay_threshold
            )
            target_cost_cfg = (
                effective_cost_config
                if has_cost_override
                else cached_cost_config
            )

            if cached_config != target_policy_cfg or cached_cost_config != target_cost_cfg:
                current_perf, policy_decision = _recompute_batch_policy_and_cascade(
                    start_batch_id=batch_id,
                    new_policy_config=target_policy_cfg,
                    new_cost_config=target_cost_cfg,
                    new_decay_threshold=target_decay,
                )
            else:
                policy_decision = PROCESSED_POLICY.get(batch_id)
                current_perf = cached_perf
            current_config = target_policy_cfg
            current_cost_config = target_cost_cfg
        else:
            policy_decision = PROCESSED_POLICY.get(batch_id)
            current_perf = cached_perf
            current_config = cached_config if cached_config is not None else effective_config
            current_cost_config = cached_cost_config

        return {
            "success": True,
            "already_processed": True,
            "batch_id": batch_id,
            "message": f"Batch {batch_id} has already been evaluated against Champion {cached_result.model_version}.",
            "result": cached_result.to_dict(),
            "drift": cached_drift.to_dict() if cached_drift is not None else None,
            "performance": current_perf.to_dict() if current_perf is not None else None,
            "policy": serialize_policy_with_config(policy_decision, current_config, current_cost_config),
            "cost_estimate": cached_cost_est.to_dict() if cached_cost_est is not None else None,
            "cost_ledger": build_cost_ledger_summary(),
        }

    # Resolve the model and provenance together; never silently fall back to v1.
    try:
        model, active, _ = registry.load_active_model()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load active champion model artifact: {e}",
        )

    # Load sample data and generate target batch slice
    if not SAMPLE_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample dataset file not found at {SAMPLE_PATH}.",
        )

    try:
        ref_df, batches = generate_chronological_batches(df)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating chronological batches: {e}",
        )

    target_batch = next((b for b in batches if b.metadata.batch_id == batch_id), None)
    if target_batch is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Batch {batch_id} not found in generated slices.",
        )

    # Score fixed model on batch
    try:
        eval_result = replace(
            score_batch(model, target_batch),
            model_version=active.version_id,
            model_sha256=active.sha256,
        )
    except ModelEvaluationError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model evaluation failed on Batch {batch_id}: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error during batch inference: {e}",
        )

    # Evaluate feature data drift on batch
    try:
        drift_detector = get_fitted_drift_detector()
        drift_report = drift_detector.evaluate_batch(target_batch.df, batch_id=batch_id)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Drift evaluation failed on Batch {batch_id}: {e}",
        )

    # Evaluate supervised model performance on batch (propagate effective decay threshold)
    try:
        y_pred = model.predict(target_batch.X)
        perf_result = evaluate_batch_performance(
            y_true=getattr(target_batch, "y", None),
            y_pred=y_pred,
            baseline_f1=active.baseline_f1_before(target_batch.metadata.start_date),
            decay_threshold=effective_decay,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Performance evaluation failed on Batch {batch_id}: {e}",
        )

    # Compute Iteration 6 labeled sample count and projected proxy compute cost
    batch_labeled = count_labeled_samples(getattr(target_batch, "y", None))
    accumulated_rows = len(ref_df) + sum(
        b.metadata.row_count for b in batches if b.metadata.batch_id <= batch_id
    )
    batch_cost_estimate = estimate_cost_for_rows(accumulated_rows, CALIBRATED_SCALING_MODEL)
    prev_state = (
        PROCESSED_POLICY_STATE_AFTER.get(batch_id - 1, PolicyState())
        if batch_id > 1
        else PolicyState()
    )

    # Evaluate retraining policy gate decision on batch monitoring signals
    try:
        if effective_cost_config is not None:
            policy_decision = evaluate_retraining_policy(
                drift_report=drift_report,
                performance_result=perf_result,
                batch_id=batch_id,
                config=effective_config,
                policy_state=prev_state,
                cost_config=effective_cost_config,
                batch_labeled_samples=batch_labeled,
                cost_estimate=batch_cost_estimate,
            )
        else:
            policy_decision = evaluate_retraining_policy(
                drift_report=drift_report,
                performance_result=perf_result,
                batch_id=batch_id,
                config=effective_config,
                cost_estimate=batch_cost_estimate,
            )
        next_state = advance_policy_state(
            prev_state,
            policy_decision,
            batch_labeled_samples=batch_labeled,
            retrain_executed=batch_id in journal.successful_batches(run_id),
        )
    except PolicyGateError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Policy gate evaluation error: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Policy gate evaluation failed on Batch {batch_id}: {e}",
        )

    # Atomic state commit: record evaluation, drift, performance, policy, config, and Iteration 6 ledger states
    PROCESSED_BATCHES[batch_id] = eval_result
    PROCESSED_DRIFT[batch_id] = drift_report
    PROCESSED_PERFORMANCE[batch_id] = perf_result
    PROCESSED_POLICY[batch_id] = policy_decision
    PROCESSED_POLICY_CONFIG[batch_id] = effective_config
    PROCESSED_COST_CONFIG[batch_id] = effective_cost_config
    PROCESSED_COST_ESTIMATE[batch_id] = batch_cost_estimate
    PROCESSED_LABELED_COUNTS[batch_id] = batch_labeled
    PROCESSED_POLICY_STATE_BEFORE[batch_id] = prev_state
    PROCESSED_POLICY_STATE_AFTER[batch_id] = next_state

    return {
        "success": True,
        "already_processed": False,
        "batch_id": batch_id,
        "message": f"Batch {batch_id} ({eval_result.start_date} to {eval_result.end_date}) successfully scored against Champion {active.version_id}.",
        "result": eval_result.to_dict(),
        "drift": drift_report.to_dict(),
        "performance": perf_result.to_dict(),
        "policy": serialize_policy_with_config(policy_decision, effective_config, effective_cost_config),
        "cost_estimate": batch_cost_estimate.to_dict(),
        "cost_ledger": build_cost_ledger_summary(reference_row_count=len(ref_df)),
    }


@app.get("/api/candidate/status")
@_governed
def get_candidate_status() -> dict[str, Any]:
    """Inspect isolated candidate model artifact and latest Candidate Evaluation Arena verdict."""
    candidate_path = get_configured_candidate_path()
    latest = (
        PROCESSED_CANDIDATE_ARENA[max(PROCESSED_CANDIDATE_ARENA.keys())]
        if PROCESSED_CANDIDATE_ARENA
        else None
    )
    if latest is not None:
        candidate_path = Path(latest["candidate_training"]["model_path"])
    return {
        "has_evaluation": latest is not None,
        "candidate_artifact_exists": candidate_path.is_file(),
        "candidate_path": str(candidate_path),
        "latest_evaluation": latest,
        "evaluations_by_batch": PROCESSED_CANDIDATE_ARENA,
    }


def _restore_gate(data):
    return QualityGateResult(
        decision=QualityGateStatus(data["decision"]), reason_key=QualityGateReasonKey(data["reason_key"]),
        reason=data["reason"], champion_metrics=ModelBenchmarkMetrics(**data["champion_metrics"]),
        candidate_metrics=ModelBenchmarkMetrics(**data["candidate_metrics"]),
        **data["deltas"], **data["checks"], champion_preserved=data["champion_preserved"],
        config=QualityGateConfig(**data["config"]),
        validation_date_range=data["validation_date_range"], candidate_path=data["candidate_path"],
        validation_data_sha256=data.get("validation_data_sha256"),
        champion_path=data["champion_path"], training_profile=data["training_profile"],
        training_cost_estimate=data["training_cost_estimate"], candidate_sha256=data["candidate_sha256"],
        champion_sha256=data["champion_sha256"], champion_version=data["champion_version"],
        evaluation_id=data["evaluation_id"],
    )


def _refresh_execution_state(batch_id):
    if batch_id in PROCESSED_POLICY_CONFIG:
        cfg = PROCESSED_POLICY_CONFIG[batch_id]
        _recompute_batch_policy_and_cascade(batch_id, cfg, PROCESSED_COST_CONFIG.get(batch_id), cfg.decay_threshold)


@app.get("/api/candidate/executions")
@_governed
def get_candidate_executions() -> dict[str, Any]:
    journal = get_execution_journal()
    run = journal.current_run()
    return {"run_id": run, "executions": journal.list_executions(run)}


@app.post("/api/candidate/evaluate")
@_governed
def evaluate_candidate_arena(
    batch_id: Optional[int] = None,
    min_f1_improvement: float = DEFAULT_MIN_F1_IMPROVEMENT,
    min_recall_floor: float = DEFAULT_MIN_RECALL_FLOOR,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Train once per run/batch/data/champion/config, then evaluate the saved candidate.

    Successful fitting starts cooldown even if the quality gate rejects or errors.
    Gate-only threshold changes benchmark the saved artifact without fitting again.
    """
    try:
        gate_config = QualityGateConfig(min_f1_improvement=min_f1_improvement, min_recall_floor=min_recall_floor)
    except QualityGateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not SAMPLE_PATH.is_file():
        raise HTTPException(status_code=404, detail=f"Sample dataset file not found at {SAMPLE_PATH}.")
    journal = get_execution_journal()
    try:
        df, dataset_sha = _sample_snapshot()
        run_id = journal.current_run(dataset_sha)
        successes = journal.successful_batches(run_id)
        choices = set(PROCESSED_POLICY) | set(successes)
        if not choices:
            raise HTTPException(status_code=400, detail="No batches have been evaluated yet. Obtain APPROVE_RETRAINING first.")
        target = batch_id if batch_id is not None else max(choices)
        registry = get_initialized_registry()
        if registry.get_active_version() is None:
            raise HTTPException(status_code=404, detail="Champion baseline model not found.")
        champion, active, _ = registry.load_active_model()
        reference, batches = generate_chronological_batches(df)
        parts = [b.df for b in batches if b.metadata.batch_id <= target]
        if not any(b.metadata.batch_id == target for b in batches):
            raise HTTPException(status_code=400, detail=f"Batch {target} does not exist.")
        accumulated = pd.concat([reference] + parts, ignore_index=True)
        dates = accumulated[DEFAULT_DATE_COLUMN].nunique()
        val_ratio = min(15, max(1, dates // 5)) / float(dates)
        training_config = {"implementation": 1, "n_estimators": 100, "random_state": 42,
                           "val_ratio": val_ratio, "features": list(DEFAULT_FEATURE_COLUMNS),
                           "class_weight": "balanced", "n_jobs": TRAINING_LIMITS.max_jobs, "validate_input": True,
                           "resource_limits": TRAINING_LIMITS.to_dict(),
                           "target": DEFAULT_TARGET_COLUMN, "date": DEFAULT_DATE_COLUMN,
                           "pandas_version": pd.__version__,
                           "sklearn_version": sklearn.__version__}
        context = {"run_id": run_id, "batch_id": target, "dataset_sha256": dataset_sha,
                   "accumulated_sha256": dataframe_fingerprint(accumulated),
                   "champion_version": active.version_id, "champion_sha256": active.sha256,
                   "training_config": training_config}
        key = fingerprint(context)
        with journal.execution_lock(key):
            job = journal.get(key)
            already_trained = job is not None and job["status"] == "SUCCEEDED"
            if not already_trained:
                policy = PROCESSED_POLICY.get(target)
                if policy is None or not policy.is_retraining_approved:
                    raise HTTPException(status_code=400, detail="Candidate training blocked: a current APPROVE_RETRAINING policy is required.")
                if PROCESSED_BATCHES[target].model_version != active.version_id:
                    raise HTTPException(status_code=409, detail="Policy was evaluated against another champion; evaluate a later batch first.")
                validate_dataset(accumulated)  # Never fit on absent or incomplete labels.
                context["policy_trigger"] = policy.to_dict()
                template = get_configured_candidate_path()
                output = template.parent / "candidates" / uuid4().hex / template.name
                context["candidate_output_path"] = str(output)
                journal.reserve(key, run_id, target, context, retry_failed=retry_failed)
                try:
                    result = train_candidate_model(
                        accumulated, model_output_path=output, champion_path=active.artifact_path,
                        val_ratio=val_ratio, n_estimators=100, random_state=42, n_jobs=TRAINING_LIMITS.max_jobs,
                    )
                except Exception as exc:
                    journal.fail(key, exc)
                    raise
                # Once fitting returns, checkpoint failures are indeterminate rather
                # than retryable FAILED work: never silently fit again after lost I/O.
                _, digest, _ = read_model_artifact(result.model_path)
                training = result.to_dict()
                training["model_sha256"] = digest
                training["training_cost_estimate"] = estimate_cost_from_profile(result.profile).to_dict()
                journal.succeed(key, training)
                job = journal.get(key)
            if journal.current_run() != run_id:
                raise GovernanceConflict("Simulation reset during training; execution retained in its original run.")
            _refresh_execution_state(target)
            training = job["training"]
            candidate, _, _ = read_model_artifact(training["model_path"], training["model_sha256"])
            gate_key = fingerprint(gate_config.to_dict())
            arena = job["evaluations"].get(gate_key)
            if arena is None:
                train_df, val_df = split_temporal_data(accumulated, val_ratio=val_ratio)
                gate = evaluate_candidate_quality_gate(
                    champion, candidate, val_df[list(DEFAULT_FEATURE_COLUMNS)], val_df[DEFAULT_TARGET_COLUMN],
                    config=gate_config, candidate_path=training["model_path"], champion_path=active.artifact_path,
                    champion_version=active.version_id,
                    train_max_date=str(train_df[DEFAULT_DATE_COLUMN].max()),
                    val_min_date=str(val_df[DEFAULT_DATE_COLUMN].min()),
                    validation_date_range=(str(val_df[DEFAULT_DATE_COLUMN].min()), str(val_df[DEFAULT_DATE_COLUMN].max())),
                    training_profile=training["profile"], training_cost_estimate=training["training_cost_estimate"],
                )
                arena = {"batch_id": target, "gate_result": gate.to_dict(), "candidate_training": training,
                         "policy_trigger": job["context"]["policy_trigger"], "execution_id": key}
                journal.save_evaluation(key, gate_key, arena)
            else:
                gate = _restore_gate(arena["gate_result"])
            PROCESSED_CANDIDATE_ARENA[target] = arena
            PROCESSED_GATE_OBJECTS[target] = gate
            return {"success": True, "batch_id": target, "decision": gate.decision.value,
                    "reason_key": gate.reason_key.value, "message": gate.reason,
                    "already_trained": already_trained, "execution_id": key, "execution_status": "SUCCEEDED",
                    "arena": arena, "cost_ledger": build_cost_ledger_summary()}
    except HTTPException:
        raise
    except GovernanceConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TrainingCapacityError:
        raise
    except (SchemaValidationError, DataQualityError, BatchGenerationError, QualityGateError, CandidateTrainingError, DataSplitError, ModelTrainingError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Candidate execution failed: {exc}") from exc


@app.get("/api/registry/status")
@_governed
def get_registry_status(measure_latency: bool = False) -> dict[str, Any]:
    """Return persistent Model Registry lineage table, active champion pointer, and audit log."""
    try:
        registry = get_initialized_registry()
        snapshot = registry.get_snapshot()
        deser_ms: Optional[float] = None
        if measure_latency and snapshot.get("active_version") is not None:
            _, _, deser_ms = registry.load_active_model()
        snapshot["active_deserialization_latency_ms"] = (
            round(deser_ms, 3) if deser_ms is not None else None
        )
        return snapshot
    except RegistryError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@app.post("/api/registry/promote")
@_governed
def promote_registry_candidate(
    batch_id: Optional[int] = None,
    notes: Optional[str] = None,
) -> dict[str, Any]:
    """Promote a Quality-Gate-PROMOTED candidate into the persistent registry as active champion.

    Strictly rejects unvalidated or REJECTED candidates and never deletes prior model binaries.
    """
    if not PROCESSED_GATE_OBJECTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No Candidate Evaluation Arena run found. Evaluate a candidate before promotion.",
        )

    target_batch_id = batch_id if batch_id is not None else max(PROCESSED_GATE_OBJECTS.keys())
    if target_batch_id not in PROCESSED_GATE_OBJECTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"No Candidate Evaluation Arena result recorded for Batch {target_batch_id}.",
        )

    gate_result = PROCESSED_GATE_OBJECTS[target_batch_id]
    try:
        registry = get_initialized_registry()
        promoted_record = registry.promote_validated_candidate(
            gate_result=gate_result,
            notes=notes,
        )
    except RegistryError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model promotion failed: {e}",
        )

    return {
        "success": True,
        "batch_id": target_batch_id,
        "promoted_version": promoted_record.to_dict(),
        "message": f"Promoted validated candidate as active champion {promoted_record.version_id}.",
        "registry": registry.get_snapshot(),
    }


@app.post("/api/registry/rollback")
@_governed
def rollback_registry_champion(
    target_version: Optional[str] = None,
    reason: str = "One-click rollback to prior known-good champion.",
) -> dict[str, Any]:
    """Atomically revert the active champion pointer to the prior known-good version."""
    try:
        registry = get_initialized_registry()
        rb = registry.rollback_model(target_version=target_version, reason=reason)
    except RegistryError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Rollback failed: {e}",
        )

    return {
        "success": True,
        "message": (
            f"Rolled back active champion from {rb.previous_version} to {rb.restored_version} "
            f"in {rb.rollback_recovery_ms:.2f} ms (deserialization: {rb.deserialization_latency_ms:.2f} ms)."
        ),
        "rollback": rb.to_dict(),
        "registry": registry.get_snapshot(),
    }


@app.post("/api/registry/health-check")
@_governed
def run_post_deployment_health_check(
    observed_f1: float,
    critical_f1_floor: float = DEFAULT_CRITICAL_F1_FLOOR,
    auto_rollback: bool = False,
) -> dict[str, Any]:
    """Evaluate active champion F1 against critical degradation floor and optionally auto-rollback."""
    try:
        registry = get_initialized_registry()
        hc = registry.check_post_deployment_health(
            observed_f1=observed_f1,
            critical_f1_floor=critical_f1_floor,
            auto_rollback=auto_rollback,
        )
    except RegistryError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Post-deployment health check failed: {e}",
        )

    return {
        "success": True,
        "message": hc.message,
        "health_check": hc.to_dict(),
        "registry": registry.get_snapshot(),
    }


@app.get("/api/scenarios")
@_governed
def get_available_scenarios() -> dict[str, Any]:
    """List pre-packaged Iteration 9 demonstration scenarios and any cached execution summaries."""
    catalog = list_scenarios()
    for entry in catalog:
        sid = entry["scenario_id"]
        cached = SCENARIO_RUN_CACHE.get(sid)
        entry["has_run"] = cached is not None
        entry["last_economic_ledger"] = (
            cached.economic_ledger.to_dict() if cached is not None else None
        )
    return {
        "scenarios": catalog,
        "executed_count": len(SCENARIO_RUN_CACHE),
        "cumulative_economic_ledger": aggregate_economic_ledgers(
            list(SCENARIO_RUN_CACHE.values())
        ).to_dict(),
    }


@app.get("/api/scenarios/ledger")
@_governed
def get_scenario_economic_ledger() -> dict[str, Any]:
    """Return cumulative Naive vs. SmartRetrain economic savings ledger across executed scenarios."""
    executed_runs = list(SCENARIO_RUN_CACHE.values())
    return {
        "executed_scenarios": [r.definition.scenario_id.value for r in executed_runs],
        "executed_count": len(executed_runs),
        "cumulative_economic_ledger": aggregate_economic_ledgers(executed_runs).to_dict(),
        "per_scenario_ledgers": {
            sid: res.economic_ledger.to_dict() for sid, res in SCENARIO_RUN_CACHE.items()
        },
    }


@app.post("/api/scenarios/{scenario_id}/run")
@_governed
def execute_demonstration_scenario(
    scenario_id: str,
    evaluate_candidate: bool = False,
    min_consecutive_degraded: Optional[int] = None,
    cooldown_batches: Optional[int] = None,
    min_labeled_samples: Optional[int] = None,
    max_retrain_cost_usd: Optional[float] = None,
    decay_threshold: Optional[float] = None,
    psi_threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Execute a demonstration using a verified snapshot of the active champion."""
    registry = get_initialized_registry()
    if registry.get_active_version() is None:
        raise HTTPException(status_code=404, detail="Champion baseline model not found. Train baseline model first.")

    if not SAMPLE_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample dataset file not found at {SAMPLE_PATH}.",
        )

    try:
        policy_cfg = PolicyConfig(
            decay_threshold=(
                decay_threshold if decay_threshold is not None else DEFAULT_DECAY_THRESHOLD
            ),
            drift_psi_threshold=(
                psi_threshold if psi_threshold is not None else DEFAULT_DRIFT_PSI_THRESHOLD
            ),
            stable_psi_threshold=DEFAULT_STABLE_PSI_THRESHOLD,
        )
        cost_cfg = CostAwarePolicyConfig(
            min_consecutive_degraded=(
                min_consecutive_degraded
                if min_consecutive_degraded is not None
                else DEFAULT_MIN_CONSECUTIVE_DEGRADED
            ),
            cooldown_batches=(
                cooldown_batches
                if cooldown_batches is not None
                else DEFAULT_COOLDOWN_BATCHES
            ),
            min_labeled_samples=(
                min_labeled_samples
                if min_labeled_samples is not None
                else DEFAULT_MIN_LABELED_SAMPLES
            ),
            max_retrain_cost_usd=max_retrain_cost_usd,
        )
    except PolicyGateError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )

    try:
        champion_model, champion_record, _ = registry.load_active_model()
        scenario_df, _ = _sample_snapshot()
        _, forecast_batches = generate_chronological_batches(scenario_df)
        run_res = run_scenario(
            scenario_id=scenario_id,
            dataset_path=SAMPLE_PATH,
            model_path=champion_record.artifact_path,
            champion_model=champion_model,
            baseline_f1=champion_record.baseline_f1_before(forecast_batches[0].metadata.start_date),
            df=scenario_df,
            policy_config=policy_cfg,
            cost_config=cost_cfg,
            scaling_model=CALIBRATED_SCALING_MODEL,
            evaluate_candidate=evaluate_candidate,
        )
    except HTTPException:
        raise
    except TrainingCapacityError:
        raise
    except ScenarioManagerError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scenario execution failed: {e}",
        )

    SCENARIO_RUN_CACHE[run_res.definition.scenario_id.value] = run_res
    cumulative_ledger = aggregate_economic_ledgers(list(SCENARIO_RUN_CACHE.values()))

    return {
        "success": True,
        "message": (
            f"Completed scenario '{run_res.definition.title}': SmartRetrain avoided "
            f"{run_res.economic_ledger.retrains_avoided}/{run_res.economic_ledger.naive_retrains} "
            f"retrains ({run_res.economic_ledger.retrain_reduction_pct:.1f}% reduction)."
        ),
        "model_version": champion_record.version_id,
        "model_sha256": champion_record.sha256,
        "run": run_res.to_dict(),
        "cumulative_economic_ledger": cumulative_ledger.to_dict(),
    }


@app.post("/api/batches/reset")
@_governed
def reset_batch_simulation() -> dict[str, Any]:
    """Reset the in-memory batch simulation stream, Iteration 6 ledger, Iteration 7 arena, and Iteration 9 scenario caches."""
    global _FITTED_DRIFT_DETECTOR, _RUNTIME_SCOPE
    run_id = get_execution_journal().reset_run()
    _RUNTIME_SCOPE = (str(get_configured_registry_path().resolve()), run_id)
    _clear_runtime_caches()
    return {
        "success": True,
        "message": "Chronological batch simulation stream reset successfully.",
    }
