"""SmartRetrain FastAPI Backend Application.

Exposes REST API endpoints for:
- Health checks
- Model artifact status inspection
- Development sample dataset inspection & validation
- Custom CSV upload validation
- Chronological baseline model training with runtime and RAM profiling
"""

import io
import math
import os
from pathlib import Path
from typing import Any, Optional
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from pydantic import BaseModel, Field

from src.data_engine.validator import (
    DataQualityError,
    SchemaValidationError,
    validate_dataset,
)
from src.data_engine.batch_generator import (
    BatchGenerationError,
    BatchMetadata,
    BatchSlice,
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
    DEFAULT_BASELINE_F1,
    PROVISIONAL_DECAY_THRESHOLD,
    BatchPerformanceResult,
    PerformanceEvaluationError,
    PerformanceStatus,
    evaluate_batch_performance,
)
from src.cost_engine.policy_gate import (
    DEFAULT_DECAY_THRESHOLD,
    DEFAULT_DRIFT_PSI_THRESHOLD,
    DEFAULT_STABLE_PSI_THRESHOLD,
    PolicyAction,
    PolicyConfig,
    PolicyDecision,
    PolicyGateError,
    PolicyRuleKey,
    evaluate_retraining_policy,
)
from src.model_engine.trainer import (
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TARGET_COLUMN,
    DataSplitError,
    ModelEngineError,
    ModelTrainingError,
    load_trained_model,
    train_baseline_model,
)

SAMPLE_PATH = Path("data/raw/sample_freshretail_50k.csv")

app = FastAPI(
    title="SmartRetrain API",
    version="1.0.0",
    description="Backend API for SmartRetrain Cost-Aware Retraining Pipeline (Iteration 1 MVP)",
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


# In-memory batch execution storage (batch_id -> BatchPredictionResult)
# Preserves chronological batch inference states in memory without requiring a database in Iteration 2.
PROCESSED_BATCHES: dict[int, BatchPredictionResult] = {}
PROCESSED_DRIFT: dict[int, BatchDriftReport] = {}
PROCESSED_PERFORMANCE: dict[int, BatchPerformanceResult] = {}
PROCESSED_POLICY: dict[int, PolicyDecision] = {}
PROCESSED_POLICY_CONFIG: dict[int, PolicyConfig] = {}


def serialize_policy_with_config(
    policy_decision: Optional[PolicyDecision],
    policy_config: Optional[PolicyConfig],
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
    return data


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
    )

# Cached fitted FeatureDriftDetector instance locked on chronological reference window
_FITTED_DRIFT_DETECTOR: Optional[FeatureDriftDetector] = None


def get_fitted_drift_detector() -> FeatureDriftDetector:
    """Resolve or initialize the drift detector fitted on the reference baseline window."""
    global _FITTED_DRIFT_DETECTOR
    if _FITTED_DRIFT_DETECTOR is None:
        if not SAMPLE_PATH.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Sample dataset file not found at {SAMPLE_PATH}.",
            )
        try:
            df = pd.read_csv(SAMPLE_PATH)
            ref_df, _ = generate_chronological_batches(df)
            detector = FeatureDriftDetector(num_bins=10, epsilon=1e-4)
            detector.fit(ref_df)
            _FITTED_DRIFT_DETECTOR = detector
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
def get_model_status() -> dict[str, Any]:
    """Inspect the persistent model artifact on disk without loading automatically on page load."""
    model_path = get_configured_model_path()
    if not model_path.is_file():
        return {
            "exists": False,
            "model_path": str(model_path),
            "status": "not_trained",
            "message": "No baseline model artifact saved yet.",
            "file_size_kb": None,
            "architecture": None,
        }

    try:
        model = load_trained_model(model_path)
        size_kb = round(model_path.stat().st_size / 1024, 2)
        return {
            "exists": True,
            "model_path": str(model_path),
            "status": "active",
            "message": "Baseline Champion Model is persisted and operational.",
            "file_size_kb": size_kb,
            "architecture": type(model).__name__,
        }
    except Exception as e:
        return {
            "exists": True,
            "model_path": str(model_path),
            "status": "corrupted",
            "message": f"Artifact exists but could not be loaded: {e}",
            "file_size_kb": round(model_path.stat().st_size / 1024, 2),
            "architecture": None,
        }


@app.get("/api/dataset/sample/summary")
def get_sample_dataset_summary() -> dict[str, Any]:
    """Load and inspect the committed FreshRetailNet-50K development sample."""
    if not SAMPLE_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample dataset file not found at {SAMPLE_PATH}.",
        )

    try:
        df = pd.read_csv(SAMPLE_PATH)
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
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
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

    try:
        df = pd.read_csv(SAMPLE_PATH)
        model_output_path = get_configured_model_path()
        result = train_baseline_model(
            df=df,
            model_output_path=model_output_path,
            val_ratio=0.33,
            random_state=42,
            n_estimators=100,
            n_jobs=-1,
            validate_input=True,
        )
        return {
            "success": True,
            "message": f"Champion Model v1 trained and saved to {result.model_path}",
            "result": result.to_dict(),
        }
    except (SchemaValidationError, DataQualityError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Data contract validation failed: {e}",
        )
    except DataSplitError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Chronological splitting failed: {e}",
        )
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
async def train_model_from_uploaded_file(file: UploadFile = File(...)) -> dict[str, Any]:
    """Train the baseline model using an uploaded CSV file."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV files are supported.",
        )

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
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
            n_jobs=-1,
            validate_input=True,
        )
        return {
            "success": True,
            "message": f"Champion Model v1 trained and saved to {result.model_path}",
            "result": result.to_dict(),
        }
    except (SchemaValidationError, DataQualityError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Validation failed: {e}",
        )
    except DataSplitError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Splitting failed: {e}",
        )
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
        df = pd.read_csv(SAMPLE_PATH)
        ref_df, batches = generate_chronological_batches(df)

        ref_date_series = ref_df[DEFAULT_DATE_COLUMN]
        ref_stockout_rate = (
            float(ref_df[DEFAULT_TARGET_COLUMN].mean())
            if DEFAULT_TARGET_COLUMN in ref_df.columns
            else None
        )

        reference_window = {
            "row_count": len(ref_df),
            "start_date": str(ref_date_series.min()),
            "end_date": str(ref_date_series.max()),
            "unique_dates": int(ref_date_series.nunique()),
            "stockout_incidence": round(ref_stockout_rate, 4) if ref_stockout_rate is not None else None,
            "baseline_f1": DEFAULT_BASELINE_F1,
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
                    )
                    if is_processed
                    else None
                ),
            }
            batch_list.append(b_dict)

        model_path = get_configured_model_path()
        model_ready = model_path.is_file()

        return {
            "dataset_source": "Development Sample (FreshRetailNet-50K)",
            "total_rows": len(df),
            "reference_window": reference_window,
            "batches": batch_list,
            "total_batches": len(batches),
            "processed_count": len(PROCESSED_BATCHES),
            "next_batch_id": next_batch_id,
            "model_ready": model_ready,
        }
    except (TemporalValidationError, BatchGenerationError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch generation failed: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate batch summary: {e}",
        )


@app.post("/api/batches/{batch_id}/predict")
def predict_batch(
    batch_id: int,
    decay_threshold: Optional[float] = None,
    drift_psi_threshold: Optional[float] = None,
    stable_psi_threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Score incoming chronological batch slice using the fixed Champion baseline model.

    Enforces strict chronological sequence: Batch 1 must be processed before Batch 2.
    Safe against repeated requests (idempotent duplicate detection).
    """
    if batch_id < 1 or batch_id > 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid batch ID {batch_id}. Expected batch 1 or 2.",
        )

    # Validate optional policy threshold query parameters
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

    effective_decay = decay_threshold if decay_threshold is not None else DEFAULT_DECAY_THRESHOLD
    effective_config = PolicyConfig(
        decay_threshold=effective_decay,
        stable_psi_threshold=resolved_stable,
        drift_psi_threshold=resolved_drift,
    )
    has_override = any(arg is not None for arg in (decay_threshold, drift_psi_threshold, stable_psi_threshold))

    # Check model artifact availability
    model_path = get_configured_model_path()
    if not model_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Champion baseline model not found at {model_path}. Train baseline model before processing batches.",
        )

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

        # If valid threshold overrides are provided, reuse cached drift & performance telemetry
        # and update threshold-dependent performance metadata and policy decision without re-running model inference.
        if has_override:
            if cached_config != effective_config:
                updated_perf = resolve_performance_with_decay_threshold(cached_perf, effective_decay)
                policy_decision = evaluate_retraining_policy(
                    drift_report=cached_drift,
                    performance_result=updated_perf,
                    batch_id=batch_id,
                    config=effective_config,
                )
                if updated_perf is not None:
                    PROCESSED_PERFORMANCE[batch_id] = updated_perf
                PROCESSED_POLICY[batch_id] = policy_decision
                PROCESSED_POLICY_CONFIG[batch_id] = effective_config
                current_perf = updated_perf
            else:
                policy_decision = PROCESSED_POLICY.get(batch_id)
                current_perf = cached_perf
            current_config = effective_config
        else:
            policy_decision = PROCESSED_POLICY.get(batch_id)
            current_perf = cached_perf
            current_config = cached_config if cached_config is not None else effective_config

        return {
            "success": True,
            "already_processed": True,
            "batch_id": batch_id,
            "message": f"Batch {batch_id} has already been evaluated against Champion Model v1.",
            "result": cached_result.to_dict(),
            "drift": cached_drift.to_dict() if cached_drift is not None else None,
            "performance": current_perf.to_dict() if current_perf is not None else None,
            "policy": serialize_policy_with_config(policy_decision, current_config),
        }

    # Load model (strictly read-only)
    try:
        model = load_trained_model(model_path)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load baseline model artifact: {e}",
        )

    # Load sample data and generate target batch slice
    if not SAMPLE_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample dataset file not found at {SAMPLE_PATH}.",
        )

    try:
        df = pd.read_csv(SAMPLE_PATH)
        _, batches = generate_chronological_batches(df)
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
        eval_result = score_batch(model, target_batch)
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
            baseline_f1=DEFAULT_BASELINE_F1,
            decay_threshold=effective_decay,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Performance evaluation failed on Batch {batch_id}: {e}",
        )

    # Evaluate retraining policy gate decision on batch monitoring signals
    try:
        policy_decision = evaluate_retraining_policy(
            drift_report=drift_report,
            performance_result=perf_result,
            batch_id=batch_id,
            config=effective_config,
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

    # Atomic state commit: record evaluation, drift, performance, policy, and config states
    PROCESSED_BATCHES[batch_id] = eval_result
    PROCESSED_DRIFT[batch_id] = drift_report
    PROCESSED_PERFORMANCE[batch_id] = perf_result
    PROCESSED_POLICY[batch_id] = policy_decision
    PROCESSED_POLICY_CONFIG[batch_id] = effective_config

    return {
        "success": True,
        "already_processed": False,
        "batch_id": batch_id,
        "message": f"Batch {batch_id} ({eval_result.start_date} to {eval_result.end_date}) successfully scored against Champion Model v1.",
        "result": eval_result.to_dict(),
        "drift": drift_report.to_dict(),
        "performance": perf_result.to_dict(),
        "policy": serialize_policy_with_config(policy_decision, effective_config),
    }


@app.post("/api/batches/reset")
def reset_batch_simulation() -> dict[str, Any]:
    """Reset the in-memory batch simulation stream state."""
    PROCESSED_BATCHES.clear()
    PROCESSED_DRIFT.clear()
    PROCESSED_PERFORMANCE.clear()
    PROCESSED_POLICY.clear()
    PROCESSED_POLICY_CONFIG.clear()
    return {
        "success": True,
        "message": "Chronological batch simulation stream reset successfully.",
    }
