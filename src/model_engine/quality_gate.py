"""SmartRetrain Model Engine: Candidate Quality Gate (Iteration 7 - Stage 7A).

Enforces strict dual-validation gating before a newly trained Candidate Model can be
approved for promotion over the active Champion Model:
- Evaluates Champion and Candidate on the EXACT same held-out chronological validation split
  using identical positive-class metric definitions (F1, Precision, Recall).
- Anti-Leakage Enforcement: Never evaluates a candidate on its own training dates.
- Dual Acceptance Gates:
  1. F1 Improvement Gate: Candidate F1 must beat Champion F1 by >= +0.03 (configurable).
  2. Recall Safety Floor: Candidate Recall must remain >= 0.75 (configurable), regardless of F1.
- Policy Gate Enforcement: Orchestrated candidate training executes ONLY when the retraining
  policy gate emits APPROVE_RETRAINING.
- Champion Isolation: Rejected (or unpromoted) candidates leave Champion v1 strictly intact.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Any, Optional, Sequence
from uuid import uuid4
import numpy as np
import pandas as pd

from src.model_engine.metadata import dataframe_fingerprint
from src.model_engine.artifacts import ArtifactIntegrityError, read_model_artifact
from src.cost_engine.policy_gate import PolicyDecision
from src.cost_engine.pricing_proxy import estimate_cost_from_profile
from src.model_engine.trainer import (
    DEFAULT_CANDIDATE_MODEL_PATH,
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_MODEL_PATH,
    DEFAULT_TARGET_COLUMN,
    ModelEngineError,
    TrainResult,
    evaluate_model,
    split_temporal_data,
    train_candidate_model,
)


DEFAULT_MIN_F1_IMPROVEMENT: float = 0.03
DEFAULT_MIN_RECALL_FLOOR: float = 0.75
_FLOAT_TOLERANCE: float = 1e-12


class QualityGateError(ModelEngineError, ValueError):
    """Raised when quality gate inputs, thresholds, policy approval, or split isolation are invalid."""
    pass


class QualityGateStatus(str, Enum):
    """Binary promotion verdict from the dual-validation candidate quality gate."""
    PROMOTED = "PROMOTED"
    REJECTED = "REJECTED"


class QualityGateReasonKey(str, Enum):
    """Stable machine-readable reason key explaining the candidate quality gate outcome."""
    CANDIDATE_PROMOTED = "CANDIDATE_PROMOTED"
    F1_IMPROVEMENT_INSUFFICIENT = "F1_IMPROVEMENT_INSUFFICIENT"
    RECALL_SAFETY_FLOOR_VIOLATED = "RECALL_SAFETY_FLOOR_VIOLATED"
    BOTH_GATES_FAILED = "BOTH_GATES_FAILED"


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


@dataclass(frozen=True)
class QualityGateConfig:
    """Configurable acceptance boundaries for Candidate vs. Champion validation.

    Attributes:
        min_f1_improvement: Minimum required absolute F1 gain (candidate_f1 - champion_f1).
            Default: +0.03.
        min_recall_floor: Minimum required Candidate Recall safety floor in [0.0, 1.0].
            Default: 0.75.
    """
    min_f1_improvement: float = DEFAULT_MIN_F1_IMPROVEMENT
    min_recall_floor: float = DEFAULT_MIN_RECALL_FLOOR

    def __post_init__(self) -> None:
        if not _is_finite_number(self.min_f1_improvement) or float(self.min_f1_improvement) < 0.0:
            raise QualityGateError(
                f"min_f1_improvement must be a non-negative finite number, got {self.min_f1_improvement}."
            )
        if (
            not _is_finite_number(self.min_recall_floor)
            or float(self.min_recall_floor) < 0.0
            or float(self.min_recall_floor) > 1.0
        ):
            raise QualityGateError(
                f"min_recall_floor must be a finite number in [0.0, 1.0], got {self.min_recall_floor}."
            )
        object.__setattr__(self, "min_f1_improvement", float(self.min_f1_improvement))
        object.__setattr__(self, "min_recall_floor", float(self.min_recall_floor))

    def to_dict(self) -> dict[str, float]:
        """Serialize quality gate configuration to JSON-safe dictionary."""
        return {
            "min_f1_improvement": self.min_f1_improvement,
            "min_recall_floor": self.min_recall_floor,
        }


@dataclass(frozen=True)
class ModelBenchmarkMetrics:
    """Supervised classification metrics evaluated on the shared held-out validation split."""
    f1: float
    precision: float
    recall: float
    validation_rows: int
    positive_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "f1": round(float(self.f1), 4),
            "precision": round(float(self.precision), 4),
            "recall": round(float(self.recall), 4),
            "validation_rows": int(self.validation_rows),
            "positive_rate": round(float(self.positive_rate), 4),
        }


@dataclass(frozen=True)
class QualityGateResult:
    """Immutable audit record of Champion vs. Candidate quality gate evaluation."""
    decision: QualityGateStatus
    reason_key: QualityGateReasonKey
    reason: str
    champion_metrics: ModelBenchmarkMetrics
    candidate_metrics: ModelBenchmarkMetrics
    f1_delta: float
    precision_delta: float
    recall_delta: float
    f1_gate_passed: bool
    recall_gate_passed: bool
    champion_preserved: bool
    config: QualityGateConfig
    validation_date_range: Optional[tuple[str, str]] = None
    candidate_path: Optional[str] = None
    champion_path: Optional[str] = None
    training_profile: Optional[dict[str, Any]] = None
    training_cost_estimate: Optional[dict[str, Any]] = None
    candidate_sha256: Optional[str] = None
    champion_sha256: Optional[str] = None
    champion_version: Optional[str] = None
    evaluation_id: str = field(default_factory=lambda: uuid4().hex)
    validation_data_sha256: Optional[str] = None

    @property
    def is_promoted(self) -> bool:
        return self.decision == QualityGateStatus.PROMOTED

    @property
    def is_rejected(self) -> bool:
        return self.decision == QualityGateStatus.REJECTED

    def to_dict(self) -> dict[str, Any]:
        """Convert quality gate verdict to strictly JSON-safe dictionary."""
        return {
            "decision": self.decision.value,
            "reason_key": self.reason_key.value,
            "reason": self.reason,
            "is_promoted": self.is_promoted,
            "champion_preserved": self.champion_preserved,
            "champion_metrics": self.champion_metrics.to_dict(),
            "candidate_metrics": self.candidate_metrics.to_dict(),
            "deltas": {
                "f1_delta": round(float(self.f1_delta), 4),
                "precision_delta": round(float(self.precision_delta), 4),
                "recall_delta": round(float(self.recall_delta), 4),
            },
            "checks": {
                "f1_gate_passed": self.f1_gate_passed,
                "recall_gate_passed": self.recall_gate_passed,
            },
            "config": self.config.to_dict(),
            "validation_date_range": list(self.validation_date_range) if self.validation_date_range is not None else None,
            "evaluation_id": self.evaluation_id,
            "validation_data_sha256": self.validation_data_sha256,
            "candidate_sha256": self.candidate_sha256,
            "champion_sha256": self.champion_sha256,
            "champion_version": self.champion_version,
            "candidate_path": self.candidate_path,
            "champion_path": self.champion_path,
            "training_profile": self.training_profile,
            "training_cost_estimate": self.training_cost_estimate,
        }


def evaluate_candidate_quality_gate(
    champion_model: Any,
    candidate_model: Any,
    X_val: pd.DataFrame | np.ndarray,
    y_val: pd.Series | np.ndarray | Sequence[int],
    config: Optional[QualityGateConfig] = None,
    validation_date_range: Optional[tuple[str, str]] = None,
    train_max_date: Optional[str] = None,
    val_min_date: Optional[str] = None,
    candidate_path: Optional[str] = None,
    champion_path: Optional[str] = None,
    training_profile: Optional[dict[str, Any]] = None,
    training_cost_estimate: Optional[dict[str, Any]] = None,
    champion_version: Optional[str] = None,
) -> QualityGateResult:
    """Evaluate Champion vs. Candidate on an identical held-out validation split.

    Both models are scored using `evaluate_model()` on the exact same `(X_val, y_val)`
    partition so comparisons are fair and scientifically valid.

    Args:
        champion_model: Active production champion estimator implementing `.predict()`.
        candidate_model: Newly trained candidate estimator implementing `.predict()`.
        X_val: Held-out validation feature matrix.
        y_val: Ground-truth binary validation targets matching X_val.
        config: Optional QualityGateConfig (defaults: min_f1_improvement=0.03, min_recall_floor=0.75).
        validation_date_range: Optional (start_date, end_date) strings for audit provenance.
        train_max_date: Optional latest training date; if supplied with val_min_date, strictly enforces
            train_max_date < val_min_date to prevent evaluating candidates on training data.
        val_min_date: Optional earliest validation date.
        candidate_path: Optional trusted artifact to load and benchmark; its hash binds the verdict.
        champion_path: Optional trusted champion artifact to load and benchmark.
        training_profile: Optional serialized ProfileResult dictionary from candidate training.
        training_cost_estimate: Optional serialized ComputeCostEstimate dictionary.
        champion_version: Registry version evaluated; required with both artifact paths for promotion.

    Returns:
        Immutable QualityGateResult with PROMOTED or REJECTED verdict and delta metrics.

    Raises:
        QualityGateError: If models lack `.predict()`, validation data is empty/mismatched,
            or temporal overlap between training and validation is detected.
    """
    cfg = config if config is not None else QualityGateConfig()

    if champion_model is None or not hasattr(champion_model, "predict"):
        raise QualityGateError("champion_model must be a fitted estimator implementing .predict().")
    if candidate_model is None or not hasattr(candidate_model, "predict"):
        raise QualityGateError("candidate_model must be a fitted estimator implementing .predict().")

    if X_val is None or y_val is None:
        raise QualityGateError("Validation features (X_val) and ground-truth labels (y_val) are required.")

    n_x = len(X_val)
    y_arr = np.asarray(y_val)
    if n_x == 0 or len(y_arr) == 0:
        raise QualityGateError("Validation split is empty; cannot run candidate quality gate.")
    if n_x != len(y_arr):
        raise QualityGateError(
            f"Validation length mismatch: X_val has {n_x} rows, y_val has {len(y_arr)} rows."
        )

    if train_max_date is not None and val_min_date is not None:
        if str(train_max_date) >= str(val_min_date):
            raise QualityGateError(
                f"Temporal leakage violation: validation split starts on '{val_min_date}', "
                f"which overlaps or precedes training max date '{train_max_date}'. "
                f"Candidates must never be evaluated on training data."
            )

    # When artifact paths are supplied, benchmark exactly the bytes identified by
    # the verdict. In-memory-only comparisons remain supported but not promotable.
    champion_sha = candidate_sha = None
    try:
        if champion_path is not None:
            champion_model, champion_sha, _ = read_model_artifact(champion_path)
        if candidate_path is not None:
            candidate_model, candidate_sha, _ = read_model_artifact(candidate_path)
    except ArtifactIntegrityError as exc:
        raise QualityGateError(str(exc)) from exc

    # Evaluate both models identically on the exact same held-out validation split
    champ_raw = evaluate_model(champion_model, X_val, y_val)
    cand_raw = evaluate_model(candidate_model, X_val, y_val)

    pos_rate = float(np.mean(y_arr == 1))
    champion_metrics = ModelBenchmarkMetrics(
        f1=float(champ_raw["f1"]),
        precision=float(champ_raw["precision"]),
        recall=float(champ_raw["recall"]),
        validation_rows=n_x,
        positive_rate=pos_rate,
    )
    candidate_metrics = ModelBenchmarkMetrics(
        f1=float(cand_raw["f1"]),
        precision=float(cand_raw["precision"]),
        recall=float(cand_raw["recall"]),
        validation_rows=n_x,
        positive_rate=pos_rate,
    )

    f1_delta = candidate_metrics.f1 - champion_metrics.f1
    precision_delta = candidate_metrics.precision - champion_metrics.precision
    recall_delta = candidate_metrics.recall - champion_metrics.recall

    f1_gate_passed = (f1_delta + _FLOAT_TOLERANCE) >= cfg.min_f1_improvement
    recall_gate_passed = (candidate_metrics.recall + _FLOAT_TOLERANCE) >= cfg.min_recall_floor

    if f1_gate_passed and recall_gate_passed:
        decision = QualityGateStatus.PROMOTED
        reason_key = QualityGateReasonKey.CANDIDATE_PROMOTED
        champion_preserved = False
        reason = (
            f"CANDIDATE PROMOTED: Candidate F1 ({candidate_metrics.f1:.4f}) exceeded Champion F1 "
            f"({champion_metrics.f1:.4f}) by {f1_delta:+.4f} (>= +{cfg.min_f1_improvement:.2f}) "
            f"and satisfied the Recall safety floor ({candidate_metrics.recall:.4f} >= "
            f"{cfg.min_recall_floor:.2f}) on {n_x:,} held-out validation rows."
        )
    elif not f1_gate_passed and not recall_gate_passed:
        decision = QualityGateStatus.REJECTED
        reason_key = QualityGateReasonKey.BOTH_GATES_FAILED
        champion_preserved = True
        reason = (
            f"CANDIDATE REJECTED (Champion v1 preserved): Candidate failed both gates — "
            f"F1 delta ({f1_delta:+.4f}) is below required +{cfg.min_f1_improvement:.2f} margin "
            f"(Candidate {candidate_metrics.f1:.4f} vs Champion {champion_metrics.f1:.4f}) AND "
            f"Candidate Recall ({candidate_metrics.recall:.4f}) fell below safety floor "
            f"({cfg.min_recall_floor:.2f})."
        )
    elif not recall_gate_passed:
        decision = QualityGateStatus.REJECTED
        reason_key = QualityGateReasonKey.RECALL_SAFETY_FLOOR_VIOLATED
        champion_preserved = True
        reason = (
            f"CANDIDATE REJECTED (Champion v1 preserved): Recall safety floor violated — "
            f"Candidate Recall ({candidate_metrics.recall:.4f}) is below minimum safety floor "
            f"({cfg.min_recall_floor:.2f}), regardless of F1 delta ({f1_delta:+.4f})."
        )
    else:
        decision = QualityGateStatus.REJECTED
        reason_key = QualityGateReasonKey.F1_IMPROVEMENT_INSUFFICIENT
        champion_preserved = True
        reason = (
            f"CANDIDATE REJECTED (Champion v1 preserved): Insufficient F1 improvement — "
            f"Candidate F1 ({candidate_metrics.f1:.4f}) vs Champion F1 ({champion_metrics.f1:.4f}) "
            f"yields delta {f1_delta:+.4f}, below required +{cfg.min_f1_improvement:.2f} threshold."
        )

    return QualityGateResult(
        decision=decision,
        validation_data_sha256=dataframe_fingerprint(pd.DataFrame(X_val).assign(__evaluation_target__=y_arr)),
        reason_key=reason_key,
        reason=reason,
        champion_metrics=champion_metrics,
        candidate_metrics=candidate_metrics,
        f1_delta=f1_delta,
        precision_delta=precision_delta,
        recall_delta=recall_delta,
        f1_gate_passed=f1_gate_passed,
        recall_gate_passed=recall_gate_passed,
        champion_preserved=champion_preserved,
        config=cfg,
        validation_date_range=validation_date_range,
        candidate_path=candidate_path,
        champion_path=champion_path,
        candidate_sha256=candidate_sha,
        champion_sha256=champion_sha,
        champion_version=champion_version,
        training_profile=training_profile,
        training_cost_estimate=training_cost_estimate,
    )


def train_and_gate_candidate(
    accumulated_df: pd.DataFrame,
    champion_model: Any,
    policy_decision: PolicyDecision,
    candidate_output_path: str | Path = DEFAULT_CANDIDATE_MODEL_PATH,
    champion_path: str | Path = DEFAULT_MODEL_PATH,
    gate_config: Optional[QualityGateConfig] = None,
    feature_columns: Optional[Sequence[str]] = None,
    target_column: str = DEFAULT_TARGET_COLUMN,
    date_column: str = DEFAULT_DATE_COLUMN,
    val_ratio: float = 0.33,
    random_state: int = 42,
    n_estimators: int = 100,
    n_jobs: Optional[int] = -1,
    validate_input: bool = True,
    champion_version: Optional[str] = None,
) -> tuple[TrainResult, QualityGateResult]:
    """Policy-gated orchestration: train isolated candidate on accumulated data and run Quality Gate.

    The candidate output path is a naming template; the actual path is returned
    in TrainResult.model_path under a unique candidates/<run-id>/ directory.
    Supply champion_version when the resulting verdict will be used for promotion.

    Enforces:
    1. Candidate training executes ONLY when `policy_decision.is_retraining_approved` is True.
    2. Candidate serializes to an isolated artifact path (never overwrites Champion v1).
    3. Champion and Candidate are benchmarked on the identical held-out chronological validation
       split produced by `split_temporal_data()`, with strict train_max_date < val_min_date check.
    4. Captures empirical candidate training runtime/RAM (`ProfileResult`) and AWS c5.xlarge
       proxy cost (`estimate_cost_from_profile`).

    Returns:
        Tuple of (TrainResult, QualityGateResult).

    Raises:
        QualityGateError: If policy_decision did not approve retraining or gating inputs fail.
    """
    if policy_decision is None or not isinstance(policy_decision, PolicyDecision):
        raise QualityGateError("A valid PolicyDecision is required to authorize candidate training.")

    if not policy_decision.is_retraining_approved:
        raise QualityGateError(
            f"Candidate training blocked: policy gate action is '{policy_decision.action.value}' "
            f"({policy_decision.rule_key.value}). Candidate training executes only when policy "
            f"approves retraining (APPROVE_RETRAINING)."
        )

    features = list(feature_columns) if feature_columns is not None else list(DEFAULT_FEATURE_COLUMNS)

    # Treat the requested candidate path as a naming template. Each evaluation
    # gets its own run directory so a later run cannot replace an earlier model.
    requested_path = Path(candidate_output_path)
    if requested_path.resolve() == Path(champion_path).resolve():
        raise QualityGateError("Candidate path conflicts with champion path.")
    candidate_output_path = requested_path.parent / "candidates" / uuid4().hex / requested_path.name

    # 1. Train isolated candidate model with profiling and atomic serialization
    train_result = train_candidate_model(
        df=accumulated_df,
        model_output_path=candidate_output_path,
        champion_path=champion_path,
        feature_columns=features,
        target_column=target_column,
        date_column=date_column,
        val_ratio=val_ratio,
        random_state=random_state,
        n_estimators=n_estimators,
        n_jobs=n_jobs,
        validate_input=validate_input,
    )

    # 2. Reproduce the exact held-out chronological validation split for head-to-head comparison
    train_df, val_df = split_temporal_data(
        accumulated_df,
        val_ratio=val_ratio,
        date_col=date_column,
    )
    X_val = val_df[features]
    y_val = val_df[target_column]

    train_max_date = str(train_df[date_column].max())
    val_min_date = str(val_df[date_column].min())
    val_max_date = str(val_df[date_column].max())

    # 3. Compute proxy cloud cost from actual measured training profile
    cost_estimate = estimate_cost_from_profile(train_result.profile)

    # 4. Run dual-validation quality gate comparing Champion vs. Candidate on identical val_df
    gate_result = evaluate_candidate_quality_gate(
        champion_model=champion_model,
        candidate_model=train_result.model,
        X_val=X_val,
        y_val=y_val,
        config=gate_config,
        validation_date_range=(val_min_date, val_max_date),
        train_max_date=train_max_date,
        val_min_date=val_min_date,
        candidate_path=str(train_result.model_path),
        champion_path=str(champion_path),
        training_profile=train_result.profile.to_dict(),
        training_cost_estimate=cost_estimate.to_dict(),
        champion_version=champion_version,
    )

    return train_result, gate_result
