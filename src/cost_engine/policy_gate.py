"""SmartRetrain Cost Engine: Basic Retraining Policy Gate (Iteration 5 - Stage 5A).

Converts empirical distribution drift and supervised performance monitoring signals
into an explicit, explainable, and auditable retraining decision:
- SKIP: System healthy or virtual drift (compute saved).
- WAIT: Awaiting delayed labels or moderate drift observation watchlist.
- APPROVE_RETRAINING: Verified performance degradation (with feature drift or silent concept drift).

Strict Decision Precedence Rules:
1. Confirmed performance degradation takes precedence over feature stability.
   If ground-truth labels are available and signed Delta F1 meets or exceeds the degradation threshold,
   return APPROVE_RETRAINING, even when feature drift is absent.
2. Missing or insufficient performance evidence must never be treated as healthy.
   Return WAIT when labels or required performance metrics are unavailable. Record whether drift
   is present or absent in the audit reason.
3. If performance is verified as healthy and monitored features are stable,
   return SKIP with rule key SYSTEM_HEALTHY.
4. If performance is verified as healthy but material feature drift is detected,
   return SKIP with rule key VIRTUAL_DRIFT. Explains that drift alone does not establish
   performance degradation and that retraining compute is being avoided.
5. If performance is verified as healthy but feature drift is moderate,
   return WAIT with rule key MODERATE_DRIFT_WATCHLIST, following watchlist behavior.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Optional

from src.cost_engine.pricing_proxy import (
    ESTIMATE_UNAVAILABLE_LABEL,
    ComputeCostEstimate,
)
from src.data_engine.batch_generator import DEFAULT_MIN_LABELED_SAMPLES
from src.monitoring.drift_detector import BatchDriftReport, DriftStatus
from src.monitoring.performance import (
    DEFAULT_BASELINE_F1,
    PROVISIONAL_DECAY_THRESHOLD,
    BatchPerformanceResult,
    PerformanceStatus,
)


class PolicyGateError(Exception):
    """Raised when policy configuration or input parameters are invalid."""
    pass


class PolicyAction(str, Enum):
    """Actionable decision output from the retraining policy gate."""
    SKIP = "SKIP"
    WAIT = "WAIT"
    APPROVE_RETRAINING = "APPROVE_RETRAINING"


class PolicyRuleKey(str, Enum):
    """Stable rule keys identifying the specific logic branch that triggered the decision."""
    # Retraining Approved (Degradation confirmed)
    PERFORMANCE_DEGRADATION = "PERFORMANCE_DEGRADATION"
    SILENT_CONCEPT_DRIFT = "SILENT_CONCEPT_DRIFT"

    # Performance Verified Healthy
    SYSTEM_HEALTHY = "SYSTEM_HEALTHY"
    VIRTUAL_DRIFT = "VIRTUAL_DRIFT"
    MODERATE_DRIFT_WATCHLIST = "MODERATE_DRIFT_WATCHLIST"

    # Performance Evidence Missing or Incomplete (Awaiting Ground Truth)
    UNLABELED_STABLE = "UNLABELED_STABLE"
    UNLABELED_DRIFT = "UNLABELED_DRIFT"
    UNLABELED_MODERATE_DRIFT = "UNLABELED_MODERATE_DRIFT"
    INSUFFICIENT_METRICS = "INSUFFICIENT_METRICS"

    # Iteration 6: Cost-Aware Stateful Guards
    TRANSIENT_DEGRADATION_WATCHLIST = "TRANSIENT_DEGRADATION_WATCHLIST"
    COOLDOWN_ACTIVE = "COOLDOWN_ACTIVE"
    INSUFFICIENT_LABELED_VOLUME = "INSUFFICIENT_LABELED_VOLUME"
    COST_BENEFIT_UNJUSTIFIED = "COST_BENEFIT_UNJUSTIFIED"


# Default thresholds matching monitoring engine constants
DEFAULT_DECAY_THRESHOLD: float = PROVISIONAL_DECAY_THRESHOLD  # 0.15
DEFAULT_STABLE_PSI_THRESHOLD: float = 0.10
DEFAULT_DRIFT_PSI_THRESHOLD: float = 0.25

# Iteration 6 cost-aware guard defaults
DEFAULT_MIN_CONSECUTIVE_DEGRADED: int = 2
DEFAULT_COOLDOWN_BATCHES: int = 3


@dataclass(frozen=True)
class PolicyConfig:
    """Configurable thresholds for retraining policy evaluation.

    Attributes:
        decay_threshold: Performance drop delta_F1 threshold for degradation (default: 0.15).
        stable_psi_threshold: Upper PSI bound for stable distribution (default: 0.10).
        drift_psi_threshold: Lower PSI bound for material feature drift (default: 0.25).
    """
    decay_threshold: float = DEFAULT_DECAY_THRESHOLD
    stable_psi_threshold: float = DEFAULT_STABLE_PSI_THRESHOLD
    drift_psi_threshold: float = DEFAULT_DRIFT_PSI_THRESHOLD

    def __post_init__(self) -> None:
        if self.decay_threshold < 0:
            raise PolicyGateError(f"decay_threshold must be non-negative, got {self.decay_threshold}.")
        if self.stable_psi_threshold < 0:
            raise PolicyGateError(f"stable_psi_threshold must be non-negative, got {self.stable_psi_threshold}.")
        if self.drift_psi_threshold <= self.stable_psi_threshold:
            raise PolicyGateError(
                f"drift_psi_threshold ({self.drift_psi_threshold}) must exceed "
                f"stable_psi_threshold ({self.stable_psi_threshold})."
            )


@dataclass(frozen=True)
class CostAwarePolicyConfig:
    """Configurable Iteration 6 stateful and economic guardrails for retraining decisions.

    Attributes:
        min_consecutive_degraded: Minimum consecutive degraded batches required before
            approving retraining (persistence filter, default: 2).
        cooldown_batches: Minimum full batches required between retraining executions (default: 3).
        min_labeled_samples: Minimum cumulative new labeled samples required since baseline
            or last retraining event (default: 500).
        max_retrain_cost_usd: Optional proxy USD ceiling above which retraining is skipped.
    """
    min_consecutive_degraded: int = DEFAULT_MIN_CONSECUTIVE_DEGRADED
    cooldown_batches: int = DEFAULT_COOLDOWN_BATCHES
    min_labeled_samples: int = DEFAULT_MIN_LABELED_SAMPLES
    max_retrain_cost_usd: Optional[float] = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.min_consecutive_degraded, int)
            or isinstance(self.min_consecutive_degraded, bool)
            or self.min_consecutive_degraded < 1
        ):
            raise PolicyGateError(
                f"min_consecutive_degraded must be an integer >= 1, got {self.min_consecutive_degraded}."
            )
        if (
            not isinstance(self.cooldown_batches, int)
            or isinstance(self.cooldown_batches, bool)
            or self.cooldown_batches < 0
        ):
            raise PolicyGateError(
                f"cooldown_batches must be a non-negative integer, got {self.cooldown_batches}."
            )
        if (
            not isinstance(self.min_labeled_samples, int)
            or isinstance(self.min_labeled_samples, bool)
            or self.min_labeled_samples < 0
        ):
            raise PolicyGateError(
                f"min_labeled_samples must be a non-negative integer, got {self.min_labeled_samples}."
            )
        if self.max_retrain_cost_usd is not None:
            if (
                isinstance(self.max_retrain_cost_usd, bool)
                or not isinstance(self.max_retrain_cost_usd, (int, float))
                or not math.isfinite(float(self.max_retrain_cost_usd))
                or float(self.max_retrain_cost_usd) <= 0.0
            ):
                raise PolicyGateError(
                    f"max_retrain_cost_usd must be a positive finite number or None, "
                    f"got {self.max_retrain_cost_usd}."
                )
            object.__setattr__(self, "max_retrain_cost_usd", float(self.max_retrain_cost_usd))

    def to_dict(self) -> dict[str, Any]:
        """Convert cost-aware policy configuration to a JSON-serializable dictionary."""
        return {
            "min_consecutive_degraded": self.min_consecutive_degraded,
            "cooldown_batches": self.cooldown_batches,
            "min_labeled_samples": self.min_labeled_samples,
            "max_retrain_cost_usd": (
                round(float(self.max_retrain_cost_usd), 6)
                if self.max_retrain_cost_usd is not None
                else None
            ),
        }


@dataclass(frozen=True)
class PolicyState:
    """Immutable sequential state tracked across chronological batches for Iteration 6 guards.

    Attributes:
        consecutive_degraded_batches: Count of consecutive degraded batches observed BEFORE
            evaluating the current batch.
        batches_since_last_retrain: Number of complete batches elapsed since the last retraining
            execution, or None if no retraining has occurred since baseline.
        cumulative_new_labeled_samples: Count of valid labeled samples accumulated since baseline
            or last retraining BEFORE adding the current batch.
        last_retrain_batch_id: Batch ID of the most recent retraining execution, if any.
    """
    consecutive_degraded_batches: int = 0
    batches_since_last_retrain: Optional[int] = None
    cumulative_new_labeled_samples: int = 0
    last_retrain_batch_id: Optional[int] = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.consecutive_degraded_batches, int)
            or isinstance(self.consecutive_degraded_batches, bool)
            or self.consecutive_degraded_batches < 0
        ):
            raise PolicyGateError(
                f"consecutive_degraded_batches must be a non-negative integer, "
                f"got {self.consecutive_degraded_batches}."
            )
        if self.batches_since_last_retrain is not None:
            if (
                not isinstance(self.batches_since_last_retrain, int)
                or isinstance(self.batches_since_last_retrain, bool)
                or self.batches_since_last_retrain < 0
            ):
                raise PolicyGateError(
                    f"batches_since_last_retrain must be a non-negative integer or None, "
                    f"got {self.batches_since_last_retrain}."
                )
        if (
            not isinstance(self.cumulative_new_labeled_samples, int)
            or isinstance(self.cumulative_new_labeled_samples, bool)
            or self.cumulative_new_labeled_samples < 0
        ):
            raise PolicyGateError(
                f"cumulative_new_labeled_samples must be a non-negative integer, "
                f"got {self.cumulative_new_labeled_samples}."
            )
        if self.last_retrain_batch_id is not None:
            if (
                not isinstance(self.last_retrain_batch_id, int)
                or isinstance(self.last_retrain_batch_id, bool)
                or self.last_retrain_batch_id < 0
            ):
                raise PolicyGateError(
                    f"last_retrain_batch_id must be a non-negative integer or None, "
                    f"got {self.last_retrain_batch_id}."
                )

    def to_dict(self) -> dict[str, Any]:
        """Convert policy state to a JSON-serializable dictionary."""
        return {
            "consecutive_degraded_batches": self.consecutive_degraded_batches,
            "batches_since_last_retrain": self.batches_since_last_retrain,
            "cumulative_new_labeled_samples": self.cumulative_new_labeled_samples,
            "last_retrain_batch_id": self.last_retrain_batch_id,
        }


@dataclass(frozen=True)
class CostAwareGuardSummary:
    """Audit summary of Iteration 6 persistence, cooldown, sample volume, and proxy cost checks."""
    cost_aware_enabled: bool
    consecutive_degraded_before: int
    consecutive_degraded_after: int
    min_consecutive_degraded: int
    cooldown_active: bool
    cooldown_remaining_batches: int
    cooldown_batches: int
    batch_labeled_samples: int
    cumulative_labeled_samples_after: int
    min_labeled_samples: int
    cost_estimate: Optional[ComputeCostEstimate] = None
    max_retrain_cost_usd: Optional[float] = None
    expected_f1_recovery_upper_bound: Optional[float] = None
    recovery_hypothesis_note: str = (
        "Expected F1 recovery is an upper-bound hypothesis based on observed decay "
        "and does not guarantee post-retraining accuracy recovery."
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert guard summary to a strictly JSON-safe dictionary."""
        return {
            "cost_aware_enabled": self.cost_aware_enabled,
            "consecutive_degraded_before": self.consecutive_degraded_before,
            "consecutive_degraded_after": self.consecutive_degraded_after,
            "min_consecutive_degraded": self.min_consecutive_degraded,
            "cooldown_active": self.cooldown_active,
            "cooldown_remaining_batches": self.cooldown_remaining_batches,
            "cooldown_batches": self.cooldown_batches,
            "batch_labeled_samples": self.batch_labeled_samples,
            "cumulative_labeled_samples_after": self.cumulative_labeled_samples_after,
            "min_labeled_samples": self.min_labeled_samples,
            "cost_estimate": self.cost_estimate.to_dict() if self.cost_estimate is not None else None,
            "max_retrain_cost_usd": (
                round(float(self.max_retrain_cost_usd), 6)
                if self.max_retrain_cost_usd is not None
                else None
            ),
            "expected_f1_recovery_upper_bound": (
                round(float(self.expected_f1_recovery_upper_bound), 4)
                if self.expected_f1_recovery_upper_bound is not None
                else None
            ),
            "recovery_hypothesis_note": self.recovery_hypothesis_note,
        }


@dataclass(frozen=True)
class SignalSummary:
    """Snapshot of input monitoring signals evaluated by the policy gate.

    Attributes:
        delta_f1: Signed F1 performance decay (baseline_f1 - batch_f1), if available.
        batch_f1: Batch positive-class F1 score, if available.
        baseline_f1: Reference baseline F1 score, if available.
        max_monitored_psi: Maximum observed PSI across monitored features, if available.
        drift_status: Categorical drift status string from drift report, if available.
        labels_available: True if ground-truth labels were present on the batch.
        is_performance_degraded: True if delta_f1 >= decay_threshold.
        is_drift_detected: True if max_monitored_psi >= drift_psi_threshold.
        is_moderate_drift: True if stable_psi_threshold <= max_monitored_psi < drift_psi_threshold.
        drifted_features: List of feature names exhibiting material drift (PSI >= drift_psi_threshold).
        moderate_features: List of feature names exhibiting moderate drift.
    """
    delta_f1: Optional[float]
    batch_f1: Optional[float]
    baseline_f1: Optional[float]
    max_monitored_psi: Optional[float]
    drift_status: Optional[str]
    labels_available: bool
    is_performance_degraded: bool
    is_drift_detected: bool
    is_moderate_drift: bool
    drifted_features: tuple[str, ...] = ()
    moderate_features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.drifted_features, tuple):
            object.__setattr__(self, "drifted_features", tuple(self.drifted_features))
        if not isinstance(self.moderate_features, tuple):
            object.__setattr__(self, "moderate_features", tuple(self.moderate_features))

    def to_dict(self) -> dict[str, Any]:
        """Convert signals to a JSON-serializable dictionary."""
        return {
            "delta_f1": round(float(self.delta_f1), 4) if self.delta_f1 is not None else None,
            "batch_f1": round(float(self.batch_f1), 4) if self.batch_f1 is not None else None,
            "baseline_f1": round(float(self.baseline_f1), 4) if self.baseline_f1 is not None else None,
            "max_monitored_psi": round(float(self.max_monitored_psi), 4) if self.max_monitored_psi is not None else None,
            "drift_status": self.drift_status,
            "labels_available": self.labels_available,
            "is_performance_degraded": self.is_performance_degraded,
            "is_drift_detected": self.is_drift_detected,
            "is_moderate_drift": self.is_moderate_drift,
            "drifted_features": list(self.drifted_features),
            "moderate_features": list(self.moderate_features),
        }


@dataclass(frozen=True)
class PolicyDecision:
    """Immutable audit record and actionable decision from the retraining policy gate.

    Attributes:
        action: Operational decision (SKIP, WAIT, APPROVE_RETRAINING).
        rule_key: Stable rule identifier (e.g. SYSTEM_HEALTHY, VIRTUAL_DRIFT, etc.).
        reason: Human-readable audit justification string.
        signals: SignalSummary of evaluated monitoring telemetry.
        batch_id: Optional 1-indexed sequential batch identifier.
        cost_analysis: Optional Iteration 6 CostAwareGuardSummary when stateful or
            compute-cost metadata is supplied.
    """
    action: PolicyAction
    rule_key: PolicyRuleKey
    reason: str
    signals: SignalSummary
    batch_id: Optional[int] = None
    cost_analysis: Optional[CostAwareGuardSummary] = None

    @property
    def is_retraining_approved(self) -> bool:
        """True if policy approved retraining."""
        return self.action == PolicyAction.APPROVE_RETRAINING

    @property
    def is_skip(self) -> bool:
        """True if policy decided to skip retraining."""
        return self.action == PolicyAction.SKIP

    @property
    def is_wait(self) -> bool:
        """True if policy decided to wait / defer."""
        return self.action == PolicyAction.WAIT

    def to_dict(self) -> dict[str, Any]:
        """Convert decision to a JSON-serializable dictionary."""
        payload: dict[str, Any] = {
            "action": self.action.value,
            "rule_key": self.rule_key.value,
            "reason": self.reason,
            "signals": self.signals.to_dict(),
            "batch_id": self.batch_id,
        }
        if self.cost_analysis is not None:
            payload["cost_analysis"] = self.cost_analysis.to_dict()
        return payload


def evaluate_retraining_policy(
    drift_report: Optional[BatchDriftReport] = None,
    performance_result: Optional[BatchPerformanceResult] = None,
    batch_id: Optional[int] = None,
    config: Optional[PolicyConfig] = None,
    decay_threshold: Optional[float] = None,
    stable_psi_threshold: Optional[float] = None,
    drift_psi_threshold: Optional[float] = None,
    policy_state: Optional[PolicyState] = None,
    cost_config: Optional[CostAwarePolicyConfig] = None,
    batch_labeled_samples: Optional[int] = None,
    cost_estimate: Optional[ComputeCostEstimate] = None,
) -> PolicyDecision:
    """Evaluate monitoring telemetry against retraining policy rules.

    Pure, deterministic gate implementing the multi-signal decision matrix and
    optional Iteration 6 stateful cost-aware guards (persistence filter, cooldown
    window, minimum labeled sample volume, and proxy compute cost ceiling).

    Backward Compatibility:
    - When `policy_state` and `cost_config` are both None, executes exact Iteration 5
      stateless decision logic.
    - When `policy_state` or `cost_config` is supplied, activates Iteration 6 stateful
      guards on degraded batches in strict order:
      Cooldown (SKIP) -> Persistence (WAIT) -> Minimum Labeled Volume (WAIT) ->
      Optional Max Proxy Cost Cap (SKIP) -> APPROVE_RETRAINING.

    Args:
        drift_report: BatchDriftReport summarizing feature distribution stability, or None.
        performance_result: BatchPerformanceResult summarizing supervised classification metrics, or None.
        batch_id: Optional sequential batch identifier override.
        config: Optional PolicyConfig object with custom thresholds.
        decay_threshold: Optional float override for performance decay threshold.
        stable_psi_threshold: Optional float override for stable PSI threshold.
        drift_psi_threshold: Optional float override for material drift PSI threshold.
        policy_state: Optional PolicyState prior to evaluating this batch (activates Iteration 6).
        cost_config: Optional CostAwarePolicyConfig (activates Iteration 6).
        batch_labeled_samples: Optional count of valid ground-truth labels in the current batch.
        cost_estimate: Optional ComputeCostEstimate from pricing_proxy.py.

    Returns:
        Immutable PolicyDecision containing action, rule key, audit reason, signal summary,
        and optional Iteration 6 cost_analysis.

    Raises:
        PolicyGateError: If custom thresholds or stateful inputs violate domain boundaries.
    """
    # 1. Resolve configuration thresholds
    if config is not None:
        cfg = config
        # Allow keyword overrides if explicitly provided
        if any(arg is not None for arg in (decay_threshold, stable_psi_threshold, drift_psi_threshold)):
            cfg = PolicyConfig(
                decay_threshold=decay_threshold if decay_threshold is not None else cfg.decay_threshold,
                stable_psi_threshold=stable_psi_threshold if stable_psi_threshold is not None else cfg.stable_psi_threshold,
                drift_psi_threshold=drift_psi_threshold if drift_psi_threshold is not None else cfg.drift_psi_threshold,
            )
    else:
        cfg = PolicyConfig(
            decay_threshold=decay_threshold if decay_threshold is not None else DEFAULT_DECAY_THRESHOLD,
            stable_psi_threshold=stable_psi_threshold if stable_psi_threshold is not None else DEFAULT_STABLE_PSI_THRESHOLD,
            drift_psi_threshold=drift_psi_threshold if drift_psi_threshold is not None else DEFAULT_DRIFT_PSI_THRESHOLD,
        )

    if batch_labeled_samples is not None:
        if (
            not isinstance(batch_labeled_samples, int)
            or isinstance(batch_labeled_samples, bool)
            or batch_labeled_samples < 0
        ):
            raise PolicyGateError(
                f"batch_labeled_samples must be a non-negative integer or None, got {batch_labeled_samples}."
            )

    cost_aware_enabled = (policy_state is not None) or (cost_config is not None)
    effective_state = policy_state if policy_state is not None else PolicyState()
    effective_cost_cfg = cost_config if cost_config is not None else CostAwarePolicyConfig()

    # 2. Resolve batch ID
    resolved_batch_id: Optional[int] = batch_id
    if resolved_batch_id is None and drift_report is not None:
        resolved_batch_id = drift_report.batch_id

    # 3. Extract and validate performance metrics
    labels_available = False
    delta_f1: Optional[float] = None
    batch_f1: Optional[float] = None
    baseline_f1: Optional[float] = None
    is_performance_degraded = False
    performance_valid = False

    if performance_result is not None:
        labels_available = bool(performance_result.labels_available)
        batch_f1 = performance_result.f1
        baseline_f1 = performance_result.baseline_f1
        raw_delta = performance_result.delta_f1

        if labels_available and raw_delta is not None:
            if isinstance(raw_delta, (int, float)) and math.isfinite(raw_delta):
                delta_f1 = float(raw_delta)
                performance_valid = True
                is_performance_degraded = (delta_f1 >= cfg.decay_threshold)

    # 4. Extract and validate drift metrics
    max_psi: Optional[float] = None
    drift_status_str: Optional[str] = None
    is_drift_detected = False
    is_moderate_drift = False
    is_stable_features = False
    drift_valid = False
    drifted_features: list[str] = []
    moderate_features: list[str] = []

    if drift_report is not None:
        drift_status_str = (
            drift_report.overall_status.value
            if isinstance(drift_report.overall_status, Enum)
            else str(drift_report.overall_status)
        )
        raw_psi = drift_report.max_monitored_feature_psi

        if raw_psi is not None and isinstance(raw_psi, (int, float)) and math.isfinite(raw_psi):
            max_psi = float(raw_psi)
            drift_valid = True
            if max_psi >= cfg.drift_psi_threshold:
                is_drift_detected = True
            elif max_psi >= cfg.stable_psi_threshold:
                is_moderate_drift = True
            else:
                is_stable_features = True
        else:
            # When max_psi is None (e.g. constant/uninformative/error), inspect categorical overall_status
            if drift_report.overall_status == DriftStatus.DRIFT_DETECTED:
                is_drift_detected = True
                drift_valid = True
            elif drift_report.overall_status == DriftStatus.MODERATE:
                is_moderate_drift = True
                drift_valid = True
            elif drift_report.overall_status == DriftStatus.STABLE:
                is_stable_features = True
                drift_valid = True

        # Extract feature-level breakdowns if available
        if hasattr(drift_report, "feature_results") and isinstance(drift_report.feature_results, dict):
            for fname, fresult in drift_report.feature_results.items():
                if getattr(fresult, "is_monitored", False):
                    f_psi = getattr(fresult, "psi", None)
                    f_status = getattr(fresult, "status", None)
                    if (f_psi is not None and f_psi >= cfg.drift_psi_threshold) or f_status == DriftStatus.DRIFT_DETECTED:
                        drifted_features.append(fname)
                    elif (f_psi is not None and f_psi >= cfg.stable_psi_threshold) or f_status == DriftStatus.MODERATE:
                        moderate_features.append(fname)

    # 5. Assemble signal telemetry snapshot
    signals = SignalSummary(
        delta_f1=delta_f1,
        batch_f1=batch_f1,
        baseline_f1=baseline_f1,
        max_monitored_psi=max_psi,
        drift_status=drift_status_str,
        labels_available=labels_available,
        is_performance_degraded=is_performance_degraded,
        is_drift_detected=is_drift_detected,
        is_moderate_drift=is_moderate_drift,
        drifted_features=tuple(drifted_features),
        moderate_features=tuple(moderate_features),
    )

    # 6. Precompute Iteration 6 stateful guard metrics
    resolved_batch_samples = (
        batch_labeled_samples if (batch_labeled_samples is not None and labels_available) else 0
    )
    cumulative_samples_after = effective_state.cumulative_new_labeled_samples + resolved_batch_samples
    cooldown_active = (
        effective_state.batches_since_last_retrain is not None
        and effective_state.batches_since_last_retrain < effective_cost_cfg.cooldown_batches
    )
    cooldown_remaining = (
        effective_cost_cfg.cooldown_batches - effective_state.batches_since_last_retrain
        if cooldown_active and effective_state.batches_since_last_retrain is not None
        else 0
    )
    expected_recovery = (
        max(0.0, float(delta_f1))
        if (performance_valid and delta_f1 is not None)
        else None
    )

    def _build_cost_summary(consecutive_after: int) -> Optional[CostAwareGuardSummary]:
        if not cost_aware_enabled and cost_estimate is None:
            return None
        return CostAwareGuardSummary(
            cost_aware_enabled=cost_aware_enabled,
            consecutive_degraded_before=effective_state.consecutive_degraded_batches,
            consecutive_degraded_after=consecutive_after,
            min_consecutive_degraded=effective_cost_cfg.min_consecutive_degraded,
            cooldown_active=cooldown_active,
            cooldown_remaining_batches=cooldown_remaining,
            cooldown_batches=effective_cost_cfg.cooldown_batches,
            batch_labeled_samples=resolved_batch_samples,
            cumulative_labeled_samples_after=cumulative_samples_after,
            min_labeled_samples=effective_cost_cfg.min_labeled_samples,
            cost_estimate=cost_estimate,
            max_retrain_cost_usd=effective_cost_cfg.max_retrain_cost_usd,
            expected_f1_recovery_upper_bound=expected_recovery,
        )

    def _format_cost_clause() -> str:
        if cost_estimate is None or not cost_estimate.available:
            return f"Estimated compute proxy cost: {ESTIMATE_UNAVAILABLE_LABEL}."
        return (
            f"Estimated compute proxy cost: {cost_estimate.formatted_cost} "
            f"({cost_estimate.estimated_runtime_seconds:.2f}s @ "
            f"${cost_estimate.assumption.hourly_rate_usd:.3f}/hr {cost_estimate.assumption.instance_type} proxy)."
        )

    # =========================================================================
    # RULE 1: Confirmed performance degradation takes precedence over feature stability
    # =========================================================================
    if performance_valid and is_performance_degraded:
        assert delta_f1 is not None  # guaranteed by performance_valid
        consecutive_after = effective_state.consecutive_degraded_batches + 1
        cost_summary = _build_cost_summary(consecutive_after=consecutive_after)

        if cost_aware_enabled:
            # Guard A: Cooldown window blocks retraining between retrains
            if cooldown_active:
                return PolicyDecision(
                    action=PolicyAction.SKIP,
                    rule_key=PolicyRuleKey.COOLDOWN_ACTIVE,
                    reason=(
                        f"SKIP: Cooldown Active -- Performance degradation detected "
                        f"(delta_F1={delta_f1:.4f} >= {cfg.decay_threshold:.4f}), but retraining is "
                        f"blocked by cooldown policy ({effective_state.batches_since_last_retrain}/"
                        f"{effective_cost_cfg.cooldown_batches} batches elapsed; "
                        f"{cooldown_remaining} remaining). {_format_cost_clause()}"
                    ),
                    signals=signals,
                    batch_id=resolved_batch_id,
                    cost_analysis=cost_summary,
                )

            # Guard B: Persistence filter ignores transient single-batch dips
            if consecutive_after < effective_cost_cfg.min_consecutive_degraded:
                return PolicyDecision(
                    action=PolicyAction.WAIT,
                    rule_key=PolicyRuleKey.TRANSIENT_DEGRADATION_WATCHLIST,
                    reason=(
                        f"WAIT: Transient Degradation Watchlist -- Single/unconfirmed accuracy dip "
                        f"detected (delta_F1={delta_f1:.4f} >= {cfg.decay_threshold:.4f}; "
                        f"{consecutive_after}/{effective_cost_cfg.min_consecutive_degraded} consecutive "
                        f"degraded batches). Transient blip ignored pending persistence confirmation. "
                        f"{_format_cost_clause()}"
                    ),
                    signals=signals,
                    batch_id=resolved_batch_id,
                    cost_analysis=cost_summary,
                )

            # Guard C: Minimum cumulative labeled sample volume
            if cumulative_samples_after < effective_cost_cfg.min_labeled_samples:
                return PolicyDecision(
                    action=PolicyAction.WAIT,
                    rule_key=PolicyRuleKey.INSUFFICIENT_LABELED_VOLUME,
                    reason=(
                        f"WAIT: Insufficient Labeled Sample Volume -- Persistent degradation detected "
                        f"(delta_F1={delta_f1:.4f}, {consecutive_after}/"
                        f"{effective_cost_cfg.min_consecutive_degraded} consecutive batches), but "
                        f"cumulative new labeled samples ({cumulative_samples_after}) is below the "
                        f"minimum volume threshold ({effective_cost_cfg.min_labeled_samples}). "
                        f"{_format_cost_clause()}"
                    ),
                    signals=signals,
                    batch_id=resolved_batch_id,
                    cost_analysis=cost_summary,
                )

            # Guard D: Optional proxy compute cost ceiling
            if (
                effective_cost_cfg.max_retrain_cost_usd is not None
                and cost_estimate is not None
                and cost_estimate.available
                and cost_estimate.estimated_cost_usd is not None
                and cost_estimate.estimated_cost_usd > effective_cost_cfg.max_retrain_cost_usd
            ):
                return PolicyDecision(
                    action=PolicyAction.SKIP,
                    rule_key=PolicyRuleKey.COST_BENEFIT_UNJUSTIFIED,
                    reason=(
                        f"SKIP: Cost-Benefit Unjustified -- Persistent degradation detected "
                        f"(delta_F1={delta_f1:.4f}), but estimated compute proxy cost "
                        f"({cost_estimate.formatted_cost}) exceeds configured ceiling "
                        f"(${effective_cost_cfg.max_retrain_cost_usd:.4f})."
                    ),
                    signals=signals,
                    batch_id=resolved_batch_id,
                    cost_analysis=cost_summary,
                )

        if is_drift_detected or is_moderate_drift:
            rule_key = PolicyRuleKey.PERFORMANCE_DEGRADATION
            drift_desc = (
                f"alongside material feature drift (max_PSI={max_psi:.4f} >= {cfg.drift_psi_threshold:.4f})"
                if is_drift_detected and max_psi is not None
                else (
                    f"alongside moderate feature drift (max_PSI={max_psi:.4f})"
                    if max_psi is not None
                    else "alongside detected feature drift"
                )
            )
            reason = (
                f"APPROVE_RETRAINING: Performance degradation confirmed "
                f"(delta_F1={delta_f1:.4f} >= {cfg.decay_threshold:.4f}) {drift_desc}. "
                f"Retraining approved."
            )
        elif is_stable_features:
            rule_key = PolicyRuleKey.SILENT_CONCEPT_DRIFT
            psi_str = (
                f"max_PSI={max_psi:.4f} < {cfg.stable_psi_threshold:.4f}"
                if max_psi is not None
                else "stable features"
            )
            reason = (
                f"APPROVE_RETRAINING: Silent Concept Drift detected. "
                f"Performance degradation confirmed (delta_F1={delta_f1:.4f} >= {cfg.decay_threshold:.4f}) "
                f"despite stable feature distributions ({psi_str}). "
                f"Retraining approved."
            )
        else:
            rule_key = PolicyRuleKey.PERFORMANCE_DEGRADATION
            reason = (
                f"APPROVE_RETRAINING: Performance degradation confirmed "
                f"(delta_F1={delta_f1:.4f} >= {cfg.decay_threshold:.4f}). "
                f"Retraining approved."
            )

        if cost_aware_enabled:
            reason = (
                f"{reason} Persistence verified ({consecutive_after}/"
                f"{effective_cost_cfg.min_consecutive_degraded} consecutive batches; "
                f"{cumulative_samples_after:,} labeled samples >= "
                f"{effective_cost_cfg.min_labeled_samples:,}). {_format_cost_clause()}"
            )

        return PolicyDecision(
            action=PolicyAction.APPROVE_RETRAINING,
            rule_key=rule_key,
            reason=reason,
            signals=signals,
            batch_id=resolved_batch_id,
            cost_analysis=cost_summary,
        )

    # =========================================================================
    # RULE 2: Missing or insufficient performance evidence must never be treated as healthy
    # =========================================================================
    if not performance_valid:
        # Unlabeled or invalid performance holds persistence streak without incrementing
        cost_summary = _build_cost_summary(
            consecutive_after=effective_state.consecutive_degraded_batches
        )
        if not labels_available:
            if is_drift_detected:
                rule_key = PolicyRuleKey.UNLABELED_DRIFT
                psi_desc = (
                    f"max_PSI={max_psi:.4f} >= {cfg.drift_psi_threshold:.4f}"
                    if max_psi is not None
                    else "drift detected"
                )
                reason = (
                    f"WAIT: Awaiting Ground-Truth Labels -- Material feature drift detected "
                    f"({psi_desc}), but model accuracy cannot be evaluated due to missing or delayed labels. "
                    f"Retraining deferred until ground truth confirms degradation."
                )
            elif is_moderate_drift:
                rule_key = PolicyRuleKey.UNLABELED_MODERATE_DRIFT
                psi_desc = f"max_PSI={max_psi:.4f}" if max_psi is not None else "moderate shift"
                reason = (
                    f"WAIT: Awaiting Ground-Truth Labels -- Moderate feature shift observed "
                    f"({psi_desc}), but model accuracy cannot be evaluated due to missing labels. "
                    f"Placed on observation watchlist."
                )
            elif is_stable_features:
                rule_key = PolicyRuleKey.UNLABELED_STABLE
                psi_str = (
                    f"max_PSI={max_psi:.4f} < {cfg.stable_psi_threshold:.4f}"
                    if max_psi is not None
                    else "stable"
                )
                reason = (
                    f"WAIT: Awaiting Ground-Truth Labels -- Feature distributions appear stable ({psi_str}), "
                    f"but model accuracy cannot be evaluated without ground-truth labels. "
                    f"Never assume healthy when unlabeled."
                )
            else:
                rule_key = PolicyRuleKey.INSUFFICIENT_METRICS
                reason = (
                    "WAIT: Insufficient Evidence -- Ground-truth labels or required performance metrics "
                    "are unavailable, and feature drift status cannot be determined."
                )
        else:
            # Labels were provided, but delta_f1 is None, NaN, inf, or uncalculated
            rule_key = PolicyRuleKey.INSUFFICIENT_METRICS
            reason = (
                "WAIT: Insufficient Evidence -- Ground-truth labels are present, but performance decay "
                "metric (delta_F1) is unavailable, non-finite, or invalid."
            )

        return PolicyDecision(
            action=PolicyAction.WAIT,
            rule_key=rule_key,
            reason=reason,
            signals=signals,
            batch_id=resolved_batch_id,
            cost_analysis=cost_summary,
        )

    # =========================================================================
    # PERFORMANCE IS VERIFIED HEALTHY (delta_f1 < cfg.decay_threshold)
    # Healthy performance resets the consecutive degradation streak to 0.
    # =========================================================================
    assert delta_f1 is not None  # guaranteed by performance_valid
    healthy_cost_summary = _build_cost_summary(consecutive_after=0)

    if not drift_valid:
        return PolicyDecision(
            action=PolicyAction.WAIT,
            rule_key=PolicyRuleKey.INSUFFICIENT_METRICS,
            reason=(
                f"WAIT: Insufficient Feature Evidence -- Model performance is verified healthy "
                f"(delta_F1={delta_f1:.4f} < {cfg.decay_threshold:.4f}), but feature drift report "
                f"is unavailable or uninformative. Feature stability cannot be verified."
            ),
            signals=signals,
            batch_id=resolved_batch_id,
            cost_analysis=healthy_cost_summary,
        )

    # RULE 4: Healthy performance + material feature drift -> SKIP (VIRTUAL_DRIFT)
    if is_drift_detected:
        psi_desc = (
            f"max_PSI={max_psi:.4f} >= {cfg.drift_psi_threshold:.4f}"
            if max_psi is not None
            else "material shift"
        )
        return PolicyDecision(
            action=PolicyAction.SKIP,
            rule_key=PolicyRuleKey.VIRTUAL_DRIFT,
            reason=(
                f"SKIP: Virtual Drift -- Material feature distribution drift detected "
                f"({psi_desc}), but model accuracy remains intact "
                f"(delta_F1={delta_f1:.4f} < {cfg.decay_threshold:.4f}). "
                f"Feature drift alone does not establish performance degradation; "
                f"retraining compute saved."
            ),
            signals=signals,
            batch_id=resolved_batch_id,
            cost_analysis=healthy_cost_summary,
        )

    # RULE 5: Healthy performance + moderate feature drift -> WAIT (MODERATE_DRIFT_WATCHLIST)
    if is_moderate_drift:
        psi_desc = (
            f"{cfg.stable_psi_threshold:.4f} <= max_PSI={max_psi:.4f} < {cfg.drift_psi_threshold:.4f}"
            if max_psi is not None
            else "moderate shift"
        )
        return PolicyDecision(
            action=PolicyAction.WAIT,
            rule_key=PolicyRuleKey.MODERATE_DRIFT_WATCHLIST,
            reason=(
                f"WAIT: Moderate Drift Watchlist -- Moderate feature shift detected "
                f"({psi_desc}) while model performance remains healthy "
                f"(delta_F1={delta_f1:.4f} < {cfg.decay_threshold:.4f}). "
                f"Placed on watchlist to observe persistence before triggering retraining."
            ),
            signals=signals,
            batch_id=resolved_batch_id,
            cost_analysis=healthy_cost_summary,
        )

    # RULE 3: Healthy performance + stable features -> SKIP (SYSTEM_HEALTHY)
    psi_desc = (
        f"max_PSI={max_psi:.4f} < {cfg.stable_psi_threshold:.4f}"
        if max_psi is not None
        else "stable"
    )
    return PolicyDecision(
        action=PolicyAction.SKIP,
        rule_key=PolicyRuleKey.SYSTEM_HEALTHY,
        reason=(
            f"SKIP: System Healthy -- No feature drift ({psi_desc}) "
            f"or performance degradation detected "
            f"(delta_F1={delta_f1:.4f} < {cfg.decay_threshold:.4f}). "
            f"Champion model remains optimal."
        ),
        signals=signals,
        batch_id=resolved_batch_id,
        cost_analysis=healthy_cost_summary,
    )


def advance_policy_state(
    prev_state: PolicyState,
    decision: PolicyDecision,
    batch_labeled_samples: int = 0,
    retrain_executed: bool = False,
) -> PolicyState:
    """Pure state transition advancing PolicyState after evaluating a chronological batch.

    Args:
        prev_state: PolicyState entering the evaluated batch.
        decision: PolicyDecision emitted for the batch.
        batch_labeled_samples: Count of valid ground-truth labels observed in the batch.
        retrain_executed: Set True when retraining actually ran for this batch; resets
            persistence streak, cumulative labeled samples, and sets cooldown counter to 0.

    Returns:
        New immutable PolicyState ready for the next chronological batch.
    """
    if (
        not isinstance(batch_labeled_samples, int)
        or isinstance(batch_labeled_samples, bool)
        or batch_labeled_samples < 0
    ):
        raise PolicyGateError(
            f"batch_labeled_samples must be a non-negative integer, got {batch_labeled_samples}."
        )

    if retrain_executed:
        return PolicyState(
            consecutive_degraded_batches=0,
            batches_since_last_retrain=0,
            cumulative_new_labeled_samples=0,
            last_retrain_batch_id=decision.batch_id,
        )

    next_batches_since = (
        prev_state.batches_since_last_retrain + 1
        if prev_state.batches_since_last_retrain is not None
        else None
    )
    added_samples = batch_labeled_samples if decision.signals.labels_available else 0
    next_cumulative = prev_state.cumulative_new_labeled_samples + added_samples

    if decision.cost_analysis is not None:
        next_consecutive = decision.cost_analysis.consecutive_degraded_after
    elif decision.signals.labels_available and decision.signals.delta_f1 is not None:
        next_consecutive = (
            prev_state.consecutive_degraded_batches + 1
            if decision.signals.is_performance_degraded
            else 0
        )
    else:
        next_consecutive = prev_state.consecutive_degraded_batches

    return PolicyState(
        consecutive_degraded_batches=next_consecutive,
        batches_since_last_retrain=next_batches_since,
        cumulative_new_labeled_samples=next_cumulative,
        last_retrain_batch_id=prev_state.last_retrain_batch_id,
    )
