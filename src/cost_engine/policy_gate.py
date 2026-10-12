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


# Default thresholds matching monitoring engine constants
DEFAULT_DECAY_THRESHOLD: float = PROVISIONAL_DECAY_THRESHOLD  # 0.15
DEFAULT_STABLE_PSI_THRESHOLD: float = 0.10
DEFAULT_DRIFT_PSI_THRESHOLD: float = 0.25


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
    """
    action: PolicyAction
    rule_key: PolicyRuleKey
    reason: str
    signals: SignalSummary
    batch_id: Optional[int] = None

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
        return {
            "action": self.action.value,
            "rule_key": self.rule_key.value,
            "reason": self.reason,
            "signals": self.signals.to_dict(),
            "batch_id": self.batch_id,
        }


def evaluate_retraining_policy(
    drift_report: Optional[BatchDriftReport] = None,
    performance_result: Optional[BatchPerformanceResult] = None,
    batch_id: Optional[int] = None,
    config: Optional[PolicyConfig] = None,
    decay_threshold: Optional[float] = None,
    stable_psi_threshold: Optional[float] = None,
    drift_psi_threshold: Optional[float] = None,
) -> PolicyDecision:
    """Evaluate monitoring telemetry against retraining policy rules.

    Pure, deterministic gate implementing the cost-aware decision matrix.
    Enforces documented precedence: verified performance degradation strictly takes
    precedence over feature stability; missing labels are never treated as healthy.

    Args:
        drift_report: BatchDriftReport summarizing feature distribution stability, or None.
        performance_result: BatchPerformanceResult summarizing supervised classification metrics, or None.
        batch_id: Optional sequential batch identifier override.
        config: Optional PolicyConfig object with custom thresholds.
        decay_threshold: Optional float override for performance decay threshold.
        stable_psi_threshold: Optional float override for stable PSI threshold.
        drift_psi_threshold: Optional float override for material drift PSI threshold.

    Returns:
        Immutable PolicyDecision containing action, rule key, audit reason, and signal summary.

    Raises:
        PolicyGateError: If custom thresholds violate domain boundaries.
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

    # =========================================================================
    # RULE 1: Confirmed performance degradation takes precedence over feature stability
    # =========================================================================
    if performance_valid and is_performance_degraded:
        assert delta_f1 is not None  # guaranteed by performance_valid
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

        return PolicyDecision(
            action=PolicyAction.APPROVE_RETRAINING,
            rule_key=rule_key,
            reason=reason,
            signals=signals,
            batch_id=resolved_batch_id,
        )

    # =========================================================================
    # RULE 2: Missing or insufficient performance evidence must never be treated as healthy
    # =========================================================================
    if not performance_valid:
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
        )

    # =========================================================================
    # PERFORMANCE IS VERIFIED HEALTHY (delta_f1 < cfg.decay_threshold)
    # Now evaluate feature drift evidence:
    # =========================================================================
    assert delta_f1 is not None  # guaranteed by performance_valid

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
    )
