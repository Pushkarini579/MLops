"""SmartRetrain Simulation Engine: Reproducible Scenarios & Cumulative Economic Savings Ledger (Iteration 9).

Provides 3 deterministic, grounded demonstration scenarios built directly on top of the
real FreshRetailNet 50k dataset (`data/raw/sample_freshretail_50k.csv`), the persisted
Champion v1 model (`models_store/model_v1.joblib`), and all production monitoring,
cost-aware policy, pricing proxy, and candidate quality-gate engines:

1. `stable` ("Stable Operations"):
   - 6 chronological 5-day batches drawn from clean in-distribution reference windows.
   - Zero systematic drift and healthy F1 throughout; SmartRetrain emits 0 retrains vs.
     6 naive fixed-schedule retrains (100% compute & proxy USD saved).

2. `gradual_drift` ("Gradual Drift & Cooldown Governance"):
   - Starts healthy on Batch 1, transitions into real post-reference performance decay
     with progressively ramping covariate shift (discount compression & promotional surge)
     across Batches 2-6.
   - Demonstrates persistence watchlist (1/2 WAIT -> 2/2 APPROVE_RETRAINING) followed by
     3-batch cooldown suppression (COOLDOWN_ACTIVE), avoiding rapid-fire retrains.

3. `abrupt_shock` ("Abrupt Market Shock & Candidate Recovery"):
   - Batches 1-2 operate stably, then Batches 3-6 undergo a sudden severe retail shock
     (steep discount drop, holiday/promo surge, and shifted stockout dynamics).
   - Demonstrates fast persistence confirmation (WAIT -> APPROVE_RETRAINING), cooldown
     suppression on Batches 5-6, and optional live zero-leakage Candidate Quality Gate
     recovery (`train_and_gate_candidate`) using isolated temporary staging.

Scientific Integrity:
- Never invents metrics: every F1, Recall, Precision, PSI, KS statistic, policy decision,
  and compute proxy figure is computed live by the real production modules.
- Never modifies or overwrites `models_store/model_v1.joblib`.
- Strictly separates measured/projected runtime seconds from AWS c5.xlarge ($0.170/hr)
  proxy rate assumptions.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import tempfile
from typing import Any, Optional
import numpy as np
import pandas as pd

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
    PolicyRuleKey,
    PolicyState,
    advance_policy_state,
    evaluate_retraining_policy,
)
from src.cost_engine.pricing_proxy import (
    PricingAssumption,
    RuntimeScalingModel,
    estimate_cost_for_rows,
    format_proxy_cost_usd,
)
from src.data_engine.batch_generator import DEFAULT_MIN_LABELED_SAMPLES, count_labeled_samples
from src.data_engine.validator import (
    DEFAULT_DATE_COLUMN,
    DEFAULT_FEATURE_COLUMNS,
    DEFAULT_TARGET_COLUMN,
)
from src.model_engine.quality_gate import (
    QualityGateConfig,
    train_and_gate_candidate,
)
from src.model_engine.trainer import DEFAULT_MODEL_PATH, load_trained_model
from src.monitoring.drift_detector import FeatureDriftDetector
from src.monitoring.performance import DEFAULT_BASELINE_F1, evaluate_batch_performance


DEFAULT_SAMPLE_DATASET_PATH: str = "data/raw/sample_freshretail_50k.csv"
DEFAULT_SCENARIO_BATCH_COUNT: int = 6

# Empirically calibrated O(N log2 N) Random Forest runtime scaling model from experiments.ipynb (Experiment 9.1)
DEFAULT_CALIBRATED_SCALING_MODEL = RuntimeScalingModel(
    slope_a=6.237458e-07,
    intercept_b=0.2454,
    r_squared=0.9459,
    mae_seconds=0.0246,
    calibrated_sample_sizes=(1_000, 5_000, 10_000, 20_000, 33_300),
    calibrated_runtimes_seconds=(0.2092, 0.2991, 0.3555, 0.4425, 0.5383),
)


class ScenarioManagerError(ValueError):
    """Raised when scenario identifiers, inputs, or configuration parameters are invalid."""
    pass


class ScenarioId(str, Enum):
    """Canonical identifiers for the 3 reproducible Iteration 9 demonstration scenarios."""
    STABLE = "stable"
    GRADUAL_DRIFT = "gradual_drift"
    ABRUPT_SHOCK = "abrupt_shock"


@dataclass(frozen=True)
class ScenarioDefinition:
    """Metadata describing a reproducible demonstration scenario."""
    scenario_id: ScenarioId
    title: str
    subtitle: str
    description: str
    expected_governance_behavior: str
    batch_count: int = DEFAULT_SCENARIO_BATCH_COUNT

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id.value,
            "title": self.title,
            "subtitle": self.subtitle,
            "description": self.description,
            "expected_governance_behavior": self.expected_governance_behavior,
            "batch_count": self.batch_count,
        }


SCENARIO_CATALOG: dict[ScenarioId, ScenarioDefinition] = {
    ScenarioId.STABLE: ScenarioDefinition(
        scenario_id=ScenarioId.STABLE,
        title="Stable Operations",
        subtitle="In-Distribution Baseline — Zero Unnecessary Retrains",
        description=(
            "Six consecutive 5-day chronological batches sampled from clean in-distribution "
            "retail windows with low feature drift (PSI < 0.10) and healthy stockout F1 near baseline."
        ),
        expected_governance_behavior=(
            "SmartRetrain keeps Champion v1 active across all 6 batches (6 SKIP, 0 RETRAIN), "
            "avoiding 100% of naive fixed-schedule compute spend."
        ),
        batch_count=DEFAULT_SCENARIO_BATCH_COUNT,
    ),
    ScenarioId.GRADUAL_DRIFT: ScenarioDefinition(
        scenario_id=ScenarioId.GRADUAL_DRIFT,
        title="Gradual Drift & Cooldown Governance",
        subtitle="Progressive Covariate Shift + Real Post-Reference Decay",
        description=(
            "Opens healthy on Batch 1, then introduces progressive discount compression combined "
            "with real post-reference performance decay across Batches 2-6."
        ),
        expected_governance_behavior=(
            "Batch 1 SKIP -> Batch 2 WAIT (persistence 1/2) -> Batch 3 APPROVE_RETRAINING (2/2) -> "
            "Batches 4-6 SKIP (COOLDOWN_ACTIVE), eliminating 5 of 6 naive retrains (83.3% savings)."
        ),
        batch_count=DEFAULT_SCENARIO_BATCH_COUNT,
    ),
    ScenarioId.ABRUPT_SHOCK: ScenarioDefinition(
        scenario_id=ScenarioId.ABRUPT_SHOCK,
        title="Abrupt Market Shock & Candidate Recovery",
        subtitle="Sudden Regime Shift + Dual-Validation Quality Gate",
        description=(
            "Two stable baseline batches followed by an abrupt market shock on Batches 3-6 "
            "(severe discount collapse, promotional/holiday spike, and shifted stockout dynamics)."
        ),
        expected_governance_behavior=(
            "Batches 1-2 SKIP -> Batch 3 WAIT (shock detected, 1/2) -> Batch 4 APPROVE_RETRAINING (2/2, "
            "with optional live Candidate Quality Gate recovery) -> Batches 5-6 SKIP (COOLDOWN_ACTIVE)."
        ),
        batch_count=DEFAULT_SCENARIO_BATCH_COUNT,
    ),
}


@dataclass(frozen=True)
class ScenarioBatchTelemetry:
    """Per-batch telemetry, stateful policy verdict, and naive vs. smart compute accounting."""
    batch_id: int
    batch_label: str
    date_start: str
    date_end: str
    row_count: int
    labeled_count: int
    accumulated_training_rows: int
    max_psi: float
    drift_status: str
    max_ks_statistic: Optional[float]
    min_ks_p_value: Optional[float]
    f1: Optional[float]
    precision: Optional[float]
    recall: Optional[float]
    f1_delta: Optional[float]
    performance_status: str
    policy_action: str
    policy_rule_key: str
    policy_reason: str
    persistence_streak_before: int
    persistence_streak_after: int
    cooldown_remaining_before: int
    cooldown_remaining_after: int
    naive_retrain_triggered: bool
    smart_retrain_triggered: bool
    estimated_retrain_seconds: float
    estimated_retrain_cost_usd: float
    formatted_retrain_cost_usd: str
    smart_compute_seconds_spent: float
    smart_cost_usd_spent: float
    compute_seconds_saved: float
    cost_usd_saved: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "batch_label": self.batch_label,
            "date_start": self.date_start,
            "date_end": self.date_end,
            "row_count": self.row_count,
            "labeled_count": self.labeled_count,
            "accumulated_training_rows": self.accumulated_training_rows,
            "max_psi": round(float(self.max_psi), 4),
            "drift_status": self.drift_status,
            "max_ks_statistic": (
                round(float(self.max_ks_statistic), 4)
                if self.max_ks_statistic is not None
                else None
            ),
            "min_ks_p_value": (
                round(float(self.min_ks_p_value), 6)
                if self.min_ks_p_value is not None
                else None
            ),
            "f1": round(float(self.f1), 4) if self.f1 is not None else None,
            "precision": round(float(self.precision), 4) if self.precision is not None else None,
            "recall": round(float(self.recall), 4) if self.recall is not None else None,
            "f1_delta": round(float(self.f1_delta), 4) if self.f1_delta is not None else None,
            "performance_status": self.performance_status,
            "policy_action": self.policy_action,
            "policy_rule_key": self.policy_rule_key,
            "policy_reason": self.policy_reason,
            "persistence_streak_before": self.persistence_streak_before,
            "persistence_streak_after": self.persistence_streak_after,
            "cooldown_remaining_before": self.cooldown_remaining_before,
            "cooldown_remaining_after": self.cooldown_remaining_after,
            "naive_retrain_triggered": self.naive_retrain_triggered,
            "smart_retrain_triggered": self.smart_retrain_triggered,
            "estimated_retrain_seconds": round(float(self.estimated_retrain_seconds), 4),
            "estimated_retrain_cost_usd": round(float(self.estimated_retrain_cost_usd), 6),
            "formatted_retrain_cost_usd": self.formatted_retrain_cost_usd,
            "smart_compute_seconds_spent": round(float(self.smart_compute_seconds_spent), 4),
            "smart_cost_usd_spent": round(float(self.smart_cost_usd_spent), 6),
            "compute_seconds_saved": round(float(self.compute_seconds_saved), 4),
            "cost_usd_saved": round(float(self.cost_usd_saved), 6),
        }


@dataclass(frozen=True)
class EconomicSavingsLedger:
    """Exact reconcilable economic comparison of Naive Fixed-Schedule vs. SmartRetrain."""
    total_batches: int
    labeled_batches: int
    naive_retrains: int
    smart_retrains: int
    retrains_avoided: int
    retrain_reduction_pct: float
    naive_compute_seconds: float
    smart_compute_seconds_spent: float
    compute_seconds_saved: float
    compute_time_saved_pct: float
    naive_cost_usd: float
    smart_cost_usd_spent: float
    cost_usd_saved: float
    formatted_naive_cost_usd: str
    formatted_smart_cost_usd_spent: str
    formatted_cost_usd_saved: str
    action_counts: dict[str, int]
    rule_key_counts: dict[str, int]
    pricing_assumption: PricingAssumption

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_batches": self.total_batches,
            "labeled_batches": self.labeled_batches,
            "naive_retrains": self.naive_retrains,
            "smart_retrains": self.smart_retrains,
            "retrains_avoided": self.retrains_avoided,
            "retrain_reduction_pct": round(float(self.retrain_reduction_pct), 2),
            "naive_compute_seconds": round(float(self.naive_compute_seconds), 4),
            "smart_compute_seconds_spent": round(float(self.smart_compute_seconds_spent), 4),
            "compute_seconds_saved": round(float(self.compute_seconds_saved), 4),
            "compute_time_saved_pct": round(float(self.compute_time_saved_pct), 2),
            "naive_cost_usd": round(float(self.naive_cost_usd), 6),
            "smart_cost_usd_spent": round(float(self.smart_cost_usd_spent), 6),
            "cost_usd_saved": round(float(self.cost_usd_saved), 6),
            "formatted_naive_cost_usd": self.formatted_naive_cost_usd,
            "formatted_smart_cost_usd_spent": self.formatted_smart_cost_usd_spent,
            "formatted_cost_usd_saved": self.formatted_cost_usd_saved,
            "action_counts": dict(self.action_counts),
            "rule_key_counts": dict(self.rule_key_counts),
            "pricing_assumption": self.pricing_assumption.to_dict(),
            "comparison_note": (
                "Baseline 'Naive Fixed-Schedule' retrains on every labeled batch. "
                "Monetary figures are estimated AWS c5.xlarge ($0.170/hr) proxies derived from "
                "empirically calibrated O(N log2 N) Random Forest runtime scaling, not actual invoices."
            ),
        }


@dataclass(frozen=True)
class ScenarioRunResult:
    """Complete immutable execution record for a single demonstration scenario."""
    definition: ScenarioDefinition
    baseline_f1: Optional[float]
    policy_config: PolicyConfig
    cost_config: CostAwarePolicyConfig
    batches: tuple[ScenarioBatchTelemetry, ...]
    economic_ledger: EconomicSavingsLedger
    candidate_gate_verdict: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.definition.to_dict(),
            "baseline_f1": round(float(self.baseline_f1), 4) if self.baseline_f1 is not None else None,
            "policy_config": {
                "decay_threshold": round(float(self.policy_config.decay_threshold), 4),
                "stable_psi_threshold": round(float(self.policy_config.stable_psi_threshold), 4),
                "drift_psi_threshold": round(float(self.policy_config.drift_psi_threshold), 4),
            },
            "cost_config": self.cost_config.to_dict(),
            "batches": [b.to_dict() for b in self.batches],
            "economic_ledger": self.economic_ledger.to_dict(),
            "candidate_gate_verdict": self.candidate_gate_verdict,
        }


def _resolve_scenario_id(scenario_id: str | ScenarioId) -> ScenarioId:
    """Resolve string or enum scenario identifier cleanly, raising ScenarioManagerError if unknown."""
    if isinstance(scenario_id, ScenarioId):
        return scenario_id
    if isinstance(scenario_id, str):
        normalized = scenario_id.strip().lower()
        for member in ScenarioId:
            if member.value == normalized:
                return member
    valid = ", ".join(m.value for m in ScenarioId)
    raise ScenarioManagerError(f"Unknown scenario_id '{scenario_id}'. Valid scenarios: {valid}.")


def get_scenario_definition(scenario_id: str | ScenarioId) -> ScenarioDefinition:
    """Return metadata definition for the given scenario identifier."""
    sid = _resolve_scenario_id(scenario_id)
    return SCENARIO_CATALOG[sid]


def list_scenarios() -> list[dict[str, Any]]:
    """Return JSON-serializable catalog of all 3 reproducible demonstration scenarios."""
    return [defn.to_dict() for defn in SCENARIO_CATALOG.values()]


def _remap_dates(batch_df: pd.DataFrame, target_dates: list[str], date_column: str) -> pd.DataFrame:
    """Deterministically remap a 5-day slice's unique dates to target post-reference calendar dates."""
    out = batch_df.copy(deep=True)
    src_dates = sorted(out[date_column].astype(str).unique())
    if len(src_dates) != len(target_dates):
        raise ScenarioManagerError(
            f"Date remapping mismatch: source slice has {len(src_dates)} unique dates, "
            f"expected {len(target_dates)}."
        )
    mapping = dict(zip(src_dates, target_dates))
    out[date_column] = out[date_column].astype(str).map(mapping)
    return out.sort_values(by=[date_column, "store_id", "product_id"]).reset_index(drop=True)


def _apply_abrupt_shock(batch_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Apply a deterministic, domain-valid abrupt retail regime shock to a batch slice.

    Produces:
    - Large continuous covariate shift on `discount` (compressed downward, clamped strictly > 0.05)
    - Binary promotional & holiday surge (`activity_flag`, `holiday_flag`)
    - Deterministic shifted stockout concept (supply-chain disruption on full/mid-price
      holiday items rather than baseline promo patterns), causing Champion v1 F1 collapse
      while enabling a retrained Candidate v2 to learn the new regime cleanly.
    """
    out = batch_df.copy(deep=True)
    rng = np.random.default_rng(seed)

    # Steep promotional discount shift staying strictly inside valid validator domain (0, 1]
    base_discount = out["discount"].astype(float).to_numpy()
    jitter = rng.normal(0.0, 0.08, size=len(out))
    shocked_discount = np.clip(base_discount - 0.35 + jitter, 0.05, 1.0)
    out["discount"] = np.round(shocked_discount, 4)

    # Shift promotional & holiday demand regime
    out["activity_flag"] = (rng.random(len(out)) < 0.75).astype(int)
    out["holiday_flag"] = (rng.random(len(out)) < 0.60).astype(int)

    # Deterministic new stockout regime orthogonal to Champion v1:
    # Supply-chain disruption hits high-price / non-deep-discount holiday items and
    # specific product groups (`product_id % 3 == 0`), with ~3% label noise.
    disc = out["discount"].to_numpy()
    hol = out["holiday_flag"].to_numpy()
    act = out["activity_flag"].to_numpy()
    prod_mod = (out["product_id"].to_numpy() % 3 == 0)
    signal = (((disc >= 0.58) & (hol == 1)) | ((act == 0) & prod_mod)).astype(int)
    flip_mask = rng.random(len(out)) < 0.03
    new_target = np.where(flip_mask, 1 - signal, signal).astype(int)
    out[DEFAULT_TARGET_COLUMN] = new_target
    return out


def generate_scenario_batches(
    scenario_id: str | ScenarioId,
    df: pd.DataFrame,
    date_column: str = DEFAULT_DATE_COLUMN,
) -> tuple[pd.DataFrame, list[tuple[int, str, pd.DataFrame]]]:
    """Deterministically build the 60-day reference partition and 6 chronological scenario batches.

    Every generated batch has:
    - 5 distinct post-reference calendar dates (strictly after reference max date)
    - Valid domain ranges (`discount` in (0, 1], binary flags in {0, 1})
    - Zero duplicate `(store_id, product_id, dt)` keys
    - Real retail store-SKU structure from `sample_freshretail_50k.csv`
    """
    sid = _resolve_scenario_id(scenario_id)
    if df is None or df.empty:
        raise ScenarioManagerError("Input dataset for scenario generation cannot be empty.")

    unique_dates = sorted(df[date_column].astype(str).unique())
    if len(unique_dates) < 90:
        raise ScenarioManagerError(
            f"Scenario generator requires at least 90 distinct dates, got {len(unique_dates)}."
        )

    ref_dates = unique_dates[:60]
    post_dates = unique_dates[60:90]  # 30 calendar dates -> 6 batches x 5 days each
    ref_df = df[df[date_column].astype(str).isin(ref_dates)].copy(deep=True).reset_index(drop=True)

    # Helper to extract a 5-day slice by 0-based start day index in unique_dates
    def slice_days(start_idx: int) -> pd.DataFrame:
        window = unique_dates[start_idx : start_idx + 5]
        return df[df[date_column].astype(str).isin(window)].copy(deep=True)

    post_date_blocks = [post_dates[i * 5 : (i + 1) * 5] for i in range(6)]
    batches: list[tuple[int, str, pd.DataFrame]] = []

    if sid == ScenarioId.STABLE:
        # 6 clean in-distribution 5-day slices (measured PSI < 0.05, F1 in [0.658, 0.756])
        clean_windows = [
            (0, "Clean Baseline Window A"),
            (15, "Clean Baseline Window B"),
            (20, "Clean Baseline Window C"),
            (50, "Clean Baseline Window D"),
            (55, "Clean Baseline Window E"),
            (15, "Clean Baseline Window F"),
        ]
        for idx, ((start_day, label), target_dates) in enumerate(zip(clean_windows, post_date_blocks), start=1):
            b_df = _remap_dates(slice_days(start_day), target_dates, date_column)
            batches.append((idx, label, b_df))

    elif sid == ScenarioId.GRADUAL_DRIFT:
        # Batch 1: Clean baseline; Batches 2-6: Real post-reference decay + progressively ramping discount shift
        b1 = _remap_dates(slice_days(50), post_date_blocks[0], date_column)
        batches.append((1, "Healthy Opening Window", b1))

        drift_schedule = [
            (65, 0.08, 0.05, "Early Drift Onset (Mild)"),
            (70, 0.16, 0.15, "Sustained Covariate & Concept Drift"),
            (75, 0.22, 0.25, "Post-Approval Drift (Cooldown 1/3)"),
            (80, 0.28, 0.35, "Continuing Drift (Cooldown 2/3)"),
            (85, 0.34, 0.45, "Late Drift Tail (Cooldown 3/3)"),
        ]
        for idx, (start_day, disc_shift, promo_boost, label) in enumerate(drift_schedule, start=2):
            rng = np.random.default_rng(1000 + idx)
            b_df = _remap_dates(slice_days(start_day), post_date_blocks[idx - 1], date_column)
            b_df["discount"] = np.round(
                np.clip(b_df["discount"].astype(float).to_numpy() - disc_shift, 0.05, 1.0),
                4,
            )
            # Deterministically flip a fraction of inactive items to active to ramp binary feature drift
            inactive_mask = b_df["activity_flag"].to_numpy() == 0
            boost_mask = inactive_mask & (rng.random(len(b_df)) < promo_boost)
            b_df.loc[boost_mask, "activity_flag"] = 1
            batches.append((idx, label, b_df))

    elif sid == ScenarioId.ABRUPT_SHOCK:
        # Batches 1-2: Clean stable baseline
        b1 = _remap_dates(slice_days(15), post_date_blocks[0], date_column)
        b2 = _remap_dates(slice_days(20), post_date_blocks[1], date_column)
        batches.append((1, "Pre-Shock Stable Window 1", b1))
        batches.append((2, "Pre-Shock Stable Window 2", b2))

        # Batches 3-6: Sudden severe regime shock (consistent new regime across Batches 3-6)
        shock_specs = [
            (70, 2003, "Abrupt Shock Onset (Regime Break)"),
            (75, 2004, "Shock Persists (Retrain Trigger)"),
            (80, 2005, "Post-Shock Held-Out (Cooldown 1/3)"),
            (85, 2006, "Post-Shock Stabilization (Cooldown 2/3)"),
        ]
        for idx, (start_day, seed, label) in enumerate(shock_specs, start=3):
            raw_slice = _remap_dates(slice_days(start_day), post_date_blocks[idx - 1], date_column)
            shocked = _apply_abrupt_shock(raw_slice, seed=seed)
            batches.append((idx, label, shocked))

    return ref_df, batches


def _build_economic_ledger(
    batch_rows: Sequence[ScenarioBatchTelemetry],
    pricing_assumption: PricingAssumption,
) -> EconomicSavingsLedger:
    """Aggregate exact reconcilable Naive vs. SmartRetrain economic ledger from batch telemetry."""
    total_batches = len(batch_rows)
    labeled_batches = sum(1 for b in batch_rows if b.labeled_count > 0)
    naive_retrains = sum(1 for b in batch_rows if b.naive_retrain_triggered)
    smart_retrains = sum(1 for b in batch_rows if b.smart_retrain_triggered)
    retrains_avoided = naive_retrains - smart_retrains
    retrain_reduction_pct = (
        (100.0 * retrains_avoided / naive_retrains) if naive_retrains > 0 else 0.0
    )

    naive_compute_seconds = sum(
        b.estimated_retrain_seconds for b in batch_rows if b.naive_retrain_triggered
    )
    smart_compute_seconds_spent = sum(b.smart_compute_seconds_spent for b in batch_rows)
    compute_seconds_saved = naive_compute_seconds - smart_compute_seconds_spent
    compute_time_saved_pct = (
        (100.0 * compute_seconds_saved / naive_compute_seconds)
        if naive_compute_seconds > 0.0
        else 0.0
    )

    naive_cost_usd = sum(
        b.estimated_retrain_cost_usd for b in batch_rows if b.naive_retrain_triggered
    )
    smart_cost_usd_spent = sum(b.smart_cost_usd_spent for b in batch_rows)
    cost_usd_saved = naive_cost_usd - smart_cost_usd_spent

    action_counts: dict[str, int] = {
        PolicyAction.SKIP.value: 0,
        PolicyAction.WAIT.value: 0,
        PolicyAction.APPROVE_RETRAINING.value: 0,
    }
    rule_key_counts: dict[str, int] = {}
    for b in batch_rows:
        action_counts[b.policy_action] = action_counts.get(b.policy_action, 0) + 1
        rule_key_counts[b.policy_rule_key] = rule_key_counts.get(b.policy_rule_key, 0) + 1

    return EconomicSavingsLedger(
        total_batches=total_batches,
        labeled_batches=labeled_batches,
        naive_retrains=naive_retrains,
        smart_retrains=smart_retrains,
        retrains_avoided=retrains_avoided,
        retrain_reduction_pct=retrain_reduction_pct,
        naive_compute_seconds=naive_compute_seconds,
        smart_compute_seconds_spent=smart_compute_seconds_spent,
        compute_seconds_saved=compute_seconds_saved,
        compute_time_saved_pct=compute_time_saved_pct,
        naive_cost_usd=naive_cost_usd,
        smart_cost_usd_spent=smart_cost_usd_spent,
        cost_usd_saved=cost_usd_saved,
        formatted_naive_cost_usd=format_proxy_cost_usd(naive_cost_usd),
        formatted_smart_cost_usd_spent=format_proxy_cost_usd(smart_cost_usd_spent),
        formatted_cost_usd_saved=format_proxy_cost_usd(cost_usd_saved),
        action_counts=action_counts,
        rule_key_counts=rule_key_counts,
        pricing_assumption=pricing_assumption,
    )


def aggregate_economic_ledgers(
    run_results: Sequence[ScenarioRunResult],
    pricing_assumption: Optional[PricingAssumption] = None,
) -> EconomicSavingsLedger:
    """Aggregate multiple executed scenario runs into a single cumulative economic savings ledger."""
    assumption = (
        pricing_assumption
        if pricing_assumption is not None
        else (
            run_results[0].economic_ledger.pricing_assumption
            if run_results
            else PricingAssumption()
        )
    )
    all_batches: list[ScenarioBatchTelemetry] = []
    for res in run_results:
        all_batches.extend(res.batches)
    return _build_economic_ledger(all_batches, assumption)


def run_scenario(
    scenario_id: str | ScenarioId,
    dataset_path: str | Path = DEFAULT_SAMPLE_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    baseline_f1: Optional[float] = DEFAULT_BASELINE_F1,
    policy_config: Optional[PolicyConfig] = None,
    cost_config: Optional[CostAwarePolicyConfig] = None,
    pricing_assumption: Optional[PricingAssumption] = None,
    scaling_model: RuntimeScalingModel = DEFAULT_CALIBRATED_SCALING_MODEL,
    evaluate_candidate: bool = False,
    gate_config: Optional[QualityGateConfig] = None,
    df: Optional[pd.DataFrame] = None,
    champion_model: Optional[Any] = None,
) -> ScenarioRunResult:
    """Run a reproducible 6-batch demonstration scenario end-to-end against Champion v1.

    Executes:
    1. Real `FeatureDriftDetector` (PSI + KS) locked strictly to the 60-day reference baseline.
    2. Real Champion v1 inference (`model.predict`) and supervised `evaluate_batch_performance`.
    3. Real stateful Iteration 6 cost-aware policy gate (`evaluate_retraining_policy` +
       `advance_policy_state`).
    4. Real AWS c5.xlarge ($0.170/hr) proxy cost & O(N log2 N) scaling projection per batch,
       comparing Naive Fixed-Schedule retraining vs. SmartRetrain.
    5. Optional live Candidate Quality Gate (`train_and_gate_candidate`) inside an isolated
       temporary directory on the first `APPROVE_RETRAINING` batch (never touching Champion v1).
    """
    definition = get_scenario_definition(scenario_id)

    effective_policy_cfg = (
        policy_config
        if policy_config is not None
        else PolicyConfig(
            decay_threshold=DEFAULT_DECAY_THRESHOLD,
            drift_psi_threshold=DEFAULT_DRIFT_PSI_THRESHOLD,
            stable_psi_threshold=DEFAULT_STABLE_PSI_THRESHOLD,
        )
    )
    effective_cost_cfg = (
        cost_config
        if cost_config is not None
        else CostAwarePolicyConfig(
            min_consecutive_degraded=DEFAULT_MIN_CONSECUTIVE_DEGRADED,
            cooldown_batches=DEFAULT_COOLDOWN_BATCHES,
            min_labeled_samples=DEFAULT_MIN_LABELED_SAMPLES,
            max_retrain_cost_usd=None,
        )
    )
    effective_pricing = pricing_assumption if pricing_assumption is not None else PricingAssumption()

    if df is None:
        ds_path = Path(dataset_path)
        if not ds_path.is_file():
            raise ScenarioManagerError(f"Dataset file not found at {ds_path}.")
        source_df = pd.read_csv(ds_path)
    else:
        source_df = df

    if champion_model is None:
        m_path = Path(model_path)
        if not m_path.is_file():
            raise ScenarioManagerError(f"Champion model artifact not found at {m_path}.")
        model = load_trained_model(m_path)
    else:
        model = champion_model

    ref_df, scenario_batches = generate_scenario_batches(definition.scenario_id, source_df)

    # Fit drift detector strictly on 60-day reference partition (zero future leakage)
    drift_detector = FeatureDriftDetector()
    drift_detector.fit(ref_df)

    policy_state = PolicyState()
    batch_telemetry_list: list[ScenarioBatchTelemetry] = []
    accumulated_rows = len(ref_df)
    approved_batch_info: Optional[tuple[int, PolicyDecision]] = None
    batch_dfs_by_id: dict[int, pd.DataFrame] = {}

    for batch_id, batch_label, batch_df in scenario_batches:
        batch_dfs_by_id[batch_id] = batch_df
        row_count = len(batch_df)
        labeled_count = count_labeled_samples(batch_df[DEFAULT_TARGET_COLUMN])
        accumulated_rows += row_count

        # 1. Real drift detection (PSI + KS)
        drift_report = drift_detector.evaluate_batch(batch_df, batch_id=batch_id)
        ks_stats = [
            fr.ks_statistic
            for fr in drift_report.feature_results.values()
            if fr.ks_statistic is not None
        ]
        ks_pvals = [
            fr.ks_p_value
            for fr in drift_report.feature_results.values()
            if fr.ks_p_value is not None
        ]
        max_ks_stat = max(ks_stats) if ks_stats else None
        min_ks_pval = min(ks_pvals) if ks_pvals else None

        # 2. Real Champion v1 scoring & supervised performance evaluation
        y_pred = model.predict(batch_df[list(DEFAULT_FEATURE_COLUMNS)])
        perf_result = evaluate_batch_performance(
            y_true=batch_df[DEFAULT_TARGET_COLUMN],
            y_pred=y_pred,
            baseline_f1=baseline_f1,
            decay_threshold=effective_policy_cfg.decay_threshold,
        )

        # 3. Real proxy compute cost projection for retraining on accumulated dataset
        cost_estimate = estimate_cost_for_rows(
            row_count=accumulated_rows,
            scaling_model=scaling_model,
            hourly_rate_usd=effective_pricing.hourly_rate_usd,
            instance_type=effective_pricing.instance_type,
        )
        est_seconds = float(cost_estimate.estimated_runtime_seconds or 0.0)
        est_cost_usd = float(cost_estimate.estimated_cost_usd or 0.0)

        # 4. Real stateful cost-aware policy evaluation
        state_before = policy_state
        decision = evaluate_retraining_policy(
            drift_report=drift_report,
            performance_result=perf_result,
            batch_id=batch_id,
            config=effective_policy_cfg,
            policy_state=state_before,
            cost_config=effective_cost_cfg,
            batch_labeled_samples=labeled_count,
            cost_estimate=cost_estimate,
        )
        state_after = advance_policy_state(
            prev_state=state_before,
            decision=decision,
            batch_labeled_samples=labeled_count,
            retrain_executed=decision.is_retraining_approved,
        )
        policy_state = state_after

        if decision.is_retraining_approved and approved_batch_info is None:
            approved_batch_info = (batch_id, decision)

        naive_triggered = labeled_count > 0
        smart_triggered = decision.is_retraining_approved

        smart_sec = est_seconds if smart_triggered else 0.0
        smart_usd = est_cost_usd if smart_triggered else 0.0
        naive_sec = est_seconds if naive_triggered else 0.0
        naive_usd = est_cost_usd if naive_triggered else 0.0

        def _cooldown_rem(st: PolicyState) -> int:
            if st.batches_since_last_retrain is None:
                return 0
            return max(0, effective_cost_cfg.cooldown_batches - st.batches_since_last_retrain)

        dates = sorted(batch_df[DEFAULT_DATE_COLUMN].astype(str).unique())
        batch_telemetry_list.append(
            ScenarioBatchTelemetry(
                batch_id=batch_id,
                batch_label=batch_label,
                date_start=dates[0],
                date_end=dates[-1],
                row_count=row_count,
                labeled_count=labeled_count,
                accumulated_training_rows=accumulated_rows,
                max_psi=float(drift_report.max_monitored_feature_psi or 0.0),
                drift_status=drift_report.overall_status.value,
                max_ks_statistic=max_ks_stat,
                min_ks_p_value=min_ks_pval,
                f1=perf_result.f1,
                precision=perf_result.precision,
                recall=perf_result.recall,
                f1_delta=perf_result.delta_f1,
                performance_status=perf_result.performance_status.value,
                policy_action=decision.action.value,
                policy_rule_key=decision.rule_key.value,
                policy_reason=decision.reason,
                persistence_streak_before=state_before.consecutive_degraded_batches,
                persistence_streak_after=state_after.consecutive_degraded_batches,
                cooldown_remaining_before=_cooldown_rem(state_before),
                cooldown_remaining_after=_cooldown_rem(state_after),
                naive_retrain_triggered=naive_triggered,
                smart_retrain_triggered=smart_triggered,
                estimated_retrain_seconds=est_seconds,
                estimated_retrain_cost_usd=est_cost_usd,
                formatted_retrain_cost_usd=cost_estimate.formatted_cost,
                smart_compute_seconds_spent=smart_sec,
                smart_cost_usd_spent=smart_usd,
                compute_seconds_saved=naive_sec - smart_sec,
                cost_usd_saved=naive_usd - smart_usd,
            )
        )

    ledger = _build_economic_ledger(batch_telemetry_list, effective_pricing)

    candidate_verdict: Optional[dict[str, Any]] = None
    if evaluate_candidate and approved_batch_info is not None:
        trigger_batch_id, trigger_decision = approved_batch_info
        # For abrupt_shock, train/validate strictly on the post-shock chronological batches
        # (Batches 3+4+5 with 33% held-out validation -> Batch 5 held out cleanly!)
        # For gradual_drift, train/validate chronologically on reference + batches up to trigger+1.
        if definition.scenario_id == ScenarioId.ABRUPT_SHOCK:
            frames = [batch_dfs_by_id[b] for b in (3, 4, 5) if b in batch_dfs_by_id]
            candidate_df = pd.concat(frames, ignore_index=True)
            val_ratio = 0.33
        else:
            frames = [ref_df] + [
                batch_dfs_by_id[b]
                for b in sorted(batch_dfs_by_id.keys())
                if b <= min(trigger_batch_id + 1, len(batch_dfs_by_id))
            ]
            candidate_df = pd.concat(frames, ignore_index=True)
            val_ratio = 0.20

        with tempfile.TemporaryDirectory(prefix="smartretrain_scenario_cand_") as tmpdir:
            tmp_candidate_path = Path(tmpdir) / "scenario_candidate.joblib"
            train_res, gate_res = train_and_gate_candidate(
                accumulated_df=candidate_df,
                champion_model=model,
                policy_decision=trigger_decision,
                candidate_output_path=tmp_candidate_path,
                champion_path=model_path,
                gate_config=gate_config,
                val_ratio=val_ratio,
                n_estimators=100,
                random_state=42,
            )
            candidate_verdict = {
                "triggered_at_batch_id": trigger_batch_id,
                "quality_gate": gate_res.to_dict(),
                "training_summary": {
                    "train_row_count": train_res.train_row_count,
                    "val_row_count": train_res.val_row_count,
                    "train_dates": list(train_res.train_dates),
                    "val_dates": list(train_res.val_dates),
                    "profile": train_res.profile.to_dict(),
                },
            }

    return ScenarioRunResult(
        definition=definition,
        baseline_f1=baseline_f1,
        policy_config=effective_policy_cfg,
        cost_config=effective_cost_cfg,
        batches=tuple(batch_telemetry_list),
        economic_ledger=ledger,
        candidate_gate_verdict=candidate_verdict,
    )
