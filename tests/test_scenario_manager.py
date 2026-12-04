"""Automated unit & integration tests for Iteration 9 Scenario Manager & Economic Savings Ledger."""

import hashlib
import json
import math
from pathlib import Path
import pytest

from src.cost_engine.policy_gate import CostAwarePolicyConfig, PolicyAction, PolicyRuleKey
from src.cost_engine.pricing_proxy import PricingAssumption
from src.model_engine.trainer import DEFAULT_MODEL_PATH
from src.simulation.scenario_manager import (
    SCENARIO_CATALOG,
    ScenarioId,
    ScenarioManagerError,
    aggregate_economic_ledgers,
    get_scenario_definition,
    list_scenarios,
    run_scenario,
)


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _assert_json_safe(payload: object) -> None:
    """Assert payload serializes cleanly with strict allow_nan=False (zero NaN/Infinity)."""
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded is not None


def test_scenario_catalog_lists_all_three_scenarios():
    catalog = list_scenarios()
    ids = [entry["scenario_id"] for entry in catalog]
    assert ids == ["stable", "gradual_drift", "abrupt_shock"]
    assert len(SCENARIO_CATALOG) == 3
    for entry in catalog:
        assert entry["batch_count"] == 6
        assert entry["title"]
        assert entry["description"]
        assert entry["expected_governance_behavior"]


def test_unknown_scenario_raises_scenario_manager_error():
    with pytest.raises(ScenarioManagerError):
        get_scenario_definition("nonexistent_scenario")
    with pytest.raises(ScenarioManagerError):
        run_scenario("invalid_scenario_id")


def test_stable_scenario_avoids_100_percent_of_naive_retrains():
    result = run_scenario(ScenarioId.STABLE)
    ledger = result.economic_ledger

    assert len(result.batches) == 6
    assert ledger.total_batches == 6
    assert ledger.labeled_batches == 6
    assert ledger.naive_retrains == 6
    assert ledger.smart_retrains == 0
    assert ledger.retrains_avoided == 6
    assert ledger.retrain_reduction_pct == pytest.approx(100.0, abs=1e-6)
    assert ledger.action_counts[PolicyAction.SKIP.value] == 6
    assert ledger.action_counts[PolicyAction.APPROVE_RETRAINING.value] == 0
    assert ledger.smart_compute_seconds_spent == pytest.approx(0.0, abs=1e-9)
    assert ledger.compute_seconds_saved == pytest.approx(ledger.naive_compute_seconds, abs=1e-6)
    assert ledger.cost_usd_saved == pytest.approx(ledger.naive_cost_usd, abs=1e-9)
    assert all(b.max_psi < 0.10 for b in result.batches)
    _assert_json_safe(result.to_dict())


def test_gradual_drift_demonstrates_persistence_approval_and_cooldown():
    result = run_scenario(ScenarioId.GRADUAL_DRIFT)
    ledger = result.economic_ledger

    assert len(result.batches) == 6
    # Batch 1 healthy SKIP -> Batch 2 WAIT (1/2) -> Batch 3 APPROVE_RETRAINING -> Batches 4-6 SKIP (cooldown/virtual)
    assert result.batches[0].policy_action == PolicyAction.SKIP.value
    assert result.batches[1].policy_action == PolicyAction.WAIT.value
    assert result.batches[1].policy_rule_key == PolicyRuleKey.TRANSIENT_DEGRADATION_WATCHLIST.value
    assert result.batches[2].policy_action == PolicyAction.APPROVE_RETRAINING.value
    assert result.batches[3].policy_action == PolicyAction.SKIP.value
    assert result.batches[3].policy_rule_key == PolicyRuleKey.COOLDOWN_ACTIVE.value

    assert ledger.naive_retrains == 6
    assert ledger.smart_retrains == 1
    assert ledger.retrains_avoided == 5
    assert ledger.retrain_reduction_pct == pytest.approx(83.3333, abs=0.05)
    assert ledger.smart_compute_seconds_spent + ledger.compute_seconds_saved == pytest.approx(
        ledger.naive_compute_seconds, abs=1e-6
    )
    assert ledger.smart_cost_usd_spent + ledger.cost_usd_saved == pytest.approx(
        ledger.naive_cost_usd, abs=1e-9
    )
    _assert_json_safe(result.to_dict())


def test_abrupt_shock_promotes_candidate_and_preserves_champion_v1_sha256():
    champion_before = _sha256(DEFAULT_MODEL_PATH)
    result = run_scenario(ScenarioId.ABRUPT_SHOCK, evaluate_candidate=True)
    champion_after = _sha256(DEFAULT_MODEL_PATH)

    # Champion v1 artifact must remain strictly bit-for-bit untouched
    assert champion_before == champion_after

    ledger = result.economic_ledger
    assert result.batches[0].policy_action == PolicyAction.SKIP.value
    assert result.batches[1].policy_action == PolicyAction.SKIP.value
    assert result.batches[2].policy_action == PolicyAction.WAIT.value
    assert result.batches[2].policy_rule_key == PolicyRuleKey.TRANSIENT_DEGRADATION_WATCHLIST.value
    assert result.batches[3].policy_action == PolicyAction.APPROVE_RETRAINING.value
    assert result.batches[4].policy_rule_key == PolicyRuleKey.COOLDOWN_ACTIVE.value
    assert result.batches[5].policy_rule_key == PolicyRuleKey.COOLDOWN_ACTIVE.value

    assert ledger.naive_retrains == 6
    assert ledger.smart_retrains == 1
    assert ledger.retrains_avoided == 5

    # Live Candidate Quality Gate should PROMOTE candidate on shifted regime
    assert result.candidate_gate_verdict is not None
    qg = result.candidate_gate_verdict["quality_gate"]
    assert qg["decision"] == "PROMOTED"
    assert qg["candidate_metrics"]["f1"] > qg["champion_metrics"]["f1"] + 0.03
    assert qg["candidate_metrics"]["recall"] >= 0.75
    _assert_json_safe(result.to_dict())


def test_scenario_runs_are_deterministic_and_aggregate_ledger_reconciles():
    r1 = run_scenario(ScenarioId.STABLE)
    r1_repeat = run_scenario(ScenarioId.STABLE)
    assert r1.to_dict() == r1_repeat.to_dict()

    r2 = run_scenario(ScenarioId.GRADUAL_DRIFT)
    r3 = run_scenario(ScenarioId.ABRUPT_SHOCK, evaluate_candidate=False)

    agg = aggregate_economic_ledgers([r1, r2, r3])
    assert agg.total_batches == 18
    assert agg.naive_retrains == 18
    assert agg.smart_retrains == 2
    assert agg.retrains_avoided == 16
    assert agg.retrain_reduction_pct == pytest.approx(100.0 * 16 / 18, abs=0.05)
    assert agg.smart_retrains + agg.retrains_avoided == agg.naive_retrains
    assert sum(agg.action_counts.values()) == agg.total_batches
    assert agg.smart_compute_seconds_spent + agg.compute_seconds_saved == pytest.approx(
        agg.naive_compute_seconds, abs=1e-6
    )
    assert agg.smart_cost_usd_spent + agg.cost_usd_saved == pytest.approx(
        agg.naive_cost_usd, abs=1e-9
    )
    assert agg.pricing_assumption == PricingAssumption()
    assert math.isfinite(agg.compute_time_saved_pct)
    _assert_json_safe(agg.to_dict())


def test_custom_cost_config_override_changes_cooldown_behavior():
    # With cooldown_batches=0 and min_consecutive_degraded=1, gradual drift approves more retrains
    aggressive_cfg = CostAwarePolicyConfig(
        min_consecutive_degraded=1,
        cooldown_batches=0,
        min_labeled_samples=500,
    )
    result = run_scenario(ScenarioId.GRADUAL_DRIFT, cost_config=aggressive_cfg)
    assert result.economic_ledger.smart_retrains > 1
    assert PolicyRuleKey.COOLDOWN_ACTIVE.value not in result.economic_ledger.rule_key_counts
