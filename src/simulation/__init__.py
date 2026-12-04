"""SmartRetrain Simulation Engine: Reproducible Demonstration Scenarios & Economic Ledger (Iteration 9)."""

from src.simulation.scenario_manager import (
    DEFAULT_CALIBRATED_SCALING_MODEL,
    SCENARIO_CATALOG,
    EconomicSavingsLedger,
    ScenarioBatchTelemetry,
    ScenarioDefinition,
    ScenarioId,
    ScenarioManagerError,
    ScenarioRunResult,
    aggregate_economic_ledgers,
    generate_scenario_batches,
    get_scenario_definition,
    list_scenarios,
    run_scenario,
)

__all__ = [
    "DEFAULT_CALIBRATED_SCALING_MODEL",
    "SCENARIO_CATALOG",
    "EconomicSavingsLedger",
    "ScenarioBatchTelemetry",
    "ScenarioDefinition",
    "ScenarioId",
    "ScenarioManagerError",
    "ScenarioRunResult",
    "aggregate_economic_ledgers",
    "generate_scenario_batches",
    "get_scenario_definition",
    "list_scenarios",
    "run_scenario",
]
