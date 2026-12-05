import React, { useState, useEffect, useCallback } from 'react';
import {
  Play,
  RotateCcw,
  CheckCircle2,
  AlertCircle,
  Clock,
  BarChart2,
  Target,
  Crosshair,
  TrendingDown,
  ShieldCheck,
  RefreshCw,
  ArrowRight,
  Database,
  Activity,
  AlertTriangle,
  Info,
  ChevronDown,
  ChevronUp,
  DollarSign,
  Sliders,
  Cpu,
  Award,
  GitBranch,
  Layers,
} from 'lucide-react';
import MetricCard from '../components/MetricCard';
import {
  getBatchesSummary,
  predictBatch,
  resetBatches,
  evaluateCandidateArena,
  promoteRegistryCandidate,
  rollbackRegistryChampion,
  runPostDeploymentHealthCheck,
  getScenarios,
  runScenarioSimulation,
} from '../services/api';

/**
 * Resolves visual styling configuration for backend drift status enums.
 * Sources of truth: 'stable' | 'moderate' | 'drift_detected' | 'uninformative' | 'error' | 'excluded'
 */
function getDriftStatusConfig(status) {
  switch (status) {
    case 'stable':
      return {
        label: 'Stable Distribution',
        shortLabel: 'Stable',
        bg: 'bg-[#E6F8F0]',
        text: 'text-[#20B981]',
        border: 'border-[#20B981]/30',
        icon: CheckCircle2,
        variant: 'green',
      };
    case 'moderate':
      return {
        label: 'Moderate Shift',
        shortLabel: 'Moderate',
        bg: 'bg-[#FEF4E6]',
        text: 'text-[#D97706]',
        border: 'border-[#F59E0B]/30',
        icon: AlertCircle,
        variant: 'orange',
      };
    case 'drift_detected':
      return {
        label: 'Drift Detected',
        shortLabel: 'Drift Detected',
        bg: 'bg-[#FDECEE]',
        text: 'text-[#F16B7A]',
        border: 'border-[#F16B7A]/30',
        icon: AlertTriangle,
        variant: 'coral',
      };
    case 'uninformative':
      return {
        label: 'Uninformative',
        shortLabel: 'Uninformative',
        bg: 'bg-[#F4F7FB]',
        text: 'text-[#7A8B9E]',
        border: 'border-[#DFE7F1]',
        icon: Info,
        variant: 'default',
      };
    case 'error':
      return {
        label: 'Evaluation Error',
        shortLabel: 'Error',
        bg: 'bg-[#FDECEE]',
        text: 'text-[#C82333]',
        border: 'border-[#F16B7A]/40',
        icon: AlertCircle,
        variant: 'coral',
      };
    case 'excluded':
      return {
        label: 'Excluded Identifier',
        shortLabel: 'Excluded ID',
        bg: 'bg-[#EEF3F8]',
        text: 'text-[#7A8B9E]',
        border: 'border-[#DFE7F1]',
        icon: Info,
        variant: 'default',
      };
    default:
      return {
        label: status || 'Unknown',
        shortLabel: status || 'Unknown',
        bg: 'bg-[#EEF3F8]',
        text: 'text-[#7A8B9E]',
        border: 'border-[#DFE7F1]',
        icon: Info,
        variant: 'default',
      };
  }
}

/**
 * Resolves visual styling configuration for backend supervised performance status.
 * Backend source of truth: 'healthy' | 'moderate_decay' | 'severe_decay' | 'degraded' | 'unlabeled'
 */
function getPerformanceStatusConfig(status) {
  switch (status) {
    case 'baseline_unavailable':
      return {
        label: 'Baseline unavailable — decay cannot be assessed',
        shortLabel: 'Baseline unavailable',
        bg: 'bg-[#F4F7FB]', text: 'text-[#7A8B9E]',
        border: 'border-[#DFE7F1]', icon: Info, variant: 'default',
      };
    case 'healthy':
      return {
        label: 'Healthy (Within Threshold)',
        shortLabel: 'Healthy',
        bg: 'bg-[#E6F8F0]',
        text: 'text-[#20B981]',
        border: 'border-[#20B981]/30',
        icon: CheckCircle2,
        variant: 'green',
      };
    case 'moderate_decay':
      return {
        label: 'Moderate Performance Decay',
        shortLabel: 'Moderate Decay',
        bg: 'bg-[#FEF4E6]',
        text: 'text-[#D97706]',
        border: 'border-[#F59E0B]/30',
        icon: AlertCircle,
        variant: 'orange',
      };
    case 'severe_decay':
      return {
        label: 'Severe Performance Decay',
        shortLabel: 'Severe Decay',
        bg: 'bg-[#FDECEE]',
        text: 'text-[#F16B7A]',
        border: 'border-[#F16B7A]/30',
        icon: AlertTriangle,
        variant: 'coral',
      };
    case 'degraded':
      return {
        label: 'Performance Degraded',
        shortLabel: 'Degraded',
        bg: 'bg-[#FDECEE]',
        text: 'text-[#F16B7A]',
        border: 'border-[#F16B7A]/30',
        icon: AlertTriangle,
        variant: 'coral',
      };
    case 'unlabeled':
      return {
        label: 'Labels Unavailable',
        shortLabel: 'Awaiting Labels',
        bg: 'bg-[#F4F7FB]',
        text: 'text-[#7A8B9E]',
        border: 'border-[#DFE7F1]',
        icon: Clock,
        variant: 'default',
      };
    default:
      return {
        label: status || 'Unknown Status',
        shortLabel: status || 'Unknown',
        bg: 'bg-[#EEF3F8]',
        text: 'text-[#7A8B9E]',
        border: 'border-[#DFE7F1]',
        icon: Info,
        variant: 'default',
      };
  }
}

/**
 * Resolves visual styling configuration for backend retraining policy action enums.
 * Actions: 'SKIP' | 'WAIT' | 'APPROVE_RETRAINING'
 */
function getPolicyActionConfig(action) {
  switch (action) {
    case 'SKIP':
      return {
        label: 'Retraining Skipped',
        shortLabel: 'SKIP',
        actionBadge: 'SKIP',
        bg: 'bg-[#E6F8F0]',
        text: 'text-[#20B981]',
        border: 'border-[#20B981]/30',
        badgeBg: 'bg-[#20B981]',
        icon: ShieldCheck,
        variant: 'green',
        tagline: 'Model Healthy / Virtual Drift',
      };
    case 'WAIT':
      return {
        label: 'Retraining Deferred',
        shortLabel: 'WAIT',
        actionBadge: 'WAIT',
        bg: 'bg-[#FEF4E6]',
        text: 'text-[#D97706]',
        border: 'border-[#F59E0B]/30',
        badgeBg: 'bg-[#F59E0B]',
        icon: Clock,
        variant: 'orange',
        tagline: 'Observation Watchlist / Awaiting Evidence',
      };
    case 'APPROVE_RETRAINING':
      return {
        label: 'Retraining Approved',
        shortLabel: 'APPROVE RETRAINING',
        actionBadge: 'APPROVE RETRAINING',
        bg: 'bg-[#FDECEE]',
        text: 'text-[#F16B7A]',
        border: 'border-[#F16B7A]/30',
        badgeBg: 'bg-[#F16B7A]',
        icon: AlertTriangle,
        variant: 'coral',
        tagline: 'Degradation Confirmed',
      };
    default:
      return {
        label: action || 'Pending Evaluation',
        shortLabel: action || 'Pending',
        actionBadge: action || 'PENDING',
        bg: 'bg-[#EEF3F8]',
        text: 'text-[#7A8B9E]',
        border: 'border-[#DFE7F1]',
        badgeBg: 'bg-[#7A8B9E]',
        icon: Info,
        variant: 'default',
        tagline: 'Decision Awaiting Evaluation',
      };
  }
}

/**
 * Formats backend policy rule keys into human-readable capitalized strings.
 */
function formatRuleKey(ruleKey) {
  if (!ruleKey) return '—';
  return ruleKey
    .split('_')
    .map((word) => word.charAt(0) + word.slice(1).toLowerCase())
    .join(' ');
}

/**
 * Resolves styled badge classes for Iteration 5 & Iteration 6 rule keys.
 */
function getRuleKeyBadgeClasses(ruleKey) {
  switch (ruleKey) {
    case 'TRANSIENT_DEGRADATION_WATCHLIST':
    case 'INSUFFICIENT_LABELED_VOLUME':
      return 'bg-[#FEF4E6] text-[#D97706] border border-[#F59E0B]/30';
    case 'COOLDOWN_ACTIVE':
    case 'COST_BENEFIT_UNJUSTIFIED':
      return 'bg-[#EEF2FF] text-[#4F46E5] border border-[#6366F1]/30';
    case 'PERFORMANCE_DEGRADATION':
    case 'SILENT_CONCEPT_DRIFT':
      return 'bg-[#FDECEE] text-[#F16B7A] border border-[#F16B7A]/30';
    case 'SYSTEM_HEALTHY':
    case 'VIRTUAL_DRIFT':
      return 'bg-[#E6F8F0] text-[#20B981] border border-[#20B981]/30';
    default:
      return 'bg-[#EEF3F8] text-[#526581] border border-[#DFE7F1]';
  }
}

/**
 * Formats numeric PSI values safely.
 */
function formatPsiValue(psi) {
  if (typeof psi === 'number' && !Number.isNaN(psi)) {
    return psi.toFixed(4);
  }
  return '—';
}

/**
 * Formats general numeric floats safely, displaying "N/A" on null/undefined.
 */
function formatFloatValue(val, digits = 4) {
  if (typeof val === 'number' && !Number.isNaN(val)) {
    return val.toFixed(digits);
  }
  return 'N/A';
}

/**
 * Formats signed delta F1 values: delta_f1 = baseline_f1 - batch_f1.
 * Positive value = performance declined; Negative value = performance improved.
 */
function formatDeltaF1(delta) {
  if (typeof delta === 'number' && !Number.isNaN(delta)) {
    const sign = delta > 0 ? '+' : '';
    return `${sign}${delta.toFixed(4)}`;
  }
  return 'N/A';
}

/**
 * Formats KS test p-values, rendering scientific notation for small asymptotic p-values.
 */
function formatKsPValue(pVal) {
  if (typeof pVal === 'number' && !Number.isNaN(pVal)) {
    if (pVal < 1e-4) {
      return pVal.toExponential(2);
    }
    return pVal.toFixed(4);
  }
  return 'N/A';
}

export default function BatchSimulation({ modelStatus, onNavigate }) {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState(null);
  const [actionMessage, setActionMessage] = useState(null);
  const [expandedExcluded, setExpandedExcluded] = useState({});

  // Iteration 6 Cost-Aware Policy Guard Controls
  const [costAwareEnabled, setCostAwareEnabled] = useState(true);
  const [minConsecutiveDegraded, setMinConsecutiveDegraded] = useState(2);
  const [cooldownBatches, setCooldownBatches] = useState(3);
  const [minLabeledSamples, setMinLabeledSamples] = useState(500);
  const [maxRetrainCostUsd, setMaxRetrainCostUsd] = useState('');

  // Iteration 7 Candidate Evaluation Arena Controls
  const [evaluatingCandidateBatchId, setEvaluatingCandidateBatchId] = useState(null);
  const [minF1Improvement, setMinF1Improvement] = useState(0.03);
  const [minRecallFloor, setMinRecallFloor] = useState(0.75);

  // Iteration 9 Demonstration Scenario Suite & Cumulative Economic Savings Ledger
  const [scenarioCatalog, setScenarioCatalog] = useState([]);
  const [selectedScenarioId, setSelectedScenarioId] = useState('gradual_drift');
  const [evaluateScenarioCandidate, setEvaluateScenarioCandidate] = useState(true);
  const [runningScenario, setRunningScenario] = useState(false);
  const [activeScenarioRun, setActiveScenarioRun] = useState(null);
  const [cumulativeEconomicLedger, setCumulativeEconomicLedger] = useState(null);

  const buildPolicyQueryOptions = () => {
    if (!costAwareEnabled) {
      return { cost_aware: false };
    }
    const opts = {
      cost_aware: true,
      min_consecutive_degraded: Number(minConsecutiveDegraded),
      cooldown_batches: Number(cooldownBatches),
      min_labeled_samples: Number(minLabeledSamples),
    };
    if (maxRetrainCostUsd !== '' && !Number.isNaN(Number(maxRetrainCostUsd))) {
      opts.max_retrain_cost_usd = Number(maxRetrainCostUsd);
    }
    return opts;
  };

  const toggleExcluded = (batchId) => {
    setExpandedExcluded((prev) => ({
      ...prev,
      [batchId]: !prev[batchId],
    }));
  };

  const fetchSummary = useCallback(async (isInitial = false) => {
    try {
      if (!isInitial) {
        setLoading(true);
      }
      setError(null);
      const [data, scenarioData] = await Promise.all([
        getBatchesSummary(),
        getScenarios().catch(() => null),
      ]);
      setSummary(data);
      if (scenarioData) {
        setScenarioCatalog(scenarioData.scenarios || []);
        setCumulativeEconomicLedger(scenarioData.cumulative_economic_ledger || null);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchSummary(true);
  }, [fetchSummary]);

  async function handleProcessNextBatch() {
    if (!summary || !summary.next_batch_id || processing) return;

    setProcessing(true);
    setError(null);
    setActionMessage(null);

    const batchToProcess = summary.next_batch_id;
    try {
      const response = await predictBatch(batchToProcess, buildPolicyQueryOptions());
      const driftSummary = response.drift
        ? ` • Feature Drift: ${
            response.drift.overall_status === 'stable'
              ? `Stable (Max PSI: ${formatPsiValue(response.drift.max_monitored_feature_psi)})`
              : `${response.drift.overall_status.toUpperCase()} (Max PSI: ${formatPsiValue(response.drift.max_monitored_feature_psi)})`
          }`
        : '';
      const perfSummary = response.performance
        ? ` • Performance: ${
            response.performance.labels_available
              ? `${response.performance.performance_status.toUpperCase()} (F1: ${formatFloatValue(response.performance.f1)}, ΔF1: ${formatDeltaF1(response.performance.delta_f1)})`
              : 'Awaiting Labels'
          }`
        : '';
      const policySummary = response.policy
        ? ` • Policy: ${response.policy.action} (${formatRuleKey(response.policy.rule_key)})`
        : '';
      const costSummary = response.cost_estimate
        ? ` • Proxy Cost: ${response.cost_estimate.formatted_cost || 'Estimate Unavailable'}`
        : '';

      setActionMessage(
        response.already_processed
          ? `Batch ${batchToProcess} was already evaluated. Retrieved cached prediction, drift, performance, and policy telemetry.`
          : `Batch ${batchToProcess} evaluated successfully (${response.result.start_date} to ${response.result.end_date})${driftSummary}${perfSummary}${policySummary}${costSummary}.`
      );
      // Refresh summary to reflect updated state
      const updatedSummary = await getBatchesSummary();
      setSummary(updatedSummary);
    } catch (err) {
      setError(err.message);
    } finally {
      setProcessing(false);
    }
  }

  async function handleReevaluateCachedBatches() {
    if (!summary || processing) return;
    const processedBatches = (summary.batches || []).filter((b) => b.status === 'processed');
    if (processedBatches.length === 0) return;

    setProcessing(true);
    setError(null);
    setActionMessage(null);
    try {
      const opts = buildPolicyQueryOptions();
      for (const b of processedBatches) {
        await predictBatch(b.batch_id, opts);
      }
      const updatedSummary = await getBatchesSummary();
      setSummary(updatedSummary);
      setActionMessage(
        `Re-evaluated ${processedBatches.length} cached batch(es) under ${
          costAwareEnabled ? 'Cost-Aware Policy Guards (Iteration 6)' : 'Stateless Policy (Iteration 5)'
        } without re-running model inference.`
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setProcessing(false);
    }
  }

  async function handleRunCandidateArena(batchId) {
    if (processing || evaluatingCandidateBatchId !== null) return;
    setEvaluatingCandidateBatchId(batchId);
    setError(null);
    setActionMessage(null);
    try {
      const res = await evaluateCandidateArena({
        batch_id: batchId,
        min_f1_improvement: Number(minF1Improvement),
        min_recall_floor: Number(minRecallFloor),
      });
      const updatedSummary = await getBatchesSummary();
      setSummary(updatedSummary);
      setActionMessage(`Candidate Evaluation Arena (Batch ${batchId}): ${res.message}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setEvaluatingCandidateBatchId(null);
    }
  }

  async function handlePromoteCandidate(batchId) {
    if (processing || evaluatingCandidateBatchId !== null) return;
    setProcessing(true);
    setError(null);
    setActionMessage(null);
    try {
      const res = await promoteRegistryCandidate(batchId);
      const updatedSummary = await getBatchesSummary();
      setSummary(updatedSummary);
      setActionMessage(`Model Registry: ${res.message}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setProcessing(false);
    }
  }

  async function handleRollback(targetVersion = null) {
    if (processing || evaluatingCandidateBatchId !== null) return;
    setProcessing(true);
    setError(null);
    setActionMessage(null);
    try {
      const res = await rollbackRegistryChampion(targetVersion);
      const updatedSummary = await getBatchesSummary();
      setSummary(updatedSummary);
      setActionMessage(`Instant Rollback: ${res.message}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setProcessing(false);
    }
  }

  async function handleSimulateHealthShock() {
    if (processing || evaluatingCandidateBatchId !== null) return;
    setProcessing(true);
    setError(null);
    setActionMessage(null);
    try {
      const res = await runPostDeploymentHealthCheck(0.42, true);
      const updatedSummary = await getBatchesSummary();
      setSummary(updatedSummary);
      setActionMessage(`Post-Deployment Health Check: ${res.message}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setProcessing(false);
    }
  }

  async function handleRunScenario(scenarioIdOverride = null) {
    if (runningScenario || processing) return;
    const targetId = scenarioIdOverride || selectedScenarioId;
    setRunningScenario(true);
    setError(null);
    setActionMessage(null);
    try {
      const opts = {
        evaluate_candidate: evaluateScenarioCandidate,
        min_consecutive_degraded: Number(minConsecutiveDegraded),
        cooldown_batches: Number(cooldownBatches),
        min_labeled_samples: Number(minLabeledSamples),
      };
      if (maxRetrainCostUsd !== '' && !Number.isNaN(Number(maxRetrainCostUsd))) {
        opts.max_retrain_cost_usd = Number(maxRetrainCostUsd);
      }
      const res = await runScenarioSimulation(targetId, opts);
      setActiveScenarioRun(res.run);
      setCumulativeEconomicLedger(res.cumulative_economic_ledger);
      const updatedCatalog = await getScenarios().catch(() => null);
      if (updatedCatalog) {
        setScenarioCatalog(updatedCatalog.scenarios || []);
      }
      setActionMessage(`Scenario Suite: ${res.message}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningScenario(false);
    }
  }

  async function handleReset() {
    if (processing) return;
    try {
      setProcessing(true);
      setError(null);
      await resetBatches();
      setActiveScenarioRun(null);
      setActionMessage('Batch simulation stream, cost-aware ledger, and scenario savings cache have been reset.');
      const [updatedSummary, updatedScenarios] = await Promise.all([
        getBatchesSummary(),
        getScenarios().catch(() => null),
      ]);
      setSummary(updatedSummary);
      if (updatedScenarios) {
        setScenarioCatalog(updatedScenarios.scenarios || []);
        setCumulativeEconomicLedger(updatedScenarios.cumulative_economic_ledger || null);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setProcessing(false);
    }
  }

  const modelReady = summary ? summary.model_ready : (modelStatus && modelStatus.exists);
  const nextBatchId = summary ? summary.next_batch_id : 1;
  const processedCount = summary ? summary.processed_count : 0;
  const totalBatches = summary ? summary.total_batches : 2;
  const isComplete = processedCount >= totalBatches;

  return (
    <div className="space-y-6">
      {/* Page Title & Context */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-[#14213D]">
            Chronological Batch Simulation
          </h1>
          <p className="mt-1 text-xs text-[#526581]">
            Simulated incoming data stream evaluated against the fixed Champion Model with multi-signal drift and performance monitoring
          </p>
        </div>

        {/* Stream Action Controls */}
        <div className="flex items-center gap-3">
          <button
            onClick={handleReset}
            disabled={
              processing ||
              runningScenario ||
              (processedCount === 0 && !(cumulativeEconomicLedger?.total_batches > 0))
            }
            className="inline-flex items-center gap-2 rounded-2xl border border-[#DFE7F1] bg-white px-4 py-2.5 text-xs font-semibold text-[#526581] shadow-sm transition-all hover:bg-[#F0F5FA] hover:text-[#14213D] active:scale-95 disabled:opacity-40 cursor-pointer"
            title="Reset stream state and scenario economic savings cache"
          >
            <RotateCcw className={`h-3.5 w-3.5 ${processing ? 'animate-spin' : ''}`} />
            <span>Reset Stream</span>
          </button>

          <button
            onClick={handleProcessNextBatch}
            disabled={processing || isComplete || !modelReady}
            className="inline-flex items-center gap-2 rounded-2xl bg-[#2878E5] px-5 py-2.5 text-xs font-bold text-white shadow-md shadow-[#2878E5]/30 transition-all hover:bg-[#1E6FD9] hover:shadow-lg active:scale-95 disabled:opacity-50 cursor-pointer"
          >
            {processing ? (
              <>
                <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                <span>Evaluating Batch {nextBatchId}...</span>
              </>
            ) : isComplete ? (
              <>
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>All Batches Evaluated</span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5 fill-white" />
                <span>Process Next Batch ({nextBatchId} of {totalBatches})</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Model Not Ready Banner */}
      {!modelReady && !loading && (
        <div className="rounded-2xl bg-[#FEF4E6] p-4 border border-[#F59E0B]/30 text-xs">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5 text-[#B45309]">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span className="font-semibold">
                Champion Model artifact not found. Baseline model must be trained before scoring incoming batches.
              </span>
            </div>
            {onNavigate && (
              <button
                onClick={() => onNavigate('training')}
                className="inline-flex items-center gap-1 rounded-xl bg-[#F59E0B] px-3 py-1.5 text-xs font-bold text-white shadow-sm hover:bg-[#D97706] cursor-pointer"
              >
                <span>Go to Model Training</span>
                <ArrowRight className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* Action Success / Notice Message */}
      {actionMessage && (
        <div className="rounded-2xl bg-[#E6F8F0] p-4 text-[#14213D] border border-[#20B981]/30 text-xs">
          <div className="flex items-center gap-2.5 text-[#137A55]">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-[#20B981]" />
            <span className="font-medium">{actionMessage}</span>
          </div>
        </div>
      )}

      {/* Error Banner */}
      {error && (
        <div className="rounded-2xl bg-[#FDECEE] p-4 text-[#14213D] border border-[#F16B7A]/30 text-xs">
          <div className="flex items-center gap-2.5 text-[#C82333]">
            <AlertCircle className="h-4 w-4 shrink-0 text-[#F16B7A]" />
            <span className="font-medium font-mono whitespace-pre-wrap">{error}</span>
          </div>
        </div>
      )}

      {/* Loading Skeleton */}
      {loading && (
        <div className="neu-card rounded-3xl p-8 text-center text-xs text-[#7A8B9E]">
          <RefreshCw className="mx-auto h-6 w-6 animate-spin text-[#2878E5] mb-2" />
          <span>Loading chronological stream partition bounds...</span>
        </div>
      )}

      {summary && (
        <div className="space-y-6">
          {/* Stream Progress Stepper Banner */}
          <div className="neu-card rounded-3xl p-6">
            <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
              <div>
                <div className="text-[11px] font-bold uppercase tracking-wider text-[#7A8B9E]">
                  Simulation Stream Timeline
                </div>
                <div className="mt-1 text-sm font-bold text-[#14213D]">
                  {isComplete ? (
                    <span className="text-[#20B981] flex items-center gap-1.5">
                      <CheckCircle2 className="h-4 w-4" /> Full 90-Day Simulation Stream Complete
                    </span>
                  ) : (
                    <span>
                      Stream Position: Batch {processedCount + 1} of {totalBatches} (
                      {processedCount === 0 ? 'Initial State' : `${processedCount} Completed`})
                    </span>
                  )}
                </div>
              </div>

              {/* Step Badges */}
              <div className="flex items-center gap-2 text-xs">
                {/* Reference Step */}
                <div className="flex items-center gap-2 rounded-xl bg-[#E8F1FC] px-3 py-1.5 border border-[#D5E4F7] font-semibold text-[#2878E5]">
                  <Database className="h-3.5 w-3.5" />
                  <span>Reference (Days 1–60)</span>
                </div>
                <ArrowRight className="h-3 w-3 text-[#A0B0C0]" />

                {/* Batch Step Badges */}
                {summary.batches.map((b, idx) => {
                  const isDone = b.status === 'processed';
                  const isCurrent = !isDone && summary.next_batch_id === b.batch_id;
                  return (
                    <React.Fragment key={b.batch_id}>
                      <div
                        className={`flex items-center gap-1.5 rounded-xl px-3 py-1.5 font-semibold text-xs border ${
                          isDone
                            ? 'bg-[#E6F8F0] text-[#20B981] border-[#20B981]/30'
                            : isCurrent
                            ? 'bg-[#FFF8E6] text-[#D97706] border-[#F59E0B]/40 shadow-sm ring-1 ring-[#F59E0B]/30'
                            : 'bg-white text-[#7A8B9E] border-[#DFE7F1]'
                        }`}
                      >
                        {isDone ? (
                          <CheckCircle2 className="h-3.5 w-3.5" />
                        ) : (
                          <span className="h-2 w-2 rounded-full bg-current" />
                        )}
                        <span>Batch {b.batch_id}</span>
                      </div>
                      {idx < summary.batches.length - 1 && (
                        <ArrowRight className="h-3 w-3 text-[#A0B0C0]" />
                      )}
                    </React.Fragment>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Reference Window Card */}
          <div className="neu-card rounded-3xl p-6 sm:p-7">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center pb-4 border-b border-[#DFE7F1]">
              <div className="flex items-center gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-2xl bg-[#E8F1FC] text-[#2878E5]">
                  <Database className="h-4 w-4" />
                </div>
                <div>
                  <h2 className="text-sm font-bold text-[#14213D]">
                    Reference Window (Days 1–60)
                  </h2>
                  <p className="text-[11px] text-[#7A8B9E]">
                    Initial baseline training horizon — fixed model architecture and drift reference distributions
                  </p>
                </div>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E8F1FC] px-3 py-1 text-[11px] font-bold text-[#2878E5]">
                <ShieldCheck className="h-3 w-3" /> Baseline Horizon
              </span>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5 text-xs">
              <div className="neu-inset rounded-xl p-3">
                <div className="text-[#7A8B9E] text-[11px]">Calendar Range</div>
                <div className="mt-0.5 font-bold text-[#14213D]">
                  {summary.reference_window.start_date} to {summary.reference_window.end_date}
                </div>
              </div>
              <div className="neu-inset rounded-xl p-3">
                <div className="text-[#7A8B9E] text-[11px]">Row Count</div>
                <div className="mt-0.5 font-bold text-[#14213D] tabular-nums">
                  {summary.reference_window.row_count.toLocaleString()} rows
                </div>
              </div>
              <div className="neu-inset rounded-xl p-3">
                <div className="text-[#7A8B9E] text-[11px]">Unique Dates</div>
                <div className="mt-0.5 font-bold text-[#14213D]">
                  {summary.reference_window.unique_dates} days (60.0%)
                </div>
              </div>
              <div className="neu-inset rounded-xl p-3">
                <div className="text-[#7A8B9E] text-[11px]">Stockout Incidence</div>
                <div className="mt-0.5 font-bold text-[#14213D]">
                  {summary.reference_window.stockout_incidence !== null && summary.reference_window.stockout_incidence !== undefined
                    ? `${(summary.reference_window.stockout_incidence * 100).toFixed(2)}%`
                    : '—'}
                </div>
              </div>
              <div className="neu-inset rounded-xl p-3">
                <div className="text-[#7A8B9E] text-[11px]">Active Champion Baseline F1</div>
                <div className="mt-0.5 font-bold text-[#2878E5] tabular-nums">
                  {summary.reference_window.baseline_f1 !== null && summary.reference_window.baseline_f1 !== undefined
                    ? summary.reference_window.baseline_f1.toFixed(4)
                    : 'Unavailable'}
                </div>
              </div>
            </div>
          </div>

          {/* Iteration 6: Cost-Aware Decision Engine & Compute Ledger */}
          <div className="neu-card rounded-3xl p-6 sm:p-7 space-y-5">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center pb-4 border-b border-[#DFE7F1]">
              <div className="flex items-center gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-2xl bg-[#E6F8F0] text-[#20B981]">
                  <DollarSign className="h-4 w-4" />
                </div>
                <div>
                  <h2 className="text-sm font-bold text-[#14213D]">
                    Cost-Aware Decision Engine &amp; Compute Ledger
                  </h2>
                  <p className="text-[11px] text-[#7A8B9E]">
                    Persistence filtering, cooldown windows, minimum labeled sample volume, and AWS c5.xlarge ($0.170/hr) proxy cost estimation
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setCostAwareEnabled((prev) => !prev)}
                  className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[11px] font-bold border transition-all cursor-pointer ${
                    costAwareEnabled
                      ? 'bg-[#E6F8F0] text-[#20B981] border-[#20B981]/30'
                      : 'bg-[#EEF3F8] text-[#526581] border-[#DFE7F1]'
                  }`}
                >
                  <Sliders className="h-3 w-3" />
                  <span>{costAwareEnabled ? 'Cost-Aware Guards: ON (Iter 6)' : 'Stateless Policy Mode (Iter 5)'}</span>
                </button>

                {processedCount > 0 && (
                  <button
                    type="button"
                    onClick={handleReevaluateCachedBatches}
                    disabled={processing}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[#2878E5] px-3 py-1.5 text-[11px] font-bold text-white shadow-sm hover:bg-[#1E6FD9] disabled:opacity-50 cursor-pointer"
                  >
                    <RefreshCw className={`h-3 w-3 ${processing ? 'animate-spin' : ''}`} />
                    <span>Apply to Cached Batches</span>
                  </button>
                )}
              </div>
            </div>

            {/* Guard Configuration Controls */}
            {costAwareEnabled && (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                <label className="neu-inset rounded-xl p-3 block">
                  <span className="text-[#7A8B9E] text-[11px] block">Persistence (Consecutive Batches)</span>
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={minConsecutiveDegraded}
                    onChange={(e) => setMinConsecutiveDegraded(Math.max(1, Number(e.target.value) || 1))}
                    className="mt-1 w-full rounded-lg border border-[#DFE7F1] bg-white px-2.5 py-1 font-bold text-[#14213D] tabular-nums focus:outline-none focus:ring-1 focus:ring-[#2878E5]"
                  />
                </label>

                <label className="neu-inset rounded-xl p-3 block">
                  <span className="text-[#7A8B9E] text-[11px] block">Cooldown Window (Batches)</span>
                  <input
                    type="number"
                    min={0}
                    max={20}
                    value={cooldownBatches}
                    onChange={(e) => setCooldownBatches(Math.max(0, Number(e.target.value) || 0))}
                    className="mt-1 w-full rounded-lg border border-[#DFE7F1] bg-white px-2.5 py-1 font-bold text-[#14213D] tabular-nums focus:outline-none focus:ring-1 focus:ring-[#2878E5]"
                  />
                </label>

                <label className="neu-inset rounded-xl p-3 block">
                  <span className="text-[#7A8B9E] text-[11px] block">Min New Labeled Samples</span>
                  <input
                    type="number"
                    min={0}
                    step={100}
                    value={minLabeledSamples}
                    onChange={(e) => setMinLabeledSamples(Math.max(0, Number(e.target.value) || 0))}
                    className="mt-1 w-full rounded-lg border border-[#DFE7F1] bg-white px-2.5 py-1 font-bold text-[#14213D] tabular-nums focus:outline-none focus:ring-1 focus:ring-[#2878E5]"
                  />
                </label>

                <label className="neu-inset rounded-xl p-3 block">
                  <span className="text-[#7A8B9E] text-[11px] block">Optional Proxy Cost Cap ($)</span>
                  <input
                    type="number"
                    min={0}
                    step="0.0001"
                    placeholder="No Cap"
                    value={maxRetrainCostUsd}
                    onChange={(e) => setMaxRetrainCostUsd(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-[#DFE7F1] bg-white px-2.5 py-1 font-bold text-[#14213D] tabular-nums placeholder:text-[#A0B0C0] placeholder:font-normal focus:outline-none focus:ring-1 focus:ring-[#2878E5]"
                  />
                </label>
              </div>
            )}

            {/* Live Cost-Aware Ledger Metrics */}
            {summary.cost_ledger && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6 text-xs">
                  <div className="neu-inset rounded-xl p-3">
                    <span className="text-[#7A8B9E] block text-[11px]">Next Retrain Proxy</span>
                    <span className="font-bold text-[#14213D] tabular-nums text-sm">
                      {summary.cost_ledger.next_retrain_estimate?.available
                        ? summary.cost_ledger.next_retrain_estimate.formatted_cost
                        : 'Estimate Unavailable'}
                    </span>
                    <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                      {summary.cost_ledger.next_retrain_estimate?.available
                        ? `~${formatFloatValue(summary.cost_ledger.next_retrain_estimate.estimated_runtime_seconds, 2)}s (${summary.cost_ledger.accumulated_training_rows?.toLocaleString()} rows)`
                        : 'Runtime unavailable'}
                    </span>
                  </div>

                  <div className="neu-inset rounded-xl p-3">
                    <span className="text-[#7A8B9E] block text-[11px]">Retrains Approved</span>
                    <span className="font-bold text-[#F16B7A] tabular-nums text-sm">
                      {summary.cost_ledger.approved_retrains}
                    </span>
                    <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                      Est. Proxy: {summary.cost_ledger.formatted_approved_cost || '$0.0000'}
                    </span>
                  </div>

                  <div className="neu-inset rounded-xl p-3">
                    <span className="text-[#7A8B9E] block text-[11px]">Avoided / Deferred</span>
                    <span className="font-bold text-[#20B981] tabular-nums text-sm">
                      {summary.cost_ledger.avoided_retrains}
                    </span>
                    <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                      Proxy Avoided: {summary.cost_ledger.formatted_avoided_cost || '$0.0000'}
                    </span>
                  </div>

                  <div className="neu-inset rounded-xl p-3">
                    <span className="text-[#7A8B9E] block text-[11px]">Persistence Streak</span>
                    <span className="font-bold text-[#14213D] tabular-nums text-sm">
                      {summary.cost_ledger.current_state?.consecutive_degraded_batches ?? 0} / {minConsecutiveDegraded}
                    </span>
                    <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                      Consecutive degraded
                    </span>
                  </div>

                  <div className="neu-inset rounded-xl p-3">
                    <span className="text-[#7A8B9E] block text-[11px]">Cooldown State</span>
                    <span className="font-bold text-[#20B981] tabular-nums text-sm">
                      {summary.cost_ledger.current_state?.batches_since_last_retrain === null ||
                      summary.cost_ledger.current_state?.batches_since_last_retrain === undefined
                        ? 'Clear'
                        : summary.cost_ledger.current_state.batches_since_last_retrain < cooldownBatches
                        ? `Active (${cooldownBatches - summary.cost_ledger.current_state.batches_since_last_retrain} left)`
                        : 'Clear'}
                    </span>
                    <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                      Window: {cooldownBatches} batches
                    </span>
                  </div>

                  <div className="neu-inset rounded-xl p-3">
                    <span className="text-[#7A8B9E] block text-[11px]">Cumulative Labels</span>
                    <span className="font-bold text-[#2878E5] tabular-nums text-sm">
                      {(summary.cost_ledger.current_state?.cumulative_new_labeled_samples ?? 0).toLocaleString()}
                    </span>
                    <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                      Min required: {minLabeledSamples.toLocaleString()}
                    </span>
                  </div>
                </div>

                <div className="rounded-xl bg-[#F0F5FA] p-3 text-[11px] border border-[#DCE6F2] flex items-start gap-2">
                  <Cpu className="h-3.5 w-3.5 text-[#2878E5] shrink-0 mt-0.5" />
                  <p className="text-[#526581] leading-relaxed">
                    <strong className="text-[#14213D]">Estimated Cloud Proxy ({summary.cost_ledger.pricing_assumption?.instance_type || 'AWS c5.xlarge'} @ ${summary.cost_ledger.pricing_assumption?.hourly_rate_usd?.toFixed(3) || '0.170'}/hr):</strong>{' '}
                    {summary.cost_ledger.pricing_assumption?.disclaimer || 'Monetary figures represent estimated compute proxies derived from empirical O(N log N) scaling, not actual cloud invoices.'}
                  </p>
                </div>
              </div>
            )}
          </div>

          {/* Iteration 8: Model Registry, Version Lineage & Instant Rollback */}
          {summary.registry && (
            <div className="neu-card rounded-3xl p-6 sm:p-7 space-y-4">
              <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center pb-4 border-b border-[#DFE7F1]">
                <div className="flex items-center gap-3">
                  <div className="flex h-9 w-9 items-center justify-center rounded-2xl bg-[#EEF2FF] text-[#4F46E5]">
                    <GitBranch className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 className="text-sm font-bold text-[#14213D]">
                      Model Registry, Version Lineage &amp; Instant Rollback
                    </h2>
                    <p className="text-[11px] text-[#7A8B9E]">
                      Persistent version lineage ({summary.registry.registry_path}) with atomic champion pointer switching and zero binary deletion
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E6F8F0] px-3 py-1 text-[11px] font-bold text-[#20B981] border border-[#20B981]/30">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    <span>Active Champion: {summary.registry.active_version || 'None'}</span>
                  </span>

                  <button
                    type="button"
                    onClick={handleSimulateHealthShock}
                    disabled={processing || !summary.registry.active_version}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-[#F59E0B]/40 bg-[#FEF4E6] px-3 py-1.5 text-[11px] font-bold text-[#D97706] hover:bg-[#FDE8C8] disabled:opacity-40 cursor-pointer"
                    title="Simulate post-deployment critical failure (F1 = 0.42 < 0.50 floor) with auto-rollback"
                  >
                    <AlertTriangle className="h-3.5 w-3.5" />
                    <span>Health Check Shock (F1 &lt; 0.50)</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => handleRollback()}
                    disabled={processing || !summary.registry.can_rollback}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[#F16B7A] px-3.5 py-1.5 text-[11px] font-bold text-white shadow-sm hover:bg-[#DC4F60] disabled:opacity-40 cursor-pointer"
                    title="Atomically revert active champion pointer to prior known-good version"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    <span>One-Click Rollback</span>
                  </button>
                </div>
              </div>

              {/* Model Lineage Table */}
              {summary.registry.versions?.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs min-w-[680px]">
                    <thead>
                      <tr className="border-b border-[#DFE7F1] text-[10px] font-bold uppercase tracking-wider text-[#7A8B9E]">
                        <th className="py-2 pr-3">Version</th>
                        <th className="py-2 pr-3">Status</th>
                        <th className="py-2 pr-3">Validation F1</th>
                        <th className="py-2 pr-3">Precision / Recall</th>
                        <th className="py-2 pr-3">SHA-256 Digest</th>
                        <th className="py-2 pr-3">Artifact Path</th>
                        <th className="py-2 text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#EEF3F8]">
                      {summary.registry.versions.map((ver) => {
                        const isActive = ver.version_id === summary.registry.active_version;
                        return (
                          <tr key={ver.version_id} className={isActive ? 'bg-[#F4FAF7]' : ''}>
                            <td className="py-2.5 pr-3 font-bold text-[#14213D] font-mono">
                              {ver.version_id}
                            </td>
                            <td className="py-2.5 pr-3">
                              <span
                                className={`inline-flex rounded-full px-2.5 py-0.5 text-[10px] font-bold border ${
                                  ver.status === 'active_champion'
                                    ? 'bg-[#E6F8F0] text-[#20B981] border-[#20B981]/30'
                                    : ver.status === 'rolled_back'
                                    ? 'bg-[#FDECEE] text-[#F16B7A] border-[#F16B7A]/30'
                                    : 'bg-[#EEF3F8] text-[#526581] border-[#DFE7F1]'
                                }`}
                              >
                                {formatRuleKey(ver.status.toUpperCase())}
                              </span>
                            </td>
                            <td className="py-2.5 pr-3 font-bold tabular-nums text-[#14213D]">
                              {formatFloatValue(ver.metrics?.f1)}
                            </td>
                            <td className="py-2.5 pr-3 tabular-nums text-[#526581]">
                              {formatFloatValue(ver.metrics?.precision)} / {formatFloatValue(ver.metrics?.recall)}
                            </td>
                            <td className="py-2.5 pr-3 font-mono text-[11px] text-[#7A8B9E]">
                              {ver.sha256 ? `${ver.sha256.slice(0, 12)}…` : '—'}
                            </td>
                            <td className="py-2.5 pr-3 font-mono text-[11px] text-[#526581]">
                              {ver.artifact_path}
                            </td>
                            <td className="py-2.5 text-right">
                              {isActive ? (
                                <span className="text-[10px] font-bold text-[#20B981]">Active</span>
                              ) : (
                                <button
                                  type="button"
                                  onClick={() => handleRollback(ver.version_id)}
                                  disabled={processing}
                                  className="rounded-lg border border-[#DFE7F1] bg-white px-2.5 py-1 text-[10px] font-bold text-[#2878E5] hover:bg-[#E8F1FC] disabled:opacity-40 cursor-pointer"
                                >
                                  Restore {ver.version_id}
                                </button>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="rounded-xl bg-[#F8FAFC] p-3 text-xs text-[#7A8B9E] border border-[#DFE7F1]">
                  No model versions registered yet. Train the baseline model to initialize Champion v1.
                </div>
              )}

              {/* Latest Registry Audit Event */}
              {summary.registry.audit_log?.length > 0 && (() => {
                const lastEvt = summary.registry.audit_log[summary.registry.audit_log.length - 1];
                return (
                  <div className="rounded-xl bg-[#F0F5FA] p-3 text-[11px] border border-[#DCE6F2] flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-[#526581]">
                      <Info className="h-3.5 w-3.5 text-[#2878E5] shrink-0" />
                      <span>
                        <strong className="text-[#14213D]">Latest Audit Event ({lastEvt.event}):</strong> {lastEvt.detail}
                      </span>
                    </div>
                    {lastEvt.rollback_recovery_ms !== undefined && (
                      <span className="shrink-0 rounded-full bg-white px-2.5 py-0.5 text-[10px] font-bold text-[#2878E5] border border-[#DCE6F2] tabular-nums">
                        Recovery: {lastEvt.rollback_recovery_ms} ms
                      </span>
                    )}
                  </div>
                );
              })()}
            </div>
          )}

          {/* Sequential Evaluation Batches */}
          <div className="space-y-6">
            <h2 className="text-sm font-bold text-[#14213D]">
              Incoming Chronological Evaluation Slices
            </h2>

            {summary.batches.map((batch) => {
              const isProcessed = batch.status === 'processed' && Boolean(batch.result);
              const res = batch.result;
              const drift = batch.drift;
              const perf = batch.performance;

              return (
                <div key={batch.batch_id} className="neu-card rounded-3xl p-6 sm:p-7 space-y-4">
                  {/* Batch Card Header */}
                  <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center pb-3 border-b border-[#DFE7F1]">
                    <div className="flex items-center gap-3">
                      <div
                        className={`flex h-8 w-8 items-center justify-center rounded-2xl text-xs font-bold ${
                          isProcessed
                            ? 'bg-[#E6F8F0] text-[#20B981]'
                            : 'bg-[#EEF3F8] text-[#526581]'
                        }`}
                      >
                        {batch.batch_id}
                      </div>
                      <div>
                        <h3 className="text-sm font-bold text-[#14213D]">
                          Batch {batch.batch_id} ({batch.start_date} to {batch.end_date})
                        </h3>
                        <p className="text-[11px] text-[#7A8B9E]">
                          15 calendar dates • {batch.row_count.toLocaleString()} observations
                        </p>
                      </div>
                    </div>

                    {/* Status Badges */}
                    <div className="flex items-center gap-2">
                      {isProcessed ? (
                        <>
                          {perf && (
                            (() => {
                              const perfCfg = getPerformanceStatusConfig(perf.performance_status);
                              const PerfIcon = perfCfg.icon;
                              return (
                                <span className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-bold border ${perfCfg.bg} ${perfCfg.text} ${perfCfg.border}`}>
                                  <PerfIcon className="h-3 w-3" />
                                  <span>{perfCfg.shortLabel}</span>
                                </span>
                              );
                            })()
                          )}
                          {batch.policy && (
                            (() => {
                              const policyCfg = getPolicyActionConfig(batch.policy.action);
                              const PolicyIcon = policyCfg.icon;
                              return (
                                <span
                                  className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-bold border ${policyCfg.bg} ${policyCfg.text} ${policyCfg.border}`}
                                  title={batch.policy.reason}
                                >
                                  <PolicyIcon className="h-3 w-3" />
                                  <span>Policy: {policyCfg.actionBadge}</span>
                                </span>
                              );
                            })()
                          )}
                          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E6F8F0] px-3 py-1 text-[11px] font-bold text-[#20B981] border border-[#20B981]/30">
                            <CheckCircle2 className="h-3.5 w-3.5" /> Evaluated
                          </span>
                        </>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EEF3F8] px-3 py-1 text-[11px] font-semibold text-[#7A8B9E]">
                          <Clock className="h-3 w-3" /> Pending Evaluation
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Batch Content: Processed Metrics or Awaiting Evaluation */}
                  {isProcessed ? (
                    <div className="space-y-4">
                      {/* Metric Cards Row */}
                      <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-6">
                        <MetricCard
                          title="F1 Score"
                          value={
                            perf?.labels_available && perf.f1 !== null
                              ? perf.f1.toFixed(4)
                              : res?.labels_available && res.metrics?.f1 !== null
                              ? res.metrics.f1.toFixed(4)
                              : 'N/A'
                          }
                          subtitle={
                            perf?.baseline_f1
                              ? `Baseline: ${perf.baseline_f1.toFixed(4)}`
                              : 'Harmonic Mean'
                          }
                          icon={BarChart2}
                          variant={perf?.labels_available ? 'green' : 'default'}
                        />
                        <MetricCard
                          title="ΔF1 Decay"
                          value={perf?.labels_available ? formatDeltaF1(perf.delta_f1) : 'N/A'}
                          subtitle={
                            perf?.labels_available
                              ? perf.delta_f1 > 0
                                ? 'Performance Drop'
                                : 'Performance Stable'
                              : 'Awaiting Labels'
                          }
                          icon={TrendingDown}
                          variant={
                            perf?.labels_available
                              ? perf.performance_status === 'healthy'
                                ? 'green'
                                : perf.performance_status === 'moderate_decay'
                                ? 'orange'
                                : perf.performance_status === 'severe_decay' || perf.performance_status === 'degraded'
                                ? 'coral'
                                : 'default'
                              : 'default'
                          }
                        />
                        <MetricCard
                          title="Precision"
                          value={
                            perf?.labels_available && perf.precision !== null
                              ? perf.precision.toFixed(4)
                              : res?.labels_available && res.metrics?.precision !== null
                              ? res.metrics.precision.toFixed(4)
                              : 'N/A'
                          }
                          subtitle="Exactness"
                          icon={Target}
                          variant="blue"
                        />
                        <MetricCard
                          title="Recall"
                          value={
                            perf?.labels_available && perf.recall !== null
                              ? perf.recall.toFixed(4)
                              : res?.labels_available && res.metrics?.recall !== null
                              ? res.metrics.recall.toFixed(4)
                              : 'N/A'
                          }
                          subtitle="Completeness"
                          icon={Crosshair}
                          variant="purple"
                        />
                        <MetricCard
                          title="Stockout Incidence"
                          value={
                            perf?.labels_available && perf.stockout_incidence !== null
                              ? `${(perf.stockout_incidence * 100).toFixed(2)}%`
                              : res?.labels_available && res.stockout_incidence !== null
                              ? `${(res.stockout_incidence * 100).toFixed(2)}%`
                              : 'N/A'
                          }
                          subtitle="Ground Truth Rate"
                          icon={Activity}
                          variant="orange"
                        />
                        <MetricCard
                          title="Max Feature PSI"
                          value={drift ? formatPsiValue(drift.max_monitored_feature_psi) : '—'}
                          subtitle={
                            drift
                              ? drift.overall_status === 'stable'
                                ? 'Stable Distribution'
                                : drift.overall_status === 'moderate'
                                ? 'Moderate Shift'
                                : drift.overall_status === 'drift_detected'
                                ? 'Drift Detected'
                                : drift.overall_status
                              : 'Awaiting Evaluation'
                          }
                          icon={ShieldCheck}
                          variant={
                            drift
                              ? drift.overall_status === 'stable'
                                ? 'green'
                                : drift.overall_status === 'moderate'
                                ? 'orange'
                                : drift.overall_status === 'drift_detected'
                                ? 'coral'
                                : 'default'
                              : 'default'
                          }
                        />
                      </div>

                      {/* Diagnostic Breakdown */}
                      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                        <div className="neu-inset rounded-xl p-3">
                          <span className="text-[#7A8B9E] block text-[11px]">Inference Runtime</span>
                          <span className="font-bold text-[#14213D] tabular-nums">
                            {res.profile?.duration_seconds ? `${res.profile.duration_seconds.toFixed(3)}s` : '—'}
                          </span>
                        </div>
                        <div className="neu-inset rounded-xl p-3">
                          <span className="text-[#7A8B9E] block text-[11px]">Peak RAM Usage</span>
                          <span className="font-bold text-[#14213D] tabular-nums">
                            {res.profile?.peak_ram_mb ? `${res.profile.peak_ram_mb.toFixed(1)} MB` : '—'}
                          </span>
                        </div>
                        <div className="neu-inset rounded-xl p-3">
                          <span className="text-[#7A8B9E] block text-[11px]">Predicted Positive Rate</span>
                          <span className="font-bold text-[#14213D] tabular-nums">
                            {res.predicted_stockout_rate !== null ? `${(res.predicted_stockout_rate * 100).toFixed(2)}%` : '—'}
                          </span>
                        </div>
                        <div className="neu-inset rounded-xl p-3">
                          <span className="text-[#7A8B9E] block text-[11px]">Predicted Stockouts</span>
                          <span className="font-bold text-[#14213D] tabular-nums">
                            {res.predictions_summary?.predicted_stockout_count?.toLocaleString()} of {res.row_count?.toLocaleString()}
                          </span>
                        </div>
                      </div>

                      {/* Cross-Signal Monitoring Matrix */}
                      <div className="neu-card-subtle rounded-2xl p-5 border border-[#E2EAF4] space-y-4">
                        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between pb-3 border-b border-[#E2EAF4]">
                          <div className="flex items-center gap-2.5">
                            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#E8F1FC] text-[#2878E5]">
                              <Activity className="h-4 w-4" />
                            </div>
                            <div>
                              <h4 className="text-xs font-bold text-[#14213D] uppercase tracking-wider">
                                Multi-Signal Telemetry Decoupling Summary
                              </h4>
                              <p className="text-[11px] text-[#7A8B9E]">
                                Independent observation of input feature drift (PSI / KS) alongside supervised predictive performance
                              </p>
                            </div>
                          </div>
                          <span className="rounded-full bg-[#EEF3F8] px-3 py-1 text-[11px] font-semibold text-[#526581]">
                            Cross-Signal View
                          </span>
                        </div>

                        {/* 4 Pillars Grid */}
                        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
                          {/* Pillar 1: Feature Drift (PSI) */}
                          <div className="rounded-xl bg-white p-3.5 border border-[#DFE7F1] shadow-xs space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold text-[#7A8B9E] uppercase">Feature Drift (PSI)</span>
                              {(() => {
                                const cfg = getDriftStatusConfig(drift?.overall_status);
                                const Icon = cfg.icon;
                                return (
                                  <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold border ${cfg.bg} ${cfg.text} ${cfg.border}`}>
                                    <Icon className="h-2.5 w-2.5" />
                                    <span>{cfg.shortLabel}</span>
                                  </span>
                                );
                              })()}
                            </div>
                            <div className="text-lg font-bold text-[#14213D] tabular-nums">
                              {drift ? `Max PSI: ${formatPsiValue(drift.max_monitored_feature_psi)}` : 'N/A'}
                            </div>
                            <p className="text-[11px] text-[#526581]">
                              Binned population shift across {drift?.monitored_feature_count ?? 3} features vs. 60-day baseline.
                            </p>
                          </div>

                          {/* Pillar 2: Continuous Shift (KS Test) */}
                          <div className="rounded-xl bg-white p-3.5 border border-[#DFE7F1] shadow-xs space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold text-[#7A8B9E] uppercase">Continuous Shift (KS)</span>
                              <span className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold bg-[#EEF3F8] text-[#526581]">
                                Two-Sample CDF
                              </span>
                            </div>
                            <div className="text-lg font-bold text-[#14213D] tabular-nums">
                              {drift?.feature_results?.discount?.ks_statistic !== null && drift?.feature_results?.discount?.ks_statistic !== undefined
                                ? `D = ${drift.feature_results.discount.ks_statistic.toFixed(4)}`
                                : 'N/A'}
                            </div>
                            <p className="text-[11px] text-[#526581]">
                              {drift?.feature_results?.discount?.ks_p_value !== null && drift?.feature_results?.discount?.ks_p_value !== undefined
                                ? `discount p-value: ${formatKsPValue(drift.feature_results.discount.ks_p_value)} (asymptotic)`
                                : 'Continuous KS evaluated on discount'}
                            </p>
                          </div>

                          {/* Pillar 3: Supervised Performance (F1 Decay) */}
                          <div className="rounded-xl bg-white p-3.5 border border-[#DFE7F1] shadow-xs space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold text-[#7A8B9E] uppercase">Performance (ΔF1)</span>
                              {(() => {
                                const cfg = getPerformanceStatusConfig(perf?.performance_status);
                                const Icon = cfg.icon;
                                return (
                                  <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold border ${cfg.bg} ${cfg.text} ${cfg.border}`}>
                                    <Icon className="h-2.5 w-2.5" />
                                    <span>{cfg.shortLabel}</span>
                                  </span>
                                );
                              })()}
                            </div>
                            <div className="text-lg font-bold text-[#14213D] tabular-nums">
                              {perf?.labels_available ? (
                                <span>
                                  {formatDeltaF1(perf.delta_f1)}{' '}
                                  <span className="text-xs font-normal text-[#526581]">
                                    ({perf.f1 !== null ? perf.f1.toFixed(4) : 'N/A'})
                                  </span>
                                </span>
                              ) : (
                                <span className="text-[#7A8B9E]">N/A</span>
                              )}
                            </div>
                            <p className="text-[11px] text-[#526581]">
                              {perf?.labels_available
                                ? `Compared to held-out baseline F1 (${perf.baseline_f1?.toFixed(4) ?? 'Unavailable'}).`
                                : 'Labels unobserved; performance metrics bypassed.'}
                            </p>
                          </div>

                          {/* Pillar 4: Label Availability */}
                          <div className="rounded-xl bg-white p-3.5 border border-[#DFE7F1] shadow-xs space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-[11px] font-bold text-[#7A8B9E] uppercase">Ground Truth Labels</span>
                              {perf?.labels_available ? (
                                <span className="inline-flex items-center gap-1 rounded-full bg-[#E6F8F0] px-2 py-0.5 text-[10px] font-bold text-[#20B981] border border-[#20B981]/30">
                                  <CheckCircle2 className="h-2.5 w-2.5" />
                                  <span>Available</span>
                                </span>
                              ) : (
                                <span className="inline-flex items-center gap-1 rounded-full bg-[#FFF8E6] px-2 py-0.5 text-[10px] font-bold text-[#D97706] border border-[#F59E0B]/30">
                                  <Clock className="h-2.5 w-2.5" />
                                  <span>Awaiting Labels</span>
                                </span>
                              )}
                            </div>
                            <div className="text-lg font-bold text-[#14213D] tabular-nums">
                              {perf?.labels_available ? (
                                `${res.row_count?.toLocaleString()} Verified`
                              ) : (
                                <span className="text-[#D97706]">Delayed Feedback</span>
                              )}
                            </div>
                            <p className="text-[11px] text-[#526581]">
                              {perf?.labels_available
                                ? 'Ground-truth stockouts present for supervised validation.'
                                : 'Delayed label feedback prevents immediate performance verification.'}
                            </p>
                          </div>
                        </div>

                        {/* Decoupling Explanation Note */}
                        <div className="rounded-xl bg-[#F0F5FA] p-3 text-[11px] border border-[#DCE6F2] space-y-1">
                          <div className="flex items-center gap-2 font-semibold text-[#14213D]">
                            <Info className="h-3.5 w-3.5 text-[#2878E5] shrink-0" />
                            <span>Multi-Signal Decoupling Principle</span>
                          </div>
                          <p className="text-[#526581] leading-relaxed">
                            Input distribution stability (PSI/KS) and predictive classification accuracy (F1) operate as independent monitoring signals.
                            A batch may demonstrate stable input distributions while simultaneously experiencing performance degradation (e.g. silent concept drift or shifting target prevalence),
                            or conversely show feature distribution shifts without accuracy loss (virtual drift). Neither signal alone establishes the cause of another.
                          </p>
                        </div>
                      </div>

                      {/* Retraining Policy Gate Decision Panel (Iteration 5 - Stage 5D) */}
                      <div className="neu-card-subtle rounded-2xl p-5 border border-[#E2EAF4] space-y-4">
                        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between pb-3 border-b border-[#E2EAF4]">
                          <div className="flex items-center gap-2.5">
                            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#E8F1FC] text-[#2878E5]">
                              <ShieldCheck className="h-4 w-4" />
                            </div>
                            <div>
                              <h4 className="text-xs font-bold text-[#14213D] uppercase tracking-wider">
                                Retraining Policy Gate Decision
                              </h4>
                              <p className="text-[11px] text-[#7A8B9E]">
                                Automated decision engine evaluating distribution drift against supervised performance decay
                              </p>
                            </div>
                          </div>

                          {/* Policy Action Badge */}
                          {batch.policy ? (
                            (() => {
                              const pCfg = getPolicyActionConfig(batch.policy.action);
                              const PIcon = pCfg.icon;
                              return (
                                <div className="flex items-center gap-2">
                                  <span
                                    className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1 text-xs font-bold border ${pCfg.bg} ${pCfg.text} ${pCfg.border}`}
                                  >
                                    <PIcon className="h-3.5 w-3.5" />
                                    <span>Action: {pCfg.actionBadge}</span>
                                  </span>
                                  <span
                                    className={`rounded-full px-2.5 py-0.5 text-[10px] font-semibold ${getRuleKeyBadgeClasses(
                                      batch.policy.rule_key
                                    )}`}
                                  >
                                    {formatRuleKey(batch.policy.rule_key)}
                                  </span>
                                </div>
                              );
                            })()
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full bg-[#EEF3F8] px-3 py-1 text-[11px] font-semibold text-[#7A8B9E]">
                              <Clock className="h-3 w-3" /> Policy Pending
                            </span>
                          )}
                        </div>

                        {batch.policy ? (
                          <div className="space-y-3.5">
                            {/* Audit Justification Banner */}
                            {(() => {
                              const pCfg = getPolicyActionConfig(batch.policy.action);
                              return (
                                <div className={`rounded-xl p-4 border ${pCfg.bg} ${pCfg.border} space-y-1.5`}>
                                  <div className="flex items-center justify-between">
                                    <span className={`text-[11px] font-bold uppercase tracking-wider ${pCfg.text}`}>
                                      Audit Rule Justification • {batch.policy.rule_key}
                                    </span>
                                    <span className={`text-[10px] font-semibold ${pCfg.text}`}>
                                      {pCfg.tagline}
                                    </span>
                                  </div>
                                  <p className="text-xs text-[#14213D] font-medium leading-relaxed">
                                    {batch.policy.reason}
                                  </p>
                                </div>
                              );
                            })()}

                            {/* Evaluated Signal Summary Grid */}
                            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5 text-xs">
                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Performance Status</span>
                                <span
                                  className={`font-bold tabular-nums text-sm ${
                                    batch.policy.signals?.is_performance_degraded
                                      ? 'text-[#F16B7A]'
                                      : 'text-[#20B981]'
                                  }`}
                                >
                                  {batch.policy.signals?.is_performance_degraded ? 'Degraded' : 'Healthy'}
                                </span>
                                <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                  {batch.policy.signals?.delta_f1 !== null && batch.policy.signals?.delta_f1 !== undefined
                                    ? `ΔF1: ${formatDeltaF1(batch.policy.signals.delta_f1)}`
                                    : 'ΔF1 Unavailable'}
                                </span>
                              </div>

                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Feature Drift State</span>
                                <span
                                  className={`font-bold tabular-nums text-sm ${
                                    batch.policy.signals?.is_drift_detected
                                      ? 'text-[#F16B7A]'
                                      : batch.policy.signals?.is_moderate_drift
                                      ? 'text-[#D97706]'
                                      : 'text-[#20B981]'
                                  }`}
                                >
                                  {batch.policy.signals?.is_drift_detected
                                    ? 'Drift Detected'
                                    : batch.policy.signals?.is_moderate_drift
                                    ? 'Moderate Shift'
                                    : 'Distribution Stable'}
                                </span>
                                <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                  Max PSI: {formatPsiValue(batch.policy.signals?.max_monitored_psi)}
                                </span>
                              </div>

                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Labels Evidence</span>
                                <span
                                  className={`font-bold tabular-nums text-sm ${
                                    batch.policy.signals?.labels_available
                                      ? 'text-[#20B981]'
                                      : 'text-[#D97706]'
                                  }`}
                                >
                                  {batch.policy.signals?.labels_available ? 'Observed' : 'Delayed / Missing'}
                                </span>
                                <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                  {batch.policy.signals?.labels_available
                                    ? 'Supervised F1 Active'
                                    : 'Deferred Verification'}
                                </span>
                              </div>

                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Materially Drifted</span>
                                <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                  {batch.policy.signals?.drifted_features?.length > 0
                                    ? batch.policy.signals.drifted_features.join(', ')
                                    : 'None (0 features)'}
                                </span>
                                <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                  {batch.policy?.config?.drift_psi_threshold !== undefined
                                    ? `PSI ≥ ${batch.policy.config.drift_psi_threshold.toFixed(2)} threshold`
                                    : 'PSI ≥ 0.25 threshold'}
                                </span>
                              </div>

                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Watchlist Features</span>
                                <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                  {batch.policy.signals?.moderate_features?.length > 0
                                    ? batch.policy.signals.moderate_features.join(', ')
                                    : 'None (0 features)'}
                                </span>
                                <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                  {batch.policy?.config?.stable_psi_threshold !== undefined && batch.policy?.config?.drift_psi_threshold !== undefined
                                    ? `${batch.policy.config.stable_psi_threshold.toFixed(2)} ≤ PSI < ${batch.policy.config.drift_psi_threshold.toFixed(2)} range`
                                    : '0.10 ≤ PSI < 0.25 range'}
                                </span>
                              </div>
                            </div>

                            {/* Iteration 6 Cost-Aware Guard & Proxy Compute Telemetry Strip */}
                            {(batch.policy.cost_analysis || batch.cost_estimate) && (
                              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs pt-1">
                                <div className="neu-inset rounded-xl p-3">
                                  <span className="text-[#7A8B9E] block text-[11px]">Projected Proxy Cost</span>
                                  <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                    {(batch.policy.cost_analysis?.cost_estimate || batch.cost_estimate)?.available
                                      ? (batch.policy.cost_analysis?.cost_estimate || batch.cost_estimate).formatted_cost
                                      : 'Estimate Unavailable'}
                                  </span>
                                  <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                    {(batch.policy.cost_analysis?.cost_estimate || batch.cost_estimate)?.available
                                      ? `~${formatFloatValue((batch.policy.cost_analysis?.cost_estimate || batch.cost_estimate).estimated_runtime_seconds, 2)}s • Estimated Proxy`
                                      : 'Rate or runtime missing'}
                                  </span>
                                </div>

                                <div className="neu-inset rounded-xl p-3">
                                  <span className="text-[#7A8B9E] block text-[11px]">Persistence Counter</span>
                                  <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                    {batch.policy.cost_analysis
                                      ? `${batch.policy.cost_analysis.consecutive_degraded_after} / ${batch.policy.cost_analysis.min_consecutive_degraded}`
                                      : 'Stateless'}
                                  </span>
                                  <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                    {batch.policy.cost_analysis?.cost_aware_enabled
                                      ? 'Cost-Aware Guard Active'
                                      : 'Iter 5 Stateless Mode'}
                                  </span>
                                </div>

                                <div className="neu-inset rounded-xl p-3">
                                  <span className="text-[#7A8B9E] block text-[11px]">Labeled Volume</span>
                                  <span className="font-bold text-[#2878E5] tabular-nums text-sm">
                                    {batch.policy.cost_analysis
                                      ? batch.policy.cost_analysis.cumulative_labeled_samples_after?.toLocaleString()
                                      : '—'}
                                  </span>
                                  <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                    {batch.policy.cost_analysis
                                      ? `Floor: ${batch.policy.cost_analysis.min_labeled_samples?.toLocaleString()} samples`
                                      : 'Volume guard inactive'}
                                  </span>
                                </div>

                                <div className="neu-inset rounded-xl p-3">
                                  <span className="text-[#7A8B9E] block text-[11px]">Max Recovery Hypothesis</span>
                                  <span className="font-bold text-[#20B981] tabular-nums text-sm">
                                    {batch.policy.cost_analysis?.expected_f1_recovery_upper_bound !== null &&
                                    batch.policy.cost_analysis?.expected_f1_recovery_upper_bound !== undefined
                                      ? `≤ +${formatFloatValue(batch.policy.cost_analysis.expected_f1_recovery_upper_bound, 4)}`
                                      : 'N/A'}
                                  </span>
                                  <span className="text-[10px] text-[#7A8B9E] block mt-0.5">
                                    Upper-bound ΔF1 (not guaranteed)
                                  </span>
                                </div>
                              </div>
                            )}

                            {/* Governance Disclaimer Note */}
                            <div className="rounded-xl bg-[#F0F5FA] p-3 text-[11px] border border-[#DCE6F2] flex items-start gap-2">
                              <Info className="h-3.5 w-3.5 text-[#2878E5] shrink-0 mt-0.5" />
                              <p className="text-[#526581] leading-relaxed">
                                <strong className="text-[#14213D]">Policy Recommendation Only:</strong> The policy gate emits an auditable recommendation based on runtime telemetry.
                                Approval does not immediately trigger candidate model training, and dollar amounts are estimated cloud compute proxies (AWS c5.xlarge @ $0.170/hr) rather than actual cloud bills.
                              </p>
                            </div>
                          </div>
                        ) : (
                          <div className="rounded-xl bg-[#F8FAFC] p-4 text-xs text-[#7A8B9E] border border-[#DFE7F1] flex items-center gap-2">
                            <Info className="h-4 w-4 text-[#7A8B9E] shrink-0" />
                            <span>Policy gate decision will be evaluated upon batch processing.</span>
                          </div>
                        )}
                      </div>

                      {/* Iteration 7: Candidate Evaluation Arena (Champion v1 vs Candidate v2) */}
                      {(batch.policy?.action === 'APPROVE_RETRAINING' || batch.candidate_arena) && (
                        <div className="neu-card-subtle rounded-2xl p-5 border border-[#D5E4F7] space-y-4">
                          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between pb-3 border-b border-[#E2EAF4]">
                            <div className="flex items-center gap-2.5">
                              <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#EEF2FF] text-[#4F46E5]">
                                <Award className="h-4 w-4" />
                              </div>
                              <div>
                                <h4 className="text-xs font-bold text-[#14213D] uppercase tracking-wider">
                                  Candidate Evaluation Arena (Dual-Validation Quality Gate)
                                </h4>
                                <p className="text-[11px] text-[#7A8B9E]">
                                  Trains isolated Candidate v2 on accumulated data and benchmarks head-to-head against Champion v1 on unseen held-out dates
                                </p>
                              </div>
                            </div>

                            {batch.policy?.action === 'APPROVE_RETRAINING' && (
                              <button
                                type="button"
                                onClick={() => handleRunCandidateArena(batch.batch_id)}
                                disabled={processing || evaluatingCandidateBatchId !== null}
                                className="inline-flex items-center gap-1.5 rounded-xl bg-[#4F46E5] px-4 py-2 text-xs font-bold text-white shadow-sm hover:bg-[#4338CA] disabled:opacity-50 cursor-pointer"
                              >
                                {evaluatingCandidateBatchId === batch.batch_id ? (
                                  <>
                                    <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                                    <span>Training &amp; Gating Candidate v2...</span>
                                  </>
                                ) : (
                                  <>
                                    <Play className="h-3.5 w-3.5 fill-white" />
                                    <span>{batch.candidate_arena ? 'Re-Run Candidate Arena' : 'Train &amp; Evaluate Candidate v2'}</span>
                                  </>
                                )}
                              </button>
                            )}
                          </div>

                          {/* Quality Gate Threshold Controls */}
                          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                            <label className="neu-inset rounded-xl p-3 block">
                              <span className="text-[#7A8B9E] text-[11px] block">Min ΔF1 Gain Threshold</span>
                              <input
                                type="number"
                                min={0}
                                max={1}
                                step="0.01"
                                value={minF1Improvement}
                                onChange={(e) => setMinF1Improvement(Math.max(0, Number(e.target.value) || 0))}
                                className="mt-1 w-full rounded-lg border border-[#DFE7F1] bg-white px-2.5 py-1 font-bold text-[#14213D] tabular-nums focus:outline-none focus:ring-1 focus:ring-[#4F46E5]"
                              />
                            </label>
                            <label className="neu-inset rounded-xl p-3 block">
                              <span className="text-[#7A8B9E] text-[11px] block">Recall Safety Floor</span>
                              <input
                                type="number"
                                min={0}
                                max={1}
                                step="0.01"
                                value={minRecallFloor}
                                onChange={(e) => setMinRecallFloor(Math.min(1, Math.max(0, Number(e.target.value) || 0)))}
                                className="mt-1 w-full rounded-lg border border-[#DFE7F1] bg-white px-2.5 py-1 font-bold text-[#14213D] tabular-nums focus:outline-none focus:ring-1 focus:ring-[#4F46E5]"
                              />
                            </label>
                            <div className="neu-inset rounded-xl p-3 col-span-2 flex items-center gap-2 text-[11px] text-[#526581]">
                              <ShieldCheck className="h-4 w-4 text-[#20B981] shrink-0" />
                              <span>
                                Champion v1 (<code className="font-mono text-[#14213D]">model_v1.joblib</code>) is strictly isolated and never overwritten during candidate evaluation.
                              </span>
                            </div>
                          </div>

                          {/* Arena Comparison Results */}
                          {batch.candidate_arena?.gate_result && (() => {
                            const gate = batch.candidate_arena.gate_result;
                            const isPromoted = gate.decision === 'PROMOTED';
                            return (
                              <div className="space-y-3.5">
                                {/* Verdict Banner */}
                                <div
                                  className={`rounded-xl p-4 border space-y-2 ${
                                    isPromoted
                                      ? 'bg-[#E6F8F0] border-[#20B981]/30'
                                      : 'bg-[#FDECEE] border-[#F16B7A]/30'
                                  }`}
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <span
                                      className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold text-white ${
                                        isPromoted ? 'bg-[#20B981]' : 'bg-[#F16B7A]'
                                      }`}
                                    >
                                      {isPromoted ? (
                                        <CheckCircle2 className="h-3.5 w-3.5" />
                                      ) : (
                                        <AlertTriangle className="h-3.5 w-3.5" />
                                      )}
                                      <span>
                                        {isPromoted
                                          ? 'CANDIDATE PROMOTED'
                                          : 'CANDIDATE REJECTED — CHAMPION V1 PRESERVED'}
                                      </span>
                                    </span>

                                    <div className="flex items-center gap-2 text-[10px] font-bold">
                                      <span
                                        className={`rounded-full px-2.5 py-0.5 border ${
                                          gate.checks?.f1_gate_passed
                                            ? 'bg-[#E6F8F0] text-[#20B981] border-[#20B981]/30'
                                            : 'bg-white text-[#F16B7A] border-[#F16B7A]/30'
                                        }`}
                                      >
                                        F1 Gate (≥ +{gate.config?.min_f1_improvement?.toFixed(2)}): {gate.checks?.f1_gate_passed ? 'PASS' : 'FAIL'}
                                      </span>
                                      <span
                                        className={`rounded-full px-2.5 py-0.5 border ${
                                          gate.checks?.recall_gate_passed
                                            ? 'bg-[#E6F8F0] text-[#20B981] border-[#20B981]/30'
                                            : 'bg-white text-[#F16B7A] border-[#F16B7A]/30'
                                        }`}
                                      >
                                        Recall Floor (≥ {gate.config?.min_recall_floor?.toFixed(2)}): {gate.checks?.recall_gate_passed ? 'PASS' : 'FAIL'}
                                      </span>
                                    </div>
                                  </div>

                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <p className="text-xs font-medium text-[#14213D] leading-relaxed">
                                      {gate.reason}
                                    </p>
                                    {isPromoted && (
                                      <button
                                        type="button"
                                        onClick={() => handlePromoteCandidate(batch.batch_id)}
                                        disabled={processing}
                                        className="inline-flex items-center gap-1.5 rounded-xl bg-[#20B981] px-3.5 py-1.5 text-xs font-bold text-white shadow-sm hover:bg-[#169C6C] disabled:opacity-50 cursor-pointer shrink-0"
                                      >
                                        <GitBranch className="h-3.5 w-3.5" />
                                        <span>Promote to Active Champion</span>
                                      </button>
                                    )}
                                  </div>
                                </div>

                                {/* Side-by-Side Champion vs Candidate Metrics */}
                                <div className="grid grid-cols-1 gap-3 md:grid-cols-2 text-xs">
                                  <div className="neu-inset rounded-xl p-4 space-y-2">
                                    <div className="flex items-center justify-between border-b border-[#DFE7F1] pb-2">
                                      <span className="font-bold text-[#14213D]">Champion v1 (Production Baseline)</span>
                                      <span className="rounded-full bg-[#E8F1FC] px-2 py-0.5 text-[10px] font-bold text-[#2878E5]">
                                        {gate.champion_preserved ? 'Active · Preserved' : 'Baseline'}
                                      </span>
                                    </div>
                                    <div className="grid grid-cols-3 gap-2 pt-1">
                                      <div>
                                        <span className="text-[10px] text-[#7A8B9E] block">Val F1</span>
                                        <span className="font-bold text-sm text-[#14213D] tabular-nums">
                                          {formatFloatValue(gate.champion_metrics?.f1)}
                                        </span>
                                      </div>
                                      <div>
                                        <span className="text-[10px] text-[#7A8B9E] block">Precision</span>
                                        <span className="font-bold text-sm text-[#14213D] tabular-nums">
                                          {formatFloatValue(gate.champion_metrics?.precision)}
                                        </span>
                                      </div>
                                      <div>
                                        <span className="text-[10px] text-[#7A8B9E] block">Recall</span>
                                        <span className="font-bold text-sm text-[#14213D] tabular-nums">
                                          {formatFloatValue(gate.champion_metrics?.recall)}
                                        </span>
                                      </div>
                                    </div>
                                  </div>

                                  <div className="neu-inset rounded-xl p-4 space-y-2">
                                    <div className="flex items-center justify-between border-b border-[#DFE7F1] pb-2">
                                      <span className="font-bold text-[#14213D]">Candidate v2 (Accumulated Data)</span>
                                      <span
                                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                                          isPromoted
                                            ? 'bg-[#E6F8F0] text-[#20B981]'
                                            : 'bg-[#FDECEE] text-[#F16B7A]'
                                        }`}
                                      >
                                        ΔF1: {gate.deltas?.f1_delta >= 0 ? `+${formatFloatValue(gate.deltas?.f1_delta)}` : formatFloatValue(gate.deltas?.f1_delta)}
                                      </span>
                                    </div>
                                    <div className="grid grid-cols-3 gap-2 pt-1">
                                      <div>
                                        <span className="text-[10px] text-[#7A8B9E] block">Val F1</span>
                                        <span className="font-bold text-sm text-[#14213D] tabular-nums">
                                          {formatFloatValue(gate.candidate_metrics?.f1)}
                                        </span>
                                      </div>
                                      <div>
                                        <span className="text-[10px] text-[#7A8B9E] block">Precision</span>
                                        <span className="font-bold text-sm text-[#14213D] tabular-nums">
                                          {formatFloatValue(gate.candidate_metrics?.precision)}
                                        </span>
                                      </div>
                                      <div>
                                        <span className="text-[10px] text-[#7A8B9E] block">Recall</span>
                                        <span
                                          className={`font-bold text-sm tabular-nums ${
                                            gate.checks?.recall_gate_passed ? 'text-[#20B981]' : 'text-[#F16B7A]'
                                          }`}
                                        >
                                          {formatFloatValue(gate.candidate_metrics?.recall)}
                                        </span>
                                      </div>
                                    </div>
                                  </div>
                                </div>

                                {/* Profiling & Split Provenance Strip */}
                                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-[11px]">
                                  <div className="rounded-xl bg-[#F8FAFC] p-2.5 border border-[#E2EAF4]">
                                    <span className="text-[#7A8B9E] block text-[10px]">Held-Out Validation Split</span>
                                    <span className="font-bold text-[#14213D]">
                                      {gate.validation_date_range ? `${gate.validation_date_range[0]} → ${gate.validation_date_range[1]}` : '—'}
                                    </span>
                                  </div>
                                  <div className="rounded-xl bg-[#F8FAFC] p-2.5 border border-[#E2EAF4]">
                                    <span className="text-[#7A8B9E] block text-[10px]">Measured Training Runtime</span>
                                    <span className="font-bold text-[#14213D] tabular-nums">
                                      {gate.training_profile?.duration_seconds !== undefined
                                        ? `${gate.training_profile.duration_seconds.toFixed(3)}s`
                                        : '—'}
                                    </span>
                                  </div>
                                  <div className="rounded-xl bg-[#F8FAFC] p-2.5 border border-[#E2EAF4]">
                                    <span className="text-[#7A8B9E] block text-[10px]">Peak RSS Memory</span>
                                    <span className="font-bold text-[#14213D] tabular-nums">
                                      {gate.training_profile?.peak_ram_mb !== undefined
                                        ? `${gate.training_profile.peak_ram_mb.toFixed(1)} MB`
                                        : '—'}
                                    </span>
                                  </div>
                                  <div className="rounded-xl bg-[#F8FAFC] p-2.5 border border-[#E2EAF4]">
                                    <span className="text-[#7A8B9E] block text-[10px]">Measured Cost Proxy</span>
                                    <span className="font-bold text-[#2878E5] tabular-nums">
                                      {gate.training_cost_estimate?.formatted_cost || 'Estimate Unavailable'}
                                    </span>
                                  </div>
                                </div>
                              </div>
                            );
                          })()}
                        </div>
                      )}

                      {/* Supervised Performance & Degradation Tracking Panel */}
                      <div className="neu-card-subtle rounded-2xl p-5 border border-[#E2EAF4] space-y-4">
                        <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between pb-3 border-b border-[#E2EAF4]">
                          <div className="flex items-center gap-2.5">
                            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#E8F1FC] text-[#2878E5]">
                              <Target className="h-4 w-4" />
                            </div>
                            <div>
                              <h4 className="text-xs font-bold text-[#14213D] uppercase tracking-wider">
                                Supervised Model Performance &amp; Degradation Tracking
                              </h4>
                              <p className="text-[11px] text-[#7A8B9E]">
                                Tracking classification accuracy decay against held-out chronological reference baseline
                              </p>
                            </div>
                          </div>

                          {/* Performance Status Badges */}
                          <div className="flex items-center gap-2">
                            {(() => {
                              const cfg = getPerformanceStatusConfig(perf?.performance_status);
                              const Icon = cfg.icon;
                              return (
                                <span className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-bold border ${cfg.bg} ${cfg.text} ${cfg.border}`}>
                                  <Icon className="h-3.5 w-3.5" />
                                  <span>{cfg.label}</span>
                                </span>
                              );
                            })()}
                            {perf?.labels_available ? (
                              <span className="rounded-full bg-[#E6F8F0] px-2.5 py-0.5 text-[10px] font-bold text-[#20B981] border border-[#20B981]/30">
                                Labels Verified
                              </span>
                            ) : (
                              <span className="rounded-full bg-[#FFF8E6] px-2.5 py-0.5 text-[10px] font-bold text-[#D97706] border border-[#F59E0B]/30">
                                Labels Unavailable
                              </span>
                            )}
                          </div>
                        </div>

                        {perf?.labels_available ? (
                          <div className="space-y-3">
                            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6 text-xs">
                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Batch F1 Score</span>
                                <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                  {formatFloatValue(perf.f1)}
                                </span>
                              </div>
                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Baseline F1 (Ref)</span>
                                <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                  {formatFloatValue(perf.baseline_f1)}
                                </span>
                              </div>
                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">ΔF1 Shift</span>
                                <span className={`font-bold tabular-nums text-sm ${perf.delta_f1 > 0 ? 'text-[#F16B7A]' : 'text-[#20B981]'}`}>
                                  {formatDeltaF1(perf.delta_f1)}
                                </span>
                              </div>
                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Decay Threshold</span>
                                <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                  {formatFloatValue(perf.decay_threshold, 2)}
                                </span>
                              </div>
                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Precision / Recall</span>
                                <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                  {formatFloatValue(perf.precision)} / {formatFloatValue(perf.recall)}
                                </span>
                              </div>
                              <div className="neu-inset rounded-xl p-3">
                                <span className="text-[#7A8B9E] block text-[11px]">Stockout Incidence</span>
                                <span className="font-bold text-[#14213D] tabular-nums text-sm">
                                  {perf.stockout_incidence !== null ? `${(perf.stockout_incidence * 100).toFixed(2)}%` : 'N/A'}
                                </span>
                              </div>
                            </div>

                            {perf.message && (
                              <div className="rounded-xl bg-[#F8FAFC] p-3 text-[11px] text-[#526581] border border-[#E2EAF4] flex items-center gap-2">
                                <Info className="h-3.5 w-3.5 text-[#2878E5] shrink-0" />
                                <span>{perf.message}</span>
                              </div>
                            )}
                          </div>
                        ) : (
                          <div className="rounded-xl bg-[#FFF8E6] p-4 text-xs text-[#B45309] border border-[#F59E0B]/30 flex items-start gap-2.5">
                            <Clock className="h-4 w-4 shrink-0 text-[#D97706] mt-0.5" />
                            <div>
                              <p className="font-bold">Awaiting Ground-Truth Labels</p>
                              <p className="mt-1 text-[11px] text-[#92400E]">
                                Ground-truth labels are currently unavailable for this slice. Unsupervised inference and feature drift detection completed successfully;
                                supervised metrics (F1, Precision, Recall, Stockout Incidence, and ΔF1 decay) are displayed as N/A until labels arrive.
                              </p>
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Feature Distribution Drift (PSI & KS) Section */}
                      {drift && (
                        <div className="neu-card-subtle rounded-2xl p-5 border border-[#E2EAF4] space-y-4">
                          {/* Section Header */}
                          <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between pb-3 border-b border-[#E2EAF4]">
                            <div className="flex items-center gap-2.5">
                              <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#E8F1FC] text-[#2878E5]">
                                <ShieldCheck className="h-4 w-4" />
                              </div>
                              <div>
                                <h4 className="text-xs font-bold text-[#14213D] uppercase tracking-wider">
                                  Feature Distribution Drift (PSI &amp; KS Testing)
                                </h4>
                                <p className="text-[11px] text-[#7A8B9E]">
                                  Comparing incoming batch feature distributions against fixed 60-day baseline horizon
                                </p>
                              </div>
                            </div>

                            {/* Overall Status Badge & Feature Counts */}
                            <div className="flex flex-wrap items-center gap-2">
                              {(() => {
                                const cfg = getDriftStatusConfig(drift.overall_status);
                                const StatusIcon = cfg.icon;
                                return (
                                  <span
                                    className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-bold border ${cfg.bg} ${cfg.text} ${cfg.border}`}
                                  >
                                    <StatusIcon className="h-3.5 w-3.5" />
                                    <span>{cfg.label}</span>
                                  </span>
                                );
                              })()}

                              <span className="rounded-full bg-[#EEF3F8] px-2.5 py-0.5 text-[10px] font-semibold text-[#526581]">
                                {drift.monitored_feature_count} Monitored
                              </span>
                              <span className="rounded-full bg-[#EEF3F8] px-2.5 py-0.5 text-[10px] font-semibold text-[#7A8B9E]">
                                {drift.excluded_feature_count} Excluded IDs
                              </span>
                              {drift.uninformative_feature_count > 0 && (
                                <span className="rounded-full bg-[#FEF4E6] px-2.5 py-0.5 text-[10px] font-semibold text-[#D97706]">
                                  {drift.uninformative_feature_count} Uninformative
                                </span>
                              )}
                              {drift.error_feature_count > 0 && (
                                <span className="rounded-full bg-[#FDECEE] px-2.5 py-0.5 text-[10px] font-semibold text-[#C82333]">
                                  {drift.error_feature_count} Errors
                                </span>
                              )}
                            </div>
                          </div>

                          {/* Threshold Configuration & KS Callout */}
                          <div className="rounded-xl bg-[#F0F5FA] p-3 text-[11px] border border-[#DCE6F2] space-y-1.5">
                            <div className="flex items-center gap-2 font-semibold text-[#14213D]">
                              <Info className="h-3.5 w-3.5 text-[#2878E5] shrink-0" />
                              <span>Monitoring Specifications &amp; KS Statistical Context</span>
                            </div>
                            <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[#526581]">
                              <span>
                                <strong className="text-[#20B981]">Stable PSI:</strong> &lt;{' '}
                                {typeof drift.stable_threshold === 'number'
                                  ? drift.stable_threshold.toFixed(2)
                                  : '0.10'}
                              </span>
                              <span>
                                <strong className="text-[#D97706]">Moderate Shift:</strong>{' '}
                                {typeof drift.stable_threshold === 'number'
                                  ? drift.stable_threshold.toFixed(2)
                                  : '0.10'}{' '}
                                &le; PSI &lt;{' '}
                                {typeof drift.drift_threshold === 'number'
                                  ? drift.drift_threshold.toFixed(2)
                                  : '0.25'}
                              </span>
                              <span>
                                <strong className="text-[#F16B7A]">Drift Detected:</strong> PSI &ge;{' '}
                                {typeof drift.drift_threshold === 'number'
                                  ? drift.drift_threshold.toFixed(2)
                                  : '0.25'}
                              </span>
                            </div>
                            <p className="text-[10px] text-[#7A8B9E] leading-relaxed border-t border-[#DFE7F1] pt-1.5">
                              <strong>Kolmogorov–Smirnov (KS) Test:</strong> Evaluated for continuous feature (<code>discount</code>).
                              Reports empirical supremum distance <span className="font-mono font-semibold text-[#14213D]">D</span> and asymptotic <span className="font-mono font-semibold text-[#14213D]">p-value</span>.
                              With large sample sizes (N &gt; 8,000), tests have high statistical power where tiny shifts yield near-zero p-values;
                              a small p-value alone does not prove actionable domain drift. Inspect effect size <span className="font-mono">D</span> alongside PSI.
                            </p>
                            {drift.evaluation_notes && (
                              <p className="text-[10px] text-[#7A8B9E] italic border-t border-[#DFE7F1] pt-1.5">
                                {drift.evaluation_notes}
                              </p>
                            )}
                          </div>

                          {/* Feature Breakdown Tables */}
                          {(() => {
                            const allResults = Object.values(drift.feature_results || {});
                            const monitored = allResults.filter((f) => f.is_monitored);
                            const excluded = allResults.filter((f) => !f.is_monitored);
                            const isExpanded = Boolean(expandedExcluded[batch.batch_id]);

                            return (
                              <div className="space-y-3">
                                <div className="overflow-x-auto">
                                  <table className="w-full text-left text-xs min-w-[750px]">
                                    <thead>
                                      <tr className="border-b border-[#DFE7F1] text-[10px] font-bold uppercase tracking-wider text-[#7A8B9E]">
                                        <th className="pb-2.5 pr-3">Feature Name</th>
                                        <th className="pb-2.5 pr-3">Type</th>
                                        <th className="pb-2.5 pr-3 text-center">Monitoring</th>
                                        <th className="pb-2.5 pr-3 text-right">PSI Score</th>
                                        <th className="pb-2.5 pr-3 text-center">PSI Status</th>
                                        <th className="pb-2.5 pr-3 text-right">KS Statistic (D)</th>
                                        <th className="pb-2.5 pr-3 text-right">KS p-value</th>
                                        <th className="pb-2.5">Evaluation Context</th>
                                      </tr>
                                    </thead>
                                    <tbody className="divide-y divide-[#EEF3F8]">
                                      {monitored.map((feat) => {
                                        const cfg = getDriftStatusConfig(feat.status);
                                        const FeatIcon = cfg.icon;
                                        return (
                                          <tr key={feat.feature_name}>
                                            <td className="py-2.5 pr-3 font-mono font-bold text-[#14213D]">
                                              {feat.feature_name}
                                            </td>
                                            <td className="py-2.5 pr-3 text-[#526581]">
                                              <span className="inline-block rounded-md bg-[#EEF3F8] px-2 py-0.5 text-[10px] font-medium text-[#526581]">
                                                {feat.feature_type === 'continuous'
                                                  ? 'Continuous (Quantiles)'
                                                  : feat.feature_type === 'binary'
                                                  ? 'Binary Flag'
                                                  : feat.feature_type}
                                              </span>
                                            </td>
                                            <td className="py-2.5 pr-3 text-center">
                                              <span className="inline-block rounded-full bg-[#E6F8F0] px-2 py-0.5 text-[9px] font-bold text-[#20B981] border border-[#20B981]/30">
                                                Monitored
                                              </span>
                                            </td>
                                            <td className="py-2.5 pr-3 text-right tabular-nums font-bold text-[#14213D]">
                                              {formatPsiValue(feat.psi)}
                                            </td>
                                            <td className="py-2.5 pr-3 text-center">
                                              <span
                                                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold border ${cfg.bg} ${cfg.text} ${cfg.border}`}
                                              >
                                                <FeatIcon className="h-2.5 w-2.5" />
                                                <span>{cfg.shortLabel}</span>
                                              </span>
                                            </td>
                                            <td className="py-2.5 pr-3 text-right tabular-nums font-semibold text-[#14213D]">
                                              {feat.ks_statistic !== null && feat.ks_statistic !== undefined
                                                ? feat.ks_statistic.toFixed(4)
                                                : <span className="text-[#7A8B9E] font-normal">N/A</span>}
                                            </td>
                                            <td className="py-2.5 pr-3 text-right tabular-nums text-[#526581]">
                                              {feat.ks_p_value !== null && feat.ks_p_value !== undefined
                                                ? formatKsPValue(feat.ks_p_value)
                                                : <span className="text-[#7A8B9E]">N/A</span>}
                                            </td>
                                            <td className="py-2.5 text-[11px] text-[#7A8B9E]">
                                              {feat.message}
                                            </td>
                                          </tr>
                                        );
                                      })}
                                    </tbody>
                                  </table>
                                </div>

                                {/* Secondary Collapsible Section for Excluded Identifiers */}
                                {excluded.length > 0 && (
                                  <div className="border-t border-[#E2EAF4] pt-2">
                                    <button
                                      type="button"
                                      onClick={() => toggleExcluded(batch.batch_id)}
                                      className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#526581] hover:text-[#14213D] transition-colors cursor-pointer"
                                    >
                                      {isExpanded ? (
                                        <ChevronUp className="h-3.5 w-3.5 text-[#2878E5]" />
                                      ) : (
                                        <ChevronDown className="h-3.5 w-3.5 text-[#2878E5]" />
                                      )}
                                      <span>
                                        {isExpanded ? 'Hide' : 'Show'}{' '}
                                        {excluded.length} Excluded Categorical Identifiers &amp; Bypassed Columns
                                      </span>
                                    </button>

                                    {isExpanded && (
                                      <div className="mt-2.5 overflow-x-auto rounded-xl bg-[#F8FAFC] p-3 border border-[#E2EAF4]">
                                        <table className="w-full text-left text-xs min-w-[750px]">
                                          <thead>
                                            <tr className="border-b border-[#E2EAF4] text-[10px] font-bold uppercase tracking-wider text-[#8E9EAF]">
                                              <th className="pb-2 pr-3">Column Name</th>
                                              <th className="pb-2 pr-3">Classification</th>
                                              <th className="pb-2 pr-3 text-center">Monitoring</th>
                                              <th className="pb-2 pr-3 text-right">PSI</th>
                                              <th className="pb-2 pr-3 text-center">Status</th>
                                              <th className="pb-2 pr-3 text-right">KS (D)</th>
                                              <th className="pb-2 pr-3 text-right">KS (p)</th>
                                              <th className="pb-2">Exclusion Rationale</th>
                                            </tr>
                                          </thead>
                                          <tbody className="divide-y divide-[#EEF3F8]">
                                            {excluded.map((feat) => {
                                              const cfg = getDriftStatusConfig(feat.status);
                                              return (
                                                <tr key={feat.feature_name}>
                                                  <td className="py-2 pr-3 font-mono font-medium text-[#526581]">
                                                    {feat.feature_name}
                                                  </td>
                                                  <td className="py-2 pr-3 text-[#8E9EAF] text-[10px]">
                                                    {feat.feature_type}
                                                  </td>
                                                  <td className="py-2 pr-3 text-center">
                                                    <span className="inline-block rounded-full bg-[#EEF3F8] px-2 py-0.5 text-[9px] font-medium text-[#7A8B9E]">
                                                      Excluded
                                                    </span>
                                                  </td>
                                                  <td className="py-2 pr-3 text-right tabular-nums text-[#8E9EAF]">
                                                    {formatPsiValue(feat.psi)}
                                                  </td>
                                                  <td className="py-2 pr-3 text-center">
                                                    <span
                                                      className={`inline-block rounded-full px-2 py-0.5 text-[9px] font-semibold ${cfg.bg} ${cfg.text}`}
                                                    >
                                                      {cfg.shortLabel}
                                                    </span>
                                                  </td>
                                                  <td className="py-2 pr-3 text-right text-[#8E9EAF]">N/A</td>
                                                  <td className="py-2 pr-3 text-right text-[#8E9EAF]">N/A</td>
                                                  <td className="py-2 text-[10px] text-[#8E9EAF]">
                                                    {feat.message}
                                                  </td>
                                                </tr>
                                              );
                                            })}
                                          </tbody>
                                        </table>
                                      </div>
                                    )}
                                  </div>
                                )}
                              </div>
                            );
                          })()}
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="rounded-2xl bg-[#F4F7FB] p-5 text-center text-xs text-[#7A8B9E] border border-[#E2EAF4]">
                      <p>
                        This batch has not been evaluated yet. Click{' '}
                        <strong className="text-[#14213D]">Process Next Batch</strong> above to evaluate
                        it against Champion Model v1 without retraining.
                      </p>
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Sequential Comparison Summary Table when at least 1 batch evaluated */}
          {processedCount > 0 && (
            <div className="neu-card rounded-3xl p-6 sm:p-7 space-y-4">
              <div className="flex items-center gap-2 pb-3 border-b border-[#DFE7F1]">
                <BarChart2 className="h-4 w-4 text-[#2878E5]" />
                <h3 className="text-sm font-bold text-[#14213D]">
                  Sequential Chronological Multi-Signal Comparison
                </h3>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs min-w-[950px]">
                  <thead>
                    <tr className="border-b border-[#DFE7F1] text-[11px] font-bold uppercase tracking-wider text-[#7A8B9E]">
                      <th className="pb-3 pr-3">Slice</th>
                      <th className="pb-3 pr-3">Dates</th>
                      <th className="pb-3 pr-3 text-right">Rows</th>
                      <th className="pb-3 pr-3 text-right">Stockout Rate</th>
                      <th className="pb-3 pr-3 text-right">F1 Score</th>
                      <th className="pb-3 pr-3 text-right">ΔF1 Shift</th>
                      <th className="pb-3 pr-3 text-center">Performance</th>
                      <th className="pb-3 pr-3 text-right">Max PSI</th>
                      <th className="pb-3 pr-3 text-center">Drift Status</th>
                      <th className="pb-3 pr-3 text-right">discount KS (D)</th>
                      <th className="pb-3 pr-3 text-center">Labels</th>
                      <th className="pb-3 text-right">Duration</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EEF3F8]">
                    {/* Reference row */}
                    <tr>
                      <td className="py-3 pr-3 font-bold text-[#2878E5]">Reference Window</td>
                      <td className="py-3 pr-3 text-[#526581]">
                        {summary.reference_window.start_date} to {summary.reference_window.end_date}
                      </td>
                      <td className="py-3 pr-3 text-right tabular-nums text-[#14213D]">
                        {summary.reference_window.row_count.toLocaleString()}
                      </td>
                      <td className="py-3 pr-3 text-right tabular-nums text-[#14213D]">
                        {summary.reference_window.stockout_incidence !== null && summary.reference_window.stockout_incidence !== undefined
                          ? `${(summary.reference_window.stockout_incidence * 100).toFixed(2)}%`
                          : '—'}
                      </td>
                      <td className="py-3 pr-3 text-right tabular-nums font-semibold text-[#2878E5]">
                        {summary.reference_window.baseline_f1 !== null && summary.reference_window.baseline_f1 !== undefined
                          ? summary.reference_window.baseline_f1.toFixed(4)
                          : 'Unavailable'}
                      </td>
                      <td className="py-3 pr-3 text-right text-[#7A8B9E]">Baseline</td>
                      <td className="py-3 pr-3 text-center">
                        <span className="inline-block rounded-full bg-[#E8F1FC] px-2 py-0.5 text-[10px] font-semibold text-[#2878E5]">
                          Reference
                        </span>
                      </td>
                      <td className="py-3 pr-3 text-right text-[#7A8B9E]">Baseline</td>
                      <td className="py-3 pr-3 text-center">
                        <span className="inline-block rounded-full bg-[#E8F1FC] px-2 py-0.5 text-[10px] font-semibold text-[#2878E5]">
                          Baseline
                        </span>
                      </td>
                      <td className="py-3 pr-3 text-right text-[#7A8B9E]">Baseline</td>
                      <td className="py-3 pr-3 text-center">
                        <span className="inline-block rounded-full bg-[#E6F8F0] px-2 py-0.5 text-[10px] font-bold text-[#20B981]">
                          Verified
                        </span>
                      </td>
                      <td className="py-3 text-right text-[#7A8B9E]">Training</td>
                    </tr>

                    {/* Batches rows */}
                    {summary.batches.map((b) => {
                      const d = b.drift;
                      const p = b.performance;
                      const driftCfg = d ? getDriftStatusConfig(d.overall_status) : null;
                      const perfCfg = p ? getPerformanceStatusConfig(p.performance_status) : null;

                      return (
                        <tr key={b.batch_id}>
                          <td className="py-3 pr-3 font-bold text-[#14213D]">
                            Batch {b.batch_id}
                          </td>
                          <td className="py-3 pr-3 text-[#526581]">
                            {b.start_date} to {b.end_date}
                          </td>
                          <td className="py-3 pr-3 text-right tabular-nums text-[#14213D]">
                            {b.row_count.toLocaleString()}
                          </td>
                          <td className="py-3 pr-3 text-right tabular-nums text-[#14213D]">
                            {p?.labels_available && p.stockout_incidence !== null
                              ? `${(p.stockout_incidence * 100).toFixed(2)}%`
                              : b.result?.labels_available && b.result.stockout_incidence !== null
                              ? `${(b.result.stockout_incidence * 100).toFixed(2)}%`
                              : '—'}
                          </td>
                          <td className="py-3 pr-3 text-right tabular-nums font-bold text-[#14213D]">
                            {p?.labels_available && p.f1 !== null
                              ? p.f1.toFixed(4)
                              : b.result?.labels_available && b.result.metrics?.f1 !== null
                              ? b.result.metrics.f1.toFixed(4)
                              : 'N/A'}
                          </td>
                          <td className="py-3 pr-3 text-right tabular-nums font-bold">
                            {p?.labels_available ? (
                              <span className={p.delta_f1 > 0 ? 'text-[#F16B7A]' : 'text-[#20B981]'}>
                                {formatDeltaF1(p.delta_f1)}
                              </span>
                            ) : (
                              <span className="text-[#7A8B9E]">N/A</span>
                            )}
                          </td>
                          <td className="py-3 pr-3 text-center">
                            {perfCfg ? (
                              <span
                                className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-bold border ${perfCfg.bg} ${perfCfg.text} ${perfCfg.border}`}
                              >
                                {perfCfg.shortLabel}
                              </span>
                            ) : (
                              <span className="text-[#7A8B9E]">—</span>
                            )}
                          </td>
                          <td className="py-3 pr-3 text-right tabular-nums font-bold text-[#14213D]">
                            {d && typeof d.max_monitored_feature_psi === 'number'
                              ? d.max_monitored_feature_psi.toFixed(4)
                              : '—'}
                          </td>
                          <td className="py-3 pr-3 text-center">
                            {driftCfg ? (
                              <span
                                className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-bold border ${driftCfg.bg} ${driftCfg.text} ${driftCfg.border}`}
                              >
                                {driftCfg.shortLabel}
                              </span>
                            ) : (
                              <span className="text-[#7A8B9E]">—</span>
                            )}
                          </td>
                          <td className="py-3 pr-3 text-right tabular-nums text-[#14213D]">
                            {d?.feature_results?.discount?.ks_statistic !== null && d?.feature_results?.discount?.ks_statistic !== undefined
                              ? d.feature_results.discount.ks_statistic.toFixed(4)
                              : <span className="text-[#7A8B9E]">N/A</span>}
                          </td>
                          <td className="py-3 pr-3 text-center">
                            {p ? (
                              p.labels_available ? (
                                <span className="inline-block rounded-full bg-[#E6F8F0] px-2 py-0.5 text-[10px] font-semibold text-[#20B981]">
                                  Yes
                                </span>
                              ) : (
                                <span className="inline-block rounded-full bg-[#FFF8E6] px-2 py-0.5 text-[10px] font-semibold text-[#D97706]">
                                  No
                                </span>
                              )
                            ) : (
                              <span className="text-[#7A8B9E]">—</span>
                            )}
                          </td>
                          <td className="py-3 text-right tabular-nums text-[#526581]">
                            {b.result ? `${b.result.profile.duration_seconds.toFixed(3)}s` : 'Pending'}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Iteration 9: Demonstration Scenario Suite & Cumulative Economic Savings Ledger */}
      <div className="neu-card rounded-3xl p-6 space-y-5">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-[#E2EAF4] pb-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#E6F8F0] text-[#20B981]">
              <Layers className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-base font-bold text-[#14213D]">
                  Demonstration Scenario Suite &amp; Cumulative Economic Savings Ledger
                </h2>
                <span className="rounded-full bg-[#E6F8F0] px-2.5 py-0.5 text-[10px] font-bold text-[#20B981]">
                  Iteration 9
                </span>
              </div>
              <p className="text-xs text-[#526581]">
                Reproducible 6-batch scenarios benchmarking Naive Fixed-Schedule retraining vs. SmartRetrain cost-aware governance on Champion v1
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-2 text-xs font-medium text-[#526581] cursor-pointer">
              <input
                type="checkbox"
                checked={evaluateScenarioCandidate}
                onChange={(e) => setEvaluateScenarioCandidate(e.target.checked)}
                className="rounded border-[#CBD5E1] text-[#2878E5] focus:ring-[#2878E5]"
              />
              <span>Run Live Quality Gate on Approval</span>
            </label>
            <button
              onClick={() => handleRunScenario()}
              disabled={runningScenario || processing || !modelReady}
              className="inline-flex items-center gap-2 rounded-2xl bg-[#20B981] px-4 py-2.5 text-xs font-bold text-white shadow-md shadow-[#20B981]/25 transition-all hover:bg-[#199D6C] active:scale-95 disabled:opacity-50 cursor-pointer"
            >
              {runningScenario ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                  <span>Running Scenario...</span>
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 fill-white" />
                  <span>Run Selected Scenario</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Scenario Selector Cards */}
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {(scenarioCatalog.length > 0
            ? scenarioCatalog
            : [
                {
                  scenario_id: 'stable',
                  title: 'Stable Operations',
                  subtitle: 'In-Distribution Baseline — Zero Unnecessary Retrains',
                  description:
                    'Six clean 5-day chronological batches with low feature drift (PSI < 0.10) and healthy F1.',
                },
                {
                  scenario_id: 'gradual_drift',
                  title: 'Gradual Drift & Cooldown Governance',
                  subtitle: 'Progressive Covariate Shift + Real Post-Reference Decay',
                  description:
                    'Demonstrates persistence watchlist (WAIT -> APPROVE) followed by 3-batch cooldown suppression.',
                },
                {
                  scenario_id: 'abrupt_shock',
                  title: 'Abrupt Market Shock & Candidate Recovery',
                  subtitle: 'Sudden Regime Shift + Dual-Validation Quality Gate',
                  description:
                    'Two stable batches followed by sudden concept shock, persistence approval, and Candidate v2 recovery.',
                },
              ]
          ).map((scen) => {
            const isSelected = selectedScenarioId === scen.scenario_id;
            return (
              <button
                key={scen.scenario_id}
                type="button"
                onClick={() => setSelectedScenarioId(scen.scenario_id)}
                className={`text-left rounded-2xl p-4 border transition-all cursor-pointer ${
                  isSelected
                    ? 'bg-[#EEF5FF] border-[#2878E5] shadow-sm'
                    : 'bg-white border-[#DFE7F1] hover:border-[#93C5FD]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold text-[#14213D]">{scen.title}</span>
                  {scen.has_run && (
                    <span className="rounded-full bg-[#E6F8F0] px-2 py-0.5 text-[10px] font-bold text-[#20B981]">
                      Ran ({scen.last_economic_ledger?.retrain_reduction_pct?.toFixed(0)}% saved)
                    </span>
                  )}
                </div>
                <p className="mt-1 text-[11px] font-semibold text-[#2878E5]">{scen.subtitle}</p>
                <p className="mt-1.5 text-[11px] leading-relaxed text-[#526581]">
                  {scen.description}
                </p>
              </button>
            );
          })}
        </div>

        {/* Cumulative Economic Savings Ledger Summary */}
        {cumulativeEconomicLedger && cumulativeEconomicLedger.total_batches > 0 && (
          <div className="rounded-2xl bg-[#F4F9F7] border border-[#20B981]/30 p-4 space-y-3">
            <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-center gap-2 text-xs font-bold text-[#14213D]">
                <DollarSign className="h-4 w-4 text-[#20B981]" />
                <span>Cumulative Economic Savings Ledger (All Executed Scenarios)</span>
              </div>
              <span className="text-[11px] font-semibold text-[#20B981]">
                {cumulativeEconomicLedger.retrain_reduction_pct.toFixed(1)}% Retrain Reduction vs. Naive Fixed-Schedule
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
              <div className="rounded-xl bg-white p-3 border border-[#DFE7F1]">
                <span className="text-[11px] text-[#7A8B9E] block">Retrains Avoided</span>
                <span className="text-lg font-bold text-[#20B981] tabular-nums">
                  {cumulativeEconomicLedger.retrains_avoided} / {cumulativeEconomicLedger.naive_retrains}
                </span>
                <span className="block text-[10px] text-[#526581]">
                  SmartRetrain ran {cumulativeEconomicLedger.smart_retrains}
                </span>
              </div>
              <div className="rounded-xl bg-white p-3 border border-[#DFE7F1]">
                <span className="text-[11px] text-[#7A8B9E] block">Compute Time Saved</span>
                <span className="text-lg font-bold text-[#14213D] tabular-nums">
                  {cumulativeEconomicLedger.compute_seconds_saved.toFixed(2)}s
                </span>
                <span className="block text-[10px] text-[#526581]">
                  Spent {cumulativeEconomicLedger.smart_compute_seconds_spent.toFixed(2)}s vs. Naive {cumulativeEconomicLedger.naive_compute_seconds.toFixed(2)}s
                </span>
              </div>
              <div className="rounded-xl bg-white p-3 border border-[#DFE7F1]">
                <span className="text-[11px] text-[#7A8B9E] block">Proxy USD Saved</span>
                <span className="text-lg font-bold text-[#20B981] tabular-nums">
                  {cumulativeEconomicLedger.formatted_cost_usd_saved}
                </span>
                <span className="block text-[10px] text-[#526581]">
                  AWS c5.xlarge ($0.170/hr) proxy
                </span>
              </div>
              <div className="rounded-xl bg-white p-3 border border-[#DFE7F1]">
                <span className="text-[11px] text-[#7A8B9E] block">Governance Decisions</span>
                <span className="text-xs font-bold text-[#14213D] tabular-nums block mt-1">
                  SKIP: {cumulativeEconomicLedger.action_counts?.SKIP ?? 0} · WAIT: {cumulativeEconomicLedger.action_counts?.WAIT ?? 0} · RETRAIN: {cumulativeEconomicLedger.action_counts?.APPROVE_RETRAINING ?? 0}
                </span>
                <span className="block text-[10px] text-[#526581] mt-0.5">
                  Across {cumulativeEconomicLedger.total_batches} evaluated batches
                </span>
              </div>
            </div>
            <p className="text-[10px] text-[#526581]">
              {cumulativeEconomicLedger.comparison_note}
            </p>
          </div>
        )}

        {/* Active Scenario 6-Batch Timeline & Candidate Verdict */}
        {activeScenarioRun && (
          <div className="space-y-4">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="text-sm font-bold text-[#14213D]">
                  Scenario Telemetry: {activeScenarioRun.scenario.title}
                </h3>
                <p className="text-[11px] text-[#526581]">
                  {activeScenarioRun.scenario.expected_governance_behavior}
                </p>
              </div>
              <span className="rounded-full bg-[#EEF3F8] px-3 py-1 text-[11px] font-bold text-[#14213D]">
                Scenario Savings: {activeScenarioRun.economic_ledger.retrains_avoided}/{activeScenarioRun.economic_ledger.naive_retrains} avoided ({activeScenarioRun.economic_ledger.retrain_reduction_pct.toFixed(1)}%) · {activeScenarioRun.economic_ledger.compute_seconds_saved.toFixed(2)}s saved
              </span>
            </div>

            {activeScenarioRun.candidate_gate_verdict && (
              <div
                className={`rounded-2xl p-4 border text-xs ${
                  activeScenarioRun.candidate_gate_verdict.quality_gate.decision === 'PROMOTED'
                    ? 'bg-[#E6F8F0] border-[#20B981]/40 text-[#0F5132]'
                    : 'bg-[#FEF4E6] border-[#F59E0B]/40 text-[#92400E]'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-bold">
                    <Award className="h-4 w-4" />
                    <span>
                      Live Candidate Quality Gate (Triggered on Batch{' '}
                      {activeScenarioRun.candidate_gate_verdict.triggered_at_batch_id}):{' '}
                      {activeScenarioRun.candidate_gate_verdict.quality_gate.decision}
                    </span>
                  </div>
                  <span className="font-mono text-[11px]">
                    Champion F1: {activeScenarioRun.candidate_gate_verdict.quality_gate.champion_metrics.f1.toFixed(4)} → Candidate F1:{' '}
                    {activeScenarioRun.candidate_gate_verdict.quality_gate.candidate_metrics.f1.toFixed(4)} (ΔF1:{' '}
                    {activeScenarioRun.candidate_gate_verdict.quality_gate.deltas.f1_delta >= 0 ? '+' : ''}
                    {activeScenarioRun.candidate_gate_verdict.quality_gate.deltas.f1_delta.toFixed(4)}, Recall:{' '}
                    {activeScenarioRun.candidate_gate_verdict.quality_gate.candidate_metrics.recall.toFixed(4)})
                  </span>
                </div>
                <p className="mt-1.5 text-[11px]">
                  {activeScenarioRun.candidate_gate_verdict.quality_gate.reason}
                </p>
              </div>
            )}

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs min-w-[920px]">
                <thead>
                  <tr className="border-b border-[#DFE7F1] text-[11px] font-bold uppercase tracking-wider text-[#7A8B9E]">
                    <th className="pb-2.5 pr-3">Batch</th>
                    <th className="pb-2.5 pr-3">Window</th>
                    <th className="pb-2.5 pr-3 text-right">Max PSI</th>
                    <th className="pb-2.5 pr-3 text-right">F1 (ΔF1)</th>
                    <th className="pb-2.5 pr-3 text-center">Persistence</th>
                    <th className="pb-2.5 pr-3 text-center">Cooldown</th>
                    <th className="pb-2.5 pr-3 text-center">SmartRetrain Policy</th>
                    <th className="pb-2.5 pr-3">Rule Key</th>
                    <th className="pb-2.5 text-right">Compute Saved</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EEF3F8]">
                  {activeScenarioRun.batches.map((b) => (
                    <tr key={b.batch_id}>
                      <td className="py-2.5 pr-3 font-bold text-[#14213D]">
                        B{b.batch_id}: {b.batch_label}
                      </td>
                      <td className="py-2.5 pr-3 text-[#526581] tabular-nums">
                        {b.date_start} → {b.date_end}
                      </td>
                      <td className="py-2.5 pr-3 text-right tabular-nums font-semibold text-[#14213D]">
                        {b.max_psi.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right tabular-nums">
                        <span className="font-bold text-[#14213D]">{b.f1 !== null ? b.f1.toFixed(4) : 'N/A'}</span>{' '}
                        <span className={b.f1_delta > 0.15 ? 'text-[#F16B7A] font-semibold' : 'text-[#20B981]'}>
                          ({formatDeltaF1(b.f1_delta)})
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 text-center tabular-nums text-[#526581]">
                        {b.persistence_streak_before} → {b.persistence_streak_after}
                      </td>
                      <td className="py-2.5 pr-3 text-center tabular-nums text-[#526581]">
                        {b.cooldown_remaining_before} → {b.cooldown_remaining_after}
                      </td>
                      <td className="py-2.5 pr-3 text-center">
                        <span
                          className={`inline-block rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                            b.policy_action === 'APPROVE_RETRAINING'
                              ? 'bg-[#FDECEE] text-[#F16B7A]'
                              : b.policy_action === 'WAIT'
                              ? 'bg-[#FEF4E6] text-[#D97706]'
                              : 'bg-[#E6F8F0] text-[#20B981]'
                          }`}
                        >
                          {b.policy_action}
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-[10px] text-[#526581]">
                        {b.policy_rule_key}
                      </td>
                      <td className="py-2.5 text-right tabular-nums font-semibold text-[#20B981]">
                        {b.smart_retrain_triggered ? (
                          <span className="text-[#F16B7A]">Spent {b.smart_compute_seconds_spent.toFixed(2)}s</span>
                        ) : (
                          <span>+{b.compute_seconds_saved.toFixed(2)}s</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
