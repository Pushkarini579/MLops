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
} from 'lucide-react';
import MetricCard from '../components/MetricCard';
import { getBatchesSummary, predictBatch, resetBatches } from '../services/api';

export default function BatchSimulation({ modelStatus, onNavigate }) {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState(null);
  const [actionMessage, setActionMessage] = useState(null);

  const fetchSummary = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const data = await getBatchesSummary();
      setSummary(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchSummary();
  }, [fetchSummary]);

  async function handleProcessNextBatch() {
    if (!summary || !summary.next_batch_id || processing) return;

    setProcessing(true);
    setError(null);
    setActionMessage(null);

    const batchToProcess = summary.next_batch_id;
    try {
      const response = await predictBatch(batchToProcess);
      setActionMessage(
        response.already_processed
          ? `Batch ${batchToProcess} was already evaluated. Retrieved cached result.`
          : `Batch ${batchToProcess} evaluated successfully (${response.result.start_date} to ${response.result.end_date}).`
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

  async function handleReset() {
    if (processing) return;
    try {
      setProcessing(true);
      setError(null);
      await resetBatches();
      setActionMessage('Batch simulation stream has been reset. Ready to evaluate from Batch 1.');
      const updatedSummary = await getBatchesSummary();
      setSummary(updatedSummary);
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
            Simulated incoming data stream evaluated against the fixed Champion Model without retraining
          </p>
        </div>

        {/* Stream Action Controls */}
        <div className="flex items-center gap-3">
          <button
            onClick={handleReset}
            disabled={processing || processedCount === 0}
            className="inline-flex items-center gap-2 rounded-2xl border border-[#DFE7F1] bg-white px-4 py-2.5 text-xs font-semibold text-[#526581] shadow-sm transition-all hover:bg-[#F0F5FA] hover:text-[#14213D] active:scale-95 disabled:opacity-40 cursor-pointer"
            title="Reset stream state to re-evaluate from Batch 1"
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

                {/* Batch 1 Step */}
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
                    Initial baseline training horizon — model architecture and parameters are fixed
                  </p>
                </div>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E8F1FC] px-3 py-1 text-[11px] font-bold text-[#2878E5]">
                <ShieldCheck className="h-3 w-3" /> Model Training Horizon
              </span>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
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
                  {summary.reference_window.stockout_incidence !== null
                    ? `${(summary.reference_window.stockout_incidence * 100).toFixed(2)}%`
                    : '—'}
                </div>
              </div>
            </div>
          </div>

          {/* Sequential Evaluation Batches */}
          <div className="space-y-6">
            <h2 className="text-sm font-bold text-[#14213D]">
              Incoming Chronological Evaluation Slices
            </h2>

            {summary.batches.map((batch) => {
              const isProcessed = batch.status === 'processed' && batch.result;
              const res = batch.result;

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

                    {/* Status Badge */}
                    <div>
                      {isProcessed ? (
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E6F8F0] px-3 py-1 text-[11px] font-bold text-[#20B981]">
                          <CheckCircle2 className="h-3.5 w-3.5" /> Evaluated on Champion Model
                        </span>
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
                      <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-5">
                        <MetricCard
                          title="F1 Score"
                          value={res.metrics.f1.toFixed(4)}
                          subtitle="Harmonic Mean"
                          icon={BarChart2}
                          variant="green"
                        />
                        <MetricCard
                          title="Precision"
                          value={res.metrics.precision.toFixed(4)}
                          subtitle="Exactness"
                          icon={Target}
                          variant="blue"
                        />
                        <MetricCard
                          title="Recall"
                          value={res.metrics.recall.toFixed(4)}
                          subtitle="Completeness"
                          icon={Crosshair}
                          variant="coral"
                        />
                        <MetricCard
                          title="Stockout Incidence"
                          value={`${(res.stockout_incidence * 100).toFixed(2)}%`}
                          subtitle="Ground Truth Rate"
                          icon={TrendingDown}
                          variant="orange"
                        />
                        <MetricCard
                          title="Inference Runtime"
                          value={`${res.profile.duration_seconds.toFixed(3)}s`}
                          subtitle={`Peak ${res.profile.peak_ram_mb.toFixed(1)} MB`}
                          icon={Clock}
                          variant="purple"
                        />
                      </div>

                      {/* Diagnostic Breakdown */}
                      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
                        <div className="neu-inset rounded-xl p-3">
                          <span className="text-[#7A8B9E]">Predicted Positive Rate:</span>{' '}
                          <span className="font-bold text-[#14213D]">
                            {(res.predicted_stockout_rate * 100).toFixed(2)}%
                          </span>
                        </div>
                        <div className="neu-inset rounded-xl p-3">
                          <span className="text-[#7A8B9E]">Mean Positive Probability:</span>{' '}
                          <span className="font-bold text-[#14213D]">
                            {res.predictions_summary.mean_positive_probability
                              ? res.predictions_summary.mean_positive_probability.toFixed(4)
                              : '—'}
                          </span>
                        </div>
                        <div className="neu-inset rounded-xl p-3">
                          <span className="text-[#7A8B9E]">Predicted Stockouts:</span>{' '}
                          <span className="font-bold text-[#14213D]">
                            {res.predictions_summary.predicted_stockout_count.toLocaleString()} of{' '}
                            {res.row_count.toLocaleString()}
                          </span>
                        </div>
                      </div>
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
                  Sequential Chronological Comparison
                </h3>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#DFE7F1] text-[11px] font-bold uppercase tracking-wider text-[#7A8B9E]">
                      <th className="pb-3 pr-4">Slice</th>
                      <th className="pb-3 pr-4">Dates</th>
                      <th className="pb-3 pr-4 text-right">Rows</th>
                      <th className="pb-3 pr-4 text-right">Stockout Rate</th>
                      <th className="pb-3 pr-4 text-right">F1 Score</th>
                      <th className="pb-3 pr-4 text-right">Precision</th>
                      <th className="pb-3 pr-4 text-right">Recall</th>
                      <th className="pb-3 text-right">Duration</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EEF3F8]">
                    {/* Reference row */}
                    <tr>
                      <td className="py-3 pr-4 font-bold text-[#2878E5]">Reference Window</td>
                      <td className="py-3 pr-4 text-[#526581]">
                        {summary.reference_window.start_date} to {summary.reference_window.end_date}
                      </td>
                      <td className="py-3 pr-4 text-right tabular-nums text-[#14213D]">
                        {summary.reference_window.row_count.toLocaleString()}
                      </td>
                      <td className="py-3 pr-4 text-right tabular-nums text-[#14213D]">
                        {summary.reference_window.stockout_incidence !== null
                          ? `${(summary.reference_window.stockout_incidence * 100).toFixed(2)}%`
                          : '—'}
                      </td>
                      <td className="py-3 pr-4 text-right text-[#7A8B9E]">—</td>
                      <td className="py-3 pr-4 text-right text-[#7A8B9E]">—</td>
                      <td className="py-3 pr-4 text-right text-[#7A8B9E]">—</td>
                      <td className="py-3 text-right text-[#7A8B9E]">Training</td>
                    </tr>

                    {/* Batches rows */}
                    {summary.batches.map((b) => (
                      <tr key={b.batch_id}>
                        <td className="py-3 pr-4 font-bold text-[#14213D]">
                          Batch {b.batch_id}
                        </td>
                        <td className="py-3 pr-4 text-[#526581]">
                          {b.start_date} to {b.end_date}
                        </td>
                        <td className="py-3 pr-4 text-right tabular-nums text-[#14213D]">
                          {b.row_count.toLocaleString()}
                        </td>
                        <td className="py-3 pr-4 text-right tabular-nums text-[#14213D]">
                          {b.result ? `${(b.result.stockout_incidence * 100).toFixed(2)}%` : '—'}
                        </td>
                        <td className="py-3 pr-4 text-right tabular-nums font-bold text-[#20B981]">
                          {b.result ? b.result.metrics.f1.toFixed(4) : '—'}
                        </td>
                        <td className="py-3 pr-4 text-right tabular-nums text-[#14213D]">
                          {b.result ? b.result.metrics.precision.toFixed(4) : '—'}
                        </td>
                        <td className="py-3 pr-4 text-right tabular-nums text-[#14213D]">
                          {b.result ? b.result.metrics.recall.toFixed(4) : '—'}
                        </td>
                        <td className="py-3 text-right tabular-nums text-[#526581]">
                          {b.result ? `${b.result.profile.duration_seconds.toFixed(3)}s` : 'Pending'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
