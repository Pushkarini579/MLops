import React, { useState } from 'react';
import {
  Cpu,
  Play,
  CheckCircle2,
  AlertCircle,
  Clock,
  HardDrive,
  Calendar,
  Layers,
  RefreshCw,
  Sliders,
  ShieldCheck,
  BarChart2,
  Target,
  Crosshair,
  ArrowRight,
} from 'lucide-react';
import MetricCard from '../components/MetricCard';
import { trainBaselineSample, trainBaselineUpload, getModelStatus } from '../services/api';

export default function ModelTraining({
  datasetSummary,
  modelStatus,
  onModelStatusUpdate,
  onTrainingSuccess,
  activeDatasetFile,
  onNavigate,
}) {
  const [training, setTraining] = useState(false);
  const [error, setError] = useState(null);
  const [trainingResult, setTrainingResult] = useState(null);

  async function handleStartTraining() {
    setTraining(true);
    setError(null);

    try {
      let response;
      if (activeDatasetFile) {
        response = await trainBaselineUpload(activeDatasetFile);
      } else {
        response = await trainBaselineSample();
      }

      setTrainingResult(response.result);
      if (onTrainingSuccess) onTrainingSuccess(response.result);

      // Refresh artifact status from backend
      try {
        const updatedStatus = await getModelStatus();
        if (onModelStatusUpdate) onModelStatusUpdate(updatedStatus);
      } catch (statusErr) {
        console.warn('Could not refresh artifact status:', statusErr);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setTraining(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-[#14213D]">
          Model Training
        </h1>
        <p className="mt-1 text-xs text-[#526581]">
          Chronological Random Forest baseline training with runtime and RAM profiling
        </p>
      </div>

      {/* Model Specification Card & Controls */}
      <div className="neu-card rounded-3xl p-6 sm:p-7">
        <div className="flex flex-col gap-6 md:flex-row md:items-center md:justify-between">
          <div className="space-y-3 max-w-xl">
            <div className="flex items-center gap-2">
              <Sliders className="h-4 w-4 text-[#2878E5]" />
              <h2 className="text-sm font-bold text-[#14213D]">
                Baseline Architecture Specification
              </h2>
            </div>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="neu-inset rounded-xl p-2.5">
                <span className="text-[#7A8B9E]">Model:</span>{' '}
                <span className="font-semibold text-[#14213D]">RandomForestClassifier</span>
              </div>
              <div className="neu-inset rounded-xl p-2.5">
                <span className="text-[#7A8B9E]">Class Weight:</span>{' '}
                <span className="font-semibold text-[#14213D]">balanced</span>
              </div>
              <div className="neu-inset rounded-xl p-2.5">
                <span className="text-[#7A8B9E]">Random Seed:</span>{' '}
                <span className="font-semibold text-[#14213D]">42 (deterministic)</span>
              </div>
              <div className="neu-inset rounded-xl p-2.5">
                <span className="text-[#7A8B9E]">Estimators:</span>{' '}
                <span className="font-semibold text-[#14213D]">100 trees (n_jobs=-1)</span>
              </div>
            </div>
            <p className="text-[11px] text-[#7A8B9E] leading-normal">
              Evaluated strictly on held-out chronological partition (max train date &lt; min validation date).
            </p>
          </div>

          {/* Training Action Button */}
          <div className="flex flex-col items-center gap-2.5 shrink-0">
            <button
              onClick={handleStartTraining}
              disabled={training}
              className="inline-flex items-center justify-center gap-2.5 rounded-2xl bg-[#2878E5] px-6 py-3.5 text-sm font-bold text-white shadow-lg shadow-[#2878E5]/30 transition-all hover:bg-[#1E6FD9] hover:shadow-xl active:scale-95 disabled:opacity-50 cursor-pointer"
            >
              {training ? (
                <>
                  <RefreshCw className="h-4 w-4 animate-spin" />
                  <span>Fitting Model & Profiling...</span>
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 fill-white" />
                  <span>Train Baseline Model</span>
                </>
              )}
            </button>
            <span className="text-[11px] text-[#7A8B9E]">
              Source:{' '}
              {activeDatasetFile ? activeDatasetFile.name : 'sample_freshretail_50k.csv'}
            </span>
          </div>
        </div>
      </div>

      {/* Error State */}
      {error && (
        <div className="rounded-2xl bg-[#FDECEE] p-5 text-[#14213D] border border-[#F16B7A]/30">
          <div className="flex items-start gap-3">
            <AlertCircle className="h-5 w-5 shrink-0 text-[#F16B7A]" />
            <div>
              <h4 className="text-xs font-bold text-[#F16B7A]">Training Run Failed</h4>
              <p className="mt-1 text-xs text-[#526581] font-mono whitespace-pre-wrap">{error}</p>
            </div>
          </div>
        </div>
      )}

      {/* Training Results */}
      {trainingResult && (
        <div className="space-y-6">
          {/* Measured Performance Metrics Row */}
          <div>
            <h3 className="text-sm font-bold text-[#14213D] mb-3">
              Measured Validation Performance
            </h3>
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
              <MetricCard
                title="F1 Score"
                value={trainingResult.metrics.f1.toFixed(4)}
                subtitle="—"
                icon={BarChart2}
                variant="green"
              />
              <MetricCard
                title="Precision"
                value={trainingResult.metrics.precision.toFixed(4)}
                subtitle="—"
                icon={Target}
                variant="blue"
              />
              <MetricCard
                title="Recall"
                value={trainingResult.metrics.recall.toFixed(4)}
                subtitle="—"
                icon={Crosshair}
                variant="coral"
              />
              <MetricCard
                title="Training Time"
                value={trainingResult.profile.duration_seconds.toFixed(2)}
                subtitle="seconds"
                icon={Clock}
                variant="purple"
              />
              <MetricCard
                title="Peak RAM"
                value={trainingResult.profile.peak_ram_mb.toFixed(1)}
                subtitle="MB"
                icon={Cpu}
                variant="orange"
              />
            </div>
          </div>

          {/* Chronological Partitioning & Artifact Persistence */}
          <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
            {/* Split Details */}
            <div className="neu-card rounded-3xl p-6">
              <div className="flex items-center gap-2.5 pb-3 border-b border-[#DFE7F1]">
                <Calendar className="h-4 w-4 text-[#526581]" />
                <h3 className="text-sm font-bold text-[#14213D]">
                  Chronological Split Verification
                </h3>
              </div>
              <div className="mt-4 space-y-3">
                <div className="neu-inset-blue rounded-xl p-3.5 text-xs">
                  <div className="flex items-center justify-between font-bold text-[#14213D]">
                    <span>Training Partition (Days 1–60)</span>
                    <span>{trainingResult.train_row_count.toLocaleString()} rows</span>
                  </div>
                  <div className="mt-1 text-[#526581]">
                    {trainingResult.train_dates[0]} to {trainingResult.train_dates[1]}
                  </div>
                </div>

                <div className="neu-inset-warm rounded-xl p-3.5 text-xs">
                  <div className="flex items-center justify-between font-bold text-[#14213D]">
                    <span>Validation Partition (Days 61–90)</span>
                    <span>{trainingResult.val_row_count.toLocaleString()} rows</span>
                  </div>
                  <div className="mt-1 text-[#526581]">
                    {trainingResult.val_dates[0]} to {trainingResult.val_dates[1]}
                  </div>
                </div>
              </div>
            </div>

            {/* Artifact Status */}
            <div className="neu-card rounded-3xl p-6">
              <div className="flex items-center gap-2.5 pb-3 border-b border-[#DFE7F1]">
                <ShieldCheck className="h-4 w-4 text-[#20B981]" />
                <h3 className="text-sm font-bold text-[#14213D]">
                  Production Artifact Saved
                </h3>
              </div>
              <div className="mt-4 rounded-2xl bg-[#F0F5FA] p-4 border border-[#DFE7F1] text-xs space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[#7A8B9E]">Artifact Path:</span>
                  <span className="font-mono font-semibold text-[#14213D]">
                    {trainingResult.artifact_path}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[#7A8B9E]">Persisted Model:</span>
                  <span className="font-semibold text-[#20B981]">Joblib Serializable</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[#7A8B9E]">Features:</span>
                  <span className="font-semibold text-[#14213D]">10 Engineered Features</span>
                </div>
                <div className="mt-2 pt-2 border-t border-[#DFE7F1] flex items-center justify-between text-[11px] text-[#526581]">
                  <span>Artifact is verified ready for downstream inference scoring.</span>
                  {onNavigate && (
                    <button
                      onClick={() => onNavigate('batches')}
                      className="inline-flex items-center gap-1 font-semibold text-[#2878E5] hover:underline cursor-pointer"
                    >
                      <span>Run Batch Stream</span>
                      <ArrowRight className="h-3 w-3" />
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
