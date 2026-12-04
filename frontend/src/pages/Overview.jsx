import React, { useState } from 'react';
import {
  Database,
  Calendar,
  Box,
  CheckCircle2,
  AlertCircle,
  Folder,
  BarChart2,
  Target,
  Crosshair,
  Clock,
  Cpu,
  ArrowRight,
  TrendingDown,
} from 'lucide-react';
import MetricCard from '../components/MetricCard';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
  LabelList,
} from 'recharts';

export default function Overview({
  backendHealthy,
  modelStatus,
  datasetSummary,
  latestRun,
  onNavigate,
}) {
  const [showPathDetails, setShowPathDetails] = useState(false);

  // Prepare real chart data from actual training results
  const chartData = latestRun
    ? [
        {
          name: 'F1 Score',
          value: Number(latestRun.metrics.f1.toFixed(4)),
          displayValue: latestRun.metrics.f1.toFixed(4),
          color: '#20B981',
        },
        {
          name: 'Precision',
          value: Number(latestRun.metrics.precision.toFixed(4)),
          displayValue: latestRun.metrics.precision.toFixed(4),
          color: '#2878E5',
        },
        {
          name: 'Recall',
          value: Number(latestRun.metrics.recall.toFixed(4)),
          displayValue: latestRun.metrics.recall.toFixed(4),
          color: '#F16B7A',
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      {/* 1. Hero Panel — Clean Typographic Hero with Understated Retail Inventory Curve */}
      <div className="neu-card relative overflow-hidden rounded-3xl p-7 sm:p-8">
        <div className="flex flex-col justify-between gap-6 md:flex-row md:items-center">
          <div className="z-10 max-w-xl">
            <p className="text-sm font-medium text-[#526581]">Welcome to</p>
            <h1 className="mt-1 text-3xl sm:text-4xl font-extrabold tracking-tight text-[#14213D]">
              SmartRetrain
            </h1>
            <p className="mt-2 text-sm text-[#526581]">
              Cost-Aware Retraining Pipeline for Retail Stockout Prediction
            </p>
          </div>

          {/* Understated Technical Inventory Graphic replacing decorative plant photo */}
          <div className="relative hidden md:flex h-28 w-72 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-[#E8F1FC] via-[#EEF5FD] to-[#E3EEFB] p-4 border border-[#D5E4F7] shadow-inner">
            <div className="w-full">
              <div className="flex items-center justify-between text-[10px] font-semibold text-[#526581]">
                <span>Inventory Trajectory</span>
                <span className="text-[#2878E5]">Reorder Window</span>
              </div>
              <svg className="mt-1.5 h-12 w-full" viewBox="0 0 200 45" fill="none">
                {/* Stockout safety threshold line */}
                <line
                  x1="0"
                  y1="34"
                  x2="200"
                  y2="34"
                  stroke="#F16B7A"
                  strokeWidth="1.5"
                  strokeDasharray="4 3"
                />
                <text x="2" y="42" fill="#F16B7A" fontSize="7" fontWeight="bold">
                  Stockout Threshold
                </text>

                {/* Inventory depleting and replenishment cycle curve */}
                <path
                  d="M 5,8 Q 35,22 65,33 T 95,12 T 135,32 T 165,10 T 195,30"
                  stroke="#2878E5"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                />
                {/* Indicator point at critical threshold */}
                <circle cx="65" cy="33" r="3" fill="#F16B7A" stroke="#FFFFFF" strokeWidth="1.5" />
                <circle cx="135" cy="32" r="3" fill="#F16B7A" stroke="#FFFFFF" strokeWidth="1.5" />
              </svg>
            </div>
          </div>
        </div>
      </div>

      {/* 2. Metric Cards — Single Horizontal Row on Desktop */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
        <MetricCard
          title="F1 Score"
          value={latestRun ? latestRun.metrics.f1.toFixed(4) : '—'}
          subtitle="—"
          icon={BarChart2}
          variant="green"
        />
        <MetricCard
          title="Precision"
          value={latestRun ? latestRun.metrics.precision.toFixed(4) : '—'}
          subtitle="—"
          icon={Target}
          variant="blue"
        />
        <MetricCard
          title="Recall"
          value={latestRun ? latestRun.metrics.recall.toFixed(4) : '—'}
          subtitle="—"
          icon={Crosshair}
          variant="coral"
        />
        <MetricCard
          title="Training Time"
          value={
            latestRun
              ? latestRun.profile.duration_seconds.toFixed(2)
              : '—'
          }
          subtitle="seconds"
          icon={Clock}
          variant="purple"
        />
        <MetricCard
          title="Peak RAM"
          value={
            latestRun
              ? latestRun.profile.peak_ram_mb.toFixed(1)
              : '—'
          }
          subtitle="MB"
          icon={Cpu}
          variant="orange"
        />
      </div>

      {/* 3. Information Panels — 3-Column Layout */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Panel A: Dataset Status */}
        <div className="neu-card flex flex-col justify-between rounded-3xl p-6">
          <div>
            <div className="flex items-center justify-between pb-4 border-b border-[#DFE7F1]">
              <div className="flex items-center gap-2.5">
                <Database className="h-5 w-5 text-[#526581]" />
                <h3 className="text-sm font-bold text-[#14213D]">Dataset Status</h3>
              </div>
              <span className="rounded-full bg-[#E6F8F0] px-3 py-1 text-xs font-semibold text-[#20B981] border border-[#20B981]/20">
                {datasetSummary ? 'Loaded' : 'Sample Ready'}
              </span>
            </div>

            <div className="mt-5 space-y-3.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[#7A8B9E]">Dataset</span>
                <span className="font-semibold text-[#14213D] truncate max-w-[170px]">
                  {datasetSummary?.file_name || 'sample_freshretail_50k.csv'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#7A8B9E]">Total Rows</span>
                <span className="font-semibold text-[#14213D]">
                  {datasetSummary?.row_count
                    ? datasetSummary.row_count.toLocaleString()
                    : '49,950'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#7A8B9E]">Total Columns</span>
                <span className="font-semibold text-[#14213D]">
                  {datasetSummary?.columns_count || 12}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#7A8B9E]">Date Range</span>
                <span className="font-semibold text-[#14213D]">
                  {datasetSummary?.date_range
                    ? `${datasetSummary.date_range[0]} to ${datasetSummary.date_range[1]}`
                    : '2024-03-28 to 2024-06-25'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#7A8B9E]">Calendar Days</span>
                <span className="font-semibold text-[#14213D]">
                  {datasetSummary?.unique_dates ? `${datasetSummary.unique_dates} days` : '90 days'}
                </span>
              </div>
            </div>

            <div className="mt-4 flex justify-end">
              <button
                onClick={() => onNavigate('dataset')}
                className="neu-pill flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold text-[#2878E5] hover:bg-slate-50 transition-colors cursor-pointer"
              >
                <span>Inspect Contract</span>
                <ArrowRight className="h-3 w-3" />
              </button>
            </div>
          </div>
        </div>

        {/* Panel B: Chronological Split */}
        <div className="neu-card flex flex-col justify-between rounded-3xl p-6">
          <div>
            <div className="flex items-center gap-2.5 pb-4 border-b border-[#DFE7F1]">
              <Calendar className="h-5 w-5 text-[#526581]" />
              <h3 className="text-sm font-bold text-[#14213D]">Chronological Split</h3>
            </div>

            <div className="mt-5 space-y-3">
              {/* Training partition */}
              <div className="neu-inset-blue rounded-2xl p-4">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#2878E5]" />
                  <span className="text-xs font-bold text-[#14213D]">Training (Days 1–60)</span>
                </div>
                <div className="mt-2 text-xs text-[#526581]">
                  {latestRun
                    ? `${latestRun.train_dates[0]} to ${latestRun.train_dates[1]}`
                    : '2024-03-28 to 2024-05-26'}
                </div>
                <div className="text-xs font-semibold text-[#526581]">
                  {latestRun
                    ? `${latestRun.train_row_count.toLocaleString()} rows`
                    : '33,300 rows'}
                </div>
              </div>

              {/* Validation partition */}
              <div className="neu-inset-warm rounded-2xl p-4">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#F59E0B]" />
                  <span className="text-xs font-bold text-[#14213D]">Validation (Days 61–90)</span>
                </div>
                <div className="mt-2 text-xs text-[#526581]">
                  {latestRun
                    ? `${latestRun.val_dates[0]} to ${latestRun.val_dates[1]}`
                    : '2024-05-27 to 2024-06-25'}
                </div>
                <div className="text-xs font-semibold text-[#526581]">
                  {latestRun
                    ? `${latestRun.val_row_count.toLocaleString()} rows`
                    : '16,650 rows'}
                </div>
              </div>
            </div>

            <div className="mt-4 flex justify-end">
              <button
                onClick={() => onNavigate('training')}
                className="neu-pill flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold text-[#2878E5] hover:bg-slate-50 transition-colors cursor-pointer"
              >
                <span>Go to Training</span>
                <ArrowRight className="h-3 w-3" />
              </button>
            </div>
          </div>
        </div>

        {/* Panel C: Model Artifact */}
        <div className="neu-card flex flex-col justify-between rounded-3xl p-6">
          <div>
            <div className="flex items-center justify-between pb-4 border-b border-[#DFE7F1]">
              <div className="flex items-center gap-2.5">
                <Box className="h-5 w-5 text-[#526581]" />
                <h3 className="text-sm font-bold text-[#14213D]">Model Artifact</h3>
              </div>
              <span
                className={`rounded-full px-3 py-1 text-xs font-semibold ${
                  modelStatus?.exists
                    ? 'bg-[#E6F8F0] text-[#20B981] border border-[#20B981]/20'
                    : 'bg-[#EEF3F8] text-[#7A8B9E] border border-[#DFE7F1]'
                }`}
              >
                {modelStatus?.exists ? 'Available' : 'Not Saved'}
              </span>
            </div>

            <div className="mt-5 rounded-2xl bg-[#F0F5FA] p-5 border border-[#DFE7F1]">
              <div className="flex items-start gap-3.5">
                {modelStatus?.exists ? (
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#E6F8F0] text-[#20B981] shadow-sm">
                    <CheckCircle2 className="h-5 w-5 stroke-[2.5]" />
                  </div>
                ) : (
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#EEF3F8] text-[#7A8B9E]">
                    <AlertCircle className="h-5 w-5" />
                  </div>
                )}
                <div className="min-w-0 flex-1">
                  <div className="text-sm font-bold text-[#14213D] truncate">
                    {modelStatus?.filename || 'model_v1.joblib'}
                  </div>
                  <div className="text-xs text-[#526581]">Saved in models_store/</div>
                  <div className="mt-1 text-[11px] text-[#7A8B9E]">
                    {modelStatus?.exists
                      ? `Size: ${modelStatus.file_size_kb || 0} KB • Ready for inference`
                      : 'Run baseline training to generate artifact'}
                  </div>
                </div>
              </div>

              <div className="mt-4 flex items-center justify-between">
                <button
                  onClick={() => setShowPathDetails(!showPathDetails)}
                  className="neu-pill flex items-center gap-2 rounded-xl px-3.5 py-1.5 text-xs font-semibold text-[#14213D] hover:bg-slate-50 transition-colors cursor-pointer"
                >
                  <Folder className="h-3.5 w-3.5 text-[#526581]" />
                  <span>{showPathDetails ? 'Hide Path' : 'Artifact Path'}</span>
                </button>
                {modelStatus?.exists && (
                  <button
                    onClick={() => onNavigate('batches')}
                    className="neu-pill flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold text-[#2878E5] hover:bg-slate-50 transition-colors cursor-pointer"
                  >
                    <span>Run Batch Stream</span>
                    <ArrowRight className="h-3 w-3" />
                  </button>
                )}
              </div>

              {showPathDetails && (
                <div className="mt-3 rounded-xl bg-white p-2.5 text-[11px] font-mono text-[#526581] border border-[#DFE7F1] break-all select-all">
                  {modelStatus?.path || 'models_store/model_v1.joblib'}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* 4. Model Performance Section — Clean Neumorphic Chart (No circular 3D art) */}
      <div className="neu-card rounded-3xl p-6 sm:p-7">
        <div className="flex items-center justify-between pb-4 border-b border-[#DFE7F1]">
          <div className="flex items-center gap-2.5">
            <BarChart2 className="h-5 w-5 text-[#526581]" />
            <h3 className="text-base font-bold text-[#14213D]">Model Performance</h3>
          </div>
          {latestRun && (
            <span className="text-xs font-medium text-[#7A8B9E]">
              Evaluated on chronological validation partition
            </span>
          )}
        </div>

        {latestRun ? (
          <div className="mt-6 flex flex-col lg:flex-row items-center gap-8">
            {/* Real Chart */}
            <div className="h-64 w-full flex-1">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  margin={{ top: 25, right: 30, left: 0, bottom: 10 }}
                  barSize={64}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2EAF4" vertical={false} />
                  <XAxis
                    dataKey="name"
                    stroke="#7A8B9E"
                    fontSize={12}
                    tickLine={false}
                    axisLine={{ stroke: '#DFE7F1' }}
                  />
                  <YAxis
                    stroke="#7A8B9E"
                    fontSize={12}
                    domain={[0, 1]}
                    tickCount={6}
                    tickLine={false}
                    axisLine={{ stroke: '#DFE7F1' }}
                  />
                  <Tooltip
                    cursor={{ fill: 'rgba(232, 241, 252, 0.4)' }}
                    contentStyle={{
                      backgroundColor: '#FFFFFF',
                      borderColor: '#DFE7F1',
                      borderRadius: '0.75rem',
                      boxShadow: '0 8px 20px -4px rgba(165, 185, 210, 0.3)',
                      color: '#14213D',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="value" radius={[8, 8, 0, 0]}>
                    <LabelList
                      dataKey="displayValue"
                      position="top"
                      fill="#14213D"
                      fontSize={12}
                      fontWeight="bold"
                    />
                    {chartData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Clean Technical Evaluation Breakdown */}
            <div className="w-full lg:w-72 shrink-0 rounded-2xl bg-[#F0F5FA] p-5 border border-[#DFE7F1] space-y-3">
              <h4 className="text-xs font-bold uppercase tracking-wider text-[#7A8B9E]">
                Metric Evaluation Summary
              </h4>
              <div className="space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-[#526581]">F1 (Harmonic Mean)</span>
                  <span className="font-bold text-[#20B981]">{latestRun.metrics.f1.toFixed(4)}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[#526581]">Precision (Class 1)</span>
                  <span className="font-bold text-[#2878E5]">
                    {latestRun.metrics.precision.toFixed(4)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[#526581]">Recall (Class 1)</span>
                  <span className="font-bold text-[#F16B7A]">
                    {latestRun.metrics.recall.toFixed(4)}
                  </span>
                </div>
              </div>
              <div className="pt-2 border-t border-[#DFE7F1] text-[11px] text-[#7A8B9E] leading-relaxed">
                Zero data-leakage chronological split verified: Max training date precedes min
                validation date.
              </div>
            </div>
          </div>
        ) : (
          /* Soft Neumorphic Empty State */
          <div className="mt-6 flex flex-col items-center justify-center rounded-2xl bg-[#F8FAFC] py-12 px-6 text-center border border-[#E2EAF4]">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[#E8F1FC] text-[#2878E5] shadow-sm">
              <BarChart2 className="h-6 w-6" />
            </div>
            <h4 className="mt-4 text-sm font-bold text-[#14213D]">
              No training run executed yet in this session
            </h4>
            <p className="mt-1 max-w-sm text-xs text-[#526581]">
              Execute a baseline training run to compute and visualize validation F1, precision,
              and recall scores.
            </p>
            <button
              onClick={() => onNavigate('training')}
              className="mt-5 inline-flex items-center gap-2 rounded-xl bg-[#2878E5] px-4 py-2 text-xs font-semibold text-white shadow-md shadow-[#2878E5]/25 hover:bg-[#1E6FD9] transition-all cursor-pointer"
            >
              <span>Go to Model Training</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
