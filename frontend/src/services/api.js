/**
 * SmartRetrain Frontend API Service Layer.
 * Communicates with FastAPI backend endpoints.
 */

const API_BASE = '/api';

/**
 * Normalizes dataset responses so that fields like date_range, date_min/max,
 * column_count/columns_count, and null_counts/missing_values are always safely accessible.
 */
function normalizeDatasetResponse(data) {
  if (!data) return data;
  const date_min =
    data.date_min ||
    (Array.isArray(data.date_range) && data.date_range[0]) ||
    '2024-03-28';
  const date_max =
    data.date_max ||
    (Array.isArray(data.date_range) && data.date_range[1]) ||
    '2024-06-25';
  const column_count =
    data.column_count ||
    data.columns_count ||
    (Array.isArray(data.columns) ? data.columns.length : 12);
  const null_counts = data.null_counts || data.missing_values || {};

  return {
    ...data,
    date_min,
    date_max,
    date_range: [date_min, date_max],
    column_count,
    columns_count: column_count,
    file_name: data.filename || data.file_name || data.source || 'sample_freshretail_50k.csv',
    null_counts,
    missing_values: null_counts,
  };
}

export async function checkHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function getModelStatus() {
  const res = await fetch(`${API_BASE}/model/status`);
  if (!res.ok) throw new Error(`Failed to fetch model status (${res.status})`);
  return res.json();
}

export async function getSampleSummary() {
  const res = await fetch(`${API_BASE}/dataset/sample/summary`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to fetch dataset summary (${res.status})`);
  }
  const data = await res.json();
  return normalizeDatasetResponse(data);
}

export async function validateDatasetFile(file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/dataset/validate`, {
    method: 'POST',
    body: formData,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || 'Dataset contract validation failed');
  }
  return normalizeDatasetResponse(data);
}

export async function trainBaselineSample() {
  const res = await fetch(`${API_BASE}/model/train`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source: 'sample' }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || 'Model training failed');
  }
  return data;
}

export async function trainBaselineUpload(file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/model/train-upload`, {
    method: 'POST',
    body: formData,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || 'Model training on uploaded file failed');
  }
  return data;
}

export async function getBatchesSummary() {
  const res = await fetch(`${API_BASE}/batches/summary`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to fetch batches summary (${res.status})`);
  }
  return res.json();
}

export async function getCostLedger() {
  const res = await fetch(`${API_BASE}/cost/ledger`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to fetch cost ledger (${res.status})`);
  }
  return res.json();
}

export async function predictBatch(batchId, options = {}) {
  const params = new URLSearchParams();
  if (options && typeof options === 'object') {
    Object.entries(options).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== '') {
        params.append(key, String(value));
      }
    });
  }
  const queryString = params.toString();
  const url = queryString
    ? `${API_BASE}/batches/${batchId}/predict?${queryString}`
    : `${API_BASE}/batches/${batchId}/predict`;

  const res = await fetch(url, {
    method: 'POST',
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Failed to evaluate batch ${batchId}`);
  }
  return data;
}

export async function getCandidateStatus() {
  const res = await fetch(`${API_BASE}/candidate/status`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to fetch candidate status (${res.status})`);
  }
  return res.json();
}

export async function evaluateCandidateArena(options = {}) {
  const params = new URLSearchParams();
  if (options && typeof options === 'object') {
    Object.entries(options).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== '') {
        params.append(key, String(value));
      }
    });
  }
  const queryString = params.toString();
  const url = queryString
    ? `${API_BASE}/candidate/evaluate?${queryString}`
    : `${API_BASE}/candidate/evaluate`;

  const res = await fetch(url, {
    method: 'POST',
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || 'Candidate training and quality gate evaluation failed');
  }
  return data;
}

export async function resetBatches() {
  const res = await fetch(`${API_BASE}/batches/reset`, {
    method: 'POST',
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || 'Failed to reset batch simulation');
  }
  return data;
}
