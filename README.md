# SmartRetrain: Multi-Signal Data Drift and Supervised Performance Monitoring Platform

SmartRetrain is a production-grade machine learning platform for monitoring data quality, temporal batch evaluation, feature distribution shift (covariate drift), and supervised model performance decay in high-volume retail supply-chain demand and stockout prediction models.

Current Milestone: **Iteration 4 — Multi-Signal Monitoring: Kolmogorov–Smirnov (KS) Testing & Supervised Performance Tracking** (Dual-Track Covariate Drift, Continuous CDF Distance, and $F_1$ Degradation Architecture).

---

## 1. System Architecture and Repository Layout

The platform follows a modular architecture separating data validation, baseline modeling, statistical monitoring, REST API delivery, and the interactive user interface:

```text
miniproj/
├── data/
│   └── raw/
│       └── sample_freshretail_50k.csv      # Committed 50k retail development dataset (49,950 rows)
├── models_store/
│   └── model_v1.joblib                     # Persisted champion baseline model artifact (RandomForest)
├── src/
│   ├── data_engine/
│   │   ├── validator.py                    # Schema, type, and domain contract validator
│   │   ├── temporal.py                     # Chronological ordering & leakage verification
│   │   └── batch_generator.py              # Chronological partitioning into reference & evaluation batches
│   ├── model_engine/
│   │   ├── trainer.py                      # Chronological baseline trainer, evaluation, & profiler
│   │   └── evaluator.py                    # Batch scoring, supervised metrics, & runtime profiling
│   ├── monitoring/
│   │   ├── __init__.py                     # Monitoring module exports (PSI, KS, Performance)
│   │   ├── drift_detector.py               # Population Stability Index (PSI) & Kolmogorov–Smirnov (KS) detector
│   │   └── performance.py                  # Supervised performance monitoring & signed F1 degradation engine
│   ├── cost_engine/
│   │   └── profiler.py                     # Wall-clock runtime and RSS peak RAM profiler
│   └── api/
│       └── main.py                         # FastAPI REST endpoints with atomic cache orchestration
├── frontend/                               # React 19 + Vite dashboard
│   ├── src/
│   │   ├── pages/
│   │   │   ├── BatchSimulation.jsx         # Multi-signal simulation, PSI/KS table, & performance view
│   │   │   ├── DatasetValidation.jsx       # Schema and data contract validation interface
│   │   │   ├── ModelTraining.jsx           # Baseline training and profiling interface
│   │   │   └── Overview.jsx                # High-level system overview
│   │   ├── components/                     # Reusable MetricCard, Header, Sidebar, ErrorBoundary
│   │   └── services/
│   │       └── api.js                      # REST API client
│   └── package.json
├── tests/                                  # Complete automated test suite (201 tests, 100% passing)
│   ├── test_api.py                         # FastAPI endpoints, KS/performance, and atomic cache tests (23 tests)
│   ├── test_batch_generator.py             # Chronological slicing & date boundary tests (14 tests)
│   ├── test_drift_detector.py              # PSI & KS mathematical & architectural unit tests (52 tests)
│   ├── test_performance.py                 # Supervised metrics & F1 degradation engine tests (28 tests)
│   ├── test_evaluator.py                   # Model scoring & batch evaluation tests (5 tests)
│   ├── test_profiler.py                    # Runtime & memory profiler tests (8 tests)
│   ├── test_temporal.py                    # Temporal ordering & leakage tests (15 tests)
│   ├── test_trainer.py                     # Baseline model training & split tests (26 tests)
│   └── test_validator.py                   # Data validation & schema integrity tests (30 tests)
├── experiments.ipynb                       # Grounded empirical drift & performance experiments notebook
├── requirements.txt                        # Python dependencies
└── WORK_BREAKDOWN_AND_EXPERIMENT_GUIDE.md  # Engineering specification and milestones
```

---

## 2. Dataset Partitioning & Chronological Boundaries

The platform operates on `data/raw/sample_freshretail_50k.csv`, containing **49,950 total rows** spanning **90 distinct calendar dates** from **2024-03-28 to 2024-06-25** across 555 complete store-SKU time series (555 observations per date).

Partitions are strictly chronological with zero temporal leakage:

| Partition | Calendar Window | Days | Row Count | Target Stockout Rate | Baseline $F_1$ / Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Reference Baseline** | 2024-03-28 to 2024-05-26 | 60 | 33,300 | 47.05% | Reference distribution for bin fitting; held-out validation (Days 41–60) baseline $F_1 = \mathbf{0.6921}$ |
| **Evaluation Batch 1** | 2024-05-27 to 2024-06-10 | 15 | 8,325 | 39.46% | Production stream slice 1 ($F_1 = 0.4991$, $\Delta F_1 = +0.1930$) |
| **Evaluation Batch 2** | 2024-06-11 to 2024-06-25 | 15 | 8,325 | 44.00% | Production stream slice 2 ($F_1 = 0.5231$, $\Delta F_1 = +0.1690$) |

**Row Conservation:** $33{,}300 + 8{,}325 + 8{,}325 = 49{,}950$ rows (100% accounted for, 0 dropped or duplicated).

---

## 3. Multi-Signal Monitoring Methodology

SmartRetrain decouples input covariate monitoring from supervised model performance evaluation, preventing false assumptions of causality between distribution shifts and model degradation.

### A. Population Stability Index (PSI)
Measures aggregate binned distribution divergence across features. For reference proportions $P = [p_1, \dots, p_k]$ and evaluation batch proportions $Q = [q_1, \dots, q_k]$ across $k$ bins:

$$\text{PSI} = \sum_{i=1}^{k} (q_i - p_i) \cdot \ln\left(\frac{q_i}{p_i}\right)$$

- **Continuous Features (`discount`):** Reference quantile binning fitted strictly on reference baseline (deduplicated via `np.unique` to 6 locked quantile intervals). Outer boundaries extend to $[-\infty, +\infty]$.
- **Binary Flags (`activity_flag`, `holiday_flag`):** Exact Bernoulli categorical distribution across classes $[0, 1]$.
- **High-Cardinality Identifiers:** Entity IDs (`store_id`, `product_id`, `city_id`, `management_group_id`, `first_category_id`, `second_category_id`, `third_category_id`) are explicitly excluded to prevent arbitrary binning artifacts.
- **Zero-Count Smoothing:** $\varepsilon = 10^{-4}$ smoothing is applied before proportion normalization.
- **Provisional Hypotheses:** $\text{PSI} < 0.10 \implies$ **Stable**; $0.10 \le \text{PSI} < 0.25 \implies$ **Moderate Shift**; $\text{PSI} \ge 0.25 \implies$ **Drift Detected**.

### B. Kolmogorov–Smirnov (KS) Two-Sample Test
Evaluates empirical cumulative distribution function (CDF) distance on continuous features without binning artifacts:

$$D = \sup_x |F_{\text{ref}}(x) - F_{\text{batch}}(x)|$$

- **Continuous Features (`discount`):** Computed via `scipy.stats.ks_2samp(..., alternative='two-sided')`, reporting supremum distance $D$ and asymptotic $p$-value.
- **Discrete & Excluded Features:** KS testing is mathematically defined on continuous distributions. For binary flags and excluded identifiers, the engine explicitly returns `None` (`null` in JSON and `"N/A"` in UI).
- **Statistical Power & Sample Size Consideration:** With large production batch sizes ($N = 8{,}325$), high statistical power drives asymptotic $p \to 0$ even under minor, practically negligible shifts. Consequently, $D$ is treated as an empirical effect-size metric, and a low $p$-value alone is not interpreted as proof of actionable drift.

### C. Supervised Performance Tracking & Signed $\Delta F_1$
Measures predictive accuracy against ground-truth inventory stockout labels (positive class 1, with zero-division safety):

- **Baseline Anchor:** Held-out validation $F_1$ measured on Days 41–60 of the reference window: $F_{1,\text{baseline}} = \mathbf{0.6921}$.
- **Signed Degradation Metric:**
  $$\Delta F_1 = F_{1,\text{baseline}} - F_{1,\text{batch}}$$
- **Sign Convention:**
  - $\Delta F_1 > 0 \implies$ Performance dropped relative to baseline.
  - $\Delta F_1 < 0 \implies$ Performance improved relative to baseline.
- **Provisional Decay Threshold:** A hypothesis threshold of $\Delta F_1 \ge 0.15$ signals significant degradation (`degraded`).

### D. Unlabeled-Batch Graceful Degradation
In production retail pipelines, ground-truth inventory labels are often delayed. When labels are unobserved (`labels_available: false`):
- Unsupervised inference and feature drift (PSI and KS) complete normally.
- Supervised metrics ($F_1$, precision, recall, stockout incidence, $\Delta F_1$) evaluate to `null` (`None`).
- Performance status resolves to `"unlabeled"`, and the UI indicates an "Awaiting Labels" state without fabricating metrics.

---

## 4. Grounded Empirical Results

All experimental measurements below are grounded in the executed cells of `experiments.ipynb` and verified through live API execution:

### A. Chronological Production Batches (Real Retail Stream)

| Metric / Dimension | Reference Window (Days 1–60) | Batch 1 (Days 61–75) | Batch 2 (Days 76–90) |
| :--- | :---: | :---: | :---: |
| **Calendar Dates** | 2024-03-28 to 2024-05-26 | 2024-05-27 to 2024-06-10 | 2024-06-11 to 2024-06-25 |
| **Row Count** | 33,300 | 8,325 | 8,325 |
| **Stockout Incidence** | 47.05% | 39.46% | 44.00% (43.99%) |
| **Classification $F_1$** | **0.6921** (Days 41–60 held-out val) | **0.4991** | **0.5231** |
| **Precision / Recall** | 0.6679 / 0.7182 | 0.4690 / 0.5333 | 0.4999 / 0.5486 |
| **Signed $\Delta F_1$** | Baseline Anchor ($0.0$) | **+0.1930** (Degraded) | **+0.1690** (Degraded) |
| **Max Monitored PSI** | Baseline Distribution | **0.0207** (Stable) | **0.0570** (Stable) |
| **`discount` PSI** | Baseline Bins | 0.0207 (Stable) | 0.0570 (Stable) |
| **`activity_flag` PSI** | Baseline Bernoulli | 0.0034 (Stable) | 0.0149 (Stable) |
| **`holiday_flag` PSI** | Baseline Bernoulli | 0.0049 (Stable) | 0.0465 (Stable) |
| **`discount` KS Statistic $D$** | Baseline CDF | **0.0589** | **0.0920** |
| **`discount` KS $p$-value** | Baseline CDF | $1.62 \times 10^{-13}$ | $1.54 \times 10^{-30}$ |
| **Performance Status** | Reference Baseline | **`degraded`** ($\Delta F_1 \ge 0.15$) | **`degraded`** ($\Delta F_1 \ge 0.15$) |
| **Overall Drift Status** | Reference Baseline | **`stable`** (PSI $< 0.10$) | **`stable`** (PSI $< 0.10$) |

### B. Multi-Signal Decoupling Principle
The empirical results reveal that in both natural production batches:
- Feature distribution shifts remain **stable** under PSI ($\text{PSI} < 0.10$).
- Continuous CDF distance detects a minor shape shift ($D = 0.0589$ and $0.0920$).
- Model classification accuracy experiences **significant degradation** ($\Delta F_1 = +0.1930$ and $+0.1690$).

This finding demonstrates that covariate stability ($P(X)$ invariant) does not guarantee performance stability, illustrating silent concept drift or shifting target prevalence ($P(Y|X)$ shifting). Neither signal alone proves the cause of another.

---

## 5. Setup, Execution, and Verification Commands

### Environment Setup
```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate       # Windows PowerShell: .\venv\Scripts\Activate.ps1
# source venv/bin/activate  # Linux/macOS

# Install Python dependencies
pip install -r requirements.txt

# Install frontend dependencies
cd frontend
npm install
cd ..
```

### Running Automated Test Suite
```bash
# Run complete test suite (201 tests, 100% passing)
python -m pytest -v

# Run focused monitoring and API tests
python -m pytest tests/test_drift_detector.py tests/test_performance.py tests/test_api.py -v
```

### Running Backend API
```bash
# Start FastAPI backend on port 8000
uvicorn src.api.main:app --reload --port 8000
```
Key Endpoints:
- `GET  /api/health` — Service readiness check
- `GET  /api/model/status` — Persisted champion model status on disk
- `GET  /api/batches/summary` — Chronological partitions, baseline F1, and processed drift/performance telemetry
- `POST /api/batches/{batch_id}/predict` — Scores batch, computes PSI & KS drift, and evaluates performance
- `POST /api/batches/reset` — Atomically clears prediction, drift, and performance in-memory caches

### Running Frontend Dashboard
```bash
cd frontend

# Start frontend development server (Vite on http://localhost:5173)
npm run dev

# Run static lint analysis (oxlint)
npm run lint

# Compile production bundle (vite build)
npm run build
```

---

## 6. Current Implementation Status & Governance

### Completed Capabilities
- [x] Strict chronological data validator and batch slicer with zero future-data leakage (`sample_freshretail_50k.csv`).
- [x] Persisted champion baseline model (`models_store/model_v1.joblib`, SHA-256: `00ba70eca887144f1e8d862d10b5c1d27dbaf836ae19c71bf8eaae1605e8963a`).
- [x] Reference-locked Population Stability Index (PSI) drift engine with epsilon smoothing and categorical exclusions.
- [x] Continuous Kolmogorov–Smirnov (KS) two-sample test reporting statistic $D$ and asymptotic $p$-value.
- [x] Supervised model performance monitoring engine tracking $F_1$, Precision, Recall, stockout rate, and signed $\Delta F_1$.
- [x] Graceful degradation on unlabeled batches with strict JSON serialization (zero `NaN` or `Infinity`).
- [x] Atomic FastAPI cache orchestration ensuring synchronized commits across inference, drift, and performance.
- [x] Neumorphic React BatchSimulation dashboard with multi-signal telemetry matrix, performance panel, and collapsible feature tables.
- [x] 201 passing automated tests covering unit, statistical, endpoint, and cache integrity.

### Current Limitations
- **Retraining Orchestration:** Automated triggering of model retraining based on concurrent multi-signal thresholds is not yet active; this is reserved for Iteration 5.
- **Client-Side Visual Verification:** Automated checks cover linting and production bundle compilation; live visual inspection requires manual user browser testing.
