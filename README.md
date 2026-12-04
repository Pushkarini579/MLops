# SmartRetrain: Multi-Signal Data Drift and Supervised Performance Monitoring Platform

SmartRetrain is a production-grade machine learning platform for monitoring data quality, temporal batch evaluation, feature distribution shift (covariate drift), and supervised model performance decay in high-volume retail supply-chain demand and stockout prediction models.

Current Milestone: **Iteration 6 — Cost-Aware Decision Engine & Compute Estimation** (Persistence Filtering, Cooldown Windows, Cumulative Labeled Sample Floor, Cloud Compute Pricing Proxy, and Live Cost-Aware Ledger).

---

## 1. System Architecture and Repository Layout

The platform follows a modular architecture separating data validation, baseline modeling, statistical monitoring, cost-aware governance, REST API delivery, and the interactive user interface:

```text
miniproj/
├── data/
│   └── raw/
│       └── sample_freshretail_50k.csv      # Committed 50k retail development dataset (49,950 rows)
├── models_store/
│   ├── model_v1.joblib                     # Persisted champion baseline model artifact (RandomForest)
│   └── model_candidate.joblib              # Isolated candidate model artifact (when candidate training runs)
├── src/
│   ├── data_engine/
│   │   ├── validator.py                    # Schema, type, and domain contract validator
│   │   ├── temporal.py                     # Chronological ordering & leakage verification
│   │   └── batch_generator.py              # Chronological partitioning & cumulative labeled sample tracking
│   ├── model_engine/
│   │   ├── trainer.py                      # Chronological baseline & candidate trainer, atomic persistence, & profiler
│   │   └── evaluator.py                    # Batch scoring, supervised metrics, & runtime profiling
│   ├── monitoring/
│   │   ├── __init__.py                     # Monitoring module exports (PSI, KS, Performance)
│   │   ├── drift_detector.py               # Population Stability Index (PSI) & Kolmogorov–Smirnov (KS) detector
│   │   └── performance.py                  # Supervised performance monitoring & signed F1 degradation engine
│   ├── cost_engine/
│   │   ├── profiler.py                     # Wall-clock runtime and RSS peak RAM profiler
│   │   ├── pricing_proxy.py                # AWS c5.xlarge ($0.170/hr) proxy cost & O(N log N) scaling estimator
│   │   └── policy_gate.py                  # Tri-state & stateful cost-aware policy gate (persistence, cooldown, volume)
│   └── api/
│       └── main.py                         # FastAPI REST endpoints with atomic caches, policy gate, & cost ledger
├── frontend/                               # React 19 + Vite dashboard
│   ├── src/
│   │   ├── pages/
│   │   │   ├── BatchSimulation.jsx         # Multi-signal simulation, policy panel, & Cost-Aware Compute Ledger
│   │   │   ├── DatasetValidation.jsx       # Schema and data contract validation interface
│   │   │   ├── ModelTraining.jsx           # Baseline training and profiling interface
│   │   │   └── Overview.jsx                # High-level system overview
│   │   ├── components/                     # Reusable MetricCard, Header, Sidebar, ErrorBoundary
│   │   └── services/
│   │       └── api.js                      # REST API client
│   └── package.json
├── tests/                                  # Automated test suite (307 collected pytest cases passed in latest run)
│   ├── test_api.py                         # FastAPI endpoints, overrides, cost ledger, & cache tests (44 test functions)
│   ├── test_app.py                         # Minimal Streamlit MVP prototype tests (4 test functions)
│   ├── test_batch_generator.py             # Chronological slicing & labeled sample volume tests (11 test functions)
│   ├── test_drift_detector.py              # PSI & KS mathematical & architectural tests (54 test functions)
│   ├── test_evaluator.py                   # Model scoring & batch evaluation tests (6 test functions)
│   ├── test_performance.py                 # Supervised metrics & F1 degradation engine tests (18 test functions)
│   ├── test_policy_gate.py                 # Policy gate, persistence, cooldown, & volume guard tests (48 test functions)
│   ├── test_pricing_proxy.py               # Cloud pricing proxy & O(N log N) scaling tests (14 test functions)
│   ├── test_profiler.py                    # Runtime & memory profiler tests (8 test functions)
│   ├── test_temporal.py                    # Temporal ordering & leakage tests (12 test functions)
│   ├── test_trainer.py                     # Baseline & isolated candidate model training (27 test functions)
│   └── test_validator.py                   # Data validation & schema integrity tests (17 test functions)
├── experiments.ipynb                       # Grounded empirical drift, policy, & runtime scaling notebook (28 cells)
├── requirements.txt                        # Python dependencies
└── WORK_BREAKDOWN_AND_EXPERIMENT_GUIDE.md  # Engineering specification and milestones
```

> [!NOTE]
> **Test Inventory Accounting:** The repository defines **263 static test functions** (`def test_*`) across 12 test modules. When executed via `pytest`, parametrization expands these definitions into **307 collected test cases**, all of which passed in the full verification run (`307 passed in 31.14s`). Static function counts are listed per file above to accurately reflect physical test definitions without conflating them with parametrized execution cases.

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

## 5. Retraining Policy Gate & Isolated Candidate Training (Iteration 5)

SmartRetrain implements an auditable, deterministic retraining policy gate (`src/cost_engine/policy_gate.py`) that unifies multi-signal drift detection and supervised performance tracking into principled operational decisions.

### A. Tri-State Policy Actions
The policy gate emits exactly one of three actions accompanied by a machine-readable reason code and an audit justification:

1. **`APPROVE_RETRAINING`**: Retraining is justified based on empirical performance degradation.
2. **`SKIP`**: No retraining is warranted (the system is performing stably, or detected shifts are benign virtual drift). Saves unnecessary cloud compute.
3. **`WAIT`**: Action is deferred (moderate drift requires closer monitoring, ground-truth labels are pending, or monitoring metrics are insufficient).

### B. Decision Precedence & Matrix Rules
The gate evaluates monitoring signals according to a strict priority hierarchy:

| Priority | Operational Scenario | Conditions | Policy Action | Reason Code | Governance Rationale |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | **Confirmed Performance Degradation** | $\Delta F_1 \ge \theta_{\text{decay}}$ and $\text{PSI} \ge \theta_{\text{drift}}$ | `APPROVE_RETRAINING` | `PERFORMANCE_DEGRADATION` | Retraining warranted due to confirmed drop in predictive accuracy alongside significant covariate drift. |
| **1** | **Silent Concept Drift** | $\Delta F_1 \ge \theta_{\text{decay}}$ and $\text{PSI} < \theta_{\text{drift}}$ | `APPROVE_RETRAINING` | `SILENT_CONCEPT_DRIFT` | **Degradation overrides feature stability.** Target distribution $P(Y\|X)$ shifted even though monitored input features $P(X)$ remained stable. |
| **2** | **Virtual Drift (Benign Shift)** | $\Delta F_1 < \theta_{\text{decay}}$ and $\text{PSI} \ge \theta_{\text{drift}}$ | `SKIP` | `VIRTUAL_DRIFT` | Significant feature shift detected, but ground-truth labels prove accuracy remains intact. Compute saved by avoiding unnecessary retraining. |
| **3** | **System Healthy** | $\Delta F_1 < \theta_{\text{decay}}$ and $\text{PSI} < \theta_{\text{stable}}$ | `SKIP` | `SYSTEM_HEALTHY` | Both feature distributions and model predictive performance remain well within calibrated bounds. |
| **4** | **Moderate Drift Watchlist** | $\Delta F_1 < \theta_{\text{decay}}$ and $\theta_{\text{stable}} \le \text{PSI} < \theta_{\text{drift}}$ | `WAIT` | `MODERATE_DRIFT_WATCHLIST` | Developing distribution shift observed while accuracy remains acceptable. Flagged for heightened monitoring. |
| **5** | **Unlabeled Batch (Labels Pending)** | $y_{\text{true}} = \text{None}$ / unobserved | `WAIT` | `UNLABELED_DRIFT` / `UNLABELED_MODERATE_DRIFT` / `UNLABELED_STABLE` | Ground-truth labels unavailable. The system **never** assumes health without labels and **never** initiates speculative retraining. |
| **6** | **Telemetry Invalid / Missing** | Non-finite or missing metrics | `WAIT` | `INSUFFICIENT_METRICS` | Defensive fallback when metrics cannot be computed safely. |

### C. Configurable Thresholds & Cached Re-Evaluation
The FastAPI endpoint `POST /api/batches/{batch_id}/predict` supports caller overrides via query parameters:
- `decay_threshold` (default: `0.15`)
- `drift_psi_threshold` (default: `0.25`)
- `stable_psi_threshold` (default: `0.10`)

**Cache-Aware Re-Evaluation Contract:**
- When a batch has already been processed, requesting the batch with new valid thresholds re-evaluates `evaluate_retraining_policy()` and synchronizes threshold-dependent performance telemetry (`decay_threshold`, `decay_threshold_source`, `decay_status`) **without** re-running costly model inference or drift calculations.
- Idempotency is preserved when no overrides are passed.
- All threshold inputs are strictly validated before cache access; non-finite (`NaN`, `inf`) or negative values are rejected with HTTP 422.
- The API response exposes both `policy.config` and `policy.applied_config` alongside performance telemetry to guarantee full provenance and eliminate telemetry contradictions.

### D. Safe Isolated Candidate Training
Model retraining is encapsulated in `src/model_engine/trainer.py::train_candidate_model()`:
- **Champion Isolation:** Candidate models are saved to `models_store/model_candidate.joblib`. The production champion model (`models_store/model_v1.joblib`) is strictly protected against accidental overwrite via path collision assertion.
- **Atomic Persistence:** Models are written through atomic staging (`.tmp.<pid>`) with automatic temporary file cleanup on both success and error.
- **No Automated Promotion:** `APPROVE_RETRAINING` does **not** automatically promote or swap production models. Candidate-versus-champion quality gate evaluation (`quality_gate.py`) is scheduled for **Iteration 7**, while registry management and rollback recovery (`registry.py`) are scheduled for **Iteration 8**.

### E. Governance & Operational Limitations
- **Advisory Gate:** An `APPROVE_RETRAINING` decision is an advisory recommendation certifying that historical degradation justifies an attempt at retraining. It does **not** guarantee that retraining on newer data will restore model accuracy (e.g., if the feature space lacks explanatory variables for the new market conditions).
- **Candidate Quality Gate Required:** A retrained candidate must undergo rigorous validation against the active champion before any promotion decision can be made.

---

## 6. Cost-Aware Decision Engine & Compute Estimation (Iteration 6)

Iteration 6 upgrades the policy gate into a stateful, cost-aware governance engine (`src/cost_engine/pricing_proxy.py`, `src/cost_engine/policy_gate.py`, `src/data_engine/batch_generator.py`) designed to prevent knee-jerk retraining on transient blips and quantify projected cloud compute proxies transparently.

### A. Cloud Compute Pricing Proxy & Runtime Scaling (`src/cost_engine/pricing_proxy.py`)
- **Proxy Formula (AWS `c5.xlarge` @ `$0.170/hr` assumption):**
  $$\text{Cost Proxy (\$)} = \frac{T_{\text{est}}}{3600} \times 0.170$$
- **Strict Separation & Proxy Honesty:** Physical execution measurements (`duration_seconds`, `peak_ram_mb` via `profiler.py`) are strictly decoupled from the price-rate assumption. All dollar figures are explicitly labeled as **Estimated Proxies**, never actual cloud invoices.
- **Graceful Degradation:** Missing, negative, or non-finite runtime parameters return `available=False` and `"Estimate Unavailable"` with strictly JSON-safe `null` numeric fields.
- **Empirical $O(N \log_2 N)$ Scaling Benchmark (`experiments.ipynb`, Experiment 9.1):**

| Training Rows ($N$) | Measured Runtime (s) | Peak RAM (MB) | Additional RAM (MB) | Fitted $O(N \log_2 N)$ (s) | Estimated Proxy Cost (USD) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 0.2092 | 394.35 | 4.59 | 0.2516 | `$0.000010` |
| 5,000 | 0.2991 | 412.96 | 18.97 | 0.2837 | `$0.000014` |
| 10,000 | 0.3555 | 425.29 | 31.77 | 0.3283 | `$0.000017` |
| 20,000 | 0.4425 | 457.83 | 64.31 | 0.4236 | `$0.000021` |
| 33,300 | 0.5383 | 484.61 | 94.27 | 0.5574 | `$0.000025` |

Fitted scaling model: $T_{\text{est}}(N) = \max(0,\; 6.2375 \times 10^{-7} \cdot N \log_2(N) + 0.2454)$ ($R^2 = 0.9459$, $\text{MAE} = 0.0246\text{ s}$).

### B. Stateful Guard Precedence (`CostAwarePolicyConfig` & `PolicyState`)
When Iteration 6 stateful cost-aware guards are active (`cost_aware=true` or guard parameters supplied), confirmed performance degradation passes through four deterministic guardrails in strict order:
1. **Cooldown Window (`COOLDOWN_ACTIVE` → `SKIP`):** Blocks retraining when fewer than `cooldown_batches` (default: `3`) full batches have elapsed since the previous retraining execution.
2. **Persistence Filter (`TRANSIENT_DEGRADATION_WATCHLIST` → `WAIT`):** Requires at least `min_consecutive_degraded` (default: `2`) consecutive degraded batches; single-batch accuracy dips are held as transient blips, and healthy batches reset the streak to `0`.
3. **Minimum Labeled Sample Volume (`INSUFFICIENT_LABELED_VOLUME` → `WAIT`):** Tracks cumulative new ground-truth labels via `src/data_engine/batch_generator.py` and requires at least `min_labeled_samples` (default: `500`).
4. **Optional Proxy Cost Ceiling (`COST_BENEFIT_UNJUSTIFIED` → `SKIP`):** Skips retraining if an explicit `max_retrain_cost_usd` cap is configured and the projected proxy cost exceeds it.

**Historical Batch Outcome (Cost-Aware Mode):**
- **Batch 1** ($\Delta F_1 = +0.1930$, persistence `1/2`, 8,325 labeled samples) → `WAIT` (`TRANSIENT_DEGRADATION_WATCHLIST`)
- **Batch 2** ($\Delta F_1 = +0.1690$, persistence `2/2`, 16,650 cumulative labeled samples) → `APPROVE_RETRAINING` (`SILENT_CONCEPT_DRIFT`, projected proxy `$0.000035`)

### C. Cost-Aware API & Dashboard Ledger
- `GET /api/cost/ledger` returns approved vs. avoided retraining counts, estimated proxy dollars approved/avoided, current persistence/cooldown/sample-volume state, and the calibrated scaling model.
- `POST /api/batches/{batch_id}/predict` supports optional `cost_aware`, `min_consecutive_degraded`, `cooldown_batches`, `min_labeled_samples`, and `max_retrain_cost_usd` query parameters with full cache-aware re-evaluation and downstream state cascading without re-scoring.
- Calling `POST /api/batches/{batch_id}/predict` without Iteration 6 query parameters preserves Iteration 5 stateless backward compatibility while attaching `cost_estimate` and `cost_ledger` metadata.

---

## 7. Setup, Execution, and Verification Commands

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
> [!NOTE]
> **Test Inventory & Execution Accounting:** The test suite defines **263 static test functions** across 12 test modules. Through pytest parametrization, these expand to **307 collected test cases**, all of which passed in the full verification run (`307 passed in 31.14s`).

```bash
# Run complete test suite (307 collected test cases)
python -m pytest -v

# Run focused Iteration 6 cost-aware, policy, and API tests
python -m pytest tests/test_pricing_proxy.py tests/test_policy_gate.py tests/test_batch_generator.py tests/test_api.py -v
```

### Running Backend API
```bash
# Start FastAPI backend on port 8000
uvicorn src.api.main:app --reload --port 8000
```
Key Endpoints:
- `GET  /api/health` — Service readiness check
- `GET  /api/model/status` — Persisted champion model status on disk
- `GET  /api/batches/summary` — Chronological partitions, baseline F1, processed telemetry, and Iteration 6 `cost_ledger`
- `GET  /api/cost/ledger` — Cumulative cost-aware governance ledger, stateful guard counters, and AWS `c5.xlarge` proxy assumptions
- `POST /api/batches/{batch_id}/predict` — Scores batch, computes PSI & KS drift, evaluates performance, runs retraining policy gate, and computes proxy cost (supports Iteration 5 threshold params and Iteration 6 `cost_aware`, `min_consecutive_degraded`, `cooldown_batches`, `min_labeled_samples`, `max_retrain_cost_usd`)
- `POST /api/batches/reset` — Atomically clears prediction, drift, performance, policy, and Iteration 6 cost ledger caches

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

## 8. Current Implementation Status & Governance

### Completed Capabilities
- [x] Strict chronological data validator and batch slicer with zero future-data leakage and cumulative labeled sample tracking (`sample_freshretail_50k.csv`).
- [x] Persisted champion baseline model (`models_store/model_v1.joblib`, SHA-256: `00ba70eca887144f1e8d862d10b5c1d27dbaf836ae19c71bf8eaae1605e8963a`).
- [x] Reference-locked Population Stability Index (PSI) drift engine with epsilon smoothing and categorical exclusions.
- [x] Continuous Kolmogorov–Smirnov (KS) two-sample test reporting statistic $D$ and asymptotic $p$-value.
- [x] Supervised model performance monitoring engine tracking $F_1$, Precision, Recall, stockout rate, and signed $\Delta F_1$.
- [x] Graceful degradation on unlabeled batches with strict JSON serialization (zero `NaN` or `Infinity`).
- [x] Deterministic tri-state retraining policy gate (`src/cost_engine/policy_gate.py`) with Iteration 6 stateful persistence, cooldown, minimum labeled volume, and optional cost-cap guardrails.
- [x] Cloud compute pricing proxy & empirically fitted $O(N \log_2 N)$ runtime scaling estimator (`src/cost_engine/pricing_proxy.py`, AWS `c5.xlarge` `$0.170/hr` proxy).
- [x] Safe isolated candidate model training (`src/model_engine/trainer.py::train_candidate_model`) with champion overwrite protection and atomic staging.
- [x] Atomic FastAPI cache orchestration with threshold and Iteration 6 cost-aware overrides, cached state cascading, and `GET /api/cost/ledger`.
- [x] Neumorphic React BatchSimulation dashboard with multi-signal telemetry matrix, retraining policy decision cards, and interactive Cost-Aware Compute Ledger.
- [x] Automated test suite verified: 307 collected pytest cases passed in full execution (across 263 static test functions in 12 test modules).

### Current Limitations
- **Candidate Quality Gate & Model Registry:** Automated candidate-versus-champion quality gate validation (`quality_gate.py`) is scheduled for **Iteration 7**, while the persistent model registry (`models_store/registry.json`) and instant rollback recovery (`registry.py`) are scheduled for **Iteration 8**, in accordance with `WORK_BREAKDOWN_AND_EXPERIMENT_GUIDE.md`.
- **Advisory Retraining & Recovery Hypothesis:** Retraining policy approval certifies empirical justification under monitored signals, and expected $F_1$ recovery is reported strictly as an upper-bound hypothesis rather than a guaranteed post-retraining gain.
- **Estimated Cloud Proxy:** Monetary compute costs are estimated proxies derived from local runtime and reference hourly rate assumptions, not actual cloud provider bills.
- **Client-Side Visual Verification:** Automated checks cover linting and production bundle compilation; live visual inspection requires manual user browser testing.
