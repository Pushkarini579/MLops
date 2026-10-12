# SmartRetrain — Incremental Development, Work Allocation & Experimental Protocol Guide

**Project Title:** SmartRetrain — Cost-Aware Retraining Pipeline for Retail Stockout Prediction  
**Working Model:** Two human contributors (Person A & Person B) collaborating via a single shared AI coding agent  
**Document Purpose:** Master blueprint defining the iteration-by-iteration work allocation, file ownership, notebook experimental protocol, automated test suites, deliverables, and rules for producing defensible numerical results.  
**Scientific Rule:** All numerical thresholds (e.g., PSI, F1 decay, recall safety floor) are **starting hypotheses** until empirically validated on real data; they must not be presented as universal truths without evidence.

---

## 1. Project Objective & Core Philosophy

SmartRetrain is a reproducible Machine Learning Operations (MLOps) prototype demonstrating how a retail stockout prediction model can be monitored over time and retrained **only when evidence and an explicit, cost-aware policy justify it**.

### The 9-Stage Progressive Lifecycle
1. Validate dataset integrity and train an initial baseline champion model.
2. Process later chronological data as sequential batches.
3. Monitor data drift (features) and model performance (when labels are available).
4. Make an explainable, auditable retraining decision (Skip, Wait/Watchlist, or Retrain).
5. Estimate compute cost and weigh it against expected quality recovery.
6. Train and evaluate a candidate model on updated data.
7. Enforce a strict quality gate: promote a candidate only if it beats the champion by an agreed margin; reject it otherwise.
8. Maintain a model version registry and verify rollback recovery after a failed health check.
9. Present the complete workflow, telemetry, and economic ledger in an interactive Streamlit dashboard.

> **Core Development Principle:** Every iteration must leave the project in a **runnable, testable state**. Add the smallest useful version of a capability first, test it, demonstrate it, and only then extend it in a later iteration. Never implement every conceivable feature at once.

---

## 2. Working Arrangement: Two People & One Shared Coding Agent

There are **two human contributors, not two separate agents**. Both team members use the same coding assistant to help with implementation, unit testing, debugging, and notebook experiments. The agent is a tool—it is **not** an independent project owner or the final authority on decisions.

### 2.1 The Two Primary Roles

```
 ┌────────────────────────────────────────────────────────┐   ┌────────────────────────────────────────────────────────┐
 │                       PERSON A                         │   │                       PERSON B                         │
 │             Data, ML & Experiment Lead                 │   │         Application, Cost & Verification Lead          │
 │                                                        │   │                                                        │
 │ • Owns: src/data_engine/*, src/model_engine/*,         │   │ • Owns: src/monitoring/*, src/cost_engine/*, app.py,   │
 │   and experiments.ipynb                                │   │   and integration tests                                │
 │ • Focus: Data sanitization, temporal ordering, batch   │   │ • Focus: Statistical drift detectors, runtime/RAM      │
 │   generation, Random Forest training, quality gates,   │   │   profilers, pricing proxies, policy gate, and UI      │
 │   and evidence generation                              │   │ • Viva Focus: PSI/KS statistical math, economic rules, │
 │ • Viva Focus: Data leakage prevention, class imbalance │   │   compute cost proxies, and end-to-end integration     │
 │   handling, tree models, and candidate validation      │   │                                                        │
 └────────────────────────────────────────────────────────┘   └────────────────────────────────────────────────────────┘
```

### 2.2 Shared Ownership & Agent Collaboration Rules
1. **Agree Before Prompting**: Agree on a feature's expected input, output, and behavior before asking the agent to write code.
2. **Bounded Tasks Only**: Give the agent one strictly bounded task at a time (files touched, specific behavior, constraints, and tests). Do not ask it to "build the whole project."
3. **Inspect Before Editing**: The agent must inspect existing files before editing; it must never rewrite or discard existing working modules.
4. **Review All Diffs**: Review diffs before accepting code. Do not blindly accept large blocks of generated code.
5. **No Hallucinated Results**: The agent must clearly distinguish between **measured results**, **assumptions**, **cost estimates**, and **illustrative examples**. It must never invent test passes or benchmark numbers.
6. **If a Test Cannot Be Run, Say So**: The agent must never claim an automated test passed simply by reading the code without executing it in the terminal.
7. **Joint Approval**: Person A and Person B must both approve changes to data splits, drift thresholds, retraining policies, and candidate promotion criteria.

---

## 3. Repository Architecture & File Ownership

Files are added **incrementally** as each iteration requires them. Do not create empty skeleton files just to match a diagram.

```text
smart-retrain/
├── data/
│   ├── raw/                      # Original, untouched CSV files (e.g. FreshRetailNet-50K sample)
│   └── processed/                # Validated data and documented temporal splits
├── models_store/                 # Serialized model artifacts (model_v1.joblib) & registry.json
├── experiments.ipynb             # Controlled experimental sandbox (used in Iterations 3–7)
├── src/
│   ├── data_engine/
│   │   ├── validator.py          # [Person A] Schema, required columns, null & range checks
│   │   ├── temporal.py           # [Person A] Date parsing, monotonicity & leakage checks
│   │   └── batch_generator.py    # [Person A] Slices remaining data into sequential batches
│   ├── monitoring/
│   │   ├── drift_detector.py     # [Person B / A in Exp] PSI & KS statistical calculators
│   │   └── performance.py        # [Person A / B in UI] Supervised F1, Precision, Recall tracking
│   ├── cost_engine/
│   │   ├── profiler.py           # [Person B] Wall-clock timer (perf_counter) & RAM (psutil)
│   │   ├── pricing_proxy.py      # [Person B] Cloud dollar cost proxy model ($0.17/hr)
│   │   └── policy_gate.py        # [Person B] Explainable skip/wait/retrain decision logic
│   ├── model_engine/
│   │   ├── trainer.py            # [Person A] Model training, hyperparameters & joblib persistence
│   │   ├── quality_gate.py       # [Person A] Candidate vs Champion validation checks
│   │   └── registry.py           # [Person B / A] Model version metadata & instant rollback
│   └── simulation/
│       └── scenario_manager.py   # [Person A / B] Injects Stable, Gradual Drift, or Abrupt Shock data
├── tests/
│   ├── test_validator.py         # Unit tests for schema & data sanitization
│   ├── test_temporal.py          # Unit tests for chronological order & time leaks
│   ├── test_batch_generator.py   # Unit tests for batch slicing & row counts
│   ├── test_drift_detector.py    # Statistical tests for PSI & KS calculations
│   ├── test_performance.py       # Unit tests for supervised metrics & edge cases
│   ├── test_policy_gate.py       # Tests for all branches of the decision matrix
│   ├── test_trainer.py           # Tests for model training & parameter reproducibility
│   ├── test_quality_gate.py      # Tests for candidate acceptance/rejection boundaries
│   └── test_registry.py          # Tests for version switching & rollback recovery
├── app.py                        # [Person B] Streamlit web dashboard & workflow orchestrator
├── requirements.txt              # Pinned project dependencies
└── README.md                     # Setup, architecture, experimental method & results
```

> [!NOTE]
> **Architectural Delivery Evolution (Streamlit Prototype vs. Decoupled Production Stack):**
> Early design drafts and initial iteration planning in this guide referenced a monolithic Streamlit application (`app.py`) for rapid interactive prototyping (preserved in the repository alongside `tests/test_app.py` for historical continuity). During development, production application delivery evolved into a decoupled, production-grade architecture comprising a FastAPI REST service (`src/api/main.py`) with atomic telemetry cache orchestration and a modern React 19 + Vite dashboard (`frontend/`). All monitoring, batch simulation, and retraining policy capabilities are fully implemented, verified, and exposed via the production REST API and React interface.

---

## 4. The Notebook: Why, When & How to Use It (`experiments.ipynb`)

### 4.1 Purpose
`experiments.ipynb` is an **empirical development tool**, not a presentation artifact. It answers questions that cannot be settled by guessing (e.g. *"Does PSI detect our simulated rainfall spike?"* or *"What runtime scaling constant applies to our Random Forest?"*). 

**Rule:** The notebook must not become a duplicate implementation of the application. Production code lives strictly in `src/`. The notebook calls those modules or runs isolated prototypes before production code is finalized.

### 4.2 Lifecycle of the Notebook
* **Iterations 1–2 (Optional)**: Explore data columns, missingness, and verify temporal boundaries. Do not delay the MVP to build complex notebooks.
* **Iteration 3 (Recommended)**: Test basic PSI behavior on stable reference data vs. artificially shifted data.
* **Iteration 4 (Recommended)**: Compare PSI and KS-test statistics; inspect cases of Virtual Drift (high drift, stable F1).
* **Iterations 5–6 (Recommended)**: Simulate decision rules across historical batches; calibrate runtime scaling ($O(N \log N)$) and pricing assumptions.
* **Iteration 7 (Recommended)**: Benchmark Champion vs. Candidate models on chronological validation splits to tune acceptance gates.
* **Iterations 8–9 (Usually Unnecessary)**: Focus shifts to software integration, unit testing, and dashboard polish.

### 4.3 Standard Notebook Protocol (Person A Leads, Person B Reviews)
For every experiment cell in `experiments.ipynb`:
1. **Question**: What engineering decision will this inform?
2. **Hypothesis**: What numerical result is expected, and why?
3. **Data**: Exact sample size, date range, and split boundaries.
4. **Method**: Detector/model, random seed, and shift transformation used.
5. **Results**: Measured values (actual numbers, not placeholders).
6. **Decision**: What threshold is recommended for production in `src/`?
7. **Review**: Person B reviews the evidence before the threshold is committed to production.

---

## 5. Iteration-by-Iteration Implementation Plan

---

### Iteration 1 — Minimal Baseline MVP (Smallest Working Prototype)

#### Goal
Prove that the dataset can be loaded, cleaned, and that a baseline classifier can be trained and evaluated.

#### Features Added
1. Load one CSV dataset and validate minimum required inputs.
2. Train one Random Forest baseline model and display basic evaluation metrics.
3. Record baseline training duration and serialize `model_v1.joblib`.

#### Work Allocation
* **Person A (Data & ML)**:
  * Inspect the dataset: identify target column, feature types, date column, null rates, and class balance (~5–10% stockouts).
  * Write `src/data_engine/validator.py`: validate schema, target values in `{0, 1}`, and handle missing values.
  * Write `src/model_engine/trainer.py`: fit `RandomForestClassifier(class_weight='balanced')`, evaluate F1, Precision, and Recall on reference split, and save `models_store/model_v1.joblib`.
* **Person B (Cost, UI & Tests)**:
  * Create initial repository structure and clean `requirements.txt`.
  * Write `src/cost_engine/profiler.py`: wrap training with `time.perf_counter()` to measure exact wall-clock seconds and `psutil` for peak RAM.
  * Build minimal `app.py`: file uploader, "Train Baseline" button, and metric display cards.
  * Write `tests/test_validator.py` and `tests/test_trainer.py`.
* **Coding Agent Tasks**: Implement scoped functions in `validator.py`, `trainer.py`, `profiler.py`, and test files. Must not invent fake datasets or claim tests passed without terminal execution.

#### Automated Tests & Checks
* Valid CSV is accepted; missing columns or non-binary targets raise informative errors.
* Baseline training produces valid metric dictionary ($F_1, \text{Precision}, \text{Recall}$) and non-empty `.joblib` file.
* Model execution is deterministic under fixed random seed (`random_state=42`).

#### Deliverable & Demo
User uploads CSV, clicks Train, views measured F1 score, Recall, and training runtime in seconds on Streamlit. `model_v1.joblib` exists on disk.

---

### Iteration 2 — Basic Chronological Batch Flow

#### Goal
Transition from a static one-time dataset run to a simulated stream of incoming chronological data.

#### Features Added
1. Chronological splitting of later data into sequential batches (e.g. weekly or bi-weekly).
2. Deployed Model v1 predicts on each incoming batch without retraining.

#### Work Allocation
* **Person A (Data & ML)**:
  * Write `src/data_engine/temporal.py`: verify timestamps are strictly sorted without future lookahead leaks.
  * Write `src/data_engine/batch_generator.py`: split data into an initial reference window (e.g. Days 1–60) and sequential batches (e.g. Batch 1 = Days 61–75, Batch 2 = Days 76–90).
* **Person B (Cost, UI & Tests)**:
  * Integrate batch generator into `app.py`: add *"Process Next Batch"* button and batch index tracker (`Batch k of N`).
  * Display batch metadata (date range, row count) and active Model v1's predictions table.
  * Write `tests/test_temporal.py` and `tests/test_batch_generator.py`.
* **Coding Agent Tasks**: Implement chronological slice generators and session state management in Streamlit. Must not random-shuffle time-series rows.

#### Automated Tests & Checks
* Assert `max(reference_timestamp) < min(batch_1_timestamp)` (strict temporal isolation).
* Row conservation check: sum of batch rows + reference rows equals total dataset rows.
* Calling predict on sequential batches uses the same `model_v1` instance without retraining.

#### Deliverable & Demo
Clicking *"Process Next Batch"* steps through Batch 1, Batch 2, and Batch 3, generating predictions on Streamlit without memory leaks or state resets.

---

### Iteration 3 — First Simple Drift Detector (PSI on Features)

#### Goal
Add the smallest functional statistical data-drift signal comparing incoming features to reference distributions.

#### Features Added
1. Population Stability Index (PSI) calculation on top numeric features.
2. Real-time drift status display: `🟢 Stable` vs. `🔴 Drift Detected`.

#### Work Allocation
* **Person A (Data & ML)**:
  * In `experiments.ipynb`: test PSI behavior on a stable control slice vs. an artificially shifted slice (e.g. +30% precipitation or promo shift).
  * Compute and lock reference quantile edges (10 decile bins) on baseline training data in `src/data_engine/batch_generator.py`.
* **Person B (Cost, UI & Tests)**:
  * Write `src/monitoring/drift_detector.py`: implement vectorized PSI calculation:
    $$\text{PSI} = \sum_{i=1}^{10} \left( \text{Actual}_i - \text{Expected}_i \right) \times \ln\left(\frac{\text{Actual}_i + \epsilon}{\text{Expected}_i + \epsilon}\right)$$
  * Update `app.py`: render PSI value and colored status badge.
  * Write `tests/test_drift_detector.py`.
* **Coding Agent Tasks**: Implement PSI math with numerical stability guards ($\epsilon = 10^{-4}$ to prevent division by zero). Must not claim universal validity of the 0.25 threshold without notebook proof.

#### Automated Tests & Checks
* PSI of reference data compared against itself returns $\approx 0.00$.
* Deliberate distribution shift in a feature increases its PSI above 0.25.
* Edge cases (zero counts, constant features) do not throw runtime exceptions.

#### Deliverable & Demo
Processing a stable batch displays `🟢 Normal (PSI: 0.04)`. Processing a shifted batch displays `🔴 Drift Detected (PSI: 0.31)`.

---

### Iteration 4 — Advanced Monitoring (KS-Test & F1 Decay Tracking)

#### Goal
Upgrade monitoring to multi-signal observability: identify *which* features drifted using KS-tests, and track supervised $F_1$/Recall metrics when ground-truth labels are available.

#### Features Added
1. Kolmogorov-Smirnov (KS) two-sample test reporting per-feature statistics and $p$-values.
2. Supervised metric tracking ($F_1$, Precision, Recall) per batch when labels exist.
3. Dual-track visualization (Features vs. Model Performance).

#### Work Allocation
* **Person A (Data & ML)**:
  * Write `src/monitoring/performance.py`: calculate batch $F_1$, Precision, and Recall when true labels exist; compute metric drop $\Delta F_1 = F_1^{\text{base}} - F_1^{\text{batch}}$.
  * In `experiments.ipynb`: analyze cases where PSI and KS disagree, and document **Virtual Drift** (high feature drift but $F_1 \ge 0.85$).
* **Person B (Cost, UI & Tests)**:
  * Update `src/monitoring/drift_detector.py`: integrate `scipy.stats.ks_2samp` across top features.
  * Update `app.py`: dual Plotly charts showing feature drift bars alongside the batch $F_1$ decay curve with a tolerance floor line ($0.78$).
  * Add UI state indicating whether ground-truth labels are available for the batch.
  * Write `tests/test_performance.py`.
* **Coding Agent Tasks**: Implement KS calculations and Plotly dynamic charts. Must not describe KS $p$-value as "model accuracy" or calculate metrics when labels are absent.

#### Automated Tests & Checks
* KS output includes statistic $D$ and $p$-value; low $p$-value flags drifted features.
* When labels are missing, metric calculation is bypassed cleanly without crashing.
* Zero-division in precision/recall is handled with `zero_division=0`.

#### Deliverable & Demo
Dashboard shows which features drifted (e.g. `precipitation: p=0.001`) and displays batch $F_1$. Explains why data drift does not automatically mean performance loss.

---

### Iteration 5 — Basic Retraining Policy Gate

#### Goal
Convert monitoring evidence into an explicit, explainable, and auditable decision: `SKIP`, `WAIT`, or `RETRAIN`.

#### Features Added
1. Rule-based policy evaluating the 4-way matrix (Data Drift $\times$ Accuracy Decay).
2. Retraining decision audit log explaining the exact justification string.

#### Work Allocation
* **Person A (Data & ML)**:
  * Refactor `src/model_engine/trainer.py` so model training can be called dynamically with new accumulated datasets.
  * In `experiments.ipynb`: simulate policy decisions across historical batches to verify that Virtual Drift cases are successfully skipped.
* **Person B (Cost, UI & Tests)**:
  * Write `src/cost_engine/policy_gate.py`: implement the decision matrix:
    - Drift False & Accuracy High &rarr; `SKIP (System Healthy)`
    - Drift True & Accuracy High &rarr; `SKIP (Virtual Drift — Compute Saved)`
    - Accuracy Low &rarr; `APPROVE_RETRAINING (Performance Degradation Confirmed)`
  * Update `app.py`: render the Decision Audit Log card showing the decision and explanation.
  * Write `tests/test_policy_gate.py`.
* **Coding Agent Tasks**: Implement deterministic branch logic and audit strings. Must not silently alter thresholds to force a specific demo outcome.

#### Automated Tests & Checks
* Every decision branch has a dedicated unit test.
* Conflicting signals follow documented precedence (performance decay takes priority over feature stability).
* Explanatory text exactly matches the triggered branch.

#### Deliverable & Demo
Stable batch &rarr; `SKIP (Healthy)`. Shifted batch with intact accuracy &rarr; `SKIP (Virtual Drift; compute saved)`. Degraded batch &rarr; `APPROVE_RETRAINING`.

---

### Iteration 6 — Cost-Aware Decision Engine & Compute Estimation

#### Goal
Prevent unnecessary retraining by introducing persistence, cooldowns, minimum data volumes, and transparent compute cost estimation.

#### Features Added
1. Persistence filter ($\ge 2$ consecutive degraded batches) and cooldown window (minimum 3 batches between retrains).
2. Runtime measurement and cloud dollar proxy model ($ \text{Time} \times \$0.17/\text{hr} $).
3. Economic cost-benefit evaluation before approving retraining.

#### Work Allocation
* **Person A (Data & ML)**:
  * Update `src/data_engine/batch_generator.py`: track cumulative new labeled samples; enforce minimum sample volume ($N \ge 500$) before retraining is eligible.
  * In `experiments.ipynb`: benchmark training time scaling across sample sizes ($1k, 5k, 10k, 20k$ rows) to fit runtime scaling constants.
* **Person B (Cost, UI & Tests)**:
  * Write `src/cost_engine/pricing_proxy.py`: convert wall-clock training seconds to estimated proxy cloud cost using AWS `c5.xlarge` rate ($0.170/hr):
    $$\text{Cost Proxy}(\$) = \frac{T_{\text{est}}}{3600} \times 0.170$$
  * Update `src/cost_engine/policy_gate.py`: incorporate persistence counter, cooldown check, and estimated compute cost trade-off.
  * Update `app.py`: render the "Cost-Aware Ledger" displaying estimated compute cost vs. expected accuracy recovery.
* **Coding Agent Tasks**: Implement persistence counters and cost formulas. Must not label local runtime as an actual cloud invoice; must clearly label it as an estimated proxy.

#### Automated Tests & Checks
* Cooldown rule blocks retraining attempts within the cooldown interval.
* Single-batch accuracy dip triggers `WATCHLIST` rather than immediate retraining.
* Cost calculations match analytical test values; missing parameters report "Estimate Unavailable."

#### Deliverable & Demo
A single-batch dip outputs `WATCHLIST: Transient blip ignored`. A persistent drop outside cooldown calculates projected cost ($0.0014) and outputs `RETRAINING JUSTIFIED`.

---

### Iteration 7 — Candidate Model Training & Quality Gate

#### Goal
When retraining is justified, train a Candidate Model on updated data and enforce a rigorous quality gate before allowing promotion. If the candidate fails, reject it and preserve Champion v1.

#### Features Added
1. Candidate Model training on accumulated historical plus recent batch data.
2. Dual-validation quality gate: Candidate must beat Champion by $\Delta F_1 \ge +0.03$ and maintain Recall safety floor ($\ge 0.75$).
3. Candidate rejection mechanism preserving current production model.

#### Work Allocation
* **Person A (Data & ML)**:
  * In `src/model_engine/trainer.py`: train Candidate Model v2 and serialize as `models_store/candidate_v2.joblib`.
  * Write `src/model_engine/quality_gate.py`: evaluate Candidate vs. Champion on a held-out validation split. Enforce improvement threshold and recall floor. Return `PROMOTED` or `REJECTED` with delta scores.
  * In `experiments.ipynb`: validate quality gate behavior on artificially corrupted vs. genuinely informative updated batches.
* **Person B (Cost, UI & Tests)**:
  * Update `app.py`: connect policy approval to candidate training; capture actual candidate runtime via `profiler.py`.
  * Build the "Candidate Evaluation Arena" in Streamlit comparing Champion v1 vs Candidate v2 metrics side-by-side with clear promotion/rejection cards.
  * Write `tests/test_quality_gate.py`.
* **Coding Agent Tasks**: Implement validation gate comparisons. Must not evaluate candidates on their own training data or promote candidates that fail safety floors.

#### Automated Tests & Checks
* Candidate training executes only when policy gate approves.
* If Candidate $F_1 \le \text{Champion } F_1 + 0.03$, candidate is rejected and Champion remains active.
* If Candidate Recall $< 0.75$, candidate is rejected regardless of $F_1$.

#### Deliverable & Demo
Retraining is triggered: Candidate v2 trains. If valid &rarr; `CANDIDATE PROMOTED`. If invalid &rarr; `CANDIDATE REJECTED; Champion v1 preserved`.

---

### Iteration 8 — Model Registry, Promotion & Instant Rollback

#### Goal
Implement safe model lifecycle management: track versions in a registry, manage the active-version pointer, and provide one-click rollback if an anomaly occurs post-deployment.

#### Features Added
1. Persistent model registry (`models_store/registry.json`) tracking lineage, metrics, and active champion status.
2. One-click / automated rollback to restore previous known-good model after a simulated post-deployment failure.

#### Work Allocation
* **Person A (Data & ML)**:
  * Write `src/model_engine/registry.py`: manage `registry.json`. Store version IDs, file paths, training timestamps, validation metrics, and active pointer.
  * Implement `rollback_model()`: atomically revert active champion pointer to prior version without deleting artifacts.
* **Person B (Cost, UI & Tests)**:
  * Update `app.py`: add Model Lineage table showing version history.
  * Implement the **"One-Click Rollback"** button on the UI.
  * Add post-deployment health check: if newly deployed model encounters critical degradation ($F_1 < 0.50$) on the subsequent batch, alert user and trigger rollback.
  * Write `tests/test_registry.py`.
* **Coding Agent Tasks**: Implement registry atomic updates and rollback logic. Must never delete prior model binaries during promotion.

#### Automated Tests & Checks
* Registry metadata is validated and persists across app restarts.
* Unvalidated candidates cannot be registered as champion.
* `rollback_model()` correctly updates active version pointer back to prior model artifact.

#### Deliverable & Demo
Promote Candidate v2. On the next batch, simulate a critical failure &rarr; click Rollback &rarr; UI instantly re-activates Champion v1 with full audit logging.

---

### Iteration 9 — Dashboard Polish, Economic Ledger & Final Evaluation

#### Goal
Unify all components into a cohesive, presentation-ready product with pre-configured demonstration scenarios and a cumulative economic savings ledger.

#### Features Added
1. Pre-packaged demonstration scenarios: **Stable**, **Gradual Drift**, and **Abrupt Shock**.
2. Cumulative Economic Ledger tracking total compute time spent, time saved, and proxy dollars saved by avoiding unnecessary retrains.
3. Clean user journey from upload to rollback.

#### Work Allocation
* **Person A (Data & ML)**:
  * Write `src/simulation/scenario_manager.py`: configure the 3 reproducible demonstration scenarios.
  * In `experiments.ipynb`: produce final evaluation summary figures comparing fixed-schedule retraining vs. SmartRetrain.
  * Draft the empirical results and methodology section of the project report.
* **Person B (Cost, UI & Tests)**:
  * Update `app.py`: add Scenario Selector dropdown in sidebar.
  * Build the **Cumulative Economic Savings Ledger**: render total compute seconds spent vs saved, and proxy USD saved.
  * Polish Streamlit layout, responsive charts, and typography.
  * Write `README.md` with setup instructions and execution commands.
  * Run end-to-end integration test suite.
* **Coding Agent Tasks**: Implement scenario generator, ledger aggregation, and README documentation. Must not claim the system works end-to-end without running the application.

#### Automated Tests & Checks
* Clean installation from `requirements.txt` runs the entire app without warnings or crashes.
* All unit and integration tests in `tests/` pass cleanly (`pytest`).
* Ledger calculations match recorded batch decisions.

#### Deliverable & Demo
The user selects a scenario (e.g. Gradual Drift), watches batches process, observes drift and cost decisions live, sees candidate validation, and inspects the cumulative dollars saved tally.

---

## 6. Numerical Results & Experimental Recording Protocol

The project must report **real numbers from actual runs**. Do not fill reports with invented numbers or target values in advance.

| Measurement Area | Exact Numerical Outputs to Record | Scientific Reporting Standard |
| :--- | :--- | :--- |
| **Dataset & Splits** | Row counts, feature counts, date boundaries, class imbalance ratio (~% stockouts). | Document exact raw CSV name, sample rows, and split indices. |
| **Baseline Model** | $F_1$, Precision, Recall, training runtime (seconds), peak RAM (MB). | State validation window, positive class definition, and random seed. |
| **Batch Processing** | Number of batches, rows per batch, average processing time (ms). | Specify batch frequency (e.g. 7 days / 500 rows). |
| **Drift Detection** | PSI values per feature, KS statistics $D$, and $p$-values. | Document shift transformations; do not claim universal detection accuracy from one test. |
| **Performance Tracking** | Per-batch $F_1$, Recall, Precision; identify batches with missing labels. | Clearly distinguish labeled batches from unlabeled/pending batches. |
| **Retraining Policy** | Counts of `SKIP`, `WATCHLIST`, and `RETRAIN` decisions across scenarios. | Report decisions on the documented scenario suite; do not overclaim real-world performance. |
| **Compute & Cost** | Actual training seconds, RAM, price rate assumption ($0.17/hr), dollar proxy. | Explicitly separate measured runtime from price rate assumptions. |
| **Candidate Quality Gate** | Champion vs Candidate metrics, absolute delta $\Delta F_1$, pass/fail decision. | Use identical validation split and identical metric definitions for both models. |
| **Model Registry & Rollback** | Deserialization latency (ms), rollback recovery time, state verification. | Report tested recovery behaviors and any untested failure modes. |
| **End-to-End System** | Total test pass count, total run duration, cumulative dollars saved. | State exact execution environment (OS, CPU, Python version). |

---

## 7. Definition of Done (DoD) for Every Iteration

An iteration is complete **only** when all of the following checks are satisfied:
1. The agreed small feature increment is fully implemented in the appropriate module under `src/`.
2. Relevant automated unit tests in `tests/` pass cleanly (`pytest`).
3. The feature is integrated into the application interface (production FastAPI backend and React dashboard, or exploratory `app.py` prototype) and runs without throwing errors.
4. A short live demo clearly demonstrates the added behavior.
5. Edge cases and exceptions (nulls, zero-divisions, missing files) are handled gracefully.
6. `README.md` or experiment notes are updated where applicable.
7. Results are 100% reproducible from a clean environment.
8. Person A and Person B both agree that the empirical evidence supports the claims made.

---

## 8. Startup Checklist: Beginning Iteration 1

To kick off **Iteration 1**:
1. **Person A & Agent**:
   - Place sample retail CSV into `data/raw/`.
   - Implement `src/data_engine/validator.py` (check columns, non-nulls, binary target).
   - Implement `src/model_engine/trainer.py` (Random Forest fit, metrics evaluation, save `model_v1.joblib`).
   - Run `tests/test_validator.py` and `tests/test_trainer.py`.
2. **Person B & Agent**:
   - Create clean virtual environment and write `requirements.txt`.
   - Implement `src/cost_engine/profiler.py` (runtime seconds & RAM measurement).
   - Implement initial `app.py` (file upload, Train button, and F1 / runtime metric cards).
   - Test Streamlit launch: `streamlit run app.py`.
3. **Both**: Verify that a model trains, metrics display, the `.joblib` artifact saves, and baseline numbers are recorded before moving to Iteration 2.
