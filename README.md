# Customer Targeting Intelligence Platform

## 1. Executive Summary

This repository implements an end-to-end **decision-driven ML system** for retail banking campaign targeting: it estimates **personal loan acceptance probability**, selects **operating thresholds** on a validation set under explicit **cost assumptions**, applies a **three-tier contact policy**, and quantifies **economic outcomes** against simple baselines. The design prioritizes **reproducibility** (YAML config, fixed splits), **metric correctness** (ROC-AUC from `predict_proba`, never from hard labels), and a **thin production API** (FastAPI) for scoring and decisions.

## 2. Problem

A bank runs outbound marketing for personal loans. Contacts are costly (email vs high-touch call), while missed high-intent customers forgo revenue. The core question is not only “who accepts?” but **which action** to take for each customer and **whether targeting beats naive baselines** at comparable or lower cost.

## 3. System Architecture

| Layer | Role |
|--------|------|
| `configs/` | Single source of truth: paths, schema, model params, threshold grid, economics |
| `pipeline/` | Load CSV, strict schema validation, feature matrix, stratified 60/20/20 split |
| `models/` | sklearn **Pipeline** (column scaling + classifier); LR baseline, RF primary; `class_weight` balanced |
| `evaluation/` | Metrics, **targeting** (top‑k, P@k, R@k, threshold vs volume comparison), **interpretability**, batched inference |
| `decision_engine/` | Tiered policy, **budget‑constrained** threshold search, campaign simulation, business KPIs vs baselines |
| `api/` | `POST /predict`, `POST /predict_batch`, `POST /decide`, `POST /simulate_campaign` |
| `run.py` | One command trains, optimizes, evaluates, writes artifacts |
| `outputs/` | `predictions.csv`, `decisions.csv`, `metrics.json`, `business_summary.json`, `feature_importance.json`, `model.joblib` |

Data never leak into preprocessing fits: estimators are **fit only on training** data inside each fold of the modeling pipeline after split.

## 4. Data

- **Source file** (config-driven path): `data/raw/loan_acceptance.csv` — tabular customer attributes and binary **Personal Loan** acceptance.
- **Dropped fields**: `ID`, `Experience`, `ZIP Code` (identifiers / high-cardinality noise per schema config).
- **Target**: `Personal Loan` (0/1).
- Rows with missing target or feature values are removed after schema checks.

## 5. Modeling

- **Algorithms**: Logistic Regression (baseline), Random Forest (primary), both with `class_weight='balanced'`.
- **Preprocessing**: `StandardScaler` on configured numeric columns; remaining features passthrough.
- **Selection**: Validation **ROC-AUC** (primary), tie-break validation **F1** on the positive class; both computed from **predicted probabilities** where applicable.
- **Artifact**: Fitted **Pipeline** plus optimal thresholds saved to `outputs/model.joblib` for the API.

## 6. Decision Intelligence

**Policy** (thresholds `t1 < t2` on acceptance probability `p`):

- `p < t1` → `no_action`
- `t1 ≤ p < t2` → `marketing_email`
- `p ≥ t2` → `high_priority_call`

**Threshold optimization** (validation set): grid search over `threshold_search` in config, minimizing **expected misallocation cost**:

- Contacting non-converters incurs **channel-specific** contact cost (email vs call).
- True converters receiving `no_action` incur **forgone-opportunity** cost (`cost_false_negative`).

**Budget constraint** (`targeting_budget` in config): when enabled, the operating `(t1, t2)` is chosen among grid points whose **validation contact count** (rows with `p ≥ t1`) is at most `max_contact_fraction × |validation|`. If no grid point fits, the run falls back to the **minimum-contact** pair on the grid and records `budget_relaxation_note` in `metrics.json`.

**Targeting analytics** (`targeting_evaluation`): fixed **top 5% / 10% / 20%** volume policies are simulated alongside the **score-threshold tier** policy so you can compare **ranking-based volume caps** vs **absolute probability cutoffs** under the same cost model (`metrics.json` → `targeting`).

**Interpretability**: `outputs/feature_importance.json` holds **Random Forest** impurity-based importance and **Logistic Regression** coefficients (post–`ColumnTransformer` feature names) for both trained pipelines.

**Decision records**: `decisions.csv` includes `reason_code`, `reason`, and `threshold_comparison` (plus narrative `rationale`) so each row documents **why** the tier was chosen, not only **what** was chosen.

**Business metrics** (test or any cohort): targeting rate, conversions among contacted, total spend, revenue (conversions × `revenue_per_conversion`), net profit, ROI. Compared to:

- **Model tiered** policy
- **Random** contact at the **same targeting rate** as the model
- **No targeting**
- **Full email blast** (everyone gets email)

## 7. Business Impact

Impact is **scenario-based**, not claimed against live A/B tests. After `python run.py`, see **`outputs/business_summary.json`** for net profit and ROI of the model policy versus baselines on the **held-out test** split. Interpretation depends entirely on the **economic assumptions** in `configs/default.yaml` (costs and revenue are configurable, not hardcoded in Python).

## 8. How to Run

**Environment** (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

**Train, optimize, evaluate, export** (from repository root):

```bash
python run.py
```

**Tests**:

```bash
python -m pytest tests/ -q
```

**API** (after `run.py` has produced `outputs/model.joblib`):

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Example (single score):

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"features\": {\"Age\": 45, \"Income\": 80, \"Family\": 3, \"CCAvg\": 2.0, \"Education\": 2, \"Mortgage\": 0, \"Securities Account\": 0, \"CD Account\": 0, \"Online\": 1, \"CreditCard\": 0}}"
```

Campaign simulation (expected profit from scores; optional `actual_outcomes` for realized KPIs):

```bash
curl -X POST http://127.0.0.1:8000/simulate_campaign -H "Content-Type: application/json" -d "{\"budget\": 50, \"strategy\": \"top_k\", \"rows\": [{\"Age\": 45, \"Income\": 120, \"Family\": 3, \"CCAvg\": 3.0, \"Education\": 2, \"Mortgage\": 0, \"Securities Account\": 0, \"CD Account\": 0, \"Online\": 1, \"CreditCard\": 0}]}"
```

## 9. Limitations

- **Static CSV** study, not a live data feed or streaming pipeline.
- **Economics are assumptions**; real campaigns need calibrated costs, channel lift, compliance, and experimentation.
- **Threshold grid** is exhaustive but coarse; production systems often add monotonic constraints, calibration, and continuous optimization.
- **No individual fairness** or regulatory compliance checks are implemented.
- **API** is a minimal synchronous service (no auth, rate limits, or model registry).

## 10. Why this is not a toy model

- **Classifier vs decision system**: The product is not a single AUC number. It couples **probability estimates**, **explicit policy tiers** (no action / email / call), **optional contact budgets**, **top‑k volume strategies**, and **economic simulation** (expected profit when labels are unknown; realized profit when optional labels are supplied).
- **Cost-sensitive behavior**: Thresholds are tuned on validation data under **stated cost asymmetry** (wasted contacts vs missed conversions), not only ranking accuracy.
- **Targeting strategies**: The same scores support **score cutoffs** and **fixed portfolio sizes** (top 5/10/20%), reflecting how marketing teams often work under **capacity or spend caps**.
- **Explainability**: Random Forest and logistic models both expose **drivers** in transformed feature space; API decisions return **reason codes** aligned to tier semantics.
- **Honesty about this dataset**: The public **bank personal loan** table is **highly separable** for off-the-shelf models; holdout metrics can look **optimistic** and **do not** represent production credit or marketing performance. **Real-world deployment** requires **temporal validation**, **policy simulation on fresh data**, **calibrated costs**, and **controlled experiments** before any operational use.

### Dataset realism (read this before citing metrics)

- **High separability** → reported ROC-AUC / precision@k can be **inflated** relative to messier production distributions.
- **Static snapshot** → no drift, no feedback loops, no compliance or channel constraints modeled here.
- **Results are scenario outputs** under `configs/default.yaml`; they are **not** evidence of live business impact.

---

**Before vs after:** The prior state was notebook-centric coursework on the same dataset. The current state is a **config-driven**, **tested**, **scriptable** pipeline with **decision logic**, **business baselines**, **budget-aware threshold search**, **targeting comparisons**, **interpretability exports**, and an **API** (including **campaign simulation**), with **no notebooks** and **no Colab-specific code**.
