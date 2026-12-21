# CausalShield – Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng: Tối Ưu Khuyến Mãi Và Cảnh Báo Sụt Giảm Cho Doanh Nghiệp SME (MVP Plan)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete end-to-end **CausalShield** Semifinals MVP (Mốc 1) — a 4-layer Data Science pipeline and 4-tab interactive Streamlit dashboard combining DuckDB out-of-core ETL, Conformal Early-Warning forecasting, debiased Causal Inference / CATE Uplift modeling (validated via Hillstrom RCT bias-recovery and DoWhy refutations), budget-constrained What-If profit optimization, and Fairness Audit.

**Architecture:** Offline Python pipeline (`src/causalshield/`) processes Dunnhumby's 8 relational tables (~39.4M rows including `causal_data`) out-of-core with DuckDB into compact Parquet panels, trains Layer 2 (`LightGBM` + Split Conformal + SHAP), Layer 3 (`DoWhy` Back-door DAG + `EconML` DML/CausalForest + 3 Refutations + DR Off-Policy Evaluation), and the Hillstrom RCT induced-bias benchmark, then serializes lightweight (<50 MB) UI artifacts into `artifacts/ui_cache/`. The Streamlit app (`app/streamlit_app.py`) reads only precomputed caches for sub-second interactive What-If simulation and filter-coupled rescue budgeting. *(Mốc 2 Finals upgrades — full Ablation Study, Promo Cannibalization, Fairness-Constrained Optimizer, and Pitch Deck polish — will be planned separately after Mốc 1 runs end-to-end.)*

**Tech Stack:** Python 3.12, DuckDB, Polars/Pandas, PyArrow, LightGBM, scikit-learn, SHAP, DoWhy, EconML, SciPy, Plotly, Streamlit, pytest.

**Spec:** `c:\Doanchuyennganh\test\docs\superpowers\specs\2026-12-22-it-got-talent-causal-sales-design.md`

## Global Constraints

- Project root is `c:\Doanchuyennganh\test\causalshield\` (isolated from `c:\Doanchuyennganh\test\superpowers\`) using a local Python 3.12 virtual environment `.venv\`.
- Truthful Dunnhumby framing everywhere (code, metrics, UI copy): use **Store Clusters / Top `STORE_ID`** and **Relative Weekly Seasonality (`WEEK_NO % 52`)** — never fabricate geographic regions or calendar holidays.
- Strict temporal hygiene: pre-treatment confounders $Z$ MUST use only records with `DAY < campaign_start_day` (zero post-treatment leakage); forecasting splits MUST be strictly chronological (train -> calibration -> test).
- Treatment $T$ on Dunnhumby MUST be **Intent-to-Treat (ITT)** from `campaign_table` (never `coupon_redempt`), and prior campaign exposure MUST be included in $Z$ to control overlapping campaigns.
- Handle 68% missing `hh_demographic` transparently: run Layer 3 (`CATE`) and Layer 4 (Profit Optimizer) on all 2,500 households with missing demographics encoded as `"Unknown"`; run Fairness Audit (`Disparate Impact >= 0.8`) strictly on the known-demographic panel (~801 households) and report exact missingness percentage.
- Precomputed UI cache under `artifacts/ui_cache/` MUST stay under **50 MB total** and Dashboard MUST perform zero live model training so it runs smoothly offline and on Streamlit Community Cloud (1 GB RAM).
- All unit and smoke tests MUST run deterministically without downloading the 2+ GB Dunnhumby dataset by using miniature schema-faithful fixtures in `tests/conftest.py`.

## Review Focus

- **Post-treatment leakage in confounders:** Transactions occurring on or after `campaign_start_day` must never enter pre-treatment RFM or display features $Z$ (pinned in Task 1: `test_etl_excludes_post_treatment_transactions_from_confounders`).
- **Extreme propensity scores / Positivity violation:** Subgroups with $e(z) \approx 0$ or $e(z) \approx 1$ must be trimmed/clipped so IPW and Doubly Robust estimators never produce `NaN`/`Inf` (pinned in Task 3: `test_causal_core_trims_extreme_propensity_scores_without_nan`).
- **Sudden demand drop vs. stable coverage in Conformal Early-Warning:** An abrupt 50% demand drop in the test window must trigger a decline alert while stable series maintain empirical coverage near $1 - \alpha$ (pinned in Task 2: `test_conformal_flags_sudden_drop_and_preserves_coverage`).
- **Zero-budget or all-negative CATE edge cases in Profit Optimizer:** When budget $B = 0$ or every customer has negative net marginal profit $\hat{\tau}(x_i) m_i - c_i \le 0$, the optimizer must target 0 households and return `0.0` spend without division-by-zero (pinned in Task 5: `test_optimizer_stops_at_negative_marginal_profit_and_zero_budget`).
- **Sparse demographic subgroups & missing UI cache:** Fairness Audit must flag insufficient subgroup support (`n < 5`) instead of dividing by zero, and the Streamlit app must render an actionable setup banner instead of crashing when `artifacts/ui_cache/` is missing (pinned in Task 5: `test_fairness_handles_sparse_demographic_subgroups_safely` and Task 7: `test_streamlit_renders_gracefully_when_cache_missing`).

---

## File Structure

- `causalshield/pyproject.toml`, `requirements.txt`, `.gitignore` — project metadata, pinned Python 3.12 dependencies, git ignores for `data/raw/`, `.venv/`, `artifacts/`.
- `src/causalshield/config.py` — central `ProjectConfig` dataclass holding paths, target campaign defaults, Conformal $\alpha = 0.10$, positivity trim `[0.05, 0.95]`, and default retail margin/cost assumptions.
- `src/causalshield/data_check.py` — schema & file presence validator for Dunnhumby (8 CSVs) and Hillstrom (1 CSV), plus automatic Hillstrom download helper.
- `src/causalshield/etl.py` — DuckDB out-of-core ETL converting 8 raw CSVs into `weekly_panel.parquet` (`WEEK_NO × STORE_CLUSTER × DEPARTMENT`) and `household_campaign_panel.parquet` (`household_key × pre-treatment Z × ITT T × post-treatment Y × store_cluster × top_department`).
- `src/causalshield/forecasting.py` — chronological train/cal/test LightGBM vs. Seasonal Naive forecaster, Split Conformal Prediction intervals, early-warning alert detector, and TreeSHAP root-cause attributions.
- `src/causalshield/causal_core.py` — `DoWhy` Back-door DAG specification, propensity overlap & SMD covariate balance diagnostics, `Naive`/`IPW`/`T-Learner`/`LinearDML`/`CausalForestDML` estimators, 4-quadrant segmentation, 3 Refutation tests, and Doubly Robust Off-Policy Evaluation (DR-Qini / DR-Profit).
- `src/causalshield/hillstrom_bench.py` — Hillstrom RCT ground-truth evaluator + controlled observational selection-bias injector proving ATE bias recovery and Qini/AUUC uplift superiority over RFM/Naive ML.
- `src/causalshield/optimizer.py` — Filter-coupled budget-constrained Profit Optimizer comparing CausalShield vs. RFM vs. Predictive ML vs. Random.
- `src/causalshield/fairness.py` — Disparate Impact Ratio auditor on the known-demographic panel with explicit missingness & sparse-group reporting.
- `src/causalshield/cache_builder.py` — serializes all pipeline results into compact (<50 MB) Parquet/JSON UI cache files with a `manifest.json` size & timestamp check.
- `scripts/fetch_datasets.py` — CLI to download Hillstrom automatically and download/verify Dunnhumby 8 CSVs.
- `scripts/run_pipeline.py` — one-command offline runner executing ETL -> Layer 2 -> Layer 3A -> Layer 3B -> Layer 4 -> UI cache.
- `app/streamlit_app.py` — 4-tab interactive Vietnamese/bilingual dashboard reading only `artifacts/ui_cache/`.
- `docs/defense_guide.md` — clear Vietnamese Q&A & formula guide helping the presenter defend every chart and causal assumption before judges.
- `tests/` — fast, schema-faithful unit & smoke test suite (`conftest.py` + 6 test modules).

---

### Task 1: Project Scaffolding, Dataset Validator & DuckDB Out-of-Core ETL (Layer 1)

**Files:**
- Create: `causalshield/pyproject.toml`
- Create: `causalshield/requirements.txt`
- Create: `causalshield/.gitignore`
- Create: `causalshield/src/causalshield/__init__.py`
- Create: `causalshield/src/causalshield/config.py`
- Create: `causalshield/src/causalshield/data_check.py`
- Create: `causalshield/src/causalshield/etl.py`
- Create: `causalshield/scripts/fetch_datasets.py`
- Create: `causalshield/tests/conftest.py`
- Create: `causalshield/tests/test_etl.py`

**Interfaces:**
- Consumes: Raw CSV files matching Dunnhumby 8-table schema (`transaction_data.csv`, `product.csv`, `hh_demographic.csv`, `campaign_table.csv`, `campaign_desc.csv`, `coupon.csv`, `coupon_redempt.csv`, `causal_data.csv`) and Hillstrom CSV schema (`recency`, `history_segment`, `history`, `mens`, `womens`, `zip_code`, `newbie`, `channel`, `segment`, `visit`, `conversion`, `spend`).
- Produces:
  - `ProjectConfig` in `causalshield.config` (`raw_dunnhumby_dir`, `raw_hillstrom_path`, `processed_dir`, `cache_dir`, `target_campaign: int = 18`, `conformal_alpha: float = 0.10`, `propensity_bounds: tuple[float, float] = (0.05, 0.95)`, `default_margin_rate: float = 0.30`, `default_campaign_cost: float = 5.0`).
  - `validate_dunnhumby_dir(raw_dir: Path) -> dict[str, int]` and `ensure_hillstrom_csv(dest: Path) -> Path` in `causalshield.data_check`.
  - `build_dunnhumby_panels(raw_dir: Path, out_dir: Path, target_campaign: int = 18, n_store_clusters: int = 5) -> dict[str, Path]` returning `{"weekly_panel": Path, "household_panel": Path, "etl_summary": Path}`.
    - `weekly_panel.parquet` columns: `week_no`, `week_of_year`, `store_cluster`, `department`, `sales_value`, `quantity`, `active_households`, `display_rate`, `mailer_rate`.
    - `household_panel.parquet` columns: `household_key`, `treated` (ITT binary from `campaign_table`), `outcome_sales` (post-treatment net spend), `outcome_retained` (binary repeat visit), `pre_recency_days`, `pre_frequency`, `pre_monetary`, `pre_avg_basket`, `pre_coupon_redemptions`, `pre_prior_campaigns`, `pre_display_exposure`, `pre_mailer_exposure`, `primary_store_cluster`, `primary_department`, `age_desc`, `income_desc`, `household_size_desc`, `has_demographics` (bool).

- [ ] **Step 1: Initialize git repo, Python 3.12 `.venv`, `pyproject.toml`, `requirements.txt`, `.gitignore`**

Initialize `c:\Doanchuyennganh\test\causalshield` with `git init`, create `.venv` via `python -m venv .venv`, write `pyproject.toml` (editable install `src` layout), `requirements.txt` (`duckdb`, `pandas`, `pyarrow`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `shap`, `dowhy`, `econml`, `plotly`, `streamlit`, `pytest`, `requests`), and `.gitignore` ignoring `.venv/`, `data/raw/`, `data/processed/`, `artifacts/`, `__pycache__/`. Install dependencies into `.venv`.

- [ ] **Step 2: Create miniature deterministic fixtures in `tests/conftest.py` and write failing tests in `tests/test_etl.py`**

```python
def test_validate_dunnhumby_dir_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="transaction_data.csv"):
        validate_dunnhumby_dir(tmp_path)

def test_etl_builds_weekly_and_household_panels(mini_dunnhumby_dir, tmp_path):
    out = build_dunnhumby_panels(mini_dunnhumby_dir, tmp_path, target_campaign=18, n_store_clusters=2)
    weekly = pd.read_parquet(out["weekly_panel"])
    hh = pd.read_parquet(out["household_panel"])
    assert {"week_no", "week_of_year", "store_cluster", "department", "sales_value", "display_rate"}.issubset(weekly.columns)
    assert {"household_key", "treated", "outcome_sales", "pre_monetary", "pre_prior_campaigns", "has_demographics"}.issubset(hh.columns)
    assert (hh.loc[~hh["has_demographics"], "age_desc"] == "Unknown").all()
    assert (hh.loc[~hh["has_demographics"], "income_desc"] == "Unknown").all()

def test_etl_excludes_post_treatment_transactions_from_confounders(mini_dunnhumby_dir, tmp_path):
    # Fixture gives household 1 a huge $9999 purchase strictly on DAY == campaign_start_day
    out = build_dunnhumby_panels(mini_dunnhumby_dir, tmp_path, target_campaign=18, n_store_clusters=2)
    hh = pd.read_parquet(out["household_panel"]).set_index("household_key")
    assert hh.loc[1, "pre_monetary"] < 500.0
    assert hh.loc[1, "outcome_sales"] >= 9999.0
```

- [ ] **Step 3: Run pytest to verify tests fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_etl.py -v`
Expected: FAIL with `ModuleNotFoundError` / `ImportError`.

- [ ] **Step 4: Implement `config.py`, `data_check.py`, `etl.py`, and `scripts/fetch_datasets.py`**

Use DuckDB SQL views over CSVs (`read_csv_auto`) so `causal_data.csv` (~36.8M rows) aggregates out-of-core without loading into pandas RAM. Derive `store_cluster` deterministically from pre-treatment store revenue quantiles (`CLUSTER_1`..`CLUSTER_K`), compute `week_of_year = ((week_no - 1) % 52) + 1`, derive ITT `treated` strictly from `campaign_table WHERE CAMPAIGN = target_campaign`, set `pre_prior_campaigns` from earlier `campaign_desc.START_DAY < target.START_DAY`, enforce `DAY < start_day` for all `pre_*` features and `start_day <= DAY <= end_day + 28` for `outcome_*`, and encode missing `hh_demographic` rows as `"Unknown"` with `has_demographics = False`. Write `scripts/fetch_datasets.py` to auto-download Hillstrom from its public MineThatData URL and validate/guide Dunnhumby placement.

- [ ] **Step 5: Run pytest to verify all ETL tests pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_etl.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml requirements.txt .gitignore src/ scripts/fetch_datasets.py tests/conftest.py tests/test_etl.py
git commit -m "feat: add project setup, dataset validation, and DuckDB out-of-core ETL"
```

---

### Task 2: Conformal Early-Warning Forecasting & SHAP Root-Cause Engine (Layer 2)

**Files:**
- Create: `causalshield/src/causalshield/forecasting.py`
- Create: `causalshield/tests/test_forecasting.py`

**Interfaces:**
- Consumes: `weekly_panel.parquet` produced by Task 1 (`week_no`, `week_of_year`, `store_cluster`, `department`, `sales_value`, `quantity`, `active_households`, `display_rate`, `mailer_rate`).
- Produces:
  - `run_conformal_early_warning(weekly_df: pd.DataFrame, alpha: float = 0.10, test_weeks: int = 12, cal_weeks: int = 12) -> dict[str, Any]` returning:
    - `"predictions"` (`pd.DataFrame`): columns `week_no`, `store_cluster`, `department`, `actual_sales`, `pred_sales`, `naive_sales`, `lower_bound`, `upper_bound`, `is_decline_alert`, `severity_score`.
    - `"metrics"` (`dict`): `lgbm_wape`, `lgbm_smape`, `naive_wape`, `naive_smape`, `empirical_coverage`, `target_coverage`, `false_alarm_rate`, `n_alerts`, `avg_lead_time_weeks`.
    - `"shap_drivers"` (`pd.DataFrame`): top SHAP feature attributions per `(store_cluster, department)` for alerted series (`store_cluster`, `department`, `feature`, `shap_value`, `direction`).

- [ ] **Step 1: Write failing tests in `tests/test_forecasting.py`**

```python
def test_conformal_flags_sudden_drop_and_preserves_coverage(synthetic_weekly_panel):
    # Fixture has 60 weeks across 4 (store_cluster, department) series;
    # series ('CLUSTER_1', 'GROCERY') drops 50% in the final 4 test weeks while others stay stable.
    res = run_conformal_early_warning(synthetic_weekly_panel, alpha=0.10, test_weeks=8, cal_weeks=10)
    preds = res["predictions"]
    dropped = preds[(preds["store_cluster"] == "CLUSTER_1") & (preds["department"] == "GROCERY")].tail(4)
    stable = preds[~((preds["store_cluster"] == "CLUSTER_1") & (preds["department"] == "GROCERY"))]
    assert dropped["is_decline_alert"].sum() >= 3
    assert 0.70 <= ((stable["actual_sales"] >= stable["lower_bound"]) & (stable["actual_sales"] <= stable["upper_bound"])).mean() <= 1.0
    assert res["metrics"]["lgbm_wape"] < res["metrics"]["naive_wape"]

def test_shap_drivers_returned_for_alerted_series(synthetic_weekly_panel):
    res = run_conformal_early_warning(synthetic_weekly_panel, alpha=0.10, test_weeks=8, cal_weeks=10)
    assert not res["shap_drivers"].empty
    assert {"store_cluster", "department", "feature", "shap_value"}.issubset(res["shap_drivers"].columns)
```

- [ ] **Step 2: Run pytest to verify tests fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_forecasting.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `run_conformal_early_warning(...)` in `src/causalshield/forecasting.py`**

Engineer strictly causal lagged features (`lag_1`, `lag_2`, `lag_4`, `rolling_mean_4`, `rolling_std_4`, cyclic `sin/cos` of `week_of_year`, `display_rate`, `mailer_rate`, `store_cluster`, `department`), split chronologically into `train` / `calibration` / `test`, train `LGBMRegressor`, compute Split Conformal nonconformity scores $|y - \hat{y}|$ on calibration set with finite-sample quantile $\lceil (n+1)(1-\alpha) \rceil / n$ normalized by series scale so heterogeneous departments get tight intervals, flag `is_decline_alert = actual_sales < lower_bound`, and compute `shap.TreeExplainer` attributions for alerted `(store_cluster, department)` rows.

- [ ] **Step 4: Run pytest to verify all forecasting tests pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_forecasting.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/causalshield/forecasting.py tests/test_forecasting.py
git commit -m "feat: add LightGBM Conformal early-warning forecasting and SHAP drivers"
```

---

### Task 3: Causal Inference Core — DoWhy DAG, Deconfounding, CATE/Uplift & Refutations (Layer 3A)

**Files:**
- Create: `causalshield/src/causalshield/causal_core.py`
- Create: `causalshield/tests/test_causal_core.py`

**Interfaces:**
- Consumes: `household_panel.parquet` produced by Task 1.
- Produces:
  - `CONFOUNDER_COLS: list[str]` in `causalshield.causal_core`.
  - `run_causal_analysis(hh_df: pd.DataFrame, propensity_bounds: tuple[float, float] = (0.05, 0.95), random_state: int = 42) -> dict[str, Any]` returning:
    - `"dag_spec"` (`dict`): nodes, directed edges, and DoWhy Back-door estimand string.
    - `"diagnostics"` (`dict`): `n_total`, `n_after_trim`, `propensity_treated`, `propensity_control`, `balance_table` (`pd.DataFrame` with `feature`, `smd_before`, `smd_after`), `max_smd_after`.
    - `"ate_comparison"` (`pd.DataFrame`): columns `method` (`Naive`, `IPW`, `T-Learner`, `LinearDML`, `CausalForestDML`), `ate`, `ci_lower`, `ci_upper`.
    - `"household_cate"` (`pd.DataFrame`): original household columns + `propensity_score`, `in_overlap`, `cate`, `cate_lower`, `cate_upper`, `baseline_spend_pred`, `uplift_segment` (`Persuadables`, `Sure Things`, `Lost Causes`, `Sleeping Dogs`).
    - `"refutations"` (`pd.DataFrame`): columns `test_name` (`Placebo Treatment`, `Random Common Cause`, `Data Subset`), `estimated_effect`, `new_effect`, `p_value`, `passed`.
    - `"dr_ope_summary"` (`dict`): Doubly Robust Off-Policy Qini & incremental profit comparison for `CausalShield` vs `RFM` vs `PredictiveML` vs `Random`.

- [ ] **Step 1: Write failing tests in `tests/test_causal_core.py`**

```python
def test_causal_core_recovers_positive_ate_and_passes_placebo_refutation(synthetic_confounded_hh_panel):
    # Fixture simulates known true CATE heterogeneity (+40 for high-recency persuadables, -15 for sleeping dogs)
    # with strong confounding (high pre_monetary households 3x more likely to be treated).
    res = run_causal_analysis(synthetic_confounded_hh_panel, random_state=42)
    ate_df = res["ate_comparison"].set_index("method")
    assert abs(ate_df.loc["LinearDML", "ate"] - ate_df.loc["Naive", "ate"]) > 1.0
    placebo = res["refutations"].set_index("test_name").loc["Placebo Treatment"]
    assert abs(placebo["new_effect"]) < abs(placebo["estimated_effect"]) * 0.5
    assert set(res["household_cate"]["uplift_segment"]).issubset({"Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"})

def test_causal_core_trims_extreme_propensity_scores_without_nan(synthetic_confounded_hh_panel):
    df = synthetic_confounded_hh_panel.copy()
    # Inject extreme outlier guaranteed to push propensity score near 1.0
    df.loc[df.index[:5], "pre_monetary"] = 1e6
    df.loc[df.index[:5], "treated"] = 1
    res = run_causal_analysis(df, propensity_bounds=(0.05, 0.95), random_state=42)
    assert not res["household_cate"]["cate"].isna().any()
    assert np.isfinite(res["ate_comparison"]["ate"]).all()
    assert res["diagnostics"]["n_after_trim"] < res["diagnostics"]["n_total"]
```

- [ ] **Step 2: Run pytest to verify tests fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_causal_core.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `run_causal_analysis(...)` in `src/causalshield/causal_core.py`**

Construct explicit DoWhy `CausalModel` graph (`Z -> T`, `Z -> Y`, `T -> Y`) and identify Back-door estimand; fit cross-fitted logistic/LGBM propensity model $e(z)$, mark `in_overlap` within `propensity_bounds`, clip propensities for IPW/DR stability, compute Standardized Mean Difference (SMD) before vs. after IPW weighting; fit `Naive`, `IPW`, `T-Learner`, `LinearDML`, and `CausalForestDML` (`econml.dml`) with `LGBMRegressor`/`LGBMClassifier` nuisance models; classify households into 4 quadrants using CATE and predicted control spend `baseline_spend_pred`; run 3 `DoWhy` refuters (`placebo_treatment_refuter`, `random_common_cause`, `data_subset_refuter`); compute Doubly Robust Off-Policy Evaluation scores $\psi_i = \hat{\mu}_1(x_i) - \hat{\mu}_0(x_i) + \frac{T_i (Y_i - \hat{\mu}_1(x_i))}{\hat{e}(x_i)} - \frac{(1-T_i)(Y_i - \hat{\mu}_0(x_i))}{1-\hat{e}(x_i)}$ to evaluate Qini/profit without circular observational bias.

- [ ] **Step 4: Run pytest to verify all causal core tests pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_causal_core.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/causalshield/causal_core.py tests/test_causal_core.py
git commit -m "feat: add DoWhy DAG, EconML CATE uplift core, refutations, and DR-OPE"
```

---

### Task 4: Hillstrom RCT Induced-Bias Recovery Benchmark (Layer 3B)

**Files:**
- Create: `causalshield/src/causalshield/hillstrom_bench.py`
- Create: `causalshield/tests/test_hillstrom_bench.py`

**Interfaces:**
- Consumes: Hillstrom CSV (`ensure_hillstrom_csv` output from Task 1) with columns `recency`, `history`, `mens`, `womens`, `zip_code`, `newbie`, `channel`, `segment`, `visit`, `conversion`, `spend`.
- Produces:
  - `run_hillstrom_bias_recovery(hillstrom_df: pd.DataFrame, treatment_arm: str = "Mens E-Mail", bias_strength: float = 2.0, random_state: int = 42) -> dict[str, Any]` returning:
    - `"ground_truth_ate"` (`float`): true RCT ATE on untouched test holdout.
    - `"ate_recovery"` (`pd.DataFrame`): columns `method` (`Naive Biased`, `IPW Debiased`, `LinearDML`, `CausalForestDML`), `estimated_ate`, `abs_error_vs_rct`, `bias_reduction_pct`.
    - `"uplift_curves"` (`pd.DataFrame`): decile-level true RCT cumulative incremental spend & Qini curve for `CausalShield`, `RFM`, `PredictiveML`, and `Random`.
    - `"summary_metrics"` (`dict`): `qini_causal`, `qini_rfm`, `qini_predictive`, `auuc_causal`, `uplift_at_20_causal`, `uplift_at_30_causal`.

- [ ] **Step 1: Write failing tests in `tests/test_hillstrom_bench.py`**

```python
def test_hillstrom_bias_recovery_reduces_naive_error(mini_hillstrom_df):
    res = run_hillstrom_bias_recovery(mini_hillstrom_df, treatment_arm="Mens E-Mail", bias_strength=2.5, random_state=42)
    rec = res["ate_recovery"].set_index("method")
    assert rec.loc["LinearDML", "abs_error_vs_rct"] < rec.loc["Naive Biased", "abs_error_vs_rct"]
    assert {"pct_targeted", "strategy", "cum_incremental_value"}.issubset(res["uplift_curves"].columns)
    assert "qini_causal" in res["summary_metrics"]
```

- [ ] **Step 2: Run pytest to verify test fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_hillstrom_bench.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `run_hillstrom_bias_recovery(...)` in `src/causalshield/hillstrom_bench.py`**

Filter to `segment.isin([treatment_arm, "No E-Mail"])`, create a stratified 50/50 split into `train_pool` and untouched `rct_holdout` (so all Qini/AUUC/ATE ground truths are measured cleanly on the genuine RCT holdout); on `train_pool`, inject realistic selection bias by keeping treated high-history customers with high probability and untreated high-history customers with lower probability (parameterized by `bias_strength`); fit `Naive Biased`, `IPW Debiased`, `LinearDML`, and `CausalForestDML` on the biased training set and score `rct_holdout` to compute exact RCT Qini curves and ATE bias recovery error.

- [ ] **Step 4: Run pytest to verify test passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_hillstrom_bench.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add src/causalshield/hillstrom_bench.py tests/test_hillstrom_bench.py
git commit -m "feat: add Hillstrom RCT induced-bias recovery benchmark"
```

---

### Task 5: Filter-Coupled Budget Profit Optimizer & Fairness Audit (Layer 4)

**Files:**
- Create: `causalshield/src/causalshield/optimizer.py`
- Create: `causalshield/src/causalshield/fairness.py`
- Create: `causalshield/tests/test_optimizer_fairness.py`

**Interfaces:**
- Consumes: `household_cate` DataFrame produced by Task 3 (`household_key`, `cate`, `baseline_spend_pred`, `pre_monetary`, `primary_store_cluster`, `primary_department`, `age_desc`, `income_desc`, `has_demographics`, `uplift_segment`).
- Produces:
  - `optimize_promotion_budget(hh_cate: pd.DataFrame, budget: float, margin_rate: float = 0.30, campaign_cost: float = 5.0, store_cluster: str | None = None, department: str | None = None) -> dict[str, Any]` in `causalshield.optimizer` returning:
    - `"comparison"` (`pd.DataFrame`): rows for `CausalShield`, `RFM`, `PredictiveML`, `Random` with columns `n_targeted`, `total_cost`, `expected_incremental_revenue`, `net_incremental_profit`, `roi_pct`, `savings_vs_rfm`.
    - `"selected_households"` (`pd.DataFrame`): households selected by `CausalShield` with `selected` (bool) and `expected_net_profit`.
    - `"curve"` (`pd.DataFrame`): profit trajectory across 0%..100% targeted share for plotting.
  - `run_fairness_audit(selected_df: pd.DataFrame, protected_cols: list[str] | None = None, min_group_size: int = 5) -> dict[str, Any]` in `causalshield.fairness` returning:
    - `"missing_demographics_pct"` (`float`), `"n_audited"` (`int`), `"n_total"` (`int`).
    - `"group_tables"` (`dict[str, pd.DataFrame]`): per protected attribute (`age_desc`, `income_desc`) with `group`, `n_households`, `selection_rate`, `disparate_impact_ratio`, `status` (`PASS`, `WARN`, `INSUFFICIENT_DATA`).
    - `"overall_pass"` (`bool`): `True` if every group with `n >= min_group_size` has `disparate_impact_ratio >= 0.80`.

- [ ] **Step 1: Write failing tests in `tests/test_optimizer_fairness.py`**

```python
def test_optimizer_beats_rfm_and_respects_filter_coupling(sample_hh_cate):
    res = optimize_promotion_budget(
        sample_hh_cate, budget=100.0, margin_rate=0.30, campaign_cost=5.0, store_cluster="CLUSTER_1"
    )
    comp = res["comparison"].set_index("strategy")
    assert comp.loc["CausalShield", "total_cost"] <= 100.0
    assert comp.loc["CausalShield", "net_incremental_profit"] > comp.loc["RFM", "net_incremental_profit"]
    assert (res["selected_households"]["primary_store_cluster"] == "CLUSTER_1").all()

def test_optimizer_stops_at_negative_marginal_profit_and_zero_budget(sample_hh_cate):
    res_zero = optimize_promotion_budget(sample_hh_cate, budget=0.0, margin_rate=0.30, campaign_cost=5.0)
    assert res_zero["comparison"].set_index("strategy").loc["CausalShield", "n_targeted"] == 0
    assert res_zero["comparison"].set_index("strategy").loc["CausalShield", "total_cost"] == 0.0

    neg = sample_hh_cate.copy()
    neg["cate"] = -10.0
    res_neg = optimize_promotion_budget(neg, budget=500.0, margin_rate=0.30, campaign_cost=5.0)
    assert res_neg["comparison"].set_index("strategy").loc["CausalShield", "n_targeted"] == 0

def test_fairness_handles_sparse_demographic_subgroups_safely(sample_hh_cate):
    df = sample_hh_cate.copy()
    df["selected"] = df["cate"] > 20.0
    audit = run_fairness_audit(df, protected_cols=["age_desc", "income_desc"], min_group_size=5)
    assert 0.0 <= audit["missing_demographics_pct"] <= 100.0
    age_tbl = audit["group_tables"]["age_desc"]
    assert "Unknown" not in set(age_tbl["group"])
    assert set(age_tbl["status"]).issubset({"PASS", "WARN", "INSUFFICIENT_DATA"})
```

- [ ] **Step 2: Run pytest to verify tests fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_optimizer_fairness.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `optimizer.py` and `fairness.py`**

In `optimizer.py`, filter by `store_cluster` / `department` if given, compute marginal net profit $v_i = \hat{\tau}(x_i) \cdot m - c$, and for `CausalShield` greedily select households with $v_i > 0$ in descending order of $v_i / c$ until budget $B$ is reached (never spending on negative-lift households); compare against `RFM` (sorted by `pre_monetary`), `PredictiveML` (sorted by `baseline_spend_pred`), and `Random` evaluated under the same $\hat{\tau}(x_i)$ profit model. In `fairness.py`, compute `missing_demographics_pct` across all rows, subset to `has_demographics == True`, flag groups with `n < min_group_size` as `INSUFFICIENT_DATA` (preventing division by zero), and compute `disparate_impact_ratio = group_rate / max_group_rate` (`PASS` if $\ge 0.80$ else `WARN`).

- [ ] **Step 4: Run pytest to verify all optimizer & fairness tests pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_optimizer_fairness.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/causalshield/optimizer.py src/causalshield/fairness.py tests/test_optimizer_fairness.py
git commit -m "feat: add filter-coupled What-If profit optimizer and Fairness Audit"
```

---

### Task 6: Offline Pipeline Orchestrator & Compact UI Cache Builder

**Files:**
- Create: `causalshield/src/causalshield/cache_builder.py`
- Create: `causalshield/scripts/run_pipeline.py`
- Create: `causalshield/tests/test_pipeline.py`

**Interfaces:**
- Consumes: All modules from Tasks 1–5 (`etl`, `forecasting`, `causal_core`, `hillstrom_bench`, `optimizer`, `fairness`).
- Produces:
  - `save_ui_cache(cache_dir: Path, payload: dict[str, Any]) -> Path`, `load_ui_cache(cache_dir: Path) -> dict[str, Any]`, and `run_full_pipeline(dunnhumby_dir: Path, hillstrom_csv: Path, processed_dir: Path, cache_dir: Path, target_campaign: int = 18, n_store_clusters: int = 5) -> Path` in `causalshield.cache_builder`, writing `manifest.json` (including `total_size_mb`, `generated_at`, `dataset_stats`) plus compact Parquet/JSON files guaranteed `< 50 MB`.
  - `scripts/run_pipeline.py` CLI accepting `--dunnhumby-dir`, `--hillstrom-csv`, `--cache-dir`, `--target-campaign` (defaults from `ProjectConfig`), running the full offline workflow in one command and printing a concise Vietnamese/English metrics summary.

- [ ] **Step 1: Write failing integration test in `tests/test_pipeline.py`**

```python
def test_end_to_end_pipeline_builds_compact_ui_cache(mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path):
    cache_dir = tmp_path / "ui_cache"
    manifest_path = run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    loaded = load_ui_cache(cache_dir)
    assert manifest_path.exists()
    assert loaded["manifest"]["total_size_mb"] < 50.0
    for key in ["forecast_preds", "shap_drivers", "household_cate", "ate_comparison", "refutations", "hillstrom_recovery", "hillstrom_curves"]:
        assert key in loaded
```

- [ ] **Step 2: Run pytest to verify test fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `cache_builder.py` and `scripts/run_pipeline.py`**

Implement `run_full_pipeline(...)` in `cache_builder.py` (invoked by thin CLI `scripts/run_pipeline.py`), validating inputs upfront with actionable download instructions if raw Dunnhumby files are absent, saving DataFrames as compressed Parquet (`snappy`) and dicts as JSON, asserting total cache size `< 50 MB`, and returning `manifest.json`.

- [ ] **Step 4: Run pytest to verify integration test passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add src/causalshield/cache_builder.py scripts/run_pipeline.py tests/test_pipeline.py
git commit -m "feat: add one-command pipeline orchestrator and compact UI cache builder"
```

---

### Task 7: 4-Tab Interactive Streamlit Dashboard & Vietnamese Defense Guide

**Files:**
- Create: `causalshield/app/streamlit_app.py`
- Create: `causalshield/docs/defense_guide.md`
- Create: `causalshield/tests/test_app_smoke.py`

**Interfaces:**
- Consumes: `load_ui_cache` (`causalshield.cache_builder`), `optimize_promotion_budget` (`causalshield.optimizer`), and `run_fairness_audit` (`causalshield.fairness`).
- Produces:
  - Interactive 4-tab Streamlit app (`streamlit run app/streamlit_app.py`) reading ONLY `artifacts/ui_cache/` (zero live ML training) with:
    1. **Tab 1 — Tổng quan & Cảnh báo sớm Conformal:** KPI strip, Conformal prediction interval chart by Store-Cluster × Department, early-warning alert table, SHAP root-cause bar chart, and quick selector forwarding the flagged cluster/department to Tab 3.
    2. **Tab 2 — Phòng thí nghiệm Nhân quả (Causal Lab):** Causal DAG diagram, Propensity Overlap histogram, Covariate Balance SMD before/after (`SMD < 0.1` line), 3 Refutation Tests table, and Hillstrom RCT bias-recovery proof chart.
    3. **Tab 3 — Đầu tư Đúng Khách & Giả lập What-If:** Filter-coupled Store-Cluster / Department selector, 4 Uplift quadrants scatter/counts, live Budget / Margin / Voucher Cost sliders calling `optimize_promotion_budget` instantaneously, and Profit & Qini comparison curves (`CausalShield` vs `RFM` vs `PredictiveML` vs `Random`).
    4. **Tab 4 — Đạo đức Dữ liệu & Minh bạch:** Live Fairness Audit (`Disparate Impact >= 0.8` on 801-hh known demographics), explicit 68% missing-demographics & PII-free disclosure, and transparent model limitations summary.
  - `docs/defense_guide.md`: Plain-Vietnamese presenter guide explaining every tab, formula (`do-operator`, `DML`, `CATE`, `Conformal`, `Disparate Impact`), and top 10 hard judge questions with crisp answers.

- [ ] **Step 1: Write failing smoke tests in `tests/test_app_smoke.py`**

```python
def test_streamlit_renders_gracefully_when_cache_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(tmp_path / "missing_cache"))
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=15).run()
    assert not at.exception
    assert any("run_pipeline.py" in w.value for w in at.warning)

def test_streamlit_renders_four_tabs_with_valid_cache(mini_ui_cache_dir, monkeypatch):
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(mini_ui_cache_dir))
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=15).run()
    assert not at.exception
    assert len(at.tabs) == 4
```

- [ ] **Step 2: Run pytest to verify smoke tests fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_app_smoke.py -v`
Expected: FAIL because `app/streamlit_app.py` does not exist.

- [ ] **Step 3: Implement `app/streamlit_app.py` and `docs/defense_guide.md`**

Build `app/streamlit_app.py` using `@st.cache_data` over `load_ui_cache`, Plotly interactive charts, truthful Vietnamese Store-Cluster & Weekly Seasonality labels (never fabricating provinces or calendar holidays), clean fallback warning when cache is absent, and live What-If recalculation via `optimize_promotion_budget` + `run_fairness_audit`. Write `docs/defense_guide.md` tailored for a first-time Python/Causal Inference presenter.

- [ ] **Step 4: Run full test suite to verify everything passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/ -v`
Expected: All tests across all 6 test files PASS with 0 failures.

- [ ] **Step 5: Commit**

```bash
git add app/streamlit_app.py docs/defense_guide.md tests/test_app_smoke.py
git commit -m "feat: add 4-tab Streamlit dashboard and Vietnamese defense guide"
```
