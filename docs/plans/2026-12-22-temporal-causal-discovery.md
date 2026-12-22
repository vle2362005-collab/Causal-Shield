# Temporal-Constrained Causal Discovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` + `superpowers:test-driven-development` + `superpowers:verification-before-completion` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fast, mathematically rigorous Temporal-Constrained Causal Discovery engine (`Time Asymmetry` + `PC Conditional Independence` + `BIC Greedy DAG Search` + `ATE Sensitivity Check`) to CausalShield across both Dunnhumby Benchmark and live SME CSV modes, surface an interactive DAG comparison & variable-role breakdown in Tab 2 (Clean Light Editorial, zero `st.info`), refresh the precomputed real-data UI cache, and update competition documentation (`project_overview.md`, `defense_guide.md`, `CausalShield-MoTaDeTai.docx`).

**Architecture:** Implement `src/causalshield/causal_discovery.py` using variance-stabilized (`log1p` + normal standardization) partial correlation Fisher-$z$ tests (Trick 1: PC pruning) followed by Forward-Backward BIC Greedy Search (Trick 2: GES + Occam's Razor) strictly constrained by 3 temporal tiers (`Z` pre-campaign $\to$ `T` binary intervention $\to$ `Y` post-campaign spend, Trick 3: Time Asymmetry), avoiding linear non-Gaussian LiNGAM reversals on binary treatments. Integrate into `causal_core.py`, `cache_builder.py`, and Tab 2 of `app/streamlit_app.py`.

**Tech Stack:** Python 3.12+, `numpy`, `scipy.stats`, `pandas`, `scikit-learn`, `econml`, `plotly`, `streamlit`, `python-docx` (or zip/XML builder if `python-docx` in venv), `pytest`.

**Spec:** [2026-12-22-temporal-causal-discovery-design.md](file:///c:/Doanchuyennganh/test/causalshield/docs/specs/2026-12-22-temporal-causal-discovery-design.md)

## Global Constraints
- Zero new PyPI runtime dependencies in `requirements.txt` (must run cleanly on Streamlit Community Cloud using existing `numpy`, `scipy`, `pandas`, `scikit-learn`, `econml`).
- Strict Temporal Tier Enforcement: zero edges allowed from `outcome_sales` to any node, and zero edges allowed from `treated` to any $Z_i$; intra-$Z$ edges must form a strictly acyclic DAG.
- Clean Light Editorial UI discipline preserved: zero `st.info(...)` blue boxes (`len(at.info) == 0`), zero decorative emojis, Deep Teal `#0F766E` highlight for discovered `True Confounder` nodes.
- Backward-compatible `load_ui_cache`: if loading an older cache folder lacking `discovered_dag_spec.json` / `discovery_roles.parquet`, `streamlit_app.py` computes `discover_temporal_dag(hh_cate)` seamlessly on the fly (`< 0.15s`).

## Review Focus
- Singular / collinear features or tiny sample sizes ($n < 15$, e.g. 4-row toy SME uploads): Fisher-$z$ degrees of freedom $n - |S| - 3 \le 1$ and Ridge/OLS matrix inversions must clamp/regularize safely without `ZeroDivisionError` or `NaN`.
- Heavy-tailed skewed spend (`pre_monetary`, `outcome_sales`): raw Pearson partial correlation is dominated by extreme VIP outliers; stabilize skewed non-negative continuous features with `log1p` before standardization.
- Cyclic intra-$Z$ orientation: greedy intra-$Z$ edge addition MUST run an explicit reachability cycle check (`_creates_cycle`) before accepting any $Z_i \to Z_j$ edge.
- Empty discovered confounder set on pure RCT / tiny random data: `LinearDML` ATE sensitivity comparison must handle `len(adjustment_cols) == 0` cleanly by falling back to unadjusted difference-in-means.
- Locked Word `.docx` file on Windows: verify whether `docs/~$usalShield-MoTaDeTai.docx` lock is released before writing `docs/CausalShield-MoTaDeTai.docx`.

---

### Task 1: Temporal-Constrained Causal Discovery Core (`causal_discovery.py`)

**Files:**
- Create: `src/causalshield/causal_discovery.py`
- Modify: `src/causalshield/causal_core.py`
- Test: `tests/test_causal_discovery.py`

**Interfaces:**
- Produces in `src/causalshield/causal_discovery.py`:
  - `discover_temporal_dag(hh_df: pd.DataFrame, alpha: float = 0.05, max_cond_size: int = 2, random_state: int = 42) -> dict[str, Any]`
    Returns:
    - `"discovered_dag_spec"`: `dict` (`nodes`, `edges`, `confounders`, `true_confounders`, `outcome_drivers`, `selection_only`, `pruned_features`, `treatment`, `outcome`, `n_candidate_edges`, `n_retained_edges`, `bic_improvement`, `method_summary`, `lingam_rejection_reason`, `sensitivity_check`)
    - `"variable_roles"`: `pd.DataFrame` (`feature`, `role_code`, `role_vi`, `has_edge_to_T`, `has_edge_to_Y`, `p_value_T`, `p_value_Y`, `partial_r_T`, `partial_r_Y`, `delta_bic_T`, `delta_bic_Y`)

- [ ] **Step 1: Write failing unit tests in `tests/test_causal_discovery.py`** verifying ground-truth recovery of True Confounder vs Outcome Driver vs Instrument vs Pruned Noise, strict temporal orientation + DAG acyclicity, ATE sensitivity consistency, and tiny 4-row sample safety.
- [ ] **Step 2: Run `pytest tests/test_causal_discovery.py -v` and confirm RED.**
- [ ] **Step 3: Implement `src/causalshield/causal_discovery.py` and attach `"discovery"` to `run_causal_analysis` in `src/causalshield/causal_core.py`.**
- [ ] **Step 4: Run `pytest tests/test_causal_discovery.py tests/test_causal_core.py -v` and confirm GREEN.**

---

### Task 2: Cache Serialization & Tab 2 Clean Light UI Integration

**Files:**
- Modify: `src/causalshield/cache_builder.py`
- Modify: `src/causalshield/ui_theme.py`
- Modify: `app/streamlit_app.py`
- Modify: `tests/test_app_smoke.py`

- [ ] **Step 1: Add failing TDD test `test_streamlit_tab2_renders_causal_discovery_toggle_and_roles` in `tests/test_app_smoke.py`** verifying Tab 2 renders the Causal Discovery DAG mode selector (`dag_view_mode`), switches cleanly between `"discovered"` and `"full"`, keeps `len(at.info) == 0`, and works in both Benchmark and SME modes.
- [ ] **Step 2: Run `pytest tests/test_app_smoke.py::test_streamlit_tab2_renders_causal_discovery_toggle_and_roles -v` and confirm RED.**
- [ ] **Step 3: Update `cache_builder.py` (serialize `discovery_roles` + `discovered_dag_spec` with graceful load fallback), `ui_theme.py` (compact discovery summary cards), and `app/streamlit_app.py` (Tab 2 DAG mode switcher, color-coded discovered DAG with intra-$Z$ edges, and expandable variable-role & LiNGAM methodological audit table).**
- [ ] **Step 4: Run full `pytest tests/ -v` and confirm 100% GREEN.**

---

### Task 3: Refresh Real 39.6M UI Cache & Update Competition Documentation

**Files:**
- Update: `artifacts/ui_cache/*` (via `scripts/run_pipeline.py`)
- Modify: `docs/project_overview.md`
- Modify: `docs/defense_guide.md`
- Update: `docs/CausalShield-MoTaDeTai.docx`

- [ ] **Step 1: Run `scripts/run_pipeline.py` on real Dunnhumby (39.6M rows) + Hillstrom (64K rows) to persist real discovered DAG & variable roles into `artifacts/ui_cache/`.**
- [ ] **Step 2: Update `docs/project_overview.md`, `docs/defense_guide.md`, and `docs/CausalShield-MoTaDeTai.docx` with the new Temporal-Constrained Causal Discovery architecture, real experimental findings, 5-tab Clean Light workflow, and LiNGAM rejection defense.**
- [ ] **Step 3: Re-run `pytest tests/ -v`, verify git status, commit, and push to `origin/main`.**
