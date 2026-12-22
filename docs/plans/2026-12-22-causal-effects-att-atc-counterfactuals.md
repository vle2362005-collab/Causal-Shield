# Potential Outcomes (`ATE / ATT / ATC` & Individual `ITE ≈ CATE` Inspector) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` + `superpowers:test-driven-development` + `superpowers:verification-before-completion` to implement task-by-task.

**Goal:** Compute and surface `ATE`, `ATT (T=1)`, and `ATC (T=0)` with missed-Persuadables breakdown in Tab 2, add an interactive 2-Scenario Individual Potential Outcomes Inspector ($\hat{Y}_i(1)$ vs. $\hat{Y}_i(0) \Rightarrow \hat{\text{CATE}}_i \approx \text{ITE}_i$) in Tab 3 across both USD Benchmark and VNĐ SME modes, refresh the real 39.6M UI cache, and update all competition documents.

**Architecture:** Add `treated_spend_pred` and `compute_effects_summary()` in `src/causalshield/causal_core.py`; persist `effects_summary.json` in `cache_builder.py` with backward-compatible fallback; add `render_effects_breakdown_html` and `render_potential_outcomes_card_html` in `src/causalshield/ui_theme.py`; wire Tab 2 and Tab 3 in `app/streamlit_app.py` with zero `st.info` boxes.

**Tech Stack:** Python 3.12+, `numpy`, `pandas`, `streamlit`, `python-docx`, `pytest`.

**Spec:** [2026-12-22-causal-effects-att-atc-counterfactuals-design.md](file:///c:/Doanchuyennganh/test/causalshield/docs/specs/2026-12-22-causal-effects-att-atc-counterfactuals-design.md)

## Global Constraints
- Zero `st.info(...)` blue boxes (`len(at.info) == 0`) and zero decorative emojis.
- Clean Light Editorial tokens (`#FFFFFF` hairline cards, Deep Teal `#0F766E` accent, `tabular-nums`, XSS-safe `html.escape`).
- Backward-compatible fallback if an older cache lacks `effects_summary.json` or `treated_spend_pred`.
- Exact currency adaptation (`USD $` vs `VNĐ đ`) and exact filtered cohort synchronization in Tab 3.

## Review Focus
- `att <= 0` division edge case: `atc_to_att_ratio` must return `None` when `att <= 0` rather than dividing by zero or displaying a misleading negative multiple.
- Empty quadrant filter in Tab 3 (e.g., if a narrow branch × category filter has 0 `Sleeping Dogs`): selector must only list quadrants present in the filtered cohort and handle empty cohort gracefully.
- Counterfactual non-negativity: `treated_spend_pred = clip(baseline_spend_pred + cate, 0, None)` so predicted spend never displays a nonsensical negative dollar/VNĐ amount.

---

### Task 1: `treated_spend_pred` & `compute_effects_summary` (`causal_core.py`)
- [ ] Write failing unit test in `tests/test_causal_core.py` verifying `effects_summary` (`ate`, `att`, `atc`, `atc > att` when VIP Sure Things are over-targeted, `missed_persuadables_pct`, safe `att <= 0` ratio handling) and `treated_spend_pred` column.
- [ ] Run pytest to confirm RED.
- [ ] Implement `compute_effects_summary()` and `treated_spend_pred` in `src/causalshield/causal_core.py`; wire into `cache_builder.py`.
- [ ] Run pytest to confirm GREEN.

### Task 2: Clean Light UI Components & Tab 2 / Tab 3 Integration
- [ ] Write failing unit/smoke tests in `tests/test_ui_theme.py` and `tests/test_app_smoke.py` verifying `cs-effects-strip` (Tab 2) and `cs-po-card` + `po_segment_filter` (Tab 3) render with `len(at.info) == 0` in both Benchmark USD and SME VNĐ modes.
- [ ] Run pytest to confirm RED.
- [ ] Add HTML helpers in `src/causalshield/ui_theme.py` and wire Tab 2 + Tab 3 in `app/streamlit_app.py`.
- [ ] Run full `pytest tests/ -v` to confirm GREEN.

### Task 3: Refresh Real 39.6M UI Cache, Update Competition Docs & Push
- [ ] Run `scripts/run_pipeline.py` to write `effects_summary.json` and updated `household_cate.parquet` (`treated_spend_pred`).
- [ ] Update `docs/project_overview.md`, `docs/defense_guide.md` (add Q12 on `ITE/CATE/ATE/ATT/ATC`), and `docs/CausalShield-MoTaDeTai-v2-CausalDiscovery.docx`.
- [ ] Run full `pytest tests/ -v`, verify git status, commit, and push to `origin/main`.
