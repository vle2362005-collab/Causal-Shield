# Phase 1 + Phase 2 Upgrade Plan: Non-Circular RCT Profit, LCB/Fairness Optimizer, Sensitivity, Cannibalization & SME Brief

**Goal:** Eliminate all 5 judge-level scientific vulnerabilities (Phase 1) and add Championship-tier retail capabilities (Phase 2) while preserving `< 2 MB` UI cache, zero `st.info` boxes, and 100% test pass rate.

## Tasks
1. **A1 (`hillstrom_bench.py`):** Compute `rct_profit_table` on untouched 21,307-customer RCT holdout using realized `Y_hold` arm differences (zero predicted-CATE circularity) across 20%, 30%, 50% targeting budgets.
2. **A2 (`optimizer.py`):** Add `risk_mode` (`"expected"` vs `"conservative"` Lower-Confidence-Bound `LCB`) and `enforce_fairness` (`Disparate Impact >= 0.80` iterative quota rebalancing turning `WARN -> PASS` and reporting `price_of_fairness`).
3. **A3 (`causal_core.py`):** Add Cinelli-Hazlett Partial-$R^2$ Unobserved Confounder Sensitivity Curve (`sensitivity_curve`) benchmarked against the strongest observed confounder (`pre_monetary`) + DML orthogonalized residual Placebo/Subset refutations.
4. **B1 (`cannibalization.py`):** DuckDB out-of-core + Two-Way Fixed Effects (`Store + Week FE`) Promo Cannibalization estimator across top commodities (`National` vs `Private` brand direct lift, cross-brand cannibalization, net category lift).
5. **B2 & B3 (`brief_exporter.py`, `sme_adapter.py`):** 1-page printable Vietnamese Monday Executive Action Brief + auto-column mapper for Vietnamese KiotViet/Sapo diacritic headers and UCI Online Retail (`Quantity * UnitPrice`) + transparent `"Synthetic SME Benchmark"` labeling.
6. **Cache & UI (`cache_builder.py`, `app/streamlit_app.py`):** Persist new artifacts with backward-compatible fallbacks, wire controls cleanly into Tabs 2, 3, 4, 5 with zero `st.info` boxes, refresh real 39.6M cache, and run full `pytest`.
