"""Tests for Layer 3B: Hillstrom RCT induced selection-bias recovery benchmark."""

from __future__ import annotations

from causalshield.hillstrom_bench import run_hillstrom_bias_recovery


def test_hillstrom_bias_recovery_reduces_naive_error(mini_hillstrom_df):
    res = run_hillstrom_bias_recovery(
        mini_hillstrom_df, treatment_arm="Mens E-Mail", bias_strength=2.5, random_state=42
    )
    rec = res["ate_recovery"].set_index("method")

    assert {"Naive Biased", "IPW Debiased", "LinearDML", "CausalForestDML"}.issubset(rec.index)
    assert rec.loc["LinearDML", "abs_error_vs_rct"] < rec.loc["Naive Biased", "abs_error_vs_rct"]
    assert rec.loc["IPW Debiased", "abs_error_vs_rct"] < rec.loc["Naive Biased", "abs_error_vs_rct"]
    assert {"pct_targeted", "strategy", "cum_incremental_value"}.issubset(res["uplift_curves"].columns)
    assert {"qini_causal", "qini_rfm", "qini_predictive", "auuc_causal", "uplift_at_20_causal", "uplift_at_30_causal"}.issubset(
        res["summary_metrics"].keys()
    )
    assert "rct_profit_table" in res
    p_tbl = res["rct_profit_table"]
    assert {"pct_budget", "strategy", "n_targeted", "realized_ate_lift", "realized_net_profit", "realized_roi_pct"}.issubset(
        p_tbl.columns
    )
    assert {"CausalShield", "RFM", "PredictiveML", "Random"}.issubset(set(p_tbl["strategy"]))


def test_packaging_compatibility_for_streamlit_cloud_and_numpy():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    req_text = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "streamlit>=1.50.0" in req_text
    hill_src = (root / "src" / "causalshield" / "hillstrom_bench.py").read_text(encoding="utf-8")
    assert "np.trapezoid(" not in hill_src
