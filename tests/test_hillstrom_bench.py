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


def test_hillstrom_ablation_matrix_evaluates_5_models_2_arms_3_costs_with_bootstrap_ci(mini_hillstrom_df):
    import numpy as np
    import pandas as pd

    # Create a 2-arm RCT fixture (Mens E-Mail, Womens E-Mail, No E-Mail) where average lift (~$2.0) * 0.40 margin < $3.00 voucher cost
    rng = np.random.default_rng(77)
    df2 = mini_hillstrom_df.copy()
    arms = rng.choice(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], size=len(df2), p=[1 / 3, 1 / 3, 1 / 3])
    df2["segment"] = arms
    is_tr = (arms != "No E-Mail").astype(float)
    # Persuadables (mens==1 & history < 180) get +$9.0 lift (profitable even at $3.00 cost), high-history VIPs get $0 lift!
    true_lift = np.where((df2["mens"].to_numpy() == 1) & (df2["history"].to_numpy() < 180.0), 9.5, 0.0)
    df2["spend"] = np.maximum(0.0, 6.0 + 0.22 * df2["history"].to_numpy() + is_tr * true_lift + rng.normal(0.0, 4.0, len(df2)))

    res = run_hillstrom_bias_recovery(df2, treatment_arm="Mens E-Mail", bias_strength=2.0, random_state=42, n_bootstrap=60)
    assert "ablation_table" in res
    abl = res["ablation_table"]

    req_cols = {
        "treatment_arm",
        "promo_cost",
        "model",
        "estimated_ate",
        "qini_coeff",
        "n_targeted",
        "realized_net_profit",
        "profit_diff_vs_rfm",
        "diff_ci95_lower",
        "diff_ci95_upper",
        "p_value_vs_rfm",
    }
    assert req_cols.issubset(abl.columns)
    assert set(abl["treatment_arm"]) == {"Mens E-Mail", "Womens E-Mail"}
    assert set(abl["promo_cost"]) == {0.15, 1.50, 3.00}
    assert {"T-Learner", "X-Learner", "DR-Learner", "LinearDML", "CausalForestDML", "RFM", "PredictiveML"}.issubset(
        set(abl["model"])
    )

    # At $3.00 voucher cost, CausalForestDML must protect against VIP over-targeting and beat RFM significantly
    mens_c3 = abl[(abl["treatment_arm"] == "Mens E-Mail") & (abl["promo_cost"] == 3.00)].set_index("model")
    assert mens_c3.loc["CausalForestDML", "profit_diff_vs_rfm"] > 0.0
    assert mens_c3.loc["CausalForestDML", "diff_ci95_lower"] < mens_c3.loc["CausalForestDML", "diff_ci95_upper"]

