"""Tests for Layer 3A: DoWhy DAG, Deconfounding, EconML CATE Uplift, Refutations, and DR-OPE."""

from __future__ import annotations

import numpy as np

from causalshield.causal_core import run_causal_analysis


def test_causal_core_recovers_positive_ate_and_passes_placebo_refutation(synthetic_confounded_hh_panel):
    res = run_causal_analysis(synthetic_confounded_hh_panel, random_state=42)
    ate_df = res["ate_comparison"].set_index("method")

    # Confounded Naive ATE must visibly diverge from debiased LinearDML
    assert {"Naive", "IPW", "T-Learner", "LinearDML", "CausalForestDML"}.issubset(ate_df.index)
    assert abs(ate_df.loc["LinearDML", "ate"] - ate_df.loc["Naive", "ate"]) > 1.0

    # Placebo refutation must collapse effect toward zero
    placebo = res["refutations"].set_index("test_name").loc["Placebo Treatment"]
    assert abs(placebo["new_effect"]) < abs(placebo["estimated_effect"]) * 0.5
    assert {"Placebo Treatment", "Random Common Cause", "Data Subset"}.issubset(set(res["refutations"]["test_name"]))

    # 4-quadrant segmentation and DR-OPE summary must be populated
    assert set(res["household_cate"]["uplift_segment"]).issubset(
        {"Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"}
    )
    assert "qini_causal_dr" in res["dr_ope_summary"]
    assert "balance_table" in res["diagnostics"]
    assert res["diagnostics"]["max_smd_after"] < res["diagnostics"]["max_smd_before"]


def test_causal_core_trims_extreme_propensity_scores_without_nan(synthetic_confounded_hh_panel):
    df = synthetic_confounded_hh_panel.copy()
    df.loc[df.index[:5], "pre_monetary"] = 1e6
    df.loc[df.index[:5], "treated"] = 1

    res = run_causal_analysis(df, propensity_bounds=(0.05, 0.95), random_state=42)
    assert not res["household_cate"]["cate"].isna().any()
    assert np.isfinite(res["ate_comparison"]["ate"]).all()
    assert res["diagnostics"]["n_after_trim"] < res["diagnostics"]["n_total"]
