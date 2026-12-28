"""Tests for Layer 3A: DoWhy DAG, Deconfounding, EconML CATE Uplift, Refutations, and DR-OPE."""

from __future__ import annotations

import numpy as np
import pandas as pd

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


def test_causal_core_includes_store_cluster_unknown_demographics_and_oof_dr_ope(synthetic_confounded_hh_panel):
    res = run_causal_analysis(synthetic_confounded_hh_panel, random_state=42)
    bal_features = set(res["diagnostics"]["balance_table"]["feature"])
    assert "has_demographics" in bal_features
    assert any(f.startswith("cluster_") for f in bal_features)
    assert any(f.startswith("age_") or f.startswith("income_") for f in bal_features)
    assert res["dr_ope_summary"]["evaluation_mode"] == "out_of_fold_cross_fitted"


def test_causal_core_strict_refutation_logic_and_extreme_positivity_fallback(synthetic_confounded_hh_panel):
    from causalshield.causal_core import _evaluate_refutation_pass

    # Significant placebo with new=45 vs base=100 MUST fail
    assert _evaluate_refutation_pass("Placebo Treatment", base_val=100.0, new_val=45.0, p_val=0.001) is False
    # Sign flip on Data Subset MUST fail
    assert _evaluate_refutation_pass("Data Subset", base_val=5.0, new_val=-2.0, p_val=0.20) is False

    # Extreme separation across confounders pushing propensity scores beyond [0.05, 0.95] must not crash
    df = synthetic_confounded_hh_panel.iloc[:60].copy().reset_index(drop=True)
    df["treated"] = (np.arange(len(df)) < 30).astype(int)
    for col in ["pre_monetary", "pre_frequency", "pre_avg_basket", "pre_coupon_redemptions"]:
        df[col] = np.where(df["treated"] == 1, 1000.0, 1.0)
    res = run_causal_analysis(df, propensity_bounds=(0.05, 0.95), random_state=42)
    assert res["diagnostics"]["positivity_warning"] is True
    assert np.isfinite(res["ate_comparison"]["ate"]).all()
    assert not res["household_cate"]["cate"].isna().any()


def test_causal_core_balances_heavy_tailed_skewed_confounders():
    from causalshield.causal_core import _segment_quadrants

    # When 12-week retail spend has std=$500 and a VIP customer has baseline=$800 with tiny lift +$8
    # (below $16.67 break-even for a $5 campaign at 30% margin), they MUST be classified as 'Sure Things', not 'Persuadables'.
    cate = np.array([8.0, 45.0, 2.0, -25.0])
    baseline = np.array([800.0, 300.0, 50.0, 400.0])
    segs = _segment_quadrants(cate, baseline, y_std=500.0)
    assert segs[0] == "Sure Things"
    assert segs[1] == "Persuadables"
    assert segs[2] == "Lost Causes"
    assert segs[3] == "Sleeping Dogs"


def test_causal_core_computes_ate_att_atc_and_counterfactual_treated_spend(synthetic_confounded_hh_panel):
    from causalshield.causal_core import compute_effects_summary

    res = run_causal_analysis(synthetic_confounded_hh_panel, random_state=42)
    hh = res["household_cate"]
    eff = res["effects_summary"]

    assert "treated_spend_pred" in hh.columns
    assert (hh["treated_spend_pred"] >= 0.0).all()
    assert np.isfinite(eff["ate"])
    assert np.isfinite(eff["att"])
    assert np.isfinite(eff["atc"])
    assert eff["n_treated_overlap"] + eff["n_control_overlap"] == eff["n_overlap"]
    assert 0.0 <= eff["missed_persuadables_pct"] <= 100.0

    # Verify safe None ratio when ATT <= 0 (edge case)
    neg_att_df = pd.DataFrame(
        {
            "treated": [1, 1, 0, 0],
            "in_overlap": [True, True, True, True],
            "cate": [-5.0, -3.0, 25.0, 35.0],
            "uplift_segment": ["Sleeping Dogs", "Sleeping Dogs", "Persuadables", "Persuadables"],
        }
    )
    neg_eff = compute_effects_summary(neg_att_df, breakeven_lift=16.67)
    assert neg_eff["att"] == -4.0
    assert neg_eff["atc"] == 30.0
    assert neg_eff["atc_to_att_ratio"] is None
    assert neg_eff["missed_persuadables_pct"] == 100.0


def test_causal_core_outputs_unobserved_confounder_sensitivity_curve_and_dml_refutations(synthetic_confounded_hh_panel):
    res = run_causal_analysis(synthetic_confounded_hh_panel, random_state=42)
    assert "sensitivity_curve" in res
    sens = res["sensitivity_curve"]
    assert {"confounder_multiple", "r2_t", "r2_y", "max_bias", "adjusted_ate_lower", "adjusted_ate_upper", "robust_positive"}.issubset(
        sens.columns
    )
    assert len(sens) >= 5
    assert sens.iloc[0]["max_bias"] == 0.0
    # Refutations must include LinearDML check alongside DoWhy Back-door OLS and pass 80% subset consistency
    assert "LinearDML" in set(res["refutations"]["refuted_estimator"])
    dml_refs = res["refutations"][res["refutations"]["refuted_estimator"] == "LinearDML"]
    assert bool(dml_refs["passed"].all()) is True


def test_effects_summary_ate_ci_matches_causal_forest_estimator_ci(synthetic_confounded_hh_panel):
    """Ensure Tab 2 ATE card 95% CI matches CausalForestDML's true inference CI rather than naive std(cate)/sqrt(n)."""
    res = run_causal_analysis(synthetic_confounded_hh_panel, random_state=42)
    ate_tbl = res["ate_comparison"].set_index("method")
    cf_row = ate_tbl.loc["CausalForestDML"]
    eff = res["effects_summary"]

    assert abs(float(eff["ate_ci_lower"]) - float(cf_row["ci_lower"])) < 1e-3
    assert abs(float(eff["ate_ci_upper"]) - float(cf_row["ci_upper"])) < 1e-3
    assert (float(eff["att_ci_upper"]) - float(eff["att_ci_lower"])) > 5.0
    assert (float(eff["atc_ci_upper"]) - float(eff["atc_ci_lower"])) > 5.0


def test_causal_core_locks_single_thread_deterministic_tree_params(synthetic_confounded_hh_panel, monkeypatch):
    """Ensure CausalForestDML and LGBMRegressor explicitly lock n_jobs=1 & deterministic=True across OS platforms."""
    import numpy as np
    import causalshield.causal_core as cc
    import causalshield.causal_discovery as cd

    cf_n_jobs_seen: list[int | None] = []
    lgb_flags_seen: list[tuple[int | None, bool | None, bool | None]] = []

    orig_cf = cc.CausalForestDML
    orig_lgb = cc.lgb.LGBMRegressor

    def spy_cf(*args, **kwargs):
        cf_n_jobs_seen.append(kwargs.get("n_jobs"))
        return orig_cf(*args, **kwargs)

    def spy_lgb(*args, **kwargs):
        lgb_flags_seen.append((kwargs.get("n_jobs"), kwargs.get("deterministic"), kwargs.get("force_col_wise")))
        return orig_lgb(*args, **kwargs)

    monkeypatch.setattr(cc, "CausalForestDML", spy_cf)
    monkeypatch.setattr(cd, "CausalForestDML", spy_cf)
    monkeypatch.setattr(cc.lgb, "LGBMRegressor", spy_lgb)

    r1 = cc.run_causal_analysis(synthetic_confounded_hh_panel, random_state=42)
    r2 = cc.run_causal_analysis(synthetic_confounded_hh_panel, random_state=42)

    assert len(cf_n_jobs_seen) >= 1
    assert all(nj == 1 for nj in cf_n_jobs_seen), f"Expected all CausalForestDML n_jobs=1, got {cf_n_jobs_seen}"
    assert len(lgb_flags_seen) >= 1
    assert all(f == (1, True, True) for f in lgb_flags_seen), f"Expected all LGBMRegressor (1, True, True), got {lgb_flags_seen}"
    np.testing.assert_allclose(r1["household_cate"]["cate"].to_numpy(), r2["household_cate"]["cate"].to_numpy(), rtol=0.0, atol=0.0)


def test_oof_dr_ope_uses_propensity_adaptive_xlearner_and_beats_rfm_under_vip_bias():
    """Under strong VIP treatment propensity (e -> 0.88) where VIPs are 0-lift Sure Things and mid-tier are Persuadables,
    OOF DR-OPE must yield positive Qini and beat RFM on Top-30% DR lift while reporting JASA-2018 ATO ATE."""
    import numpy as np
    import pandas as pd
    import causalshield.causal_core as cc

    rng = np.random.default_rng(314)
    n = 450
    pre_monetary = rng.lognormal(mean=5.5, sigma=0.85, size=n)
    pre_frequency = np.maximum(1, np.round(pre_monetary / 35.0 + rng.normal(0, 1.5, n)))
    pre_recency = rng.integers(2, 65, size=n).astype(float)
    z_m = (np.log1p(pre_monetary) - np.mean(np.log1p(pre_monetary))) / np.std(np.log1p(pre_monetary))
    prop = 1.0 / (1.0 + np.exp(-(1.35 * z_m + 0.15)))
    treated = rng.binomial(1, prop)

    # VIPs (top 35% pre_monetary) have 0 lift; moderate shoppers with higher recency have +65 lift
    vip_cut = float(np.percentile(pre_monetary, 65))
    true_cate = np.where(pre_monetary >= vip_cut, 0.0, np.where(pre_recency >= 22, 65.0, 12.0))
    baseline = 40.0 + 0.80 * pre_monetary + rng.normal(0.0, 35.0, size=n)
    outcome = np.maximum(0.0, baseline + treated * true_cate)

    panel = pd.DataFrame(
        {
            "household_key": np.arange(1, n + 1),
            "treated": treated,
            "outcome_sales": outcome,
            "pre_recency_days": pre_recency,
            "pre_frequency": pre_frequency,
            "pre_monetary": pre_monetary,
            "pre_avg_basket": pre_monetary / pre_frequency,
            "pre_coupon_redemptions": rng.poisson(1.0, size=n).astype(float),
            "pre_prior_campaigns": rng.binomial(2, 0.3, size=n).astype(float),
            "pre_display_exposure": rng.uniform(0.05, 0.4, size=n),
            "pre_mailer_exposure": rng.uniform(0.05, 0.3, size=n),
            "primary_store_cluster": rng.choice(["CLUSTER_1", "CLUSTER_2"], size=n),
            "primary_department": "GROCERY",
            "age_desc": "Unknown",
            "income_desc": "Unknown",
            "has_demographics": False,
        }
    )
    res = cc.run_causal_analysis(panel, random_state=42)
    dr = res["dr_ope_summary"]
    assert "ato_overlap_ate" in dr
    assert dr["qini_causal_dr"] > 0.0
    assert dr["top30_dr_avg_lift_causal"] > dr["top30_dr_avg_lift_rfm"]




