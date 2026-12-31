"""Tests for Layer 4: Filter-coupled What-If Profit Optimizer and Fairness Audit."""

from __future__ import annotations

from causalshield.fairness import run_fairness_audit
from causalshield.optimizer import optimize_promotion_budget, split_pilot_holdout


def test_optimizer_beats_rfm_and_respects_filter_coupling(sample_hh_cate):
    res = optimize_promotion_budget(
        sample_hh_cate,
        budget=100.0,
        margin_rate=0.30,
        campaign_cost=5.0,
        store_cluster="CLUSTER_1",
    )
    comp = res["comparison"].set_index("strategy")

    assert comp.loc["CausalShield", "total_cost"] <= 100.0
    assert comp.loc["CausalShield", "net_incremental_profit"] > comp.loc["RFM", "net_incremental_profit"]
    assert comp.loc["CausalShield", "net_incremental_profit"] > comp.loc["PredictiveML", "net_incremental_profit"]
    assert (res["selected_households"]["primary_store_cluster"] == "CLUSTER_1").all()
    assert {"pct_targeted", "strategy", "net_incremental_profit"}.issubset(res["curve"].columns)


def test_optimizer_stops_at_negative_marginal_profit_and_zero_budget(sample_hh_cate):
    res_zero = optimize_promotion_budget(sample_hh_cate, budget=0.0, margin_rate=0.30, campaign_cost=5.0)
    comp_zero = res_zero["comparison"].set_index("strategy")
    assert comp_zero.loc["CausalShield", "n_targeted"] == 0
    assert comp_zero.loc["CausalShield", "total_cost"] == 0.0
    assert comp_zero.loc["CausalShield", "roi_pct"] == 0.0

    neg = sample_hh_cate.copy()
    neg["cate"] = -10.0
    res_neg = optimize_promotion_budget(neg, budget=500.0, margin_rate=0.30, campaign_cost=5.0)
    comp_neg = res_neg["comparison"].set_index("strategy")
    assert comp_neg.loc["CausalShield", "n_targeted"] == 0
    assert comp_neg.loc["CausalShield", "net_incremental_profit"] == 0.0


def test_fairness_handles_sparse_demographic_subgroups_safely(sample_hh_cate):
    df = sample_hh_cate.copy()
    df["selected"] = df["cate"] > 20.0
    audit = run_fairness_audit(df, protected_cols=["age_desc", "income_desc"], min_group_size=5)

    assert 60.0 <= audit["missing_demographics_pct"] <= 70.0
    assert audit["n_audited"] == 42
    assert audit["n_total"] == 120
    age_tbl = audit["group_tables"]["age_desc"]
    assert "Unknown" not in set(age_tbl["group"])
    assert age_tbl.set_index("group").loc["65+", "status"] == "INSUFFICIENT_DATA"
    assert set(age_tbl["status"]).issubset({"PASS", "WARN", "INSUFFICIENT_DATA"})


def test_fairness_marks_all_sparse_subgroups_as_insufficient_data_not_pass(sample_hh_cate):
    # Only 3 known-demographic households total -> every subgroup has n < 5
    df = sample_hh_cate.iloc[:3].copy()
    df["selected"] = True
    audit = run_fairness_audit(df, protected_cols=["age_desc", "income_desc"], min_group_size=5)
    assert audit["overall_status"] == "INSUFFICIENT_DATA"
    assert audit["overall_pass"] is False


def test_optimizer_supports_conservative_lcb_and_fairness_constrained_rebalancing(sample_hh_cate):
    import numpy as np
    df = sample_hh_cate.copy()
    # Create high uncertainty on half of Persuadables and strong age disparity so unconstrained fails 4/5ths
    df["cate_lower"] = np.where(df.index % 2 == 0, df["cate"] - 5.0, df["cate"] - 45.0)
    df["cate_upper"] = df["cate"] + 25.0
    # Bias high CATE strongly toward one age group ("25-34") among known demographics
    known_idx = df.index[df["has_demographics"]].tolist()
    for i, idx in enumerate(known_idx):
        if i < 14:
            df.loc[idx, "age_desc"] = "25-34"
            df.loc[idx, "income_desc"] = "50-74K"
            df.loc[idx, "cate"] = 48.0
            df.loc[idx, "cate_lower"] = 35.0
        elif i < 28:
            df.loc[idx, "age_desc"] = "45-54"
            df.loc[idx, "income_desc"] = "25-34K"
            df.loc[idx, "cate"] = 22.0
            df.loc[idx, "cate_lower"] = 18.0
        else:
            df.loc[idx, "age_desc"] = "19-24"
            df.loc[idx, "income_desc"] = "Under 15K"
            df.loc[idx, "cate"] = 19.0
            df.loc[idx, "cate_lower"] = 17.0

    res_exp = optimize_promotion_budget(df, budget=150.0, margin_rate=0.30, campaign_cost=5.0, risk_mode="expected")
    res_lcb = optimize_promotion_budget(df, budget=150.0, margin_rate=0.30, campaign_cost=5.0, risk_mode="conservative")
    assert res_lcb["comparison"].set_index("strategy").loc["CausalShield", "n_targeted"] <= (
        res_exp["comparison"].set_index("strategy").loc["CausalShield", "n_targeted"]
    )

    # Unconstrained tight budget picks mostly 25-34 -> WARN; enforce_fairness=True must lift Disparate Impact to PASS
    res_unfair = optimize_promotion_budget(df, budget=90.0, margin_rate=0.30, campaign_cost=5.0, enforce_fairness=False)
    audit_unfair = run_fairness_audit(res_unfair["selected_households"], min_group_size=5)
    assert audit_unfair["overall_status"] == "WARN"

    res_fair = optimize_promotion_budget(
        df,
        budget=90.0,
        margin_rate=0.30,
        campaign_cost=5.0,
        enforce_fairness=True,
        min_group_size=5,
    )
    audit_fair = run_fairness_audit(res_fair["selected_households"], min_group_size=5)
    assert audit_fair["overall_status"] == "PASS"
    assert audit_fair["overall_pass"] is True
    assert "fairness_summary" in res_fair
    assert res_fair["fairness_summary"]["price_of_fairness"] >= 0.0


def test_optimizer_fairness_rebalancing_resolves_multi_attribute_tied_leaders_and_violators():
    """Regression test: when multiple subgroups tie across age_desc & income_desc (6+ age & 12+ income groups),
    enforce_fairness=True must converge all the way to overall_status == 'PASS' without stalling."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(77)
    n = 480
    ages = rng.choice(["19-24", "25-34", "35-44", "45-54", "55-64", "65+"], size=n, p=[0.10, 0.22, 0.24, 0.22, 0.12, 0.10])
    incomes = rng.choice(
        ["Under 15K", "15-24K", "25-34K", "35-49K", "50-74K", "75-99K", "100-124K", "125-149K", "150-174K", "200K+"],
        size=n,
    )
    base_cate = (
        np.where(ages == "19-24", 8.0, 24.0)
        + np.where(np.isin(incomes, ["Under 15K", "15-24K"]), -8.0, 12.0)
        + rng.normal(0.0, 14.0, size=n)
    )
    df = pd.DataFrame(
        {
            "household_key": np.arange(1, n + 1),
            "cate": base_cate,
            "cate_lower": base_cate - 12.0,
            "baseline_spend_pred": rng.uniform(50.0, 300.0, size=n),
            "pre_monetary": rng.uniform(60.0, 400.0, size=n),
            "primary_store_cluster": "CLUSTER_1",
            "primary_department": "GROCERY",
            "age_desc": np.where(np.arange(n) < 180, ages, "Unknown"),
            "income_desc": np.where(np.arange(n) < 180, incomes, "Unknown"),
            "has_demographics": np.arange(n) < 180,
            "uplift_segment": np.where(base_cate > 16.67, "Persuadables", "Sure Things"),
        }
    )
    opt_uncon = optimize_promotion_budget(df, budget=720.0, margin_rate=0.30, campaign_cost=5.0, enforce_fairness=False)
    assert run_fairness_audit(opt_uncon["selected_households"])["overall_status"] == "WARN"

    opt_fair = optimize_promotion_budget(df, budget=720.0, margin_rate=0.30, campaign_cost=5.0, enforce_fairness=True)
    aud_fair = run_fairness_audit(opt_fair["selected_households"])
    assert aud_fair["overall_status"] == "PASS"


def test_split_pilot_holdout_stratifies_20_percent_with_balanced_pre_monetary(sample_hh_cate):
    import numpy as np
    import pandas as pd

    opt = optimize_promotion_budget(sample_hh_cate, budget=300.0, margin_rate=0.30, campaign_cost=5.0)
    targets = opt["selected_households"]
    targets = targets[targets["selected"]].reset_index(drop=True)
    assert len(targets) >= 10

    pilot = split_pilot_holdout(targets, holdout_ratio=0.20, campaign_cost=5.0, random_state=42)
    treat_df = pilot["treatment_df"]
    hold_df = pilot["holdout_df"]
    comb_df = pilot["combined_df"]
    summ = pilot["summary"]

    expected_holdout = int(round(len(targets) * 0.20))
    assert len(hold_df) == expected_holdout
    assert len(treat_df) == len(targets) - expected_holdout
    assert len(comb_df) == len(targets)
    assert set(treat_df["household_key"]).isdisjoint(set(hold_df["household_key"]))
    assert set(comb_df["pilot_group"]).issubset({"A_Send_Voucher", "B_Holdout_Control"})

    # Stratified block randomization must keep pre-treatment spend well-balanced (|SMD| < 0.15)
    assert abs(float(summ["pre_monetary_smd"])) < 0.15
    assert np.isclose(summ["pilot_cost_saved"], expected_holdout * 5.0)

    # Determinism check
    pilot_repeat = split_pilot_holdout(targets, holdout_ratio=0.20, campaign_cost=5.0, random_state=42)
    assert list(hold_df["household_key"]) == list(pilot_repeat["holdout_df"]["household_key"])

    # Edge cases: empty & single-row dataframe
    empty_res = split_pilot_holdout(targets.iloc[:0], holdout_ratio=0.20)
    assert empty_res["summary"]["n_total"] == 0
    assert empty_res["treatment_df"].empty and empty_res["holdout_df"].empty

    one_res = split_pilot_holdout(targets.iloc[:1], holdout_ratio=0.20)
    assert one_res["summary"]["n_treatment"] == 1
    assert one_res["summary"]["n_holdout"] == 0


def test_evaluate_pilot_realized_roi_computes_lift_ci_and_scale_up_verdict(sample_hh_cate):
    from causalshield.optimizer import evaluate_pilot_realized_roi, simulate_post_pilot_invoices

    opt = optimize_promotion_budget(sample_hh_cate, budget=300.0, margin_rate=0.30, campaign_cost=5.0)
    targets = opt["selected_households"]
    targets = targets[targets["selected"]].reset_index(drop=True)
    pilot = split_pilot_holdout(targets, holdout_ratio=0.20, campaign_cost=5.0, random_state=42)

    post_inv = simulate_post_pilot_invoices(
        pilot["combined_df"],
        campaign_cost=5.0,
        margin_rate=0.30,
        random_state=42,
    )
    assert {"ma_khach_hang", "ngay_mua", "thanh_tien"}.issubset(post_inv.columns)

    ev = evaluate_pilot_realized_roi(
        pilot_combined_df=pilot["combined_df"],
        post_invoices_df=post_inv,
        margin_rate=0.30,
        campaign_cost=5.0,
        n_bootstrap=600,
        random_state=42,
    )
    summ = ev["summary"]
    assert summ["n_treatment"] == pilot["summary"]["n_treatment"]
    assert summ["n_holdout"] == pilot["summary"]["n_holdout"]
    assert summ["observed_ate_lift"] > 20.0
    assert summ["realized_net_profit"] > 0.0
    assert summ["net_profit_ci95_lower"] < summ["realized_net_profit"] < summ["net_profit_ci95_upper"]
    assert 0.0 <= summ["p_value"] <= 1.0
    assert "NHÂN RỘNG" in summ["decision_verdict"]
    assert len(ev["group_comparison"]) == 2


def test_evaluate_pilot_realized_roi_matches_raw_phone_to_hashed_kh_id_and_flags_unprofitable_pilot():
    import pandas as pd
    from causalshield.optimizer import evaluate_pilot_realized_roi
    from causalshield.sme_adapter import hash_customer_id

    raw_phones = [f"0908000{i:03d}" for i in range(1, 21)]
    pilot_df = pd.DataFrame(
        {
            "household_key": list(range(1, 21)),
            "customer_display_id": [hash_customer_id(p) for p in raw_phones],
            "pilot_group": ["A_Send_Voucher" if i < 16 else "B_Holdout_Control" for i in range(20)],
            "cate": [120_000.0] * 20,
            "baseline_spend_pred": [200_000.0] * 20,
        }
    )
    # Raw POS invoices contain un-hashed phone numbers and identical 200,000 VND spend for both A and B (zero lift!)
    raw_post_invoices = pd.DataFrame(
        [
            {"Số điện thoại": p, "Ngày bán": "2026-12-10", "Khách cần trả": "200.000 đ"}
            for p in raw_phones
        ]
    )
    ev = evaluate_pilot_realized_roi(
        pilot_combined_df=pilot_df,
        post_invoices_df=raw_post_invoices,
        margin_rate=0.35,
        campaign_cost=40_000.0,
        n_bootstrap=400,
        random_state=42,
    )
    summ = ev["summary"]
    assert summ["n_matched_buyers"] == 20
    assert abs(summ["observed_ate_lift"]) < 1e-6
    assert summ["realized_net_profit"] == -16 * 40_000.0
    assert "KHÔNG SINH LỜI" in summ["decision_verdict"]



