"""Tests for Layer 4: Filter-coupled What-If Profit Optimizer and Fairness Audit."""

from __future__ import annotations

from causalshield.fairness import run_fairness_audit
from causalshield.optimizer import optimize_promotion_budget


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
