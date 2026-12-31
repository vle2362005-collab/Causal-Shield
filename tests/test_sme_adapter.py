"""Tests for SME self-serve CSV adapter (KiotViet/Sapo style VND invoices + natural control group)."""

from __future__ import annotations

import pandas as pd
import pytest

from causalshield.sme_adapter import (
    build_sme_household_panel,
    generate_sample_sme_csvs,
    hash_customer_id,
    run_sme_quick_analysis,
)


def test_hash_customer_id_is_deterministic_and_hides_raw_phone():
    raw = "0901234567"
    hashed = hash_customer_id(raw)
    assert hashed.startswith("KH_")
    assert raw not in hashed
    assert hashed == hash_customer_id(" 0901234567 ")


def test_build_sme_panel_creates_natural_control_group_and_prevents_leakage():
    invoices = pd.DataFrame(
        [
            # Pre-campaign (before 2026-11-01)
            {"ma_khach_hang": "0901", "ngay_mua": "2026-10-05", "chi_nhanh": "CN_Q1", "nhom_hang": "Skin", "thanh_tien": 200000},
            {"ma_khach_hang": "0902", "ngay_mua": "2026-10-10", "chi_nhanh": "CN_Q7", "nhom_hang": "Skin", "thanh_tien": 300000},
            # Post-campaign sentinel on exact launch day 2026-11-01 MUST go to outcome_sales, NEVER pre_monetary
            {"ma_khach_hang": "0901", "ngay_mua": "2026-11-01", "chi_nhanh": "CN_Q1", "nhom_hang": "Skin", "thanh_tien": 9000000},
            {"ma_khach_hang": "0902", "ngay_mua": "2026-11-12", "chi_nhanh": "CN_Q7", "nhom_hang": "Skin", "thanh_tien": 150000},
        ]
    )
    # Only 0901 received the promotion -> 0902 MUST automatically become Natural Control (treated == 0)
    campaign = pd.DataFrame([{"ma_khach_hang": "0901", "ngay_gui_ma": "2026-11-01", "ten_chien_dich": "Sale11"}])

    res = build_sme_household_panel(invoices, campaign, anonymize_ids=False)
    panel = res["panel"].set_index("customer_display_id")

    assert panel.loc["0901", "treated"] == 1
    assert panel.loc["0902", "treated"] == 0
    assert panel.loc["0901", "pre_monetary"] == 200000.0
    assert panel.loc["0901", "outcome_sales"] == 9000000.0
    assert res["summary"]["n_treated"] == 1
    assert res["summary"]["n_control"] == 1


def test_build_sme_panel_rejects_missing_required_columns():
    bad_invoices = pd.DataFrame([{"ma_khach_hang": "0901", "ngay_mua": "2026-10-01"}])
    campaign = pd.DataFrame([{"ma_khach_hang": "0901"}])
    with pytest.raises(ValueError, match="thanh_tien"):
        build_sme_household_panel(bad_invoices, campaign)


def test_run_sme_quick_analysis_works_end_to_end_in_vnd():
    invoices_df, campaign_df = generate_sample_sme_csvs(n_customers=240, random_state=42)
    out = run_sme_quick_analysis(
        invoices_df=invoices_df,
        campaign_df=campaign_df,
        voucher_cost=40000.0,
        margin_rate=0.35,
        budget=3000000.0,
        anonymize_ids=True,
    )
    comp = out["optimization"]["comparison"].set_index("strategy")
    assert out["panel_summary"]["n_control"] > 50
    assert out["panel_summary"]["n_treated"] > 50
    assert comp.loc["CausalShield", "net_incremental_profit"] > comp.loc["RFM", "net_incremental_profit"]
    assert not out["recommended_targets"].empty
    assert all(str(cid).startswith("KH_") for cid in out["recommended_targets"]["customer_display_id"])


def test_run_sme_quick_analysis_compat_fallback_if_legacy_callable_lacks_breakeven_kwarg(monkeypatch):
    import causalshield.causal_core as real_cc
    import causalshield.sme_adapter as sme_mod

    def legacy_run_causal_analysis(hh_df, propensity_bounds=(0.05, 0.95), random_state=42):
        return real_cc.run_causal_analysis(hh_df, propensity_bounds=propensity_bounds, random_state=random_state)

    monkeypatch.setattr(sme_mod, "run_causal_analysis", legacy_run_causal_analysis)
    invoices_df, campaign_df = generate_sample_sme_csvs(n_customers=120, random_state=42)
    out = sme_mod.run_sme_quick_analysis(
        invoices_df=invoices_df,
        campaign_df=campaign_df,
        voucher_cost=40000.0,
        margin_rate=0.35,
        budget=2000000.0,
    )
    assert out["panel_summary"]["n_customers"] == 120
    assert "Persuadables" in set(out["causal"]["household_cate"]["uplift_segment"])


def test_run_sme_full_bundle_supports_weekly_conformal_and_optional_demographics():
    from causalshield.sme_adapter import build_sme_household_panel, run_sme_full_bundle

    invoices_df, campaign_df = generate_sample_sme_csvs(n_customers=240, random_state=42)
    bundle = run_sme_full_bundle(
        invoices_df=invoices_df,
        campaign_df=campaign_df,
        voucher_cost=40000.0,
        margin_rate=0.35,
        budget=3000000.0,
        anonymize_ids=True,
    )
    assert bundle["forecast_available"] is True
    assert not bundle["forecast"]["predictions"].empty
    assert bundle["forecast"]["metrics"]["n_alerts"] >= 1
    assert bundle["panel_summary"]["n_customers"] == 240

    # Short 3-week CSV with optional do_tuoi & thu_nhap columns should gracefully disable Tab 1 forecast without crashing
    short_inv = pd.DataFrame(
        [
            {"ma_khach_hang": "0901", "ngay_mua": "2026-10-15", "thanh_tien": 200000, "do_tuoi": "18-24", "thu_nhap": "Duoi10Tr"},
            {"ma_khach_hang": "0902", "ngay_mua": "2026-10-18", "thanh_tien": 250000, "do_tuoi": "25-34", "thu_nhap": "10-20Tr"},
            {"ma_khach_hang": "0903", "ngay_mua": "2026-10-20", "thanh_tien": 180000, "do_tuoi": "18-24", "thu_nhap": "Duoi10Tr"},
            {"ma_khach_hang": "0904", "ngay_mua": "2026-10-22", "thanh_tien": 300000, "do_tuoi": "35-44", "thu_nhap": "Tren20Tr"},
            {"ma_khach_hang": "0901", "ngay_mua": "2026-11-03", "thanh_tien": 520000, "do_tuoi": "18-24", "thu_nhap": "Duoi10Tr"},
            {"ma_khach_hang": "0902", "ngay_mua": "2026-11-04", "thanh_tien": 490000, "do_tuoi": "25-34", "thu_nhap": "10-20Tr"},
            {"ma_khach_hang": "0903", "ngay_mua": "2026-11-05", "thanh_tien": 150000, "do_tuoi": "18-24", "thu_nhap": "Duoi10Tr"},
            {"ma_khach_hang": "0904", "ngay_mua": "2026-11-06", "thanh_tien": 210000, "do_tuoi": "35-44", "thu_nhap": "Tren20Tr"},
        ]
    )
    short_camp = pd.DataFrame(
        [
            {"ma_khach_hang": "0901", "ngay_gui_ma": "2026-11-01"},
            {"ma_khach_hang": "0902", "ngay_gui_ma": "2026-11-01"},
        ]
    )
    built_demo = build_sme_household_panel(short_inv, short_camp, anonymize_ids=False)
    assert bool(built_demo["panel"]["has_demographics"].all()) is True
    assert set(built_demo["panel"]["age_desc"]) == {"18-24", "25-34", "35-44"}

    short_bundle = run_sme_full_bundle(short_inv, short_camp, anonymize_ids=True)
    assert short_bundle["forecast_available"] is False
    assert "8 tuần" in short_bundle["forecast_unavailable_reason"]


def test_load_sample_cafe_vn_csvs_loads_real_anonymized_cafe_dataset():
    from causalshield.sme_adapter import REAL_CAFE_VN_LABEL, load_sample_cafe_vn_csvs

    inv_df, camp_df = load_sample_cafe_vn_csvs()
    assert "Cafe" in REAL_CAFE_VN_LABEL
    assert len(inv_df) >= 30000
    assert len(camp_df) >= 300
    assert {"ma_khach_hang", "ngay_mua", "thanh_tien"}.issubset(inv_df.columns)
    assert "KHACH_LE" in set(inv_df["ma_khach_hang"].astype(str))
    non_walkin = [x for x in inv_df["ma_khach_hang"].astype(str).unique() if x != "KHACH_LE"]
    assert all(x.startswith("KH_") for x in non_walkin)



