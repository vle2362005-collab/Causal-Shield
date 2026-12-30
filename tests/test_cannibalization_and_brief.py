"""Tests for Phase 2: Two-Way Fixed Effects Promo Cannibalization, Monday Action Brief, and KiotViet/UCI column mapper."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causalshield.cannibalization import analyze_panel_cannibalization
from causalshield.brief_exporter import generate_monday_action_brief_html
from causalshield.sme_adapter import build_sme_household_panel


def test_two_way_fe_cannibalization_recovers_direct_lift_and_negative_cross_brand_steal():
    rng = np.random.default_rng(42)
    rows = []
    for store_id in range(1, 16):
        store_fe = store_id * 10.0
        for week_no in range(1, 25):
            week_fe = 15.0 * np.sin(week_no / 4.0)
            nat_promo = float(rng.uniform(0.0, 0.8))
            priv_promo = float(rng.uniform(0.0, 0.5))
            # True DGP: promoting National brand boosts National sales +120, steals -45 from Private brand -> Net +75
            nat_sales = 200.0 + store_fe + week_fe + 120.0 * nat_promo - 20.0 * priv_promo + rng.normal(0, 3.0)
            priv_sales = 110.0 + 0.5 * store_fe + 0.5 * week_fe - 45.0 * nat_promo + 60.0 * priv_promo + rng.normal(0, 2.5)
            rows.append(
                {
                    "store_id": f"S{store_id}",
                    "week_no": week_no,
                    "commodity_desc": "SOFT DRINKS",
                    "nat_promo_rate": nat_promo,
                    "priv_promo_rate": priv_promo,
                    "nat_sales": max(0.0, nat_sales),
                    "priv_sales": max(0.0, priv_sales),
                }
            )
    df = pd.DataFrame(rows)
    res = analyze_panel_cannibalization(df)
    tbl = res["commodity_table"].set_index("commodity_desc")

    assert "SOFT DRINKS" in tbl.index
    row = tbl.loc["SOFT DRINKS"]
    assert 100.0 <= row["direct_lift_per_full_promo"] <= 140.0
    assert -60.0 <= row["cross_brand_effect"] <= -30.0
    assert 55.0 <= row["net_category_lift"] <= 95.0
    assert 25.0 <= row["cannibalization_ratio_pct"] <= 50.0
    assert "ăn thịt" in row["verdict_vi"].lower()


def test_monday_action_brief_escapes_xss_and_includes_three_action_sections():
    html_doc = generate_monday_action_brief_html(
        business_name="Chuỗi Mỹ Phẩm <script>alert(1)</script>",
        currency="VND",
        top_alert_label="CN_Quan7 | ChamSocDa",
        n_alerts=4,
        top_shap_driver="Tỷ lệ trưng bày giảm",
        n_persuadables_selected=75,
        n_excluded_vips_dogs=112,
        budget_text="3,000,000 đ",
        net_profit_text="+4,301,218 đ",
        roi_text="+143.4%",
        fairness_status="PASS (Đã bật Ràng buộc Công bằng 4/5)",
        cannibalization_note="Ngành Nước giải khát có tỷ lệ tự ăn thịt nội bộ 31%.",
    )
    assert "<script>" not in html_doc
    assert "&lt;script&gt;" in html_doc
    assert "HÀNH ĐỘNG 1" in html_doc
    assert "HÀNH ĐỘNG 2" in html_doc
    assert "HÀNH ĐỘNG 3" in html_doc
    assert "CN_Quan7 | ChamSocDa" in html_doc


def test_sme_adapter_auto_maps_vietnamese_kiotviet_diacritics_and_uci_online_retail_columns():
    # 1. KiotViet / Sapo Vietnamese headers with diacritics
    kv_inv = pd.DataFrame(
        [
            {"Số điện thoại": "0909111222", "Ngày chứng từ": "2026-10-10", "Khách cần trả": "350,000", "Chi nhánh": "Quận 1", "Nhóm hàng": "Sữa rửa mặt"},
            {"Số điện thoại": "0909333444", "Ngày chứng từ": "2026-10-12", "Khách cần trả": "420,000", "Chi nhánh": "Quận 7", "Nhóm hàng": "Kem chống nắng"},
            {"Số điện thoại": "0909111222", "Ngày chứng từ": "2026-11-05", "Khách cần trả": "680,000", "Chi nhánh": "Quận 1", "Nhóm hàng": "Sữa rửa mặt"},
            {"Số điện thoại": "0909333444", "Ngày chứng từ": "2026-11-06", "Khách cần trả": "200,000", "Chi nhánh": "Quận 7", "Nhóm hàng": "Kem chống nắng"},
        ]
    )
    kv_camp = pd.DataFrame([{"Số điện thoại": "0909111222", "Ngày gửi": "2026-11-01"}])
    res_kv = build_sme_household_panel(kv_inv, kv_camp, anonymize_ids=True)
    assert res_kv["summary"]["n_customers"] == 2
    assert res_kv["summary"]["n_treated"] == 1
    assert res_kv["summary"]["n_control"] == 1

    # 2. UCI Online Retail style headers (CustomerID, InvoiceDate, Quantity * UnitPrice, Country, Description)
    uci_inv = pd.DataFrame(
        [
            {"CustomerID": "17850", "InvoiceDate": "2011-10-05 08:26", "Quantity": 6, "UnitPrice": 2.55, "Country": "United Kingdom", "Description": "LANTERN"},
            {"CustomerID": "13047", "InvoiceDate": "2011-10-07 09:10", "Quantity": 4, "UnitPrice": 3.75, "Country": "United Kingdom", "Description": "MUG"},
            {"CustomerID": "17850", "InvoiceDate": "2011-11-04 10:00", "Quantity": 12, "UnitPrice": 2.55, "Country": "United Kingdom", "Description": "LANTERN"},
        ]
    )
    uci_camp = pd.DataFrame([{"CustomerID": "17850", "CampaignDate": "2011-11-01"}])
    res_uci = build_sme_household_panel(uci_inv, uci_camp, anonymize_ids=True)
    assert res_uci["summary"]["n_customers"] == 2
    assert float(res_uci["panel"]["pre_monetary"].max()) == round(6 * 2.55, 2)


def test_real_uci_online_retail_sample_csvs_load_and_build_panel():
    from pathlib import Path

    sample_dir = Path(__file__).resolve().parents[1] / "data" / "sample_real_uci_sme"
    inv_path = sample_dir / "uci_online_retail_invoices.csv"
    camp_path = sample_dir / "uci_campaign_recipients.csv"
    assert inv_path.is_file() and camp_path.is_file()

    inv_df = pd.read_csv(inv_path)
    camp_df = pd.read_csv(camp_path)
    assert {"InvoiceNo", "CustomerID", "InvoiceDate", "Quantity", "UnitPrice", "UnitPrice_GBP", "Country"}.issubset(
        inv_df.columns
    )
    res = build_sme_household_panel(inv_df, camp_df, anonymize_ids=True)
    assert res["summary"]["n_customers"] == 360
    assert res["summary"]["n_treated"] >= 100
    assert res["summary"]["n_control"] >= 100


def test_real_cafe_vn_sample_csvs_load_with_zero_pii_and_build_panel():
    from pathlib import Path

    sample_dir = Path(__file__).resolve().parents[1] / "data" / "sample_real_cafe_vn"
    inv_path = sample_dir / "cafe_doc_la_invoices_sha256.csv"
    camp_path = sample_dir / "cafe_doc_la_placebo_vip_log.csv"
    assert inv_path.is_file() and camp_path.is_file()

    inv_df = pd.read_csv(inv_path)
    camp_df = pd.read_csv(camp_path)
    assert {"ma_khach_hang", "ngay_mua", "thanh_tien", "chi_nhanh", "nhom_hang"}.issubset(inv_df.columns)
    valid_ids = inv_df["ma_khach_hang"].astype(str).str.startswith("KH_") | (inv_df["ma_khach_hang"].astype(str) == "KHACH_LE")
    assert valid_ids.all()
    assert len(inv_df) >= 30000

    res = build_sme_household_panel(inv_df, camp_df, anonymize_ids=True)
    assert res["summary"]["n_customers"] >= 700
    assert res["summary"]["n_treated"] >= 250
    assert res["summary"]["n_control"] >= 300

    from causalshield.sme_adapter import run_sme_full_bundle

    bundle = run_sme_full_bundle(inv_df, camp_df, voucher_cost=15000.0, margin_rate=0.55, budget=1500000.0)
    assert bundle["forecast_available"] is True
    assert bundle["forecast"]["metrics"]["n_alerts"] >= 1
    assert bundle["forecast"]["metrics"]["false_alarm_rate"] <= 0.05
    assert bundle["forecast"]["metrics"]["lgbm_wape"] < bundle["forecast"]["metrics"]["naive_wape"]

