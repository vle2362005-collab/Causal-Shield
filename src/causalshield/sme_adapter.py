"""Self-serve SME POS/CRM CSV adapter (KiotViet / Sapo / Haravan format in VND)."""

from __future__ import annotations

import hashlib
import inspect
from typing import Any
import numpy as np
import pandas as pd

from causalshield.causal_core import run_causal_analysis
from causalshield.optimizer import optimize_promotion_budget


REQUIRED_INVOICE_COLS: set[str] = {"ma_khach_hang", "ngay_mua", "thanh_tien"}
REQUIRED_CAMPAIGN_COLS: set[str] = {"ma_khach_hang"}


def hash_customer_id(raw_id: Any) -> str:
    """One-way SHA-256 anonymization of customer phone/ID (Nghị định 13/2023/NĐ-CP compliant)."""
    cleaned = str(raw_id).strip()
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:10].upper()
    return f"KH_{digest}"


def generate_sample_sme_csvs(
    n_customers: int = 300,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a realistic Vietnamese SME dataset (Invoices + Past Promo Recipients in VND).

    Simulates a 3-branch retail chain using KiotViet/Sapo where staff previously sent 50,000đ vouchers
    disproportionately to VIP regular shoppers (Sure Things), while medium-recency customers are the
    true Persuadables (+340,000đ incremental spend) and a small segment are Sleeping Dogs (-160,000đ).
    """
    rng = np.random.default_rng(random_state)
    branches = ["CN_Quan1", "CN_Quan7", "CN_ThuDuc"]
    categories = ["ChamSocDa", "TrangDiem", "ThucPhamBoSung"]
    campaign_date = pd.Timestamp("2026-11-01")

    invoice_rows: list[dict[str, Any]] = []
    campaign_rows: list[dict[str, Any]] = []

    for i in range(1, n_customers + 1):
        cust_id = f"090{1000000 + i:07d}"
        branch = str(rng.choice(branches, p=[0.4, 0.35, 0.25]))
        cat = str(rng.choice(categories, p=[0.5, 0.3, 0.2]))

        # Customer latent profile: 30% VIP Sure Things, 35% Persuadables, 25% Lost Causes, 10% Sleeping Dogs
        archetype = str(rng.choice(["VIP_Sure", "Persuadable", "Lost", "Sleeping"], p=[0.30, 0.35, 0.25, 0.10]))

        if archetype == "VIP_Sure":
            n_pre = int(rng.integers(6, 12))
            last_offset = int(rng.integers(2, 14))
            order_mean = 420_000.0
            treat_prob = 0.82  # Staff heavily over-targeted VIPs!
            base_post = 950_000.0
            true_lift = 0.0
        elif archetype == "Persuadable":
            n_pre = int(rng.integers(2, 6))
            last_offset = int(rng.integers(22, 65))
            order_mean = 240_000.0
            treat_prob = 0.38
            base_post = 180_000.0
            true_lift = 360_000.0
        elif archetype == "Sleeping":
            n_pre = int(rng.integers(4, 8))
            last_offset = int(rng.integers(5, 20))
            order_mean = 330_000.0
            treat_prob = 0.65
            base_post = 520_000.0
            true_lift = -180_000.0
        else:  # Lost Cause
            n_pre = int(rng.integers(1, 3))
            last_offset = int(rng.integers(55, 110))
            order_mean = 140_000.0
            treat_prob = 0.20
            base_post = 40_000.0
            true_lift = 10_000.0

        # Pre-campaign invoices (strictly before 2026-11-01)
        if n_pre > 1:
            earlier_offsets = rng.integers(last_offset + 3, 130, size=n_pre - 1)
            offsets = np.sort(np.append(earlier_offsets, last_offset))[::-1]
        else:
            offsets = np.array([last_offset])

        for off in offsets:
            dt = (campaign_date - pd.Timedelta(days=int(off))).strftime("%Y-%m-%d")
            amt = round(max(50_000.0, float(rng.normal(order_mean, 45_000.0))), -3)
            invoice_rows.append(
                {
                    "ma_khach_hang": cust_id,
                    "ngay_mua": dt,
                    "chi_nhanh": branch,
                    "nhom_hang": cat,
                    "thanh_tien": int(amt),
                }
            )

        treated = int(rng.random() < treat_prob)
        if treated == 1:
            campaign_rows.append(
                {
                    "ma_khach_hang": cust_id,
                    "ngay_gui_ma": "2026-11-01",
                    "ten_chien_dich": "Voucher_TriAn_40K",
                }
            )

        # Post-campaign spend (2026-11-01 to 2026-11-28)
        expected_post = max(0.0, base_post + treated * true_lift + float(rng.normal(0.0, 55_000.0)))
        if expected_post >= 60_000.0:
            n_post = 2 if expected_post > 450_000.0 else 1
            for _ in range(n_post):
                post_dt = (campaign_date + pd.Timedelta(days=int(rng.integers(1, 28)))).strftime("%Y-%m-%d")
                invoice_rows.append(
                    {
                        "ma_khach_hang": cust_id,
                        "ngay_mua": post_dt,
                        "chi_nhanh": branch,
                        "nhom_hang": cat,
                        "thanh_tien": int(round(expected_post / n_post, -3)),
                    }
                )

    return pd.DataFrame(invoice_rows), pd.DataFrame(campaign_rows)


def build_sme_household_panel(
    invoices_df: pd.DataFrame,
    campaign_df: pd.DataFrame,
    campaign_start_date: str | None = None,
    post_window_days: int = 30,
    anonymize_ids: bool = True,
) -> dict[str, Any]:
    """Convert raw SME POS invoices + campaign recipient list into a leakage-free CausalShield panel.

    Any customer in `invoices_df` (with history before `campaign_start_date`) who does NOT appear in
    `campaign_df` automatically becomes part of the Natural Control Group (`treated = 0`).
    """
    missing_inv = REQUIRED_INVOICE_COLS - set(invoices_df.columns)
    if missing_inv:
        raise ValueError(
            f"File Hóa đơn thiếu cột bắt buộc: {', '.join(sorted(missing_inv))}. "
            "Cần tối thiểu các cột: ma_khach_hang, ngay_mua, thanh_tien."
        )
    missing_camp = REQUIRED_CAMPAIGN_COLS - set(campaign_df.columns)
    if missing_camp:
        raise ValueError(
            f"File Danh sách khuyến mãi thiếu cột bắt buộc: {', '.join(sorted(missing_camp))}. "
            "Cần tối thiểu cột: ma_khach_hang."
        )

    inv = invoices_df.copy()
    camp = campaign_df.copy()

    inv["raw_id"] = inv["ma_khach_hang"].astype(str).str.strip()
    camp["raw_id"] = camp["ma_khach_hang"].astype(str).str.strip()
    inv["dt"] = pd.to_datetime(inv["ngay_mua"], errors="coerce")
    if inv["dt"].isna().all():
        raise ValueError("Cột `ngay_mua` không đúng định dạng ngày (ví dụ hợp lệ: 2026-10-25).")
    inv = inv.dropna(subset=["dt"]).copy()
    inv["thanh_tien"] = pd.to_numeric(inv["thanh_tien"], errors="coerce").fillna(0.0).clip(lower=0.0)

    if "chi_nhanh" not in inv.columns:
        inv["chi_nhanh"] = "CN_Chinh"
    if "nhom_hang" not in inv.columns:
        inv["nhom_hang"] = "TongHop"

    if campaign_start_date:
        start_ts = pd.to_datetime(campaign_start_date)
    elif "ngay_gui_ma" in camp.columns and not pd.to_datetime(camp["ngay_gui_ma"], errors="coerce").isna().all():
        start_ts = pd.to_datetime(camp["ngay_gui_ma"], errors="coerce").dropna().min()
    else:
        # Fallback: 75th percentile date of invoice history
        start_ts = inv["dt"].quantile(0.75)

    end_ts = start_ts + pd.Timedelta(days=int(post_window_days))

    pre_inv = inv[inv["dt"] < start_ts].copy()
    if pre_inv.empty:
        raise ValueError(
            f"Không có hóa đơn nào trước ngày bắt đầu chiến dịch ({start_ts.strftime('%Y-%m-%d')}) "
            "để làm lịch sử khách hàng (biến gây nhiễu Z)."
        )
    post_inv = inv[(inv["dt"] >= start_ts) & (inv["dt"] <= end_ts)].copy()

    # Pre-treatment customer universe (prevents survivorship bias from post-only new walk-ins)
    all_raw_ids = sorted(set(pre_inv["raw_id"].unique()) | set(camp["raw_id"].unique()))
    treated_set = set(camp["raw_id"].unique())

    pre_agg = (
        pre_inv.groupby("raw_id", as_index=False)
        .agg(
            last_dt=("dt", "max"),
            pre_frequency=("dt", "count"),
            pre_monetary=("thanh_tien", "sum"),
            pre_avg_basket=("thanh_tien", "mean"),
        )
    )
    pre_agg["pre_recency_days"] = (start_ts - pre_agg["last_dt"]).dt.days.clip(lower=1).astype(float)

    top_branch = (
        pre_inv.groupby(["raw_id", "chi_nhanh"], as_index=False)["thanh_tien"]
        .sum()
        .sort_values(["raw_id", "thanh_tien"], ascending=[True, False])
        .drop_duplicates("raw_id")[["raw_id", "chi_nhanh"]]
        .rename(columns={"chi_nhanh": "primary_store_cluster"})
    )
    top_cat = (
        pre_inv.groupby(["raw_id", "nhom_hang"], as_index=False)["thanh_tien"]
        .sum()
        .sort_values(["raw_id", "thanh_tien"], ascending=[True, False])
        .drop_duplicates("raw_id")[["raw_id", "nhom_hang"]]
        .rename(columns={"nhom_hang": "primary_department"})
    )

    post_agg = (
        post_inv.groupby("raw_id", as_index=False)
        .agg(
            outcome_sales=("thanh_tien", "sum"),
            post_orders=("dt", "count"),
        )
    )
    post_agg["outcome_retained"] = (post_agg["post_orders"] > 0).astype(int)

    base = pd.DataFrame({"raw_id": all_raw_ids})
    base["household_key"] = np.arange(1, len(base) + 1, dtype=int)
    base["customer_display_id"] = base["raw_id"].map(hash_customer_id) if anonymize_ids else base["raw_id"]
    base["treated"] = base["raw_id"].isin(treated_set).astype(int)

    panel = (
        base.merge(pre_agg.drop(columns=["last_dt"]), on="raw_id", how="left")
        .merge(top_branch, on="raw_id", how="left")
        .merge(top_cat, on="raw_id", how="left")
        .merge(post_agg[["raw_id", "outcome_sales", "outcome_retained"]], on="raw_id", how="left")
    )

    max_rec = float(panel["pre_recency_days"].max()) if panel["pre_recency_days"].notna().any() else 90.0
    panel["pre_recency_days"] = panel["pre_recency_days"].fillna(max_rec + 15.0)
    panel["pre_frequency"] = panel["pre_frequency"].fillna(0.0)
    panel["pre_monetary"] = panel["pre_monetary"].fillna(0.0)
    panel["pre_avg_basket"] = panel["pre_avg_basket"].fillna(0.0)
    panel["pre_coupon_redemptions"] = 0.0
    panel["pre_prior_campaigns"] = 0.0
    panel["pre_display_exposure"] = 0.0
    panel["pre_mailer_exposure"] = 0.0
    panel["primary_store_cluster"] = panel["primary_store_cluster"].fillna("CN_Chinh").astype(str)
    panel["primary_department"] = panel["primary_department"].fillna("TongHop").astype(str)
    panel["outcome_sales"] = panel["outcome_sales"].fillna(0.0)
    panel["outcome_retained"] = panel["outcome_retained"].fillna(0).astype(int)
    panel["age_desc"] = "Unknown"
    panel["income_desc"] = "Unknown"
    panel["household_size_desc"] = "Unknown"
    panel["has_demographics"] = False

    if anonymize_ids:
        panel = panel.drop(columns=["raw_id"])

    n_tr = int(panel["treated"].sum())
    n_ct = int(len(panel) - n_tr)
    if n_tr < 1 or n_ct < 1:
        raise ValueError(
            f"Cần có cả khách nhận khuyến mãi và khách thuộc Nhóm đối chứng (không nhận mã). "
            f"Hiện có: {n_tr} nhận mã, {n_ct} đối chứng."
        )

    summary = {
        "campaign_start_date": start_ts.strftime("%Y-%m-%d"),
        "post_end_date": end_ts.strftime("%Y-%m-%d"),
        "n_customers": int(len(panel)),
        "n_treated": n_tr,
        "n_control": n_ct,
        "anonymized": bool(anonymize_ids),
    }
    return {"panel": panel, "summary": summary}


def run_sme_quick_analysis(
    invoices_df: pd.DataFrame,
    campaign_df: pd.DataFrame,
    voucher_cost: float = 40_000.0,
    margin_rate: float = 0.35,
    budget: float = 3_000_000.0,
    campaign_start_date: str | None = None,
    post_window_days: int = 30,
    anonymize_ids: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """End-to-end self-serve CausalShield pipeline for an SME uploading 2 POS/CRM CSVs."""
    built = build_sme_household_panel(
        invoices_df=invoices_df,
        campaign_df=campaign_df,
        campaign_start_date=campaign_start_date,
        post_window_days=post_window_days,
        anonymize_ids=anonymize_ids,
    )
    panel = built["panel"]
    if built["summary"]["n_treated"] < 2 or built["summary"]["n_control"] < 2:
        raise ValueError("Cần tối thiểu 2 khách nhận khuyến mãi và 2 khách thuộc Nhóm đối chứng để chạy mô hình nhân quả.")
    breakeven = float(voucher_cost / max(margin_rate, 0.01))

    if "breakeven_lift" in inspect.signature(run_causal_analysis).parameters:
        causal_res = run_causal_analysis(
            panel,
            breakeven_lift=breakeven,
            random_state=random_state,
        )
    else:
        causal_res = run_causal_analysis(
            panel,
            random_state=random_state,
        )
        hh_tmp = causal_res["household_cate"].copy()
        cate_vals = hh_tmp["cate"].to_numpy(dtype=float)
        base_vals = hh_tmp["baseline_spend_pred"].to_numpy(dtype=float)
        y_std = float(np.std(panel["outcome_sales"].to_numpy(dtype=float)))
        neg_thresh = -max(1.0, min(0.5 * breakeven, 0.15 * max(y_std, 1.0)))
        med_base = float(np.median(base_vals))
        hh_tmp["uplift_segment"] = np.where(
            cate_vals > breakeven,
            "Persuadables",
            np.where(
                cate_vals < neg_thresh,
                "Sleeping Dogs",
                np.where(base_vals >= med_base, "Sure Things", "Lost Causes"),
            ),
        )
        causal_res["household_cate"] = hh_tmp
    hh_cate = causal_res["household_cate"]
    opt_res = optimize_promotion_budget(
        hh_cate,
        budget=budget,
        margin_rate=margin_rate,
        campaign_cost=voucher_cost,
    )

    sel = opt_res["selected_households"].copy()
    rec_targets = (
        sel[sel["selected"]]
        .sort_values("expected_net_profit", ascending=False)[
            [
                "customer_display_id",
                "primary_store_cluster",
                "primary_department",
                "pre_monetary",
                "pre_recency_days",
                "cate",
                "expected_net_profit",
                "uplift_segment",
            ]
        ]
        .reset_index(drop=True)
    )

    avoid = sel[sel["uplift_segment"].isin(["Sure Things", "Sleeping Dogs"])].copy()
    avoid["ly_do_khong_gui_ma"] = np.where(
        avoid["uplift_segment"] == "Sure Things",
        "Khách VIP vốn tự mua — tặng mã làm mất không biên lợi nhuận",
        "Nhóm nhạy cảm quảng cáo (Sleeping Dogs) — gửi tin dễ gây phản cảm/giảm mua",
    )
    avoid_targets = (
        avoid.sort_values("uplift_segment")[
            [
                "customer_display_id",
                "primary_store_cluster",
                "pre_monetary",
                "cate",
                "uplift_segment",
                "ly_do_khong_gui_ma",
            ]
        ]
        .reset_index(drop=True)
    )

    return {
        "panel_summary": built["summary"],
        "causal": causal_res,
        "optimization": opt_res,
        "recommended_targets": rec_targets,
        "avoid_targets": avoid_targets,
    }
