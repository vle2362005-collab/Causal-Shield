"""Self-serve SME POS/CRM CSV adapter (KiotViet / Sapo / Haravan format in VND)."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import re
from typing import Any
import numpy as np
import pandas as pd

from causalshield.causal_core import run_causal_analysis
from causalshield.forecasting import run_conformal_early_warning
from causalshield.optimizer import optimize_promotion_budget


REQUIRED_INVOICE_COLS: set[str] = {"ma_khach_hang", "ngay_mua", "thanh_tien"}
REQUIRED_CAMPAIGN_COLS: set[str] = {"ma_khach_hang"}

_GENERIC_WALKIN_IDS: set[str] = {
    "khach_le",
    "khach le",
    "khách lẻ",
    "walkin",
    "walk-in",
    "walk_in",
    "vang_lai",
    "vang lai",
    "vãng lai",
    "guest",
    "anonymous",
}

SYNTHETIC_SME_BENCHMARK_LABEL: str = (
    "Bộ Mô phỏng Chuẩn POS SME Việt Nam (Synthetic Benchmark · 300 khách · 3 chi nhánh TP.HCM · VNĐ)"
)

REAL_CAFE_VN_LABEL: str = (
    "Dữ liệu POS Thực tế — Quán Cafe Việt Nam (31.900 hóa đơn · 11 nhóm món · Đã ẩn danh SHA-256 · VNĐ)"
)


def load_sample_cafe_vn_csvs(repo_root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the pre-anonymized real Vietnamese Cafe POS dataset (31,900 orders + VIP Placebo check)."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    sample_dir = root / "data" / "sample_real_cafe_vn"
    inv_path = sample_dir / "cafe_doc_la_invoices_sha256.csv"
    camp_path = sample_dir / "cafe_doc_la_placebo_vip_log.csv"
    if not inv_path.is_file() or not camp_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu mẫu Quán Cafe VN tại {sample_dir}")
    return pd.read_csv(inv_path), pd.read_csv(camp_path)

_INVOICE_COL_ALIASES: dict[str, tuple[str, ...]] = {
    "ma_khach_hang": (
        "ma_khach_hang",
        "mã khách hàng",
        "ma khach hang",
        "mã kh",
        "ma kh",
        "số điện thoại",
        "so dien thoai",
        "điện thoại",
        "dien thoai",
        "sdt",
        "sđt",
        "customerid",
        "customer_id",
        "customer id",
    ),
    "ngay_mua": (
        "ngay_mua",
        "ngày mua",
        "ngay mua",
        "ngày chứng từ",
        "ngay chung tu",
        "ngày bán",
        "ngay ban",
        "thời gian",
        "thoi gian",
        "ngày tạo",
        "ngay tao",
        "invoicedate",
        "invoice_date",
        "invoice date",
        "date",
    ),
    "thanh_tien": (
        "thanh_tien",
        "thành tiền",
        "thanh tien",
        "khách cần trả",
        "khach can tra",
        "tổng tiền hàng",
        "tong tien hang",
        "tổng cộng",
        "tong cong",
        "doanh thu",
        "amount",
        "total",
        "sales",
        "sales_value",
    ),
    "chi_nhanh": (
        "chi_nhanh",
        "chi nhánh",
        "chi nhanh",
        "cửa hàng",
        "cua hang",
        "store",
        "store_id",
        "branch",
        "region",
        "country",
    ),
    "nhom_hang": (
        "nhom_hang",
        "nhóm hàng",
        "nhom hang",
        "ngành hàng",
        "nganh hang",
        "danh mục",
        "danh muc",
        "category",
        "department",
        "description",
    ),
    "do_tuoi": ("do_tuoi", "độ tuổi", "do tuoi", "age", "age_desc"),
    "thu_nhap": ("thu_nhap", "thu nhập", "thu nhap", "income", "income_desc"),
}

_QTY_ALIASES: tuple[str, ...] = ("quantity", "qty", "so_luong", "số lượng", "so luong")
_PRICE_ALIASES: tuple[str, ...] = ("unitprice", "unit_price", "unit price", "price", "don_gia", "đơn giá", "don gia")

_CAMPAIGN_COL_ALIASES: dict[str, tuple[str, ...]] = {
    "ma_khach_hang": _INVOICE_COL_ALIASES["ma_khach_hang"],
    "ngay_gui_ma": (
        "ngay_gui_ma",
        "ngày gửi mã",
        "ngay gui ma",
        "ngày gửi",
        "ngay gui",
        "campaigndate",
        "campaign_date",
        "campaign date",
        "sent_date",
    ),
    "ten_chien_dich": ("ten_chien_dich", "tên chiến dịch", "ten chien dich", "campaign", "campaign_name"),
}


def _clean_money_series(series: pd.Series) -> pd.Series:
    """Parse numeric or formatted currency strings ('350,000', '350.000 đ', '2.55') cleanly."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0.0)

    def _parse_val(val: Any) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return 0.0
        txt = str(val).strip()
        if not txt or txt.lower() in {"nan", "none", "null"}:
            return 0.0
        txt = re.sub(r"[đ₫$€£\s]|vnd|usd", "", txt, flags=re.IGNORECASE)
        txt = txt.replace(",", "")
        if re.match(r"^[+-]?\d{1,3}(\.\d{3})+$", txt):
            txt = txt.replace(".", "")
        try:
            return float(txt)
        except ValueError:
            return 0.0

    return series.map(_parse_val).astype(float)


def _clean_id_series(series: pd.Series) -> pd.Series:
    """Normalize customer phone/ID strings, stripping float '.0' suffixes and flagging missing IDs as empty."""
    def _norm(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        s = str(v).strip()
        if s.lower() in {"", "nan", "none", "null", "<na>"}:
            return ""
        return re.sub(r"\.0$", "", s)

    return series.map(_norm)


def normalize_sme_columns(
    invoices_df: pd.DataFrame,
    campaign_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Auto-map Vietnamese KiotViet/Sapo diacritic headers and English UCI Online Retail headers."""
    inv = invoices_df.copy()
    lower_to_orig = {str(c).strip().lower(): c for c in inv.columns}

    rename_inv: dict[Any, str] = {}
    for canonical, aliases in _INVOICE_COL_ALIASES.items():
        if canonical in inv.columns:
            continue
        for alias in aliases:
            if alias in lower_to_orig:
                rename_inv[lower_to_orig[alias]] = canonical
                break
    if rename_inv:
        inv = inv.rename(columns=rename_inv)

    # UCI Online Retail support: synthesize `thanh_tien = Quantity * UnitPrice` when total column is absent
    if "thanh_tien" not in inv.columns:
        lower_after = {str(c).strip().lower(): c for c in inv.columns}
        qty_col = next((lower_after[a] for a in _QTY_ALIASES if a in lower_after), None)
        price_col = next((lower_after[a] for a in _PRICE_ALIASES if a in lower_after), None)
        if qty_col is not None and price_col is not None:
            qty_num = _clean_money_series(inv[qty_col])
            price_num = _clean_money_series(inv[price_col])
            inv["thanh_tien"] = (qty_num * price_num).round(4)

    if "thanh_tien" in inv.columns:
        inv["thanh_tien"] = _clean_money_series(inv["thanh_tien"])

    if "ma_khach_hang" in inv.columns:
        inv["ma_khach_hang"] = _clean_id_series(inv["ma_khach_hang"])
        inv = inv[inv["ma_khach_hang"] != ""].copy()

    if campaign_df is None:
        return inv, None

    camp = campaign_df.copy()
    camp_lower = {str(c).strip().lower(): c for c in camp.columns}
    rename_camp: dict[Any, str] = {}
    for canonical, aliases in _CAMPAIGN_COL_ALIASES.items():
        if canonical in camp.columns:
            continue
        for alias in aliases:
            if alias in camp_lower:
                rename_camp[camp_lower[alias]] = canonical
                break
    if rename_camp:
        camp = camp.rename(columns=rename_camp)
    if "ma_khach_hang" in camp.columns:
        camp["ma_khach_hang"] = _clean_id_series(camp["ma_khach_hang"])
        camp = camp[camp["ma_khach_hang"] != ""].copy()

    return inv, camp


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
    age_groups = ["18-24", "25-34", "35-44", "45+"]
    inc_groups = ["Duoi_10Tr", "10_20Tr", "Tren_20Tr"]
    campaign_date = pd.Timestamp("2026-11-01")
    history_days = 140  # 20 full pre-campaign weeks + 4 full post-campaign weeks = 24 weeks

    invoice_rows: list[dict[str, Any]] = []
    campaign_rows: list[dict[str, Any]] = []

    for i in range(1, n_customers + 1):
        cust_id = f"090{1000000 + i:07d}"
        branch = str(rng.choice(branches, p=[0.38, 0.37, 0.25]))
        cat = str(rng.choice(categories, p=[0.48, 0.32, 0.20]))

        has_demo = bool(rng.random() < 0.65)
        age_val = str(rng.choice(age_groups, p=[0.22, 0.42, 0.24, 0.12])) if has_demo else "Unknown"
        inc_val = str(rng.choice(inc_groups, p=[0.28, 0.46, 0.26])) if has_demo else "Unknown"

        # Customer latent profile: 30% VIP Sure Things, 35% Persuadables, 25% Lost Causes, 10% Sleeping Dogs
        archetype = str(rng.choice(["VIP_Sure", "Persuadable", "Lost", "Sleeping"], p=[0.30, 0.35, 0.25, 0.10]))

        if archetype == "VIP_Sure":
            last_offset = int(rng.integers(2, 13))
            step_days = int(rng.integers(12, 16))
            offsets = np.arange(last_offset, history_days, step_days)
            order_mean = 420_000.0
            treat_prob = 0.82  # Staff heavily over-targeted VIPs!
            base_post = 960_000.0
            true_lift = 0.0
        elif archetype == "Persuadable":
            last_offset = int(rng.integers(22, 56))
            step_days = int(rng.integers(24, 34))
            offsets = np.arange(last_offset, history_days, step_days)
            order_mean = 240_000.0
            treat_prob = 0.38
            base_post = 190_000.0
            true_lift = 360_000.0
        elif archetype == "Sleeping":
            last_offset = int(rng.integers(5, 19))
            step_days = int(rng.integers(18, 25))
            offsets = np.arange(last_offset, history_days, step_days)
            order_mean = 330_000.0
            treat_prob = 0.65
            base_post = 520_000.0
            true_lift = -180_000.0
        else:  # Lost Cause
            last_offset = int(rng.integers(55, 115))
            n_extra = int(rng.integers(0, 2))
            if n_extra > 0 and last_offset + 25 < history_days:
                offsets = np.array([last_offset, int(rng.integers(last_offset + 20, history_days))])
            else:
                offsets = np.array([last_offset])
            order_mean = 150_000.0
            treat_prob = 0.20
            base_post = 45_000.0
            true_lift = 10_000.0

        for off in np.sort(offsets)[::-1]:
            jitter_off = int(np.clip(int(off) + int(rng.integers(-2, 3)), 1, history_days))
            dt = (campaign_date - pd.Timedelta(days=jitter_off)).strftime("%Y-%m-%d")
            amt = round(max(50_000.0, float(rng.normal(order_mean, 35_000.0))), -3)
            invoice_rows.append(
                {
                    "ma_khach_hang": cust_id,
                    "ngay_mua": dt,
                    "chi_nhanh": branch,
                    "nhom_hang": cat,
                    "thanh_tien": int(amt),
                    "do_tuoi": age_val,
                    "thu_nhap": inc_val,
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

        # Post-campaign spend (2026-11-01 to 2026-11-28 = 4 full weeks)
        expected_post = max(0.0, base_post + treated * true_lift + float(rng.normal(0.0, 50_000.0)))
        if expected_post >= 60_000.0:
            n_post = 2 if expected_post > 450_000.0 else 1
            for p_idx in range(n_post):
                if n_post == 2:
                    day_off = int(rng.integers(0, 14)) if p_idx == 0 else int(rng.integers(14, 28))
                else:
                    day_off = int(rng.integers(0, 28))
                order_val = expected_post / n_post
                # Localized competitor shock in CN_Quan7 | ChamSocDa during the final 2 weeks (days 14..27)
                if branch == "CN_Quan7" and cat == "ChamSocDa" and day_off >= 14:
                    order_val *= 0.28
                if order_val >= 40_000.0:
                    post_dt = (campaign_date + pd.Timedelta(days=day_off)).strftime("%Y-%m-%d")
                    invoice_rows.append(
                        {
                            "ma_khach_hang": cust_id,
                            "ngay_mua": post_dt,
                            "chi_nhanh": branch,
                            "nhom_hang": cat,
                            "thanh_tien": int(round(order_val, -3)),
                            "do_tuoi": age_val,
                            "thu_nhap": inc_val,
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
    inv_norm, camp_norm = normalize_sme_columns(invoices_df, campaign_df)
    assert camp_norm is not None

    missing_inv = REQUIRED_INVOICE_COLS - set(inv_norm.columns)
    if missing_inv:
        raise ValueError(
            f"File Hóa đơn thiếu cột bắt buộc: {', '.join(sorted(missing_inv))}. "
            "Cần tối thiểu các cột: ma_khach_hang (hoặc Số điện thoại / CustomerID), "
            "ngay_mua (hoặc Ngày chứng từ / InvoiceDate), thanh_tien (hoặc Khách cần trả / Quantity + UnitPrice)."
        )
    missing_camp = REQUIRED_CAMPAIGN_COLS - set(camp_norm.columns)
    if missing_camp:
        raise ValueError(
            f"File Danh sách khuyến mãi thiếu cột bắt buộc: {', '.join(sorted(missing_camp))}. "
            "Cần tối thiểu cột: ma_khach_hang (hoặc Số điện thoại / CustomerID)."
        )

    inv = inv_norm
    camp = camp_norm

    inv["raw_id"] = inv["ma_khach_hang"].astype(str).str.strip()
    camp["raw_id"] = camp["ma_khach_hang"].astype(str).str.strip()
    # Exclude generic POS walk-in placeholders (e.g., KiotViet 'Khách lẻ' / 'KHACH_LE') from individual
    # customer CATE modeling — walk-ins still count 100% toward store-level revenue in Tab 1 weekly panel.
    walkin_mask = inv["raw_id"].str.lower().isin(_GENERIC_WALKIN_IDS)
    n_walkin_orders = int(walkin_mask.sum())
    if n_walkin_orders > 0 and (~walkin_mask).any():
        inv = inv[~walkin_mask].copy()
    camp = camp[~camp["raw_id"].str.lower().isin(_GENERIC_WALKIN_IDS)].copy()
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

    # Extract optional demographic columns (`do_tuoi`/`age_desc`, `thu_nhap`/`income_desc`) if provided
    age_map: dict[str, str] = {}
    inc_map: dict[str, str] = {}
    for src_df in (inv, camp):
        for age_col in ("do_tuoi", "age_desc"):
            if age_col in src_df.columns:
                sub = src_df[["raw_id", age_col]].dropna().drop_duplicates("raw_id")
                for r_id, val in zip(sub["raw_id"], sub[age_col]):
                    sval = str(val).strip()
                    if sval and sval.lower() not in {"nan", "none", "unknown", ""}:
                        age_map[str(r_id)] = sval
        for inc_col in ("thu_nhap", "income_desc"):
            if inc_col in src_df.columns:
                sub = src_df[["raw_id", inc_col]].dropna().drop_duplicates("raw_id")
                for r_id, val in zip(sub["raw_id"], sub[inc_col]):
                    sval = str(val).strip()
                    if sval and sval.lower() not in {"nan", "none", "unknown", ""}:
                        inc_map[str(r_id)] = sval

    panel["age_desc"] = panel["raw_id"].map(lambda k: age_map.get(str(k), "Unknown"))
    panel["income_desc"] = panel["raw_id"].map(lambda k: inc_map.get(str(k), "Unknown"))
    panel["household_size_desc"] = "Unknown"
    panel["has_demographics"] = (panel["age_desc"] != "Unknown") | (panel["income_desc"] != "Unknown")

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


def build_sme_weekly_panel(
    invoices_df: pd.DataFrame,
    campaign_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Aggregate raw SME POS invoices into contiguous weekly `(store_cluster, department, week_no)` series."""
    inv, camp_norm = normalize_sme_columns(invoices_df, campaign_df)
    missing_inv = REQUIRED_INVOICE_COLS - set(inv.columns)
    if missing_inv:
        raise ValueError(f"File Hóa đơn thiếu cột bắt buộc: {', '.join(sorted(missing_inv))}.")
    campaign_df = camp_norm
    inv["raw_id"] = inv["ma_khach_hang"].astype(str).str.strip()
    inv["dt"] = pd.to_datetime(inv["ngay_mua"], errors="coerce")
    inv = inv.dropna(subset=["dt"]).copy()
    if inv.empty:
        raise ValueError("Không có dòng hóa đơn hợp lệ sau khi chuẩn hóa ngày mua.")

    inv["thanh_tien"] = pd.to_numeric(inv["thanh_tien"], errors="coerce").fillna(0.0).clip(lower=0.0)
    inv["store_cluster"] = inv["chi_nhanh"].fillna("CN_Chinh").astype(str) if "chi_nhanh" in inv.columns else "CN_Chinh"
    inv["department"] = inv["nhom_hang"].fillna("TongHop").astype(str) if "nhom_hang" in inv.columns else "TongHop"

    min_dt = inv["dt"].min().normalize()
    max_dt = inv["dt"].max().normalize()
    inv["week_no"] = ((inv["dt"].dt.normalize() - min_dt).dt.days // 7) + 1

    max_w = int(inv["week_no"].max())
    max_w_start = min_dt + pd.Timedelta(days=(max_w - 1) * 7)
    if max_w > 8 and (max_dt - max_w_start).days < 5:
        inv = inv[inv["week_no"] < max_w].copy()

    promo_weeks: set[int] = set()
    treated_ids: set[str] = set()
    if campaign_df is not None and "ma_khach_hang" in campaign_df.columns:
        treated_ids = set(campaign_df["ma_khach_hang"].astype(str).str.strip().unique())
        if "ngay_gui_ma" in campaign_df.columns:
            c_dts = pd.to_datetime(campaign_df["ngay_gui_ma"], errors="coerce").dropna()
            for c_dt in c_dts:
                w_idx = int(((c_dt.normalize() - min_dt).days // 7) + 1)
                promo_weeks.add(w_idx)

    inv["is_treated_cust"] = inv["raw_id"].isin(treated_ids).astype(float)
    weekly = (
        inv.groupby(["store_cluster", "department", "week_no"], as_index=False)
        .agg(
            sales_value=("thanh_tien", "sum"),
            quantity=("thanh_tien", "count"),
            active_households=("raw_id", "nunique"),
            treated_share=("is_treated_cust", "mean"),
        )
    )
    weekly["display_rate"] = 0.0
    weekly["mailer_rate"] = np.where(weekly["week_no"].isin(promo_weeks), weekly["treated_share"], 0.0)
    weekly = weekly.drop(columns=["treated_share"]).sort_values(["store_cluster", "department", "week_no"]).reset_index(drop=True)

    return {
        "weekly_df": weekly,
        "n_unique_weeks": int(weekly["week_no"].nunique()),
        "n_invoices": int(len(invoices_df)),
        "min_date": min_dt.strftime("%Y-%m-%d"),
        "max_date": max_dt.strftime("%Y-%m-%d"),
    }


def run_sme_full_bundle(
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
    """Build complete 5-tab CausalShield bundle (Conformal Tab 1 + Causal Tab 2 + Optimizer Tab 3/5 + Fairness Tab 4) in VND."""
    quick = run_sme_quick_analysis(
        invoices_df=invoices_df,
        campaign_df=campaign_df,
        voucher_cost=voucher_cost,
        margin_rate=margin_rate,
        budget=budget,
        campaign_start_date=campaign_start_date,
        post_window_days=post_window_days,
        anonymize_ids=anonymize_ids,
        random_state=random_state,
    )
    wk_info = build_sme_weekly_panel(invoices_df=invoices_df, campaign_df=campaign_df)
    n_weeks = wk_info["n_unique_weeks"]

    forecast_res: dict[str, Any] | None = None
    forecast_available = False
    forecast_reason = ""

    if n_weeks >= 8:
        eff_window = min(12, max(2, n_weeks // 5))
        try:
            forecast_res = run_conformal_early_warning(
                wk_info["weekly_df"],
                alpha=0.10,
                test_weeks=eff_window,
                cal_weeks=eff_window,
                min_series_weeks=min(6, max(4, n_weeks // 2)),
                random_state=random_state,
            )
            forecast_available = True
        except ValueError as exc:
            forecast_reason = str(exc)
    else:
        forecast_reason = (
            f"Cần tối thiểu 8 tuần lịch sử hóa đơn để chạy mô hình Cảnh báo sớm Conformal ở Tab 1 "
            f"(file hiện tại có {n_weeks} tuần: {wk_info['min_date']} → {wk_info['max_date']}). "
            "Các Tab 2, 3, 4 và 5 vẫn hoạt động đầy đủ trên dữ liệu của bạn!"
        )

    return {
        **quick,
        "n_invoices": wk_info["n_invoices"],
        "n_unique_weeks": n_weeks,
        "invoice_min_date": wk_info["min_date"],
        "invoice_max_date": wk_info["max_date"],
        "forecast_available": forecast_available,
        "forecast_unavailable_reason": forecast_reason,
        "forecast": forecast_res,
    }
