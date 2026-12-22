"""CausalShield 5-Tab Interactive Dashboard (Global Data Source Switcher: Benchmark USD & Live SME CSV VND)."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_SRC_DIR = str((Path(__file__).resolve().parents[1] / "src").resolve())


def _sync_local_package(src_dir: str, pkg_name: str = "causalshield") -> None:
    """Ensure local `src/causalshield` takes precedence and evict stale hot-reloaded modules on Streamlit Cloud."""
    if not sys.path or sys.path[0] != src_dir:
        if src_dir in sys.path:
            sys.path.remove(src_dir)
        sys.path.insert(0, src_dir)

    pkg_dir = (Path(src_dir) / pkg_name).resolve()
    if not pkg_dir.exists():
        return

    disk_sig = tuple(
        (p.name, p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(pkg_dir.rglob("*.py"))
    )
    loaded_keys = [k for k in list(sys.modules) if k == pkg_name or k.startswith(f"{pkg_name}.")]
    loaded_pkg = sys.modules.get(pkg_name)

    is_stale = loaded_pkg is None or getattr(loaded_pkg, "_CAUSALSHIELD_DISK_SIG", None) != disk_sig
    if not is_stale:
        for key in loaded_keys:
            mod = sys.modules.get(key)
            mod_file = getattr(mod, "__file__", None)
            if not mod_file:
                is_stale = True
                break
            try:
                Path(mod_file).resolve().relative_to(pkg_dir)
            except ValueError:
                is_stale = True
                break

    if is_stale and loaded_keys:
        importlib.invalidate_caches()
        for key in loaded_keys:
            sys.modules.pop(key, None)

    pkg_mod = importlib.import_module(pkg_name)
    setattr(pkg_mod, "_CAUSALSHIELD_DISK_SIG", disk_sig)


_sync_local_package(_SRC_DIR)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from causalshield.cache_builder import load_ui_cache
from causalshield.config import ProjectConfig
from causalshield.fairness import run_fairness_audit
from causalshield.optimizer import optimize_promotion_budget
from causalshield.sme_adapter import generate_sample_sme_csvs, run_sme_full_bundle


st.set_page_config(
    page_title="CausalShield — Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng cho SME",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_cached_artifacts(cache_dir_str: str) -> dict:
    return load_ui_cache(Path(cache_dir_str))


@st.cache_data(show_spinner=False)
def _get_sample_sme_templates() -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate_sample_sme_csvs(n_customers=300, random_state=42)


@st.cache_data(show_spinner=False)
def _compute_cached_sme_bundle(
    invoices_df: pd.DataFrame,
    campaign_df: pd.DataFrame,
    voucher_cost: float,
    margin_rate: float,
    budget: float,
    anonymize_ids: bool,
) -> dict:
    return run_sme_full_bundle(
        invoices_df=invoices_df,
        campaign_df=campaign_df,
        voucher_cost=voucher_cost,
        margin_rate=margin_rate,
        budget=budget,
        anonymize_ids=anonymize_ids,
    )


def _resolve_cache_dir() -> Path:
    env_dir = os.environ.get("CAUSALSHIELD_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    cfg = ProjectConfig()
    return cfg.resolve_path(cfg.cache_dir)


def _fmt_money(val: float, currency: str, signed: bool = False) -> str:
    if currency == "VND":
        return f"{val:+,.0f} đ" if signed else f"{val:,.0f} đ"
    sign = "+" if (signed and val >= 0) else ("-" if val < 0 else "")
    return f"{sign}${abs(val):,.2f}"


FEATURE_VI_LABELS: dict[str, str] = {
    "household_key": "Mã khách hàng ẩn danh (household_key)",
    "customer_display_id": "Mã khách hàng ẩn danh SHA-256 (customer_display_id)",
    "treated": "Nhận khuyến mãi T=1 / Đối chứng T=0 (treated)",
    "outcome_sales": "Chi tiêu sau mở chiến dịch 1 tháng (outcome_sales)",
    "pre_recency_days": "Mua lần cuối cách đây bao nhiêu ngày (pre_recency_days)",
    "pre_frequency": "Đã ghé mua bao nhiêu lần (pre_frequency)",
    "pre_monetary": "Tổng tiền đã chi trước chiến dịch (pre_monetary)",
    "pre_avg_basket": "Trung bình mỗi hóa đơn (pre_avg_basket)",
    "pre_prior_campaigns": "Số đợt KM từng nhận trước đây (pre_prior_campaigns)",
    "pre_coupon_redemptions": "Số lần từng dùng mã giảm giá (pre_coupon_redemptions)",
    "pre_display_exposure": "Tiếp xúc trưng bày tại quầy trước đó (pre_display_exposure)",
    "pre_mailer_exposure": "Tiếp xúc ấn phẩm quảng cáo trước đó (pre_mailer_exposure)",
    "primary_store_cluster": "Chi nhánh hay mua (primary_store_cluster)",
    "age_desc": "Độ tuổi nếu có — thiếu ghi Unknown (age_desc)",
    "income_desc": "Thu nhập nếu có — thiếu ghi Unknown (income_desc)",
    "has_demographics": "Có hồ sơ tuổi/thu nhập hay không (has_demographics)",
    # Tab 1 SHAP time-series drivers
    "norm_lag_1": "Doanh số tuần liền trước / nền (norm_lag_1)",
    "norm_lag_2": "Doanh số cách 2 tuần / nền (norm_lag_2)",
    "norm_lag_4": "Doanh số cách 4 tuần / nền (norm_lag_4)",
    "norm_lag_52": "Doanh số cùng kỳ năm trước / nền (norm_lag_52)",
    "norm_rolling_mean_4": "Trung bình trượt 4 tuần / nền (norm_rolling_mean_4)",
    "norm_rolling_mean_8": "Trung bình trượt 8 tuần / nền (norm_rolling_mean_8)",
    "discount_rate": "Tỷ lệ giảm giá trong tuần (discount_rate)",
    "display_rate": "Tỷ lệ trưng bày khuyến mãi (display_rate)",
    "mailer_rate": "Tỷ lệ gửi khuyến mãi trong tuần (mailer_rate)",
    "display_share": "Tỷ lệ trưng bày khuyến mãi (display_share)",
    "mailer_share": "Tỷ lệ tờ rơi quảng cáo (mailer_share)",
    "cluster_code": "Mã cụm chi nhánh (cluster_code)",
    "dept_code": "Mã ngành hàng (dept_code)",
    "n_baskets": "Số lượng hóa đơn trong tuần (n_baskets)",
    "n_households": "Số hộ ghé mua trong tuần (n_households)",
    "week_sin": "Chu kỳ mùa vụ trong năm — Sin (week_sin)",
    "week_cos": "Chu kỳ mùa vụ trong năm — Cos (week_cos)",
}


def _format_feature_vi(feat: str) -> str:
    if feat in FEATURE_VI_LABELS:
        return FEATURE_VI_LABELS[feat]
    if feat.startswith("cluster_"):
        return f"Chi nhánh hay mua: {feat.replace('cluster_', '')} (primary_store_cluster)"
    if feat.startswith("age_"):
        suffix = feat.replace("age_", "")
        note = "thiếu ghi Unknown" if suffix == "Unknown" else f"nhóm {suffix}"
        return f"Độ tuổi ({note} — age_desc)"
    if feat.startswith("income_"):
        suffix = feat.replace("income_", "")
        note = "thiếu ghi Unknown" if suffix == "Unknown" else f"mức {suffix}"
        return f"Thu nhập ({note} — income_desc)"
    return feat


def _render_dag_figure(dag_spec: dict) -> go.Figure:
    confounders = dag_spec.get("confounders", [])
    n_c = max(len(confounders), 1)
    fig = go.Figure()

    xs_c = np.linspace(0.06, 0.94, n_c)
    pos = {}
    for x, col in zip(xs_c, confounders):
        pos[col] = (float(x), 0.85)
    pos["treated"] = (0.25, 0.20)
    pos["outcome_sales"] = (0.75, 0.20)

    for edge in dag_spec.get("edges", []):
        src, dst = edge["source"], edge["target"]
        if src not in pos or dst not in pos:
            continue
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        is_causal = src == "treated" and dst == "outcome_sales"
        fig.add_annotation(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=3 if is_causal else 1.1,
            arrowcolor="#16a34a" if is_causal else "#94a3b8",
        )

    for node, (x, y) in pos.items():
        if node == "treated":
            color, label = "#2563eb", "T: Nhận Chiến dịch / Đối chứng (treated)"
            hover = "Biến can thiệp T: Khách được gửi mã (T=1) vs Nhóm đối chứng tự nhiên (T=0)"
        elif node == "outcome_sales":
            color, label = "#16a34a", "Y: Chi tiêu sau 1 tháng (outcome_sales)"
            hover = "Cột kết quả: Sau ngày mở chiến dịch 1 tháng, người đó mua bao nhiêu tiền? (outcome_sales)"
        else:
            color, label = "#f59e0b", node.replace("pre_", "Z: ")
            hover = f"Biến gây nhiễu Z: {_format_feature_vi(node)}"
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(size=24 if node in ("treated", "outcome_sales") else 14, color=color),
                text=[label],
                hovertext=[hover],
                textposition="bottom center" if y < 0.5 else "top center",
                hoverinfo="text",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Đồ thị Nhân quả (Causal DAG) — Cắt đường gây nhiễu Back-door để tính Toán tử do(T)",
        xaxis=dict(visible=False, range=[-0.08, 1.08]),
        yaxis=dict(visible=False, range=[0.0, 1.10]),
        height=340,
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


def _resolve_sme_inputs_from_session(sample_inv: pd.DataFrame, sample_camp: pd.DataFrame) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str, str | None]:
    """Read uploaded CSVs or sample SME DataFrames before rendering tabs so Tabs 1-5 stay synchronized."""
    inv_up = st.session_state.get("sme_inv_upload")
    camp_up = st.session_state.get("sme_camp_upload")
    if inv_up is not None and camp_up is not None:
        try:
            inv_up.seek(0)
            camp_up.seek(0)
            inv_df = pd.read_csv(inv_up)
            camp_df = pd.read_csv(camp_up)
            return inv_df, camp_df, "Dữ liệu CSV Doanh nghiệp vừa tải lên", None
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            return None, None, "", f"Không thể đọc file CSV vừa tải lên (vui lòng lưu đúng định dạng CSV UTF-8): {exc}"

    if st.session_state.get("sme_use_sample", False) or st.session_state.get("active_data_source") == "sme":
        st.session_state["sme_use_sample"] = True
        return (
            sample_inv,
            sample_camp,
            "Dữ liệu Mẫu Chuỗi Bán lẻ SME Việt Nam (300 khách hàng, 3 chi nhánh TP.HCM)",
            None,
        )
    return None, None, "", None


def _render_sme_tab(
    sample_inv: pd.DataFrame,
    sample_camp: pd.DataFrame,
    sme_bundle: dict | None,
    sme_source_label: str,
    sme_error: str | None,
) -> None:
    st.subheader("🏢 Nạp Dữ liệu Doanh nghiệp SME & Đồng bộ Toàn Hệ thống Tab 1 → 5 (KiotViet / Sapo / Haravan — VNĐ)")
    st.info(
        "**Cách Doanh nghiệp SME sử dụng xuyên suốt cả 5 Tab mà không cần chạy A/B Test:**\n"
        "1. **Tải lên 2 file CSV** từ phần mềm bán hàng ở dưới: **(1) Hóa đơn bán hàng** (từ 8 tuần trở lên để mở khóa cả Cảnh báo sớm Tab 1; tùy chọn thêm cột `do_tuoi`, `thu_nhap` cho Tab 4) và **(2) Danh sách khách đã gửi mã khuyến mãi** đợt trước.\n"
        "2. **Tự động tách Nhóm Đối chứng tự nhiên (`T = 0`) & Đồng bộ Tab 1 → 5:** Ngay khi tải file (hoặc bấm chạy dữ liệu mẫu bên dưới), toàn bộ **Tab 1, Tab 2, Tab 3, Tab 4 và Tab 5** sẽ chuyển sang phân tích chính doanh nghiệp của bạn bằng **VNĐ**!\n"
        "3. **Chuyển đổi linh hoạt:** Dùng công tắc **Chế độ dữ liệu** ở thanh bên trái để chuyển qua lại 1 chạm giữa *Dữ liệu Doanh nghiệp (VNĐ)* và *Benchmark Quốc tế ($)*."
    )

    dl1, dl2, dl3 = st.columns([1, 1, 1.4])
    with dl1:
        st.download_button(
            "📥 Tải File Mẫu 1: Hóa đơn bán hàng (.csv)",
            data=sample_inv.to_csv(index=False).encode("utf-8-sig"),
            file_name="hoa_don_ban_hang_mau.csv",
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            "📥 Tải File Mẫu 2: Danh sách gửi mã (.csv)",
            data=sample_camp.to_csv(index=False).encode("utf-8-sig"),
            file_name="danh_sach_gui_khuyen_mai_mau.csv",
            mime="text/csv",
        )
    with dl3:
        st.button(
            "⚡ Chạy thử & Đồng bộ Tab 1→5 bằng Dữ liệu Mẫu SME Việt Nam (300 khách — VNĐ)",
            key="btn_sme_demo",
            type="primary",
        )

    st.markdown("#### Hoặc tải lên 2 file CSV thực tế của doanh nghiệp bạn")
    up1, up2 = st.columns(2)
    up1.file_uploader(
        "File 1 — Hóa đơn bán hàng (`ma_khach_hang`, `ngay_mua`, `thanh_tien`, tùy chọn `chi_nhanh`, `nhom_hang`, `do_tuoi`, `thu_nhap`)",
        type=["csv"],
        key="sme_inv_upload",
    )
    up2.file_uploader(
        "File 2 — Danh sách khách đã gửi khuyến mãi (`ma_khach_hang`, tùy chọn `ngay_gui_ma`, `ten_chien_dich`)",
        type=["csv"],
        key="sme_camp_upload",
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.number_input(
        "Chi phí 1 Voucher + Gửi tin (VNĐ)",
        min_value=5_000,
        max_value=500_000,
        value=int(st.session_state.get("sme_voucher_vnd", 40_000)),
        step=5_000,
        key="sme_voucher_vnd",
    )
    p2.slider(
        "Biên lãi gộp trung bình (%)",
        min_value=10,
        max_value=80,
        value=int(st.session_state.get("sme_margin_pct", 35)),
        step=5,
        key="sme_margin_pct",
    )
    p3.number_input(
        "Ngân sách khuyến mãi đợt tới (VNĐ)",
        min_value=0,
        max_value=500_000_000,
        value=int(st.session_state.get("sme_budget_vnd", 3_000_000)),
        step=500_000,
        key="sme_budget_vnd",
    )
    p4.checkbox(
        "Ẩn danh SĐT/Mã khách (SHA-256)",
        value=bool(st.session_state.get("sme_anonymize", True)),
        key="sme_anonymize",
    )

    if sme_error:
        st.error(sme_error)
        return

    if sme_bundle is None:
        st.caption(
            "👆 Bấm nút **Chạy thử & Đồng bộ Tab 1→5 bằng Dữ liệu Mẫu SME Việt Nam** ở trên (hoặc tải 2 file CSV của bạn lên) "
            "để xem toàn bộ hệ thống phân tích trên dữ liệu doanh nghiệp bằng VNĐ."
        )
        return

    psum = sme_bundle["panel_summary"]
    ate_tbl = sme_bundle["causal"]["ate_comparison"].set_index("method")
    comp_tbl = sme_bundle["optimization"]["comparison"].set_index("strategy")
    naive_vnd = float(ate_tbl.loc["Naive", "ate"])
    causal_vnd = float(ate_tbl.loc["CausalForestDML", "ate"])

    sync_note = (
        "🔄 **Đã đồng bộ sang toàn bộ Tab 1, Tab 2, Tab 3 và Tab 4 (VNĐ)!** Bạn có thể bấm lên các tab phía trên để xem chi tiết."
        if st.session_state.get("active_data_source") == "sme"
        else "ℹ️ Thanh bên trái đang chọn **Benchmark Quốc tế ($)**. Hãy gạt sang **🏢 Doanh nghiệp SME (VNĐ)** ở thanh bên trái để xem dữ liệu này trên cả Tab 1–4."
    )
    st.success(
        f"✅ Đã phân tích xong **{sme_source_label}** (Lịch sử hóa đơn: `{sme_bundle['invoice_min_date']}` → `{sme_bundle['invoice_max_date']}`, "
        f"`{sme_bundle['n_unique_weeks']}` tuần; Mốc đánh giá chiến dịch: `{psum['campaign_start_date']}` → `{psum['post_end_date']}`): "
        f"Tổng **{psum['n_customers']} khách**, trong đó **{psum['n_treated']} khách Nhận mã (`T=1`)** và hệ thống tự động tách "
        f"**{psum['n_control']} khách vào Nhóm Đối chứng tự nhiên (`T=0`)**!\n\n{sync_note}"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ảo giác BI thường (Trừ ngang)", f"{naive_vnd:+,.0f} đ/khách", delta="Bị nhiễu do ưu tiên VIP", delta_color="off")
    k2.metric("Tác động Thật (CausalShield)", f"{causal_vnd:+,.0f} đ/khách", delta="Đã khử nhiễu lịch sử mua")
    k3.metric(
        "Lãi ròng Đợt tới (CausalShield)",
        f"{comp_tbl.loc['CausalShield', 'net_incremental_profit']:+,.0f} đ",
        delta=f"ROI {comp_tbl.loc['CausalShield', 'roi_pct']:.1f}%",
    )
    k4.metric(
        "Vượt hơn cách tặng VIP (RFM)",
        f"{comp_tbl.loc['CausalShield', 'savings_vs_rfm']:+,.0f} đ",
        delta=f"RFM: {comp_tbl.loc['RFM', 'net_incremental_profit']:+,.0f} đ",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        curve_df = sme_bundle["optimization"]["curve"]
        if not curve_df.empty:
            fig_sme = px.line(
                curve_df,
                x="pct_targeted",
                y="net_incremental_profit",
                color="strategy",
                title="Đường cong Lợi nhuận Ròng Tăng thêm (VNĐ) theo % Khách hàng Phát Voucher",
                labels={"pct_targeted": "% Tệp khách hàng phát voucher", "net_incremental_profit": "Lợi nhuận ròng tăng thêm (VNĐ)"},
            )
            fig_sme.add_hline(y=0, line_dash="dot", line_color="#64748b")
            fig_sme.update_layout(height=330)
            st.plotly_chart(fig_sme, width="stretch")
    with c_right:
        st.markdown("**Bảng so sánh Hiệu quả Kinh tế dưới Ngân sách của Doanh nghiệp (VNĐ)**")
        st.dataframe(sme_bundle["optimization"]["comparison"], width="stretch", hide_index=True)

    rec_df = sme_bundle["recommended_targets"]
    avoid_df = sme_bundle["avoid_targets"]

    sme_col_cfg = {
        "customer_display_id": st.column_config.TextColumn("Mã khách hàng ẩn danh"),
        "primary_store_cluster": st.column_config.TextColumn("Chi nhánh hay mua (primary_store_cluster)"),
        "primary_department": st.column_config.TextColumn("Ngành hàng chính"),
        "pre_monetary": st.column_config.NumberColumn("Tổng chi trước chiến dịch (pre_monetary)", format="%,.0f đ"),
        "pre_recency_days": st.column_config.NumberColumn("Mua lần cuối cách đây — ngày (pre_recency_days)", format="%.0f ngày"),
        "cate": st.column_config.NumberColumn("Chi tiêu tăng thêm dự kiến (CATE)", format="%+,.0f đ"),
        "expected_net_profit": st.column_config.NumberColumn("Lãi ròng tăng thêm dự kiến", format="%+,.0f đ"),
        "uplift_segment": st.column_config.TextColumn("Nhóm phản ứng nhân quả"),
        "ly_do_khong_gui_ma": st.column_config.TextColumn("Lý do không nên gửi mã"),
    }

    out1, out2 = st.columns(2)
    with out1:
        st.markdown(f"#### 🎯 Danh sách NÊN TẶNG VOUCHER đợt tới ({len(rec_df)} khách `Persuadables`)")
        st.download_button(
            f"📥 Xuất CSV {len(rec_df)} khách Nên Tặng Voucher (đẩy vào Zalo OA / KiotViet)",
            data=rec_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="danh_sach_nen_tang_voucher.csv",
            mime="text/csv",
        )
        st.dataframe(rec_df.head(15), width="stretch", hide_index=True, column_config=sme_col_cfg)
    with out2:
        st.markdown(f"#### 🚫 Danh sách KHÔNG NÊN TỐN MÃ ({len(avoid_df)} khách `Sure Things` & `Sleeping Dogs`)")
        st.download_button(
            f"📥 Xuất CSV {len(avoid_df)} khách Cần Loại trừ Khuyến mãi (Tiết kiệm ngân sách)",
            data=avoid_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="danh_sach_khong_gui_voucher.csv",
            mime="text/csv",
        )
        st.dataframe(avoid_df.head(15), width="stretch", hide_index=True, column_config=sme_col_cfg)


def main() -> None:
    st.title("🛡️ CausalShield — Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng Cho SME")
    st.caption(
        "Mảnh ghép trí tuệ nhân quả giúp doanh nghiệp vừa và nhỏ tối ưu ngân sách khuyến mãi và cảnh báo sớm "
        "sụt giảm doanh số có kiểm chứng ngay trên dữ liệu POS sẵn có — không cần chạy A/B testing tốn kém."
    )

    cache_dir = _resolve_cache_dir()
    try:
        data = _load_cached_artifacts(str(cache_dir))
    except FileNotFoundError:
        st.warning(
            f"Chưa tìm thấy dữ liệu cache tại `{cache_dir}`. "
            "Hãy chạy lệnh `python scripts/fetch_datasets.py` và `python scripts/run_pipeline.py` "
            "để xử lý dữ liệu offline và tạo cache cho Dashboard."
        )
        st.code(
            "python scripts/fetch_datasets.py\npython scripts/run_pipeline.py\nstreamlit run app/streamlit_app.py",
            language="bash",
        )
        return

    # Synchronize data source triggers from Tab 5 BEFORE instantiating the sidebar radio widget
    if "active_data_source" not in st.session_state:
        st.session_state["active_data_source"] = "benchmark"

    if st.session_state.get("btn_sme_demo", False):
        st.session_state["sme_use_sample"] = True
        st.session_state["active_data_source"] = "sme"

    inv_up = st.session_state.get("sme_inv_upload")
    camp_up = st.session_state.get("sme_camp_upload")
    if inv_up is not None and camp_up is not None:
        upload_sig = (
            getattr(inv_up, "name", ""),
            getattr(inv_up, "size", 0),
            getattr(camp_up, "name", ""),
            getattr(camp_up, "size", 0),
        )
        if upload_sig != st.session_state.get("_last_sme_upload_sig"):
            st.session_state["_last_sme_upload_sig"] = upload_sig
            st.session_state["active_data_source"] = "sme"

    sample_inv, sample_camp = _get_sample_sme_templates()
    sme_inv_df, sme_camp_df, sme_source_label, sme_error = _resolve_sme_inputs_from_session(sample_inv, sample_camp)
    sme_bundle: dict | None = None

    if sme_inv_df is not None and sme_camp_df is not None and sme_error is None:
        voucher_vnd = float(st.session_state.get("sme_voucher_vnd", 40_000))
        margin_rate_sme = float(st.session_state.get("sme_margin_pct", 35)) / 100.0
        budget_vnd = float(st.session_state.get("sme_budget_vnd", 3_000_000))
        anonymize_sme = bool(st.session_state.get("sme_anonymize", True))
        try:
            with st.spinner("Đang đồng bộ dữ liệu SME (Cảnh báo Conformal + Khử nhiễu Nhân quả + Tối ưu VNĐ)..."):
                sme_bundle = _compute_cached_sme_bundle(
                    invoices_df=sme_inv_df,
                    campaign_df=sme_camp_df,
                    voucher_cost=voucher_vnd,
                    margin_rate=margin_rate_sme,
                    budget=budget_vnd,
                    anonymize_ids=anonymize_sme,
                )
        except ValueError as exc:
            sme_error = f"Lỗi dữ liệu đầu vào: {exc}"
            if st.session_state.get("active_data_source") == "sme":
                st.session_state["active_data_source"] = "benchmark"

    with st.sidebar:
        st.header("Nguồn Dữ liệu & Hệ thống")
        active_source = st.radio(
            "Chế độ dữ liệu (Tab 1 → 5):",
            options=["benchmark", "sme"],
            format_func=lambda mode: (
                "📊 Benchmark Quốc tế ($)"
                if mode == "benchmark"
                else "🏢 Doanh nghiệp SME (VNĐ)"
            ),
            key="active_data_source",
        )

        # If user toggled directly to "sme" on the sidebar for the first time, compute the SME sample bundle right away
        if active_source == "sme" and sme_bundle is None and sme_error is None:
            st.session_state["sme_use_sample"] = True
            sme_source_label = "Dữ liệu Mẫu Chuỗi Bán lẻ SME Việt Nam (300 khách hàng, 3 chi nhánh TP.HCM)"
            sme_bundle = _compute_cached_sme_bundle(
                invoices_df=sample_inv,
                campaign_df=sample_camp,
                voucher_cost=float(st.session_state.get("sme_voucher_vnd", 40_000)),
                margin_rate=float(st.session_state.get("sme_margin_pct", 35)) / 100.0,
                budget=float(st.session_state.get("sme_budget_vnd", 3_000_000)),
                anonymize_ids=bool(st.session_state.get("sme_anonymize", True)),
            )

        if active_source == "sme" and sme_bundle is not None:
            psum_sb = sme_bundle["panel_summary"]
            st.metric("Tổng hóa đơn SME", f"{sme_bundle['n_invoices']:,}")
            st.metric("Số khách hàng phân tích", f"{psum_sb['n_customers']:,}")
            st.metric("Nhận mã / Đối chứng T=0", f"{psum_sb['n_treated']} / {psum_sb['n_control']}")
        else:
            etl_sum = data["etl_summary"]
            st.metric("Tổng bản ghi thô (Big Data)", f"{etl_sum.get('total_raw_records', 0):,}")
            st.metric("Số hộ gia đình phân tích", f"{etl_sum.get('n_households', 0):,}")
            st.metric("Dung lượng UI Cache", f"{data['manifest'].get('total_size_mb', 0):.2f} MB")

    is_sme_mode = active_source == "sme" and sme_bundle is not None
    currency = "VND" if is_sme_mode else "USD"
    unit_label = "khách" if is_sme_mode else "hộ"

    if is_sme_mode:
        fc_avail = bool(sme_bundle["forecast_available"])
        fc_unavail_msg = sme_bundle["forecast_unavailable_reason"]
        fc_metrics = sme_bundle["forecast"]["metrics"] if fc_avail else {}
        fc_preds = sme_bundle["forecast"]["predictions"] if fc_avail else pd.DataFrame()
        shap_df = sme_bundle["forecast"]["shap_drivers"] if fc_avail else pd.DataFrame()
        dag_spec = sme_bundle["causal"]["dag_spec"]
        hh_cate = sme_bundle["causal"]["household_cate"]
        ate_df = sme_bundle["causal"]["ate_comparison"]
        bal_df = sme_bundle["causal"]["diagnostics"]["balance_table"]
        ref_df = sme_bundle["causal"]["refutations"]
        diag = sme_bundle["causal"]["diagnostics"]
        dr_ope = sme_bundle["causal"]["dr_ope_summary"]
        cluster_state_key = "tab3_cluster_sme"
        dept_state_key = "tab3_dept_sme"
    else:
        fc_avail = True
        fc_unavail_msg = ""
        fc_metrics = data["forecast_metrics"]
        fc_preds = data["forecast_preds"]
        shap_df = data["shap_drivers"]
        dag_spec = data["dag_spec"]
        hh_cate = data["household_cate"]
        ate_df = data["ate_comparison"]
        bal_df = data["balance_table"]
        ref_df = data["refutations"]
        diag = data["diagnostics_summary"]
        dr_ope = data["dr_ope_summary"]
        cluster_state_key = "tab3_cluster"
        dept_state_key = "tab3_dept"

    hill_rec = data["hillstrom_recovery"]
    hill_curves = data["hillstrom_curves"]
    hill_metrics = data["hillstrom_metrics"]

    if is_sme_mode:
        st.caption(
            f"🏢 **Đang hiển thị toàn bộ Tab 1 → 5 theo nguồn:** `{sme_source_label}` (Đơn vị: **VNĐ**). "
            "Bạn có thể chuyển về `📊 Benchmark Quốc tế ($)` ở thanh bên trái bất cứ lúc nào."
        )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1️⃣ Cảnh báo sớm Conformal",
            "2️⃣ Phòng thí nghiệm Nhân quả",
            "3️⃣ Tối ưu Khuyến mãi & What-If",
            "4️⃣ Đạo đức Dữ liệu & Minh bạch",
            "5️⃣ 🏢 Doanh nghiệp SME Dùng thử",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: CONFORMAL EARLY-WARNING & SHAP
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Cảnh báo sớm Sụt giảm Doanh số có Bảo chứng Xác suất (Conformal Early-Warning)")
        st.info(
            "**Hiểu đơn giản cho Chủ Doanh nghiệp:** Phần mềm bán hàng thông thường báo động theo ngưỡng cứng (ví dụ cứ giảm 20% là báo), "
            "dẫn tới báo động giả liên tục ở mặt hàng biến động mạnh. **Dải màu xanh Conformal** dưới đây tự co giãn theo độ biến động riêng "
            "của từng ngành hàng — chỉ đánh dấu **❌ đỏ** khi doanh số rơi thủng ngưỡng an toàn toán học (tỷ lệ báo động giả < 5%)."
        )
        if not fc_avail:
            st.warning(fc_unavail_msg)
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "LightGBM WAPE",
                f"{fc_metrics['lgbm_wape']*100:.1f}%",
                delta=f"sMAPE {fc_metrics['lgbm_smape']*100:.1f}% vs Naive {fc_metrics['naive_smape']*100:.1f}%",
                delta_color="inverse",
            )
            c2.metric("Tỷ lệ Báo động giả (Lower-tail)", f"{fc_metrics['false_alarm_rate']*100:.2f}%", delta="Mục tiêu ≤ 5.0%")
            c3.metric("Số điểm cảnh báo sụt giảm", f"{fc_metrics['n_alerts']}")
            c4.metric("Cảnh báo sớm trung bình", f"{fc_metrics['avg_lead_time_weeks']} tuần trước đáy")

            series_pairs = (
                fc_preds.groupby(["store_cluster", "department"], as_index=False)["is_decline_alert"]
                .sum()
                .sort_values("is_decline_alert", ascending=False)
            )
            if series_pairs.empty:
                st.info("Chưa có chuỗi dữ liệu dự báo trong cửa sổ kiểm thử.")
            else:
                pair_options = [(str(r.store_cluster), str(r.department), int(r.is_decline_alert)) for r in series_pairs.itertuples()]
                sel_pair = st.selectbox(
                    "Chọn Cụm Cửa hàng / Chi nhánh × Ngành hàng để kiểm tra:",
                    pair_options,
                    key="tab1_pair_sme" if is_sme_mode else "tab1_pair_bench",
                    format_func=lambda p: f"{p[0]} | {p[1]} ({p[2]} cảnh báo)",
                )
                sel_cluster, sel_dept, sel_alert_cnt = sel_pair

                if st.button(
                    f"🎯 Chuyển cụm/ngành hàng ({sel_cluster} · {sel_dept}) sang Tab 3 để tối ưu giải cứu",
                    key="handoff_tab1_to_tab3",
                ):
                    st.session_state[cluster_state_key] = sel_cluster
                    st.session_state[dept_state_key] = sel_dept
                    st.success(f"Đã đồng bộ bộ lọc sang Tab 3: **{sel_cluster} | {sel_dept}** ({sel_alert_cnt} cảnh báo). Hãy bấm sang Tab 3!")

                sub_fc = fc_preds[(fc_preds["store_cluster"] == sel_cluster) & (fc_preds["department"] == sel_dept)].sort_values("week_no")

                fig_fc = go.Figure()
                fig_fc.add_trace(
                    go.Scatter(
                        x=list(sub_fc["week_no"]) + list(sub_fc["week_no"])[::-1],
                        y=list(sub_fc["upper_bound"]) + list(sub_fc["lower_bound"])[::-1],
                        fill="toself",
                        fillcolor="rgba(37, 99, 235, 0.15)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Dải tin cậy Conformal (90%)",
                    )
                )
                fig_fc.add_trace(go.Scatter(x=sub_fc["week_no"], y=sub_fc["pred_sales"], mode="lines", name="Dự báo LightGBM", line=dict(color="#2563eb")))
                fig_fc.add_trace(go.Scatter(x=sub_fc["week_no"], y=sub_fc["actual_sales"], mode="lines+markers", name="Doanh số thực tế", line=dict(color="#0f172a")))
                alerts_pt = sub_fc[sub_fc["is_decline_alert"]]
                if not alerts_pt.empty:
                    fig_fc.add_trace(
                        go.Scatter(
                            x=alerts_pt["week_no"],
                            y=alerts_pt["actual_sales"],
                            mode="markers",
                            name="Cảnh báo sụt giảm bất thường",
                            marker=dict(color="#dc2626", size=11, symbol="x"),
                        )
                    )
                y_axis_label = "Doanh số (VNĐ)" if currency == "VND" else "Doanh số ($)"
                fig_fc.update_layout(
                    title=f"Dự báo & Dải Conformal: {sel_cluster} — {sel_dept} (theo tuần tương đối WEEK_NO)",
                    xaxis_title="Tuần (WEEK_NO)",
                    yaxis_title=y_axis_label,
                    height=380,
                )
                st.plotly_chart(fig_fc, width="stretch")

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown("**Top yếu tố giải thích nguyên nhân chuẩn hóa theo nền (SHAP Drivers)**")
                    sub_shap = shap_df[(shap_df["store_cluster"] == sel_cluster) & (shap_df["department"] == sel_dept)].head(8).copy()
                    if not sub_shap.empty:
                        sub_shap["feature_vi"] = sub_shap["feature"].astype(str).map(_format_feature_vi)
                        fig_shap = px.bar(
                            sub_shap.sort_values("shap_value"),
                            x="shap_value",
                            y="feature_vi",
                            orientation="h",
                            color="direction",
                            labels={"shap_value": "Mức đóng góp SHAP", "feature_vi": "Yếu tố ảnh hưởng"},
                            color_discrete_map={"positive": "#16a34a", "negative": "#dc2626"},
                        )
                        fig_shap.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
                        st.plotly_chart(fig_shap, width="stretch")
                    else:
                        st.info("Chuỗi này không kích hoạt cảnh báo sụt giảm trong cửa sổ kiểm thử.")
                with col_r:
                    st.markdown("**Danh sách cảnh báo sụt giảm gần nhất**")
                    alert_tbl = fc_preds[fc_preds["is_decline_alert"]].sort_values("severity_score", ascending=False)[
                        ["week_no", "store_cluster", "department", "actual_sales", "lower_bound", "severity_score"]
                    ].head(10)
                    money_fmt = "%,.0f đ" if currency == "VND" else "$%,.2f"
                    st.dataframe(
                        alert_tbl,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "week_no": st.column_config.NumberColumn("Tuần (week_no)"),
                            "store_cluster": st.column_config.TextColumn("Chi nhánh / Cụm"),
                            "department": st.column_config.TextColumn("Ngành hàng"),
                            "actual_sales": st.column_config.NumberColumn("Doanh số thực tế", format=money_fmt),
                            "lower_bound": st.column_config.NumberColumn("Ngưỡng sàn Conformal", format=money_fmt),
                            "severity_score": st.column_config.NumberColumn("Mức độ nghiêm trọng", format="%.3f"),
                        },
                    )

    # ------------------------------------------------------------------
    # TAB 2: CAUSAL LAB (3 GIFTS + REFUTATIONS + HILLSTROM RCT PROOF)
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Phòng thí nghiệm Nhân quả — 3 Món quà Causal Inference & Kiểm chứng 4 tầng")
        naive_ate_val = float(ate_df.set_index("method").loc["Naive", "ate"])
        if is_sme_mode:
            psum_t2 = sme_bundle["panel_summary"]
            dataset_intro = (
                f"**① Dữ liệu Doanh nghiệp SME & Nhóm Đối chứng Tự nhiên (`{sme_source_label}` — "
                f"{psum_t2['n_customers']} khách, trong đó {psum_t2['n_control']} khách `T = 0` không được gửi mã):**\n"
                f"Nếu trừ ngang kiểu BI thường (`Naive`), doanh nghiệp bị ảo giác chiến dịch mang lại **{_fmt_money(naive_ate_val, 'VND', signed=True)}/khách** do ưu tiên khách VIP. "
                "CausalShield tự động đối chiếu và khử nhiễu từng khách trên các cột dữ liệu chuẩn hóa:"
            )
        else:
            dataset_intro = (
                "**① Dữ liệu Siêu thị & Nhóm Đối chứng Tự nhiên (`Dunnhumby` — 2.500 hộ, trong đó 1.367 hộ `T = 0` không được gửi mã):**\n"
                "Bất kỳ doanh nghiệp nào cũng có sẵn nhóm khách không nhận mã ở đợt khuyến mãi trước. Thay vì trừ ngang kiểu BI thường (`Naive` bị ảo giác **+$454/hộ** do ưu tiên VIP), CausalShield đối chiếu từng hộ trên các cột dữ liệu gốc:"
            )
        st.info(
            f"{dataset_intro}\n"
            "- **Mã khách hàng ẩn danh (`household_key`)**\n"
            "- **Mua lần cuối cách đây bao nhiêu ngày (`pre_recency_days`)**\n"
            "- **Đã ghé mua bao nhiêu lần (`pre_frequency`)**\n"
            "- **Tổng tiền đã chi trước chiến dịch (`pre_monetary`) + trung bình mỗi hóa đơn (`pre_avg_basket`)**\n"
            "- **Trước đây từng nhận/dùng mã giảm giá mấy lần (`pre_prior_campaigns`, `pre_coupon_redemptions`)**\n"
            "- **Chi nhánh hay mua (`primary_store_cluster`), độ tuổi / thu nhập nếu có (`age_desc`, `income_desc` — thiếu thì ghi `Unknown`)**\n"
            "- **Và cột kết quả:** Sau ngày mở chiến dịch 1 tháng, người đó mua bao nhiêu tiền? (`outcome_sales`)."
        )
        with st.expander("📋 Xem mẫu bảng dữ liệu thực tế của các khách hàng đã gắn chú thích từng cột"):
            preview_cols = [
                "customer_display_id",
                "household_key",
                "treated",
                "pre_recency_days",
                "pre_frequency",
                "pre_monetary",
                "pre_avg_basket",
                "pre_prior_campaigns",
                "pre_coupon_redemptions",
                "primary_store_cluster",
                "age_desc",
                "income_desc",
                "outcome_sales",
            ]
            avail_preview = [c for c in preview_cols if c in hh_cate.columns]
            preview_fmt = "%,.0f đ" if currency == "VND" else "$%.2f"
            st.dataframe(
                hh_cate[avail_preview].head(10),
                width="stretch",
                hide_index=True,
                column_config={
                    "customer_display_id": st.column_config.TextColumn("Mã SĐT ẩn danh SHA-256"),
                    "household_key": st.column_config.NumberColumn("Mã khách hàng ẩn danh (household_key)"),
                    "treated": st.column_config.NumberColumn("Nhận mã T=1 / Đối chứng T=0 (treated)"),
                    "pre_recency_days": st.column_config.NumberColumn("Mua cuối cách đây — ngày (pre_recency_days)"),
                    "pre_frequency": st.column_config.NumberColumn("Đã ghé mua — lần (pre_frequency)"),
                    "pre_monetary": st.column_config.NumberColumn("Tổng tiền đã chi trước KM (pre_monetary)", format=preview_fmt),
                    "pre_avg_basket": st.column_config.NumberColumn("Trung bình mỗi hóa đơn (pre_avg_basket)", format=preview_fmt),
                    "pre_prior_campaigns": st.column_config.NumberColumn("Số đợt KM từng nhận (pre_prior_campaigns)"),
                    "pre_coupon_redemptions": st.column_config.NumberColumn("Số lần dùng mã giảm giá (pre_coupon_redemptions)"),
                    "primary_store_cluster": st.column_config.TextColumn("Chi nhánh hay mua (primary_store_cluster)"),
                    "age_desc": st.column_config.TextColumn("Độ tuổi — thiếu ghi Unknown (age_desc)"),
                    "income_desc": st.column_config.TextColumn("Thu nhập — thiếu ghi Unknown (income_desc)"),
                    "outcome_sales": st.column_config.NumberColumn("Kết quả chi tiêu sau 1 tháng (outcome_sales)", format=preview_fmt),
                },
            )
        st.plotly_chart(_render_dag_figure(dag_spec), width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**1. Bóc trần 'Ảo giác BI': Trừ ngang bị nhiễu (Naive) vs. Đã Khử nhiễu (DML/CausalForest)**")
            fig_ate = go.Figure()
            fig_ate.add_trace(
                go.Bar(
                    x=ate_df["method"],
                    y=ate_df["ate"],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=(ate_df["ci_upper"] - ate_df["ate"]).clip(lower=0),
                        arrayminus=(ate_df["ate"] - ate_df["ci_lower"]).clip(lower=0),
                    ),
                    marker_color=["#dc2626", "#64748b", "#f59e0b", "#3b82f6", "#0ea5e9", "#16a34a"][: len(ate_df)],
                )
            )
            ate_unit = "VNĐ/khách" if currency == "VND" else "$/hộ"
            fig_ate.update_layout(yaxis_title=f"Ước lượng tác động trung bình ATE ({ate_unit})", height=390)
            st.plotly_chart(fig_ate, width="stretch")

        with col_b:
            st.markdown("**2. Bằng chứng Cân bằng 2 Nhóm Nhận mã & Đối chứng (`SMD < 0.10` = Chuẩn vàng)**")
            bal_plot = bal_df.copy()
            bal_plot["feature_vi"] = bal_plot["feature"].astype(str).map(_format_feature_vi)
            fig_smd = go.Figure()
            fig_smd.add_trace(go.Scatter(x=bal_plot["smd_before"], y=bal_plot["feature_vi"], mode="markers", name="Trước khử nhiễu (Thiên lệch nặng)", marker=dict(color="#dc2626", size=10)))
            fig_smd.add_trace(go.Scatter(x=bal_plot["smd_after"], y=bal_plot["feature_vi"], mode="markers", name="Sau khử nhiễu CausalShield", marker=dict(color="#16a34a", size=10)))
            fig_smd.add_vline(x=0.10, line_dash="dash", line_color="#64748b", annotation_text="Chuẩn cân bằng 0.10")
            fig_smd.update_layout(xaxis_title="Độ lệch chuẩn hóa giữa 2 nhóm (SMD)", height=390)
            st.plotly_chart(fig_smd, width="stretch")

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown(f"**3. Độ chồng lấn Điểm xu hướng (Overlap: {diag['n_after_trim']}/{diag['n_total']} {unit_label} có đối chứng tương đương)**")
            fig_ov = go.Figure()
            fig_ov.add_trace(go.Histogram(x=diag["propensity_treated"], name="Nhóm Nhận mã (T=1)", opacity=0.6, marker_color="#2563eb"))
            fig_ov.add_trace(go.Histogram(x=diag["propensity_control"], name="Nhóm Đối chứng tự nhiên (T=0)", opacity=0.6, marker_color="#94a3b8"))
            fig_ov.update_layout(barmode="overlay", xaxis_title="Xác suất được gửi chiến dịch P(T=1|Z)", height=290)
            st.plotly_chart(fig_ov, width="stretch")

        with col_d:
            st.markdown("**4. Bộ 3 Kiểm định Phản chứng (Cố tình tráo dữ liệu rác xem mô hình có bị lừa không)**")
            st.dataframe(ref_df, width="stretch", hide_index=True)
            with st.expander("Xem chi tiết thông số Doubly Robust Off-Policy Evaluation"):
                st.json(dr_ope)

        st.divider()
        st.markdown("### ② Kiểm chứng Toán học trên Bộ Dữ liệu Chuẩn Hillstrom RCT (64.000 khách — Đã biết đáp án thật)")
        st.info(
            "**Ý nghĩa & Cấu trúc dữ liệu Hillstrom RCT (thước đo chuẩn quốc tế cố định để chứng minh độ chính xác thuật toán — doanh nghiệp SME không cần bộ này):**\n"
            "Bộ dữ liệu thử nghiệm ngẫu nhiên có đối chứng (chia 50/50 từ đầu nên biết sẵn đáp án thật) gồm các cột cho từng khách hàng: "
            "**lịch sử mua năm trước (`history`)**, **độ mới — mua lần cuối cách đây bao lâu (`recency`)**, **kênh mua (`channel`)**, "
            "**vùng ở (`zip_code`)** và **cột kết quả: số tiền chi tiêu sau 2 tuần (`spend`)**."
        )
        hc1, hc2 = st.columns(2)
        with hc1:
            st.dataframe(
                hill_rec,
                width="stretch",
                hide_index=True,
                column_config={
                    "method": st.column_config.TextColumn("Phương pháp ước lượng"),
                    "estimated_ate": st.column_config.NumberColumn("Tác động ước lượng trên tập nhiễu ($)", format="$%.4f"),
                    "ground_truth_ate": st.column_config.NumberColumn("Đáp án thật RCT trên spend ($)", format="$%.4f"),
                    "abs_error_vs_rct": st.column_config.NumberColumn("Sai số tuyệt đối ($)", format="$%.4f"),
                    "bias_reduction_pct": st.column_config.NumberColumn("Tỷ lệ khử nhiễu (%)", format="%.2f%%"),
                },
            )
            st.caption(
                f"Đáp án thật trên tập đối chứng ngẫu nhiên độc lập (`n = {hill_metrics['n_rct_holdout']:,}`): "
                f"**ATE = +${hill_metrics['ground_truth_ate']:.4f}** → `LinearDML` khôi phục lại **+${hill_rec.set_index('method').loc['LinearDML', 'estimated_ate']:.4f}** "
                f"(khử tới **{hill_rec.set_index('method').loc['LinearDML', 'bias_reduction_pct']:.1f}%** sai lệch!)."
            )
        with hc2:
            fig_hill = px.line(
                hill_curves,
                x="pct_targeted",
                y="cum_incremental_value",
                color="strategy",
                title="Đường cong Qini trên Tập Đối chứng Ngẫu nhiên Độc lập (Hillstrom Holdout)",
                labels={"pct_targeted": "% Khách hàng mục tiêu", "cum_incremental_value": "Doanh số tăng thêm tích lũy ($)"},
            )
            fig_hill.update_layout(height=320)
            st.plotly_chart(fig_hill, width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: FILTER-COUPLED WHAT-IF PROFIT OPTIMIZER
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Đầu tư Đúng Khách & Giả lập Lợi nhuận What-If (Liên kết từ Tab 1)")
        st.info(
            "**Ý nghĩa 4 Nhóm khách hàng để Chủ Doanh nghiệp ra quyết định:**\n"
            "- 🟢 **Persuadables (Nên tặng Voucher):** Chỉ mua thêm *nhờ* có khuyến mãi → **Tập trung ngân sách vào đây!**\n"
            "- 🟡 **Sure Things (Khách VIP tự mua):** Không giảm giá họ vẫn mua đều → **Đừng tặng voucher kẻo mất không biên lợi nhuận** (đây là chỗ BI/RFM truyền thống hay đốt tiền nhất!).\n"
            "- ⚪ **Lost Causes (Không phản hồi):** Tặng mã cũng không mua → **Không lãng phí ngân sách.**\n"
            "- 🔴 **Sleeping Dogs (Phản tác dụng):** Nhắn tin khuyến mãi nhiều làm họ khó chịu và mua ít đi → **Tuyệt đối chặn gửi tin!**"
        )
        clusters = ["ALL"] + sorted(hh_cate["primary_store_cluster"].astype(str).unique().tolist())
        depts = ["ALL"] + sorted(hh_cate["primary_department"].astype(str).unique().tolist())
        if cluster_state_key not in st.session_state or st.session_state[cluster_state_key] not in clusters:
            st.session_state[cluster_state_key] = "ALL"
        if dept_state_key not in st.session_state or st.session_state[dept_state_key] not in depts:
            st.session_state[dept_state_key] = "ALL"

        f1, f2, f3, f4, f5 = st.columns(5)
        f_cluster = f1.selectbox("Lọc Chi nhánh / Cụm (từ Tab 1)", clusters, key=cluster_state_key)
        f_dept = f2.selectbox("Lọc Ngành hàng", depts, key=dept_state_key)

        cohort_mask = pd.Series(True, index=hh_cate.index)
        if f_cluster != "ALL":
            cohort_mask &= hh_cate["primary_store_cluster"] == f_cluster
        if f_dept != "ALL":
            cohort_mask &= hh_cate["primary_department"] == f_dept
        cohort_size = int(cohort_mask.sum())

        if is_sme_mode:
            default_vc = int(st.session_state.get("sme_voucher_vnd", 40_000))
            default_mg = int(st.session_state.get("sme_margin_pct", 35))
            campaign_cost = float(
                f3.slider("Chi phí voucher/khách (VNĐ)", min_value=5_000, max_value=200_000, value=min(max(default_vc, 5_000), 200_000), step=5_000)
            )
            margin_rate = float(f4.slider("Biên lãi gộp (%)", min_value=10, max_value=80, value=default_mg, step=5, key="tab3_margin_sme")) / 100.0
            max_b = max(float(cohort_size * campaign_cost), campaign_cost * 5.0)
            default_b = min(float(st.session_state.get("sme_budget_vnd", 3_000_000)), float(max_b))
            step_b = float(max(campaign_cost, 50_000.0))
            budget = float(
                f5.slider("Ngân sách chiến dịch (VNĐ)", min_value=0.0, max_value=float(max_b), value=float(default_b), step=step_b)
            )
        else:
            campaign_cost = f3.slider("Chi phí voucher/hộ ($)", min_value=1.0, max_value=25.0, value=5.0, step=1.0)
            margin_rate = f4.slider("Biên lãi gộp (%)", min_value=10, max_value=60, value=30, step=5) / 100.0
            max_b = max(float(cohort_size * campaign_cost), campaign_cost * 10.0)
            budget = f5.slider("Ngân sách chiến dịch ($)", min_value=0.0, max_value=float(max_b), value=float(round(0.30 * max_b, 1)), step=float(campaign_cost))

        opt = optimize_promotion_budget(
            hh_cate,
            budget=budget,
            margin_rate=margin_rate,
            campaign_cost=campaign_cost,
            store_cluster=f_cluster,
            department=f_dept,
        )
        comp = opt["comparison"].set_index("strategy")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Lãi ròng CausalShield",
            _fmt_money(float(comp.loc["CausalShield", "net_incremental_profit"]), currency),
            delta=f"ROI {comp.loc['CausalShield', 'roi_pct']:.1f}%",
        )
        m2.metric("Lãi ròng BI / RFM (Tặng VIP)", _fmt_money(float(comp.loc["RFM", "net_incremental_profit"]), currency))
        m3.metric("Chênh lệch lợi nhuận vượt RFM", _fmt_money(float(comp.loc["CausalShield", "savings_vs_rfm"]), currency, signed=True))
        m4.metric(f"Số {unit_label} phát mã / Tập lọc", f"{int(comp.loc['CausalShield', 'n_targeted'])} / {opt['n_cohort']}")

        p1, p2 = st.columns(2)
        with p1:
            if not opt["curve"].empty:
                profit_axis = "Lợi nhuận tăng thêm ròng (VNĐ)" if currency == "VND" else "Lợi nhuận tăng thêm ròng ($)"
                fig_curve = px.line(
                    opt["curve"],
                    x="pct_targeted",
                    y="net_incremental_profit",
                    color="strategy",
                    title="Lợi nhuận Tăng thêm Ròng theo Tỷ lệ Khách hàng Nhận Voucher",
                    labels={"pct_targeted": "% Khách hàng phát voucher", "net_incremental_profit": profit_axis},
                )
                fig_curve.add_hline(y=0, line_dash="dot", line_color="#64748b")
                fig_curve.update_layout(height=340)
                st.plotly_chart(fig_curve, width="stretch")
        with p2:
            seg_counts = opt["selected_households"]["uplift_segment"].value_counts().reset_index()
            seg_counts.columns = ["Nhóm hành vi nhân quả", "Số lượng"]
            fig_seg = px.bar(
                seg_counts,
                x="Nhóm hành vi nhân quả",
                y="Số lượng",
                color="Nhóm hành vi nhân quả",
                title="Phân bố 4 Nhóm Phản ứng Nhân quả trong Tập Đang Xem",
                color_discrete_map={
                    "Persuadables": "#16a34a",
                    "Sure Things": "#f59e0b",
                    "Lost Causes": "#94a3b8",
                    "Sleeping Dogs": "#dc2626",
                },
            )
            fig_seg.update_layout(height=340, showlegend=False)
            st.plotly_chart(fig_seg, width="stretch")

        st.dataframe(opt["comparison"], width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: DATA ETHICS, FAIRNESS AUDIT & TRANSPARENCY
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Kiểm toán Đạo đức Dữ liệu & Công bằng (Fairness Audit)")
        audit = run_fairness_audit(opt["selected_households"], protected_cols=["age_desc", "income_desc"], min_group_size=5)

        e1, e2, e3 = st.columns(3)
        status_label = {
            "PASS": "ĐẠT (PASS)",
            "WARN": "CẢNH BÁO CHÊNH LỆCH (WARN)",
            "INSUFFICIENT_DATA": "KHÔNG ĐỦ DỮ LIỆU NHÂN KHẨU HỌC",
        }.get(audit["overall_status"], audit["overall_status"])
        e1.metric("Trạng thái Công bằng (Quy tắc 4/5 ≥ 0.80)", status_label)
        e2.metric(f"Số {unit_label} có tuổi/thu nhập được kiểm toán", f"{audit['n_audited']} / {audit['n_total']}")
        e3.metric("Tỷ lệ thiếu tuổi/thu nhập (Công khai)", f"{audit['missing_demographics_pct']:.1f}%")

        st.info(
            "**Tại sao có cảnh báo này và ý nghĩa thực tế là gì?** Khi thuật toán chỉ tối ưu lợi nhuận thuần túy, nó có xu hướng ưu tiên tặng mã cho nhóm thu nhập cao (vì giỏ hàng của họ lớn hơn) và ít chọn nhóm thu nhập thấp/sinh viên hơn. "
            "Tab Kiểm toán Đạo đức giúp doanh nghiệp **nhìn thấy ngay độ lệch này** để chủ động dành riêng chương trình ưu đãi bình đẳng cho nhóm thu nhập thấp hoặc khách hàng trẻ. "
            "Nếu doanh nghiệp SME không thu thập tuổi/thu nhập trong file CSV (được gắn nhãn `Unknown`, 100% bảo mật PII), hệ thống sẽ tự động kiểm toán thêm **độ công bằng phân bổ ngân sách giữa các Chi nhánh & Ngành hàng** ngay bên dưới."
        )

        for col_name, label in [
            ("age_desc", "Kiểm toán theo Độ tuổi nếu có (`age_desc` — thiếu thì ghi `Unknown`)"),
            ("income_desc", "Kiểm toán theo Thu nhập nếu có (`income_desc` — thiếu thì ghi `Unknown`)"),
        ]:
            if col_name in audit["group_tables"] and not audit["group_tables"][col_name].empty:
                st.markdown(f"**{label}**")
                st.dataframe(audit["group_tables"][col_name], width="stretch", hide_index=True)

        if is_sme_mode:
            st.divider()
            st.markdown("#### 🏬 Kiểm toán Công bằng Phân bổ Khuyến mãi giữa các Chi nhánh & Ngành hàng SME")
            branch_audit = run_fairness_audit(
                opt["selected_households"],
                protected_cols=["primary_store_cluster", "primary_department"],
                min_group_size=3,
            )
            for col_name, label in [
                ("primary_store_cluster", "Phân bổ theo Chi nhánh hay mua (`primary_store_cluster`)"),
                ("primary_department", "Phân bổ theo Ngành hàng chính (`primary_department`)"),
            ]:
                if col_name in branch_audit["group_tables"] and not branch_audit["group_tables"][col_name].empty:
                    st.markdown(f"**{label}**")
                    st.dataframe(branch_audit["group_tables"][col_name], width="stretch", hide_index=True)

        with st.expander("Model Card & Giới hạn Giả định Nhân quả (Minh bạch Khoa học)"):
            st.markdown(
                """
                - **Giả định nhận dạng nhân quả:** Không tồn tại biến gây nhiễu ẩn lớn chưa quan sát được ngoài tập biến $Z$ tiền can thiệp (`Unconfoundedness`), tính dương (`Positivity` kiểm soát bởi cắt tỉa Propensity Score), và không can thiệp chéo giữa các hộ (`SUTVA`).
                - **Biến can thiệp $T$:** Thiết kế theo chuẩn **Intent-to-Treat (ITT)** từ danh sách khách được gửi chiến dịch — không dùng danh sách đã nhập mã giảm giá để tránh thiên lệch tự chọn.
                - **Giới hạn phạm vi:** Không thay thế hệ thống POS/BI; không dự báo được các cú sốc ngoại sinh đột ngột nằm ngoài cơ sở dữ liệu (ví dụ đối thủ xả kho đột xuất hoặc khủng hoảng truyền thông).
                """
            )

    # ------------------------------------------------------------------
    # TAB 5: SELF-SERVE SME MODE (UPLOAD CSV / 1-CLICK VNĐ DEMO)
    # ------------------------------------------------------------------
    with tab5:
        _render_sme_tab(
            sample_inv=sample_inv,
            sample_camp=sample_camp,
            sme_bundle=sme_bundle if (st.session_state.get("sme_use_sample") or inv_up is not None) else None,
            sme_source_label=sme_source_label,
            sme_error=sme_error,
        )


if __name__ == "__main__":
    main()
