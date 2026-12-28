"""CausalShield 5-Tab Analytics Workspace — Clean Light Editorial UI (Benchmark USD & Live SME CSV VND)."""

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

from causalshield.brief_exporter import generate_monday_action_brief_html
from causalshield.cache_builder import load_ui_cache
from causalshield.causal_core import compute_effects_summary, compute_unobserved_sensitivity_curve
from causalshield.causal_discovery import discover_temporal_dag
from causalshield.config import ProjectConfig
from causalshield.fairness import run_fairness_audit
from causalshield.optimizer import optimize_promotion_budget, split_pilot_holdout
from causalshield.sme_adapter import (
    SYNTHETIC_SME_BENCHMARK_LABEL,
    generate_sample_sme_csvs,
    run_sme_full_bundle,
)
from causalshield.ui_theme import (
    PALETTE,
    PLOTLY_CONFIG,
    QUADRANT_COLORS,
    STRATEGY_COLORS,
    get_custom_css,
    render_discovery_strip_html,
    render_effects_breakdown_html,
    render_executive_strip_html,
    render_field_legend_grid_html,
    render_inline_term_chips_html,
    render_potential_outcomes_card_html,
    render_quadrant_legend_html,
    render_section_header_html,
    render_sme_steps_html,
    render_top_header_html,
    style_plotly_fig,
)


st.set_page_config(
    page_title="CausalShield — Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng cho SME",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _current_pkg_sig_hash() -> int:
    pkg = sys.modules.get("causalshield")
    return hash(getattr(pkg, "_CAUSALSHIELD_DISK_SIG", ()))


@st.cache_data(show_spinner=False)
def _load_cached_artifacts(cache_dir_str: str, manifest_mtime_ns: int, pkg_sig_hash: int) -> dict:
    _ = (manifest_mtime_ns, pkg_sig_hash)
    return load_ui_cache(Path(cache_dir_str))


@st.cache_data(show_spinner=False)
def _get_sample_sme_templates(pkg_sig_hash: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    _ = pkg_sig_hash
    return generate_sample_sme_csvs(n_customers=300, random_state=42)


@st.cache_data(show_spinner=False)
def _compute_cached_sme_bundle(
    invoices_df: pd.DataFrame,
    campaign_df: pd.DataFrame,
    voucher_cost: float,
    margin_rate: float,
    budget: float,
    anonymize_ids: bool,
    pkg_sig_hash: int,
) -> dict:
    _ = pkg_sig_hash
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
    "norm_lag_8": "Doanh số cách 8 tuần / nền (norm_lag_8)",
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

HOUSEHOLD_FIELD_GUIDE: list[tuple[str, str]] = [
    ("Mã khách hàng ẩn danh", "household_key"),
    ("Mua lần cuối cách đây bao nhiêu ngày", "pre_recency_days"),
    ("Đã ghé mua bao nhiêu lần", "pre_frequency"),
    ("Tổng tiền đã chi trước chiến dịch", "pre_monetary"),
    ("Trung bình mỗi hóa đơn", "pre_avg_basket"),
    ("Trước đây từng nhận / dùng mã giảm giá mấy lần", "pre_prior_campaigns · pre_coupon_redemptions"),
    ("Chi nhánh hay mua", "primary_store_cluster"),
    ("Độ tuổi / thu nhập nếu có — thiếu thì ghi Unknown", "age_desc · income_desc"),
    ("Cột kết quả: Sau ngày mở chiến dịch 1 tháng mua bao nhiêu tiền?", "outcome_sales"),
]

HILLSTROM_FIELD_CHIPS: list[tuple[str, str]] = [
    ("Lịch sử mua năm trước", "history"),
    ("Độ mới (lần mua gần nhất)", "recency"),
    ("Kênh mua", "channel"),
    ("Vùng ở", "zip_code"),
    ("Kết quả: Chi tiêu sau 2 tuần", "spend"),
]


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
    is_discovered = dag_spec.get("mode") == "temporal_pc_ges_bic"
    true_conf = set(dag_spec.get("true_confounders", []))
    out_drv = set(dag_spec.get("outcome_drivers", []))
    sel_only = set(dag_spec.get("selection_only", []))

    n_c = max(len(confounders), 1)
    fig = go.Figure()

    xs_c = np.linspace(0.06, 0.94, n_c)
    pos = {}
    for idx, (x, col) in enumerate(zip(xs_c, confounders)):
        # Stagger vertical y on discovered DAG so intra-Z directed edges never collide through horizontal neighbors
        y_val = (0.89 if idx % 2 == 0 else 0.67) if (is_discovered and n_c > 3) else 0.84
        pos[col] = (float(x), y_val)
    pos["treated"] = (0.26, 0.18)
    pos["outcome_sales"] = (0.74, 0.18)

    for edge in dag_spec.get("edges", []):
        src, dst = edge["source"], edge["target"]
        if src not in pos or dst not in pos:
            continue
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        e_type = edge.get("edge_type", "")
        is_causal = src == "treated" and dst == "outcome_sales"
        if is_causal:
            e_color, e_width = PALETTE["accent"], 3.0
        elif e_type == "intra_confounder":
            e_color, e_width = "#94A3B8", 1.15
        elif is_discovered and src in true_conf:
            e_color, e_width = "#0D9488", 1.65
        else:
            e_color, e_width = "#CBD5E1" if not is_discovered else "#64748B", 1.1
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
            arrowsize=1.1,
            arrowwidth=e_width,
            arrowcolor=e_color,
        )

    for node, (x, y) in pos.items():
        if node == "treated":
            color, size = PALETTE["ink"], 20
            label = "T: Nhận chiến dịch / Đối chứng (treated)"
            hover = "Tầng thời gian 2 (t = t0) — Biến can thiệp nhị phân: Nhận mã (T=1) vs Đối chứng tự nhiên (T=0)"
            t_color = PALETTE["ink"]
        elif node == "outcome_sales":
            color, size = PALETTE["accent"], 20
            label = "Y: Chi tiêu sau 1 tháng (outcome_sales)"
            hover = "Tầng thời gian 3 (t > t0) — Cột kết quả: Sau ngày mở chiến dịch 1 tháng mua bao nhiêu tiền?"
            t_color = PALETTE["ink"]
        elif is_discovered:
            label = node.replace("pre_", "Z: ")
            if node in true_conf:
                color, size, t_color = PALETTE["accent"], 15, PALETTE["accent"]
                role_txt = "Biến gây nhiễu thật (Z → T & Z → Y)"
            elif node in out_drv:
                color, size, t_color = "#334155", 12, PALETTE["ink"]
                role_txt = "Yếu tố dẫn dắt doanh số (chỉ Z → Y)"
            elif node in sel_only:
                color, size, t_color = PALETTE["caution"], 12, PALETTE["ink_secondary"]
                role_txt = "Biến chỉ tác động gửi mã (chỉ Z → T)"
            else:
                color, size, t_color = "#CBD5E1", 9.5, "#94A3B8"
                role_txt = "Đã cắt cạnh trực tiếp bởi kiểm định PC + Occam BIC"
            hover = f"Tầng 1 (t < t0) · {_format_feature_vi(node)} — {role_txt}"
        else:
            color, size, t_color = "#64748B", 11, PALETTE["ink"]
            label = node.replace("pre_", "Z: ")
            hover = f"Biến gây nhiễu Z (Back-door đầy đủ): {_format_feature_vi(node)}"

        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(
                    size=size,
                    color=color,
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                text=[label],
                hovertext=[hover],
                textfont=dict(size=10.5 if node not in ("treated", "outcome_sales") else 12, color=t_color),
                textposition="bottom center" if y < 0.4 else "top center",
                hoverinfo="text",
                showlegend=False,
            )
        )

    style_plotly_fig(fig, height=350, show_legend=False, margin_t=42, margin_b=14)
    dag_title = (
        "Đồ thị Nhân quả Khám phá từ Dữ liệu (Temporal PC + GES BIC) — Xanh lục lam: True Confounder · Xám nhạt: Đã cắt cạnh thừa"
        if is_discovered
        else "Đồ thị Nhân quả Bảo thủ (Full Back-door DAG) — Nối toàn bộ biến tiền chiến dịch Z vào T và Y để tính Toán tử do(T)"
    )
    fig.update_layout(
        title=dag_title,
        xaxis=dict(visible=False, range=[-0.08, 1.08]),
        yaxis=dict(visible=False, range=[0.0, 1.12]),
    )
    return fig


def _resolve_sme_inputs_from_session(
    sample_inv: pd.DataFrame,
    sample_camp: pd.DataFrame,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str, str | None]:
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
            SYNTHETIC_SME_BENCHMARK_LABEL,
            None,
        )
    return None, None, "", None


def _render_pilot_holdout_panel(
    targets_df: pd.DataFrame,
    currency: str,
    unit_label: str,
    campaign_cost: float,
    key_prefix: str,
) -> None:
    """Render Clean Light Editorial 80/20 Stratified Pilot Holdout splitter & CSV exports (zero st.info boxes)."""
    pilot = split_pilot_holdout(
        targets_df=targets_df,
        holdout_ratio=0.20,
        stratify_col="primary_store_cluster",
        score_col="pre_monetary",
        campaign_cost=campaign_cost,
        random_state=42,
    )
    treat_df = pilot["treatment_df"]
    hold_df = pilot["holdout_df"]
    summ = pilot["summary"]

    if summ["n_total"] < 2:
        st.caption(f"Tập đang chọn hiện có {summ['n_total']} {unit_label} (cần tối thiểu 2 {unit_label} để tách Nhóm A và Nhóm B).")
        return

    abs_smd = abs(float(summ["pre_monetary_smd"]))
    smd_tag = "Đạt chuẩn cân bằng RCT (< 0.10)" if abs_smd < 0.10 else "Đã phân tầng theo Chi nhánh × Mức chi tiêu"
    mean_t_txt = _fmt_money(float(summ["mean_pre_monetary_treatment"]), currency)
    mean_h_txt = _fmt_money(float(summ["mean_pre_monetary_holdout"]), currency)
    saved_txt = _fmt_money(float(summ["pilot_cost_saved"]), currency)

    st.markdown(
        f'<div class="cs-field-box">'
        f'<div class="cs-field-box-title">Thiết kế Thử nghiệm Đối chứng Thực địa 2 Nhóm — Stratified 80% / 20% A/B Pilot ({summ["n_total"]} {unit_label})</div>'
        f'<div class="cs-sec-note">'
        f'• <b>Nhóm A — Gửi Voucher (80%):</b> <code>{summ["n_treatment"]} {unit_label}</code> (Chi tiêu gốc TB: <code>{mean_t_txt}</code>) &nbsp;|&nbsp; '
        f'<b>Nhóm B — Đối chứng Giữ lại Không gửi (20%):</b> <code>{summ["n_holdout"]} {unit_label}</code> (Chi tiêu gốc TB: <code>{mean_h_txt}</code> · tiết kiệm ngay <code>{saved_txt}</code> vốn test).<br>'
        f'• <b>Kiểm định cân bằng tiền thực nghiệm:</b> <code>|SMD| = {abs_smd:.3f}</code> ({smd_tag}). '
        f'Sau 2–4 tuần chạy trên chuỗi cửa hàng nhỏ, đo trực tiếp <code>Lãi ròng thực địa = (Chi tiêu TB Nhóm A − Chi tiêu TB Nhóm B) × Số {unit_label} Nhóm A × Biên lãi gộp − Chi phí mã Nhóm A</code> trước khi nhân rộng toàn chuỗi.'
        f"</div></div>",
        unsafe_allow_html=True,
    )
    dl_a, dl_b = st.columns(2)
    with dl_a:
        st.download_button(
            f"Xuất CSV Nhóm A — Gửi Voucher (80% · {summ['n_treatment']} {unit_label})",
            data=treat_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"pilot_{key_prefix}_nhom_A_gui_voucher_80pct.csv",
            mime="text/csv",
            key=f"dl_pilot_a_{key_prefix}",
            help="Danh sách 80% khách nhận voucher trong đợt Pilot thực địa.",
        )
    with dl_b:
        st.download_button(
            f"Xuất CSV Nhóm B — Đối chứng Không gửi (20% · {summ['n_holdout']} {unit_label})",
            data=hold_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"pilot_{key_prefix}_nhom_B_doi_chung_holdout_20pct.csv",
            mime="text/csv",
            key=f"dl_pilot_b_{key_prefix}",
            help="Danh sách 20% khách đối chứng giữ lại KHÔNG gửi voucher để đo chênh lệch doanh số tiền thật sau 2–4 tuần.",
        )


def _render_sme_tab(
    sample_inv: pd.DataFrame,
    sample_camp: pd.DataFrame,
    sme_bundle: dict | None,
    sme_source_label: str,
    sme_error: str | None,
) -> None:
    st.markdown(
        render_section_header_html(
            "Trạm Nạp Dữ liệu Doanh nghiệp SME (KiotViet / Sapo / Haravan — VNĐ)",
            "Tải lên 2 file CSV thực tế hoặc kích hoạt Bộ Mô phỏng Chuẩn POS SME Việt Nam (Synthetic Benchmark · 300 khách) để tự động đồng bộ kết quả phân tích bằng VNĐ sang toàn bộ Tab 1 đến Tab 5.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(render_sme_steps_html(), unsafe_allow_html=True)

    dl1, dl2, dl3 = st.columns([1, 1, 1.35])
    with dl1:
        st.download_button(
            "Tải Mẫu 1: Hóa đơn (.csv)",
            data=sample_inv.to_csv(index=False).encode("utf-8-sig"),
            file_name="hoa_don_ban_hang_mau.csv",
            mime="text/csv",
            help="Định dạng hóa đơn tối thiểu: ma_khach_hang, ngay_mua, thanh_tien (tùy chọn chi_nhanh, nhom_hang, do_tuoi, thu_nhap).",
        )
    with dl2:
        st.download_button(
            "Tải Mẫu 2: Đã gửi mã (.csv)",
            data=sample_camp.to_csv(index=False).encode("utf-8-sig"),
            file_name="danh_sach_gui_khuyen_mai_mau.csv",
            mime="text/csv",
            help="Danh sách khách hàng đã nhận tin nhắn/voucher ở đợt trước; khách không nằm trong file này tự làm Nhóm đối chứng T=0.",
        )
    with dl3:
        st.button(
            "Chạy thử Synthetic Benchmark SME (300 khách · VNĐ)",
            key="btn_sme_demo",
            type="primary",
            help="Kích hoạt Bộ Mô phỏng Chuẩn POS SME Việt Nam (Synthetic Benchmark · 24 tuần · 3 chi nhánh TP.HCM) và đồng bộ sang toàn bộ 5 Tab.",
        )

    st.markdown(
        render_section_header_html(
            "Tải lên 2 file CSV thực tế của doanh nghiệp (Tự nhận diện cột KiotViet / Sapo có dấu & UCI Online Retail)",
            "Hỗ trợ tự động ánh xạ tiêu đề Tiếng Việt (Số điện thoại, Ngày chứng từ, Khách cần trả, Chi nhánh, Nhóm hàng) lẫn chuẩn quốc tế (CustomerID, InvoiceDate, Quantity × UnitPrice). SĐT được băm 1 chiều SHA-256 trên RAM.",
        ),
        unsafe_allow_html=True,
    )
    up1, up2 = st.columns(2)
    up1.file_uploader(
        "File 1 — Hóa đơn bán hàng (cần: ma_khach_hang, ngay_mua, thanh_tien)",
        type=["csv"],
        key="sme_inv_upload",
        help="Khuyến nghị xuất từ 8 tuần hóa đơn trở lên để mở khóa đầy đủ Cảnh báo sớm Conformal ở Tab 1. Có thể kèm cột chi_nhanh, nhom_hang, do_tuoi, thu_nhap.",
    )
    up2.file_uploader(
        "File 2 — Danh sách khách đã gửi khuyến mãi (cần: ma_khach_hang)",
        type=["csv"],
        key="sme_camp_upload",
        help="Nên chọn danh sách khách ĐƯỢC GỬI tin/voucher (Intent-to-Treat), không chỉ danh sách khách đã bấm dùng mã. Có thể kèm ngay_gui_ma, ten_chien_dich.",
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.number_input(
        "Chi phí 1 Voucher + Gửi tin (VNĐ)",
        min_value=5_000,
        max_value=500_000,
        value=int(st.session_state.get("sme_voucher_vnd", 40_000)),
        step=5_000,
        key="sme_voucher_vnd",
        help="Tổng chi phí trực tiếp cho mỗi khách hàng khi gửi mã khuyến mãi (giá trị giảm + phí Zalo OA / SMS).",
    )
    p2.slider(
        "Biên lãi gộp trung bình (%)",
        min_value=10,
        max_value=80,
        value=int(st.session_state.get("sme_margin_pct", 35)),
        step=5,
        key="sme_margin_pct",
        help="Tỷ lệ lợi nhuận gộp trên doanh thu (dùng để tính điểm hòa vốn voucher và lãi ròng tăng thêm).",
    )
    p3.number_input(
        "Ngân sách khuyến mãi đợt tới (VNĐ)",
        min_value=0,
        max_value=500_000_000,
        value=int(st.session_state.get("sme_budget_vnd", 3_000_000)),
        step=500_000,
        key="sme_budget_vnd",
        help="Ngân sách tối đa dự kiến cho đợt phát voucher tiếp theo.",
    )
    p4.checkbox(
        "Ẩn danh SĐT/Mã khách (SHA-256)",
        value=bool(st.session_state.get("sme_anonymize", True)),
        key="sme_anonymize",
        help="Bật để mã hóa 1 chiều số điện thoại thành mã KH_XXXXXXXXXX theo chuẩn bảo vệ dữ liệu cá nhân.",
    )

    if sme_error:
        st.error(sme_error)
        return

    if sme_bundle is None:
        st.caption(
            "Bấm nút Chạy thử Synthetic Benchmark SME (Bộ Mô phỏng Chuẩn POS SME Việt Nam) hoặc tải lên 2 file CSV thực tế ở trên để xem kết quả phân tích, Bản tin Hành động Sáng Thứ 2 và xuất danh sách phát voucher."
        )
        return

    psum = sme_bundle["panel_summary"]
    ate_tbl = sme_bundle["causal"]["ate_comparison"].set_index("method")
    comp_tbl = sme_bundle["optimization"]["comparison"].set_index("strategy")
    naive_vnd = float(ate_tbl.loc["Naive", "ate"])
    causal_vnd = float(ate_tbl.loc["CausalForestDML", "ate"])

    sync_note = (
        "Đã đồng bộ sang toàn bộ Tab 1–4 (VNĐ)."
        if st.session_state.get("active_data_source") == "sme"
        else "Thanh bên trái đang chọn Benchmark Quốc tế ($); gạt sang Doanh nghiệp SME (VNĐ) để xem dữ liệu này trên Tab 1–4."
    )
    st.success(
        f"Đã phân tích xong {sme_source_label} ({sme_bundle['n_unique_weeks']} tuần hóa đơn; mốc đánh giá {psum['campaign_start_date']} → {psum['post_end_date']}): "
        f"{psum['n_customers']} khách hàng gồm {psum['n_treated']} khách Nhận mã (T=1) và tự động tách {psum['n_control']} khách vào Nhóm Đối chứng tự nhiên (T=0). {sync_note}"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Báo cáo trừ ngang hay gây ảo giác (Naive)",
        f"{naive_vnd:+,.0f} đ/khách",
        delta="Bị nhiễu do ưu tiên VIP tự mua",
        delta_color="off",
        help="Chênh lệch trừ ngang giữa khách nhận mã và chưa nhận mã — bị thổi phồng vì nhân viên thường gửi mã cho khách VIP vốn đã mua nhiều.",
    )
    k2.metric(
        "Doanh số tăng thêm thật nhờ mã",
        f"{causal_vnd:+,.0f} đ/khách",
        delta="Đã khử nhiễu lịch sử mua",
        help="Sức mua tăng thêm thuần túy nhờ khuyến mãi sau khi cân bằng lịch sử chi tiêu giữa nhóm nhận mã và nhóm đối chứng tự nhiên.",
    )
    k3.metric(
        "Lợi nhuận thêm đợt tới (Ước tính)",
        f"{comp_tbl.loc['CausalShield', 'net_incremental_profit']:+,.0f} đ",
        delta=f"ROI ước tính {comp_tbl.loc['CausalShield', 'roi_pct']:.1f}%",
        help="Lợi nhuận tăng thêm ròng ƯỚC TÍNH trước chiến dịch khi chỉ gửi mã cho nhóm khách mua thêm nhờ voucher. Nên bấm Tách 20% Nhóm Đối chứng Pilot bên dưới để thử nhỏ trên 1 cửa hàng thật.",
    )
    k4.metric(
        "Lời hơn cách tặng VIP truyền thống (RFM)",
        f"{comp_tbl.loc['CausalShield', 'savings_vs_rfm']:+,.0f} đ",
        delta=f"Nếu tặng VIP: {comp_tbl.loc['RFM', 'net_incremental_profit']:+,.0f} đ",
        help="Khoản lợi nhuận ước tính tiết kiệm và gia tăng thêm so với cách truyền thống chỉ lọc khách VIP chi tiêu cao nhất để tặng mã.",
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
                color_discrete_map=STRATEGY_COLORS,
                title="Lợi nhuận Ròng Tăng thêm (VNĐ) theo % Khách hàng Phát Voucher",
                labels={"pct_targeted": "% Tệp khách hàng phát voucher", "net_incremental_profit": "Lợi nhuận ròng tăng thêm (VNĐ)"},
            )
            fig_sme.add_hline(y=0, line_dash="dot", line_color=PALETTE["neutral"])
            style_plotly_fig(fig_sme, height=340)
            st.plotly_chart(fig_sme, width="stretch", config=PLOTLY_CONFIG)
    with c_right:
        st.markdown(
            render_section_header_html(
                "So sánh hiệu quả kinh tế dưới ngân sách hiện tại (VNĐ)",
                "Đối chiếu trực tiếp chiến lược CausalShield với cách tặng VIP (RFM), dự báo chi tiêu và ngẫu nhiên.",
            ),
            unsafe_allow_html=True,
        )
        st.dataframe(sme_bundle["optimization"]["comparison"], width="stretch", hide_index=True)

    rec_df = sme_bundle["recommended_targets"]
    avoid_df = sme_bundle["avoid_targets"]

    top_sme_alert = "Toàn chuỗi SME"
    n_sme_alerts = 0
    top_sme_shap = "Biến động chu kỳ tuần & lịch gửi mã"
    if sme_bundle.get("forecast_available") and sme_bundle.get("forecast"):
        fc_sme_p = sme_bundle["forecast"]["predictions"]
        n_sme_alerts = int(sme_bundle["forecast"]["metrics"].get("n_alerts", 0))
        al_rows = fc_sme_p[fc_sme_p["is_decline_alert"]].sort_values("severity_score", ascending=False)
        if not al_rows.empty:
            r0 = al_rows.iloc[0]
            top_sme_alert = f"{r0['store_cluster']} | {r0['department']}"
            sh_sme = sme_bundle["forecast"]["shap_drivers"]
            sh_sub = sh_sme[(sh_sme["store_cluster"] == r0["store_cluster"]) & (sh_sme["department"] == r0["department"])]
            if not sh_sub.empty:
                top_sme_shap = _format_feature_vi(str(sh_sub.iloc[0]["feature"]))

    sme_fair_audit = run_fairness_audit(
        sme_bundle["optimization"]["selected_households"],
        protected_cols=["age_desc", "income_desc"],
        min_group_size=5,
    )
    sme_brief_html = generate_monday_action_brief_html(
        business_name=sme_source_label,
        currency="VND",
        top_alert_label=top_sme_alert,
        n_alerts=n_sme_alerts,
        top_shap_driver=top_sme_shap,
        n_persuadables_selected=int(len(rec_df)),
        n_excluded_vips_dogs=int(len(avoid_df)),
        budget_text=f"{float(comp_tbl.loc['CausalShield', 'total_cost']):,.0f} đ",
        net_profit_text=f"{float(comp_tbl.loc['CausalShield', 'net_incremental_profit']):+,.0f} đ",
        roi_text=f"{float(comp_tbl.loc['CausalShield', 'roi_pct']):+.1f}%",
        fairness_status=str(sme_fair_audit["overall_status"]),
        cannibalization_note="Khuyến nghị rà soát chéo giá kệ đối với các mã SKU khuyến mãi sâu cùng ngành hàng.",
    )
    act_s1, act_s2 = st.columns([1.35, 1.0])
    with act_s1:
        st.download_button(
            "Tải Bản tin Hành động Sáng Thứ 2 (1 Trang A4 HTML / In PDF)",
            data=sme_brief_html.encode("utf-8"),
            file_name="ban_tin_hanh_dong_sang_thu_2_sme.html",
            mime="text/html",
            key="dl_sme_monday_brief",
            help="Mở file trên trình duyệt và bấm Ctrl+P để in hoặc xuất PDF 1 trang A4 gửi Quản lý Chi nhánh vào sáng Thứ 2.",
        )
    with act_s2:
        if st.button(
            "Tách sẵn 20% Nhóm Đối chứng Pilot",
            key="btn_pilot_split_sme",
            help="Tự động chia phân tầng ngẫu nhiên danh sách Nên Tặng Voucher thành 80% Nhóm A (Gửi mã) và 20% Nhóm B (Đối chứng giữ lại không gửi) để thử nhỏ trên 1 cửa hàng thật và đo ROI tiền thật sau 2–4 tuần.",
        ):
            st.session_state["show_pilot_split_sme"] = not bool(st.session_state.get("show_pilot_split_sme", False))

    st.caption(
        "Lưu ý minh bạch: Lợi nhuận hiển thị ở trên là ước tính ngoại tuyến trước chiến dịch. "
        "Để chốt lãi tiền thật, hãy bấm «Tách sẵn 20% Nhóm Đối chứng Pilot» để chạy thử nhỏ trên 1 cửa hàng thật (80% nhận mã vs. 20% không nhận mã đối chứng) trong 2–4 tuần."
    )

    if st.session_state.get("show_pilot_split_sme", False):
        _render_pilot_holdout_panel(
            targets_df=rec_df,
            currency="VND",
            unit_label="khách",
            campaign_cost=float(st.session_state.get("sme_voucher_vnd", 40_000)),
            key_prefix="sme",
        )

    sme_col_cfg = {
        "customer_display_id": st.column_config.TextColumn("Mã khách hàng ẩn danh", help="Mã khách hàng sau khi băm SHA-256."),
        "primary_store_cluster": st.column_config.TextColumn("Chi nhánh hay mua (primary_store_cluster)"),
        "primary_department": st.column_config.TextColumn("Ngành hàng chính"),
        "pre_monetary": st.column_config.NumberColumn("Tổng chi trước KM (pre_monetary)", format="%,.0f đ"),
        "pre_recency_days": st.column_config.NumberColumn("Mua lần cuối cách đây (pre_recency_days)", format="%.0f ngày"),
        "cate": st.column_config.NumberColumn("Gửi mã có giúp mua thêm không? (CATE)", format="%+,.0f đ"),
        "expected_net_profit": st.column_config.NumberColumn("Gửi mã có thêm lợi nhuận không? (Ước tính)", format="%+,.0f đ"),
        "uplift_segment": st.column_config.TextColumn("Phân nhóm phản hồi mã"),
        "ly_do_khong_gui_ma": st.column_config.TextColumn("Lý do không nên gửi mã"),
    }

    out1, out2 = st.columns(2)
    with out1:
        st.markdown(
            render_section_header_html(
                f"Danh sách NÊN TẶNG VOUCHER ({len(rec_df)} khách — Gửi mã có thêm lợi nhuận)",
                "Nhóm chỉ mua thêm nhờ có khuyến mãi (Persuadables), ước tính tạo lãi ròng dương sau khi trừ chi phí voucher.",
            ),
            unsafe_allow_html=True,
        )
        st.download_button(
            f"Xuất CSV {len(rec_df)} khách Nên Tặng Voucher",
            data=rec_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="danh_sach_nen_tang_voucher.csv",
            mime="text/csv",
            help="Tải file CSV chuẩn UTF-8 BOM để nhập thẳng vào Zalo OA, KiotViet hoặc Sapo.",
        )
        st.dataframe(rec_df.head(15), width="stretch", hide_index=True, column_config=sme_col_cfg)
    with out2:
        st.markdown(
            render_section_header_html(
                f"Danh sách KHÔNG NÊN TỐN MÃ ({len(avoid_df)} khách — Quen tự mua hoặc dễ khó chịu)",
                "Loại bỏ khách quen vốn tự mua (Sure Things) để không mất biên lãi oan và chặn gửi tin với nhóm dễ khó chịu (Sleeping Dogs).",
            ),
            unsafe_allow_html=True,
        )
        st.download_button(
            f"Xuất CSV {len(avoid_df)} khách Cần Loại trừ Khuyến mãi",
            data=avoid_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="danh_sach_khong_gui_voucher.csv",
            mime="text/csv",
            help="Danh sách loại trừ giúp tránh đốt ngân sách vào nhóm không cần giảm giá.",
        )
        st.dataframe(avoid_df.head(15), width="stretch", hide_index=True, column_config=sme_col_cfg)


def main() -> None:
    st.markdown(get_custom_css(), unsafe_allow_html=True)

    pkg_sig_hash = _current_pkg_sig_hash()
    cache_dir = _resolve_cache_dir()
    manifest_file = cache_dir / "manifest.json"
    try:
        if not manifest_file.is_file():
            raise FileNotFoundError(str(manifest_file))
        data = _load_cached_artifacts(str(cache_dir), manifest_file.stat().st_mtime_ns, pkg_sig_hash)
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

    sample_inv, sample_camp = _get_sample_sme_templates(pkg_sig_hash)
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
                    pkg_sig_hash=pkg_sig_hash,
                )
        except ValueError as exc:
            sme_error = f"Lỗi dữ liệu đầu vào: {exc}"
            if st.session_state.get("active_data_source") == "sme":
                st.session_state["active_data_source"] = "benchmark"

    with st.sidebar:
        st.markdown('<div class="cs-sb-kicker">Nguồn dữ liệu hiển thị</div>', unsafe_allow_html=True)
        active_source = st.radio(
            "Chế độ dữ liệu (Tab 1 → 5):",
            options=["benchmark", "sme"],
            format_func=lambda mode: (
                "Benchmark Quốc tế ($)"
                if mode == "benchmark"
                else "Doanh nghiệp SME (VNĐ)"
            ),
            key="active_data_source",
            help="Chuyển đổi 1 chạm toàn bộ Tab 1–5 giữa bộ dữ liệu kiểm chứng chuẩn quốc tế (USD) và dữ liệu bán hàng SME từ Tab 5 (VNĐ).",
        )

        # If user toggled directly to "sme" on the sidebar for the first time, compute the SME sample bundle right away
        if active_source == "sme" and sme_bundle is None and sme_error is None:
            st.session_state["sme_use_sample"] = True
            sme_source_label = SYNTHETIC_SME_BENCHMARK_LABEL
            sme_bundle = _compute_cached_sme_bundle(
                invoices_df=sample_inv,
                campaign_df=sample_camp,
                voucher_cost=float(st.session_state.get("sme_voucher_vnd", 40_000)),
                margin_rate=float(st.session_state.get("sme_margin_pct", 35)) / 100.0,
                budget=float(st.session_state.get("sme_budget_vnd", 3_000_000)),
                anonymize_ids=bool(st.session_state.get("sme_anonymize", True)),
                pkg_sig_hash=pkg_sig_hash,
            )

        st.markdown('<div class="cs-sb-divider"></div><div class="cs-sb-kicker">Quy mô dữ liệu đang mở</div>', unsafe_allow_html=True)
        if active_source == "sme" and sme_bundle is not None:
            psum_sb = sme_bundle["panel_summary"]
            st.metric("Tổng hóa đơn SME", f"{sme_bundle['n_invoices']:,}", help="Tổng số dòng hóa đơn đã nạp từ File 1.")
            st.metric("Số khách hàng phân tích", f"{psum_sb['n_customers']:,}", help="Tổng khách có lịch sử mua trước ngày mở chiến dịch.")
            st.metric(
                "Nhận mã / Đối chứng (T=0)",
                f"{psum_sb['n_treated']} / {psum_sb['n_control']}",
                help="Tỷ lệ khách nhận mã khuyến mãi so với Nhóm đối chứng tự nhiên được tách tự động.",
            )
        else:
            etl_sum = data["etl_summary"]
            st.metric("Tổng bản ghi thô (Big Data)", f"{etl_sum.get('total_raw_records', 0):,}", help="Tổng số dòng giao dịch và hiển thị từ bộ Dunnhumby Complete Journey.")
            st.metric("Số hộ gia đình phân tích", f"{etl_sum.get('n_households', 0):,}", help="Tổng hộ gia đình có đầy đủ lịch sử mua trước chiến dịch Campaign 18.")
            st.metric("Dung lượng UI Cache", f"{data['manifest'].get('total_size_mb', 0):.2f} MB", help="Dữ liệu tiền xử lý nén gọn dưới 50 MB giúp tải tức thì trên Cloud.")

    is_sme_mode = active_source == "sme" and sme_bundle is not None
    currency = "VND" if is_sme_mode else "USD"
    unit_label = "khách" if is_sme_mode else "hộ"

    if is_sme_mode:
        fc_avail = bool(sme_bundle["forecast_available"])
        fc_unavail_msg = sme_bundle["forecast_unavailable_reason"]
        fc_metrics = sme_bundle["forecast"]["metrics"] if fc_avail else {}
        fc_preds = sme_bundle["forecast"]["predictions"] if fc_avail else pd.DataFrame()
        fc_ablation = sme_bundle["forecast"].get("ablation_table", pd.DataFrame()) if fc_avail else pd.DataFrame()
        shap_df = sme_bundle["forecast"]["shap_drivers"] if fc_avail else pd.DataFrame()
        dag_spec = sme_bundle["causal"]["dag_spec"]
        hh_cate = sme_bundle["causal"]["household_cate"]
        sme_disc = sme_bundle["causal"].get("discovery") or discover_temporal_dag(hh_cate)
        disc_spec = sme_disc["discovered_dag_spec"]
        disc_roles = sme_disc["variable_roles"]
        ate_df = sme_bundle["causal"]["ate_comparison"]
        sme_breakeven = float(st.session_state.get("sme_voucher_vnd", 40_000)) / max(
            float(st.session_state.get("sme_margin_pct", 35)) / 100.0, 0.01
        )
        effects_sum = sme_bundle["causal"].get("effects_summary") or compute_effects_summary(
            hh_cate, breakeven_lift=sme_breakeven
        )
        bal_df = sme_bundle["causal"]["diagnostics"]["balance_table"]
        ref_df = sme_bundle["causal"]["refutations"]
        sens_df = sme_bundle["causal"].get("sensitivity_curve")
        if sens_df is None:
            hh_ov_s = hh_cate[hh_cate["in_overlap"].astype(bool)] if "in_overlap" in hh_cate.columns else hh_cate
            s_cols = [c for c in ["pre_monetary", "pre_frequency", "pre_recency_days", "pre_avg_basket"] if c in hh_ov_s.columns]
            sens_df = compute_unobserved_sensitivity_curve(
                Y_ov=hh_ov_s["outcome_sales"].to_numpy(dtype=float),
                T_ov=hh_ov_s["treated"].to_numpy(dtype=float),
                X_ov=hh_ov_s[s_cols].to_numpy(dtype=float),
                feat_names=s_cols,
                base_ate=float(ate_df.set_index("method").loc["CausalForestDML", "ate"]),
            )
        diag = sme_bundle["causal"]["diagnostics"]
        dr_ope = sme_bundle["causal"]["dr_ope_summary"]
        cluster_state_key = "tab3_cluster_sme"
        dept_state_key = "tab3_dept_sme"
        is_synth_sme = st.session_state.get("sme_inv_upload") is None
        source_badge = (
            f"Synthetic Benchmark SME (VNĐ) · {sme_bundle['panel_summary']['n_customers']:,} khách"
            if is_synth_sme
            else f"CSV Thực tế SME (VNĐ) · {sme_bundle['panel_summary']['n_customers']:,} khách"
        )
    else:
        fc_avail = True
        fc_unavail_msg = ""
        fc_metrics = data["forecast_metrics"]
        fc_preds = data["forecast_preds"]
        fc_ablation = data.get("forecast_ablation", pd.DataFrame())
        shap_df = data["shap_drivers"]
        dag_spec = data["dag_spec"]
        hh_cate = data["household_cate"]
        if "discovered_dag_spec" in data and "discovery_roles" in data:
            disc_spec = data["discovered_dag_spec"]
            disc_roles = data["discovery_roles"]
        else:
            bench_disc = discover_temporal_dag(hh_cate)
            disc_spec = bench_disc["discovered_dag_spec"]
            disc_roles = bench_disc["variable_roles"]
        ate_df = data["ate_comparison"]
        effects_sum = data.get("effects_summary") or compute_effects_summary(hh_cate, breakeven_lift=16.67)
        bal_df = data["balance_table"]
        ref_df = data["refutations"]
        sens_df = data["sensitivity_curve"]
        diag = data["diagnostics_summary"]
        dr_ope = data["dr_ope_summary"]
        cluster_state_key = "tab3_cluster"
        dept_state_key = "tab3_dept"
        source_badge = "Benchmark Quốc tế (USD $) · 39,6M bản ghi"

    hill_rec = data["hillstrom_recovery"]
    hill_curves = data["hillstrom_curves"]
    hill_rct_profit = data["hillstrom_rct_profit"]
    hill_ablation = data.get("hillstrom_ablation", pd.DataFrame())
    hill_metrics = data["hillstrom_metrics"]
    multi_camp_tbl = data.get("multi_campaign_table", pd.DataFrame())
    cannib_tbl = data["cannibalization_table"]
    cannib_sum = data["cannibalization_summary"]

    # Top Header + 3-Card Executive Decision Strip (understand the whole value proposition in 3 seconds)
    st.markdown(render_top_header_html(is_sme_mode=is_sme_mode, source_badge=source_badge), unsafe_allow_html=True)

    ate_indexed = ate_df.set_index("method")
    naive_ate_val = float(ate_indexed.loc["Naive", "ate"])
    cf_ate_val = float(ate_indexed.loc["CausalForestDML", "ate"])

    if is_sme_mode:
        exec_comp = sme_bundle["optimization"]["comparison"].set_index("strategy")
    else:
        default_opt = optimize_promotion_budget(
            hh_cate,
            budget=round(0.30 * len(hh_cate) * 5.0, 1),
            margin_rate=0.30,
            campaign_cost=5.0,
        )
        exec_comp = default_opt["comparison"].set_index("strategy")

    cs_profit_val = float(exec_comp.loc["CausalShield", "net_incremental_profit"])
    cs_roi_val = float(exec_comp.loc["CausalShield", "roi_pct"])
    savings_vs_rfm_val = float(exec_comp.loc["CausalShield", "savings_vs_rfm"])

    if fc_avail:
        card1 = {
            "label": "Rủi ro sụt giảm doanh số",
            "tag": "Conformal 90%",
            "value": f"{fc_metrics['n_alerts']} điểm cảnh báo",
            "sub": f"Tỷ lệ báo động giả {fc_metrics['false_alarm_rate']*100:.2f}% (≤ 5%) · phát hiện sớm {fc_metrics['avg_lead_time_weeks']} tuần",
            "tone": "danger" if int(fc_metrics["n_alerts"]) > 0 else "teal",
        }
    else:
        card1 = {
            "label": "Rủi ro sụt giảm doanh số",
            "tag": "Conformal 90%",
            "value": "Cần ≥ 8 tuần hóa đơn",
            "sub": f"File hiện có {sme_bundle['n_unique_weeks']} tuần lịch sử · Tab 2–5 đã hoàn tất",
            "tone": "neutral",
        }

    exec_cards = [
        card1,
        {
            "label": "Hiệu ứng thật của khuyến mãi",
            "tag": "Đã khử nhiễu",
            "value": f"{_fmt_money(cf_ate_val, currency, signed=True)}/{unit_label}",
            "sub": f"So với ảo giác BI trừ ngang {_fmt_money(naive_ate_val, currency, signed=True)}/{unit_label} (bị thiên lệch VIP)",
            "tone": "teal",
        },
        {
            "label": "Lợi nhuận tăng thêm (Ước tính)",
            "tag": f"ROI {cs_roi_val:.1f}%",
            "value": _fmt_money(cs_profit_val, currency, signed=True),
            "sub": f"Ước tính vượt cách tặng VIP (RFM) {_fmt_money(savings_vs_rfm_val, currency, signed=True)}",
            "tone": "positive" if cs_profit_val >= 0 else "neutral",
        },
    ]
    st.markdown(render_executive_strip_html(exec_cards), unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Cảnh báo sớm",
            "Phòng thí nghiệm Nhân quả",
            "Tối ưu ngân sách",
            "Công bằng & Minh bạch",
            "Dữ liệu Doanh nghiệp",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: CONFORMAL EARLY-WARNING & SHAP
    # ------------------------------------------------------------------
    with tab1:
        st.markdown(
            render_section_header_html(
                "Cảnh báo sớm sụt giảm doanh số có bảo chứng xác suất (Conformal Early-Warning)",
                "Dải tin cậy tự co giãn theo độ biến động riêng của từng ngành hàng — chỉ đánh dấu đỏ khi doanh số rơi thủng ngưỡng an toàn toán học (< 5% báo động giả).",
            ),
            unsafe_allow_html=True,
        )
        if not fc_avail:
            st.warning(fc_unavail_msg)
        else:
            c1, c2, c3, c4 = st.columns(4)
            wape_diff_pp = (float(fc_metrics["lgbm_wape"]) - float(fc_metrics["naive_wape"])) * 100.0
            c1.metric(
                "Sai số dự báo (LightGBM WAPE)",
                f"{fc_metrics['lgbm_wape']*100:.2f}%",
                delta=f"{wape_diff_pp:+.2f}% vs Naive ({fc_metrics['naive_wape']*100:.2f}%) · sMAPE {fc_metrics['lgbm_smape']*100:.1f}%",
                delta_color="inverse",
                help="WAPE đo sai số tổng doanh số tuyệt đối giữa mô hình Seasonal-Residual LightGBM và doanh số thực tế — thấp hơn Seasonal Naive chứng tỏ dự báo chính xác hơn.",
            )
            c2.metric(
                "Báo động giả (Lower-tail)",
                f"{fc_metrics['false_alarm_rate']*100:.2f}%",
                delta=f"Độ phủ {fc_metrics.get('empirical_coverage', 0.90)*100:.1f}% · Mục tiêu ≤ 5.0%",
                help="Tỷ lệ cảnh báo nhầm ở đuôi dưới khi không có sụt giảm thực sự. Bảo chứng Weighted Locally-Adaptive Conformal giữ báo giả dưới 5% và độ phủ sát 90%.",
            )
            c3.metric(
                "Điểm cảnh báo sụt giảm",
                f"{fc_metrics['n_alerts']}",
                help="Tổng số tuần có doanh số thực tế rơi xuống dưới ngưỡng sàn Conformal 90% trong cửa sổ kiểm thử.",
            )
            c4.metric(
                "Cảnh báo sớm trung bình",
                f"{fc_metrics['avg_lead_time_weeks']} tuần",
                help="Số tuần phát hiện sớm trung bình trước khi chuỗi doanh số chạm đáy sụt giảm.",
            )

            series_pairs = (
                fc_preds.groupby(["store_cluster", "department"], as_index=False)["is_decline_alert"]
                .sum()
                .sort_values("is_decline_alert", ascending=False)
            )
            if series_pairs.empty:
                st.caption("Chưa có chuỗi dữ liệu dự báo trong cửa sổ kiểm thử.")
            else:
                pair_options = [(str(r.store_cluster), str(r.department), int(r.is_decline_alert)) for r in series_pairs.itertuples()]
                ctrl_l, ctrl_r = st.columns([1.8, 1.2], vertical_alignment="bottom")
                with ctrl_l:
                    sel_pair = st.selectbox(
                        "Chọn Cụm Cửa hàng / Chi nhánh × Ngành hàng để kiểm tra:",
                        pair_options,
                        key="tab1_pair_sme" if is_sme_mode else "tab1_pair_bench",
                        format_func=lambda p: f"{p[0]} | {p[1]} ({p[2]} cảnh báo)",
                        help="Danh sách sắp xếp ưu tiên các cặp Chi nhánh × Ngành hàng có nhiều điểm cảnh báo rơi ngưỡng nhất lên đầu.",
                    )
                sel_cluster, sel_dept, sel_alert_cnt = sel_pair

                with ctrl_r:
                    handoff_clicked = st.button(
                        f"Mở Tab 3 tối ưu ({sel_cluster} · {sel_dept})",
                        key="handoff_tab1_to_tab3",
                        type="primary",
                        help="Tự động điền chi nhánh và ngành hàng đang sụt giảm vào bộ lọc tối ưu ngân sách ở Tab 3.",
                    )
                if handoff_clicked:
                    st.session_state[cluster_state_key] = sel_cluster
                    st.session_state[dept_state_key] = sel_dept
                    st.success(f"Đã đồng bộ bộ lọc sang Tab 3: {sel_cluster} | {sel_dept} ({sel_alert_cnt} cảnh báo). Bấm sang Tab 3 để xem phương án giải cứu.")

                sub_fc = fc_preds[(fc_preds["store_cluster"] == sel_cluster) & (fc_preds["department"] == sel_dept)].sort_values("week_no")

                fig_fc = go.Figure()
                fig_fc.add_trace(
                    go.Scatter(
                        x=list(sub_fc["week_no"]) + list(sub_fc["week_no"])[::-1],
                        y=list(sub_fc["upper_bound"]) + list(sub_fc["lower_bound"])[::-1],
                        fill="toself",
                        fillcolor="rgba(15, 118, 110, 0.11)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Dải an toàn Conformal (90%)",
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=sub_fc["week_no"],
                        y=sub_fc["pred_sales"],
                        mode="lines",
                        name="Dự báo LightGBM",
                        line=dict(color=PALETTE["accent"], width=2.2),
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=sub_fc["week_no"],
                        y=sub_fc["actual_sales"],
                        mode="lines+markers",
                        name="Doanh số thực tế",
                        line=dict(color=PALETTE["ink"], width=2.0),
                        marker=dict(size=5, color=PALETTE["ink"]),
                    )
                )
                alerts_pt = sub_fc[sub_fc["is_decline_alert"]]
                if not alerts_pt.empty:
                    fig_fc.add_trace(
                        go.Scatter(
                            x=alerts_pt["week_no"],
                            y=alerts_pt["actual_sales"],
                            mode="markers",
                            name="Cảnh báo rơi ngưỡng",
                            marker=dict(color=PALETTE["danger"], size=11, symbol="x", line=dict(width=1.5)),
                        )
                    )
                y_axis_label = "Doanh số (VNĐ)" if currency == "VND" else "Doanh số ($)"
                fig_fc.update_layout(
                    title=f"Dự báo & Dải Conformal: {sel_cluster} — {sel_dept} (theo tuần tương đối WEEK_NO)",
                    xaxis_title="Tuần (WEEK_NO)",
                    yaxis_title=y_axis_label,
                )
                style_plotly_fig(fig_fc, height=380)
                st.plotly_chart(fig_fc, width="stretch", config=PLOTLY_CONFIG)

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown(
                        render_section_header_html(
                            "Yếu tố giải thích biến động (SHAP Drivers)",
                            "Đo mức đóng góp chuẩn hóa của từng yếu tố tới mức dự báo (xanh lá kéo tăng, đỏ kéo giảm).",
                        ),
                        unsafe_allow_html=True,
                    )
                    sub_shap = shap_df[(shap_df["store_cluster"] == sel_cluster) & (shap_df["department"] == sel_dept)].head(8).copy()
                    if not sub_shap.empty:
                        sub_shap["feature_vi"] = sub_shap["feature"].astype(str).map(_format_feature_vi)
                        fig_shap = px.bar(
                            sub_shap.sort_values("shap_value"),
                            x="shap_value",
                            y="feature_vi",
                            orientation="h",
                            color="direction",
                            labels={"shap_value": "Mức đóng góp SHAP", "feature_vi": ""},
                            color_discrete_map={"positive": PALETTE["positive"], "negative": PALETTE["danger"]},
                        )
                        style_plotly_fig(fig_shap, height=310, margin_t=28)
                        st.plotly_chart(fig_shap, width="stretch", config=PLOTLY_CONFIG)
                    else:
                        st.caption("Chuỗi này không kích hoạt cảnh báo sụt giảm trong cửa sổ kiểm thử.")
                with col_r:
                    st.markdown(
                        render_section_header_html(
                            "Danh sách điểm cảnh báo nghiêm trọng nhất",
                            "Sắp xếp theo mức độ rơi sâu dưới ngưỡng sàn Conformal (severity_score).",
                        ),
                        unsafe_allow_html=True,
                    )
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
                            "severity_score": st.column_config.NumberColumn("Độ nghiêm trọng", format="%.3f"),
                        },
                    )

                if not fc_ablation.empty:
                    with st.expander(
                        "Bảng Đối chứng Thực nghiệm Ablation 3 Phương pháp Cảnh báo sớm (Ngưỡng cứng BI -20% vs. Global Conformal vs. Locally-Adaptive Weighted Conformal)"
                    ):
                        abl_disp = fc_ablation.copy()
                        for pct_c in ["false_alarm_rate", "empirical_coverage", "series_coverage_std", "mean_relative_width"]:
                            if pct_c in abl_disp.columns:
                                abl_disp[pct_c] = (abl_disp[pct_c].astype(float) * 100.0).round(2)
                        st.dataframe(
                            abl_disp,
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "method": st.column_config.TextColumn("Phương pháp Cảnh báo"),
                                "false_alarm_rate": st.column_config.NumberColumn("Báo động giả Calibration (%)", format="%.2f%%"),
                                "empirical_coverage": st.column_config.NumberColumn("Độ phủ Thực tế Test (%)", format="%.2f%%"),
                                "series_coverage_std": st.column_config.NumberColumn("Độ lệch phủ giữa các ngành — Std (%)", format="%.2f%%"),
                                "mean_relative_width": st.column_config.NumberColumn("Độ rộng dải tương đối (%)", format="%.2f%%"),
                                "n_alerts": st.column_config.NumberColumn("Số điểm cảnh báo Test"),
                            },
                        )

    # ------------------------------------------------------------------
    # TAB 2: CAUSAL LAB (3 GIFTS + REFUTATIONS + HILLSTROM RCT PROOF)
    # ------------------------------------------------------------------
    with tab2:
        if is_sme_mode:
            psum_t2 = sme_bundle["panel_summary"]
            t2_note = (
                f"Đối chiếu {psum_t2['n_treated']} khách Nhận mã (T=1) với {psum_t2['n_control']} khách Nhóm đối chứng tự nhiên (T=0) "
                f"trong {sme_source_label} để loại bỏ ảo giác BI trừ ngang ({_fmt_money(naive_ate_val, 'VND', signed=True)}/khách)."
            )
        else:
            t2_note = (
                "Đối chiếu nhóm nhận chiến dịch (T=1) với 1.367 hộ Nhóm đối chứng tự nhiên không nhận mã (T=0) trong 2.500 hộ Dunnhumby "
                "để bóc trần ảo giác BI trừ ngang (+$454.66/hộ do thiên lệch VIP)."
            )

        st.markdown(
            render_section_header_html("Phòng thí nghiệm Nhân quả — Khử nhiễu & Kiểm chứng 4 tầng", t2_note),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_field_legend_grid_html(
                HOUSEHOLD_FIELD_GUIDE,
                title="Chú thích trực tiếp từng cột dữ liệu khách hàng dùng trong mô hình nhân quả",
            ),
            unsafe_allow_html=True,
        )

        with st.expander("Xem mẫu bảng dữ liệu thực tế của từng khách hàng (10 dòng đầu)"):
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
                    "pre_monetary": st.column_config.NumberColumn("Tổng chi trước KM (pre_monetary)", format=preview_fmt),
                    "pre_avg_basket": st.column_config.NumberColumn("Trung bình mỗi hóa đơn (pre_avg_basket)", format=preview_fmt),
                    "pre_prior_campaigns": st.column_config.NumberColumn("Đợt KM từng nhận (pre_prior_campaigns)"),
                    "pre_coupon_redemptions": st.column_config.NumberColumn("Số lần dùng mã (pre_coupon_redemptions)"),
                    "primary_store_cluster": st.column_config.TextColumn("Chi nhánh hay mua (primary_store_cluster)"),
                    "age_desc": st.column_config.TextColumn("Độ tuổi — thiếu ghi Unknown (age_desc)"),
                    "income_desc": st.column_config.TextColumn("Thu nhập — thiếu ghi Unknown (income_desc)"),
                    "outcome_sales": st.column_config.NumberColumn("Chi tiêu sau 1 tháng (outcome_sales)", format=preview_fmt),
                },
            )

        dag_mode = st.radio(
            "Chế độ Đồ thị Nhân quả (Causal Discovery vs. Domain Back-door):",
            options=["discovered", "full"],
            format_func=lambda m: (
                "Khám phá từ dữ liệu (Temporal PC + GES BIC)"
                if m == "discovered"
                else "Đồ thị Back-door đầy đủ (Bảo thủ)"
            ),
            horizontal=True,
            key="dag_view_mode",
            help="Chế độ Khám phá tự động dùng Bất đối xứng Thời gian (Z → T → Y), Kiểm định Độc lập có điều kiện PC (Fisher-z) và Tìm kiếm Tham lam BIC để chỉ giữ các cạnh nhân quả thực sự có ý nghĩa thống kê.",
        )

        sens_chk = disc_spec.get("sensitivity_check", {})
        true_conf_list = disc_spec.get("true_confounders", [])
        top_conf_preview = ", ".join(true_conf_list[:3]) if true_conf_list else "Không phát hiện thiên lệch chọn mẫu mạnh"
        if len(true_conf_list) > 3:
            top_conf_preview += f" (+{len(true_conf_list) - 3})"

        disc_cards = [
            {
                "label": "Tinh gọn cạnh (Occam BIC)",
                "value": f"{disc_spec.get('n_retained_edges', 0)} / {disc_spec.get('n_candidate_edges', 0)} cạnh giữ lại",
                "sub": f"Gồm {disc_spec.get('n_intra_z_edges', 0)} cạnh nội tại Z → Z · cải thiện BIC -{disc_spec.get('bic_improvement', 0):.1f}",
            },
            {
                "label": "Biến gây nhiễu thật (Z → T & Z → Y)",
                "value": f"{len(true_conf_list)} biến True Confounder",
                "sub": f"Thủ phạm chính: {top_conf_preview}",
            },
            {
                "label": "Độ ổn định ATE (Khám phá vs. Đầy đủ)",
                "value": f"{_fmt_money(float(sens_chk.get('ate_discovered', 0.0)), currency, signed=True)} vs {_fmt_money(float(sens_chk.get('ate_full_backdoor', 0.0)), currency, signed=True)}",
                "sub": (
                    f"Cùng nằm trong 95% CI ({sens_chk.get('discovered_feature_count', 0)}/{sens_chk.get('full_feature_count', 0)} biến · cần lọc CATE từng nhóm)"
                    if sens_chk.get("consistent", True)
                    else "Có chênh lệch khi lược bớt biến — nên giữ tập đầy đủ"
                ),
            },
        ]
        st.markdown(
            render_discovery_strip_html(disc_cards, disc_spec.get("lingam_rejection_reason", "")),
            unsafe_allow_html=True,
        )

        active_dag_spec = disc_spec if dag_mode == "discovered" else dag_spec
        st.plotly_chart(_render_dag_figure(active_dag_spec), width="stretch", config=PLOTLY_CONFIG)

        with st.expander("Xem bảng kiểm định Khám phá Nhân quả từng biến (PC Fisher-z p-value, ΔBIC & Vai trò nhân quả)"):
            roles_disp = disc_roles.copy()
            roles_disp["feature_vi"] = roles_disp["feature"].astype(str).map(_format_feature_vi)
            cols_order = [
                "feature_vi",
                "role_vi",
                "has_edge_to_T",
                "p_value_T",
                "delta_bic_T",
                "has_edge_to_Y",
                "p_value_Y",
                "delta_bic_Y",
            ]
            avail_rcols = [c for c in cols_order if c in roles_disp.columns]
            st.dataframe(
                roles_disp[avail_rcols],
                width="stretch",
                hide_index=True,
                column_config={
                    "feature_vi": st.column_config.TextColumn("Biến tiền chiến dịch (Tầng thời gian Z)"),
                    "role_vi": st.column_config.TextColumn("Vai trò nhân quả khám phá từ dữ liệu"),
                    "has_edge_to_T": st.column_config.CheckboxColumn("Cạnh Z → T"),
                    "p_value_T": st.column_config.NumberColumn("PC p-value (T)", format="%.4f"),
                    "delta_bic_T": st.column_config.NumberColumn("ΔBIC (T)", format="%+.2f"),
                    "has_edge_to_Y": st.column_config.CheckboxColumn("Cạnh Z → Y"),
                    "p_value_Y": st.column_config.NumberColumn("PC p-value (Y)", format="%.4f"),
                    "delta_bic_Y": st.column_config.NumberColumn("ΔBIC (Y)", format="%+.2f"),
                },
            )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                render_section_header_html(
                    "1. Bóc trần ảo giác BI: Naive (nhiễu) vs. Đã khử nhiễu (DML / CausalForest)",
                    "Thanh đỏ phản ánh sai số cộng gộp sức mua tự nhiên của VIP; thanh xanh lục lam là tác động thật sau khử nhiễu.",
                ),
                unsafe_allow_html=True,
            )
            bar_colors = []
            for m in ate_df["method"]:
                if m == "Naive":
                    bar_colors.append(PALETTE["danger"])
                elif m == "CausalForestDML":
                    bar_colors.append(PALETTE["accent"])
                elif m == "LinearDML":
                    bar_colors.append("#0D9488")
                else:
                    bar_colors.append("#CBD5E1")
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
                        color="#64748B",
                        thickness=1.3,
                    ),
                    marker_color=bar_colors,
                )
            )
            ate_unit = "VNĐ/khách" if currency == "VND" else "$/hộ"
            fig_ate.update_layout(yaxis_title=f"Tác động trung bình ATE ({ate_unit})")
            style_plotly_fig(fig_ate, height=390, show_legend=False, margin_t=24)
            st.plotly_chart(fig_ate, width="stretch", config=PLOTLY_CONFIG)

        with col_b:
            st.markdown(
                render_section_header_html(
                    "2. Bằng chứng cân bằng 2 nhóm Nhận mã & Đối chứng (Chuẩn vàng SMD < 0.10)",
                    "Sau khi gán trọng số nhân quả, mọi đặc trưng lịch sử mua của 2 nhóm hội tụ sát vạch 0.10.",
                ),
                unsafe_allow_html=True,
            )
            bal_plot = bal_df.copy()
            bal_plot["feature_vi"] = bal_plot["feature"].astype(str).map(_format_feature_vi)
            fig_smd = go.Figure()
            fig_smd.add_trace(
                go.Scatter(
                    x=bal_plot["smd_before"],
                    y=bal_plot["feature_vi"],
                    mode="markers",
                    name="Trước khử nhiễu (Thiên lệch)",
                    marker=dict(color=PALETTE["danger"], size=9),
                )
            )
            fig_smd.add_trace(
                go.Scatter(
                    x=bal_plot["smd_after"],
                    y=bal_plot["feature_vi"],
                    mode="markers",
                    name="Sau khử nhiễu CausalShield",
                    marker=dict(color=PALETTE["positive"], size=9),
                )
            )
            fig_smd.add_vline(
                x=0.10,
                line_dash="dash",
                line_color=PALETTE["neutral"],
                annotation_text="Ngưỡng 0.10",
                annotation_font_color=PALETTE["ink_muted"],
            )
            fig_smd.update_layout(xaxis_title="Độ lệch chuẩn hóa giữa 2 nhóm (SMD)")
            style_plotly_fig(fig_smd, height=390, margin_t=36)
            st.plotly_chart(fig_smd, width="stretch", config=PLOTLY_CONFIG)

        st.markdown(
            render_section_header_html(
                "Phân rã 3 Hiệu ứng Nhân quả: ATE (Toàn tệp) · ATT (Đã gửi mã T=1) · ATC (Bị bỏ quên T=0)",
                "Khung Kết quả Tiềm năng (Potential Outcomes) không chỉ hỏi 'vì sao' mà định lượng chiến dịch cũ đã sinh lời đến đâu và cơ hội nào đang bị bỏ sót ở nhóm chưa gửi.",
            ),
            unsafe_allow_html=True,
        )
        be_lift = float(effects_sum.get("breakeven_lift", 16.67))
        ate_ov = float(effects_sum["ate"])
        att_ov = float(effects_sum["att"])
        atc_ov = float(effects_sum["atc"])
        ratio_atc = effects_sum.get("atc_to_att_ratio")
        missed_pct = float(effects_sum.get("missed_persuadables_pct", 0.0))
        p_tr = int(effects_sum.get("persuadables_in_treated", 0))
        p_ct = int(effects_sum.get("persuadables_in_control", 0))

        att_tone = "danger" if att_ov < 0 else ("caution" if att_ov < be_lift else "positive")
        att_status = "dưới ngưỡng hòa vốn" if att_ov < be_lift else "vượt ngưỡng hòa vốn"
        atc_tone = "positive" if atc_ov > att_ov and atc_ov > 0 else "neutral"
        ratio_txt = f"Cao gấp {ratio_atc:.2f}x ATT · " if ratio_atc is not None else ""

        eff_cards = [
            {
                "tag": f"ATE · n={effects_sum['n_overlap']:,}",
                "label": "Tác động Toàn tệp · E[Y(1)−Y(0)]",
                "value": f"{_fmt_money(ate_ov, currency, signed=True)}/{unit_label}",
                "sub": (
                    f"Kỳ vọng nếu phát đại trà toàn miền chồng lấn "
                    f"(95% CI: [{_fmt_money(float(effects_sum['ate_ci_lower']), currency, signed=True)}, "
                    f"{_fmt_money(float(effects_sum['ate_ci_upper']), currency, signed=True)}])."
                ),
                "tone": "teal",
            },
            {
                "tag": f"ATT · T=1 (n={effects_sum['n_treated_overlap']:,})",
                "label": "Hậu kiểm Nhóm đã gửi mã · E[τ|T=1]",
                "value": f"{_fmt_money(att_ov, currency, signed=True)}/{unit_label}",
                "sub": (
                    f"Chiến dịch cũ đang {att_status} {_fmt_money(be_lift, currency)}/{unit_label} "
                    f"· chỉ chứa {p_tr:,} {unit_label} Persuadables."
                ),
                "tone": att_tone,
            },
            {
                "tag": f"ATC · T=0 (n={effects_sum['n_control_overlap']:,})",
                "label": "Cơ hội Nhóm bị bỏ quên · E[τ|T=0]",
                "value": f"{_fmt_money(atc_ov, currency, signed=True)}/{unit_label}",
                "sub": (
                    f"{ratio_txt}chứa {p_ct:,}/{p_tr + p_ct:,} ({missed_pct:.1f}%) "
                    f"{unit_label} Persuadables chưa từng được phát mã."
                ),
                "tone": atc_tone,
            },
        ]
        st.markdown(
            render_effects_breakdown_html(eff_cards, verdict=str(effects_sum["targeting_verdict"])),
            unsafe_allow_html=True,
        )

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown(
                render_section_header_html(
                    f"3. Độ chồng lấn Điểm xu hướng (Overlap: {diag['n_after_trim']}/{diag['n_total']} {unit_label})",
                    "Xác suất nhận chiến dịch P(T=1|Z) của 2 nhóm chồng lấn nhau đảm bảo tồn tại đối chứng tương đương.",
                ),
                unsafe_allow_html=True,
            )
            fig_ov = go.Figure()
            fig_ov.add_trace(go.Histogram(x=diag["propensity_treated"], name="Nhóm Nhận mã (T=1)", opacity=0.65, marker_color=PALETTE["accent"]))
            fig_ov.add_trace(go.Histogram(x=diag["propensity_control"], name="Nhóm Đối chứng (T=0)", opacity=0.55, marker_color="#94A3B8"))
            fig_ov.update_layout(barmode="overlay", xaxis_title="Xác suất nhận chiến dịch P(T=1|Z)")
            style_plotly_fig(fig_ov, height=300, margin_t=36)
            st.plotly_chart(fig_ov, width="stretch", config=PLOTLY_CONFIG)

        with col_d:
            st.markdown(
                render_section_header_html(
                    "4. Bộ 5 Kiểm định Phản chứng Nhân quả (DoWhy OLS & Orthogonalized LinearDML)",
                    "Kiểm định Placebo tráo nhãn ngẫu nhiên, thêm nhiễu giả và cắt 80% mẫu trên cả OLS lẫn phần dư trực giao Double Machine Learning.",
                ),
                unsafe_allow_html=True,
            )
            st.dataframe(ref_df, width="stretch", hide_index=True)
            with st.expander("Xem chi tiết thông số Doubly Robust Off-Policy Evaluation (OOF DR-OPE)"):
                st.json(dr_ope)

        col_e, col_f = st.columns(2)
        with col_e:
            bench_feat_name = str(sens_df["benchmark_feature"].iloc[0]) if not sens_df.empty else "pre_monetary"
            st.markdown(
                render_section_header_html(
                    f"5. Độ nhạy Biến gây nhiễu Ẩn ngoại sinh (Cinelli-Hazlett Partial-R² · chuẩn so sánh: {bench_feat_name})",
                    "Đo biên sai lệch tối đa nếu có cú sốc ngoại sinh chưa quan sát (đối thủ giảm giá, thời tiết) mạnh gấp 0.25× đến 2.0× biến lịch sử chi tiêu mạnh nhất.",
                ),
                unsafe_allow_html=True,
            )
            if not sens_df.empty:
                fig_sens = go.Figure()
                fig_sens.add_trace(
                    go.Scatter(
                        x=list(sens_df["confounder_multiple"]) + list(sens_df["confounder_multiple"])[::-1],
                        y=list(sens_df["adjusted_ate_upper"]) + list(sens_df["adjusted_ate_lower"])[::-1],
                        fill="toself",
                        fillcolor="rgba(15, 118, 110, 0.12)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Dải biên OVB (Cinelli-Hazlett)",
                    )
                )
                fig_sens.add_trace(
                    go.Scatter(
                        x=sens_df["confounder_multiple"],
                        y=sens_df["adjusted_ate_lower"],
                        mode="lines+markers",
                        name="Cận dưới ATE xấu nhất",
                        line=dict(color=PALETTE["accent"], width=2.2),
                    )
                )
                fig_sens.add_hline(y=0.0, line_dash="dash", line_color=PALETTE["danger"])
                sens_unit = "VNĐ/khách" if currency == "VND" else "$/hộ"
                fig_sens.update_layout(
                    xaxis_title=f"Độ mạnh nhiễu ẩn so với {bench_feat_name} (× lần)",
                    yaxis_title=f"ATE hiệu chỉnh cận dưới ({sens_unit})",
                )
                style_plotly_fig(fig_sens, height=295, margin_t=28)
                st.plotly_chart(fig_sens, width="stretch", config=PLOTLY_CONFIG)

        with col_f:
            st.markdown(
                render_section_header_html(
                    "6. Hiệu ứng Tự ăn thịt Khuyến mãi giữa các Nhãn hàng (Two-Way Fixed Effects: Store + Week FE)",
                    "Tách bạch Sức bật trực tiếp của nhãn đang khuyến mãi với mức Ăn mòn doanh số sang nhãn cùng kệ để tính Tăng trưởng Ngành hàng Thuần.",
                ),
                unsafe_allow_html=True,
            )
            if not is_sme_mode and not cannib_tbl.empty:
                c_plot = cannib_tbl.head(6).copy()
                fig_can = go.Figure()
                fig_can.add_trace(
                    go.Bar(
                        x=c_plot["commodity_desc"],
                        y=c_plot["direct_lift_per_full_promo"],
                        name="Sức bật trực tiếp (Direct Lift)",
                        marker_color=PALETTE["accent"],
                    )
                )
                fig_can.add_trace(
                    go.Bar(
                        x=c_plot["commodity_desc"],
                        y=c_plot["cross_brand_effect"],
                        name="Tác động chéo nhãn cùng kệ (Cross-Brand)",
                        marker_color=PALETTE["danger"],
                    )
                )
                fig_can.add_trace(
                    go.Bar(
                        x=c_plot["commodity_desc"],
                        y=c_plot["net_category_lift"],
                        name="Tăng trưởng ngành hàng thuần (Net Lift)",
                        marker_color=PALETTE["positive"],
                    )
                )
                fig_can.update_layout(barmode="group", yaxis_title="Hiệu ứng doanh số / cửa hàng-tuần ($)")
                style_plotly_fig(fig_can, height=295, margin_t=28)
                st.plotly_chart(fig_can, width="stretch", config=PLOTLY_CONFIG)
                with st.expander(
                    f"Xem bảng chi tiết {cannib_sum.get('n_commodities_analyzed', len(cannib_tbl))} ngành hàng Two-Way Fixed Effects "
                    f"(Tỷ lệ ăn mòn TB: {cannib_sum.get('avg_cannibalization_ratio_pct', 0.0):.1f}%)"
                ):
                    st.dataframe(cannib_tbl, width="stretch", hide_index=True)
            else:
                st.markdown(
                    '<div class="cs-field-box">'
                    '<div class="cs-field-box-title">Phân tích Tự ăn thịt Khuyến mãi cấp SKU (Two-Way Fixed Effects)</div>'
                    '<div class="cs-sec-note">Chế độ CSV SME tiêu chuẩn chỉ yêu cầu 2 bảng Hóa đơn &amp; Danh sách gửi mã cho gọn nhẹ nên không bắt buộc nhật ký trưng bày từng mã vạch National vs. Private Brand. '
                    'Chuyển nút gạt thanh bên trái sang <code>Benchmark Quốc tế ($)</code> để xem mô hình Two-Way Fixed Effects bóc tách tỷ lệ tự ăn thịt trên 39,6 triệu bản ghi siêu thị thực tế.</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        if not is_sme_mode and not multi_camp_tbl.empty:
            st.markdown(
                render_section_header_html(
                    "7. Thực nghiệm Tổng quát hóa Đa Chiến dịch Lịch sử (Multi-Campaign Generalization: Campaign 8 · 13 · 18)",
                    "Kiểm chứng lặp lại trên 3 chiến dịch TypeA độc lập theo thời gian (Day 412 · Day 504 · Day 587) để chứng minh hiện tượng BI ảo giác VIP và quy luật ATC > ATT không phải ngẫu nhiên ở 1 chiến dịch.",
                ),
                unsafe_allow_html=True,
            )
            st.dataframe(
                multi_camp_tbl,
                width="stretch",
                hide_index=True,
                column_config={
                    "campaign_id": st.column_config.NumberColumn("Mã Chiến dịch"),
                    "campaign_type": st.column_config.TextColumn("Loại KM"),
                    "start_day": st.column_config.NumberColumn("Ngày bắt đầu (START_DAY)"),
                    "n_treated": st.column_config.NumberColumn("Số hộ Nhận mã (T=1)"),
                    "n_control": st.column_config.NumberColumn("Đối chứng (T=0)"),
                    "naive_ate": st.column_config.NumberColumn("Ảo giác BI Naive ($/hộ)", format="$%+,.2f"),
                    "linear_dml_ate": st.column_config.NumberColumn("LinearDML ATE ($/hộ)", format="$%+,.2f"),
                    "causal_forest_ate": st.column_config.NumberColumn("CausalForest ATE ($/hộ)", format="$%+,.2f"),
                    "att": st.column_config.NumberColumn("ATT Đã gửi T=1 ($/hộ)", format="$%+,.2f"),
                    "atc": st.column_config.NumberColumn("ATC Bị bỏ quên T=0 ($/hộ)", format="$%+,.2f"),
                    "bias_removed_pct": st.column_config.NumberColumn("Tỷ lệ khử nhiễu VIP (%)", format="%.1f%%"),
                    "atc_exceeds_att": st.column_config.CheckboxColumn("ATC > ATT?"),
                },
            )

        st.divider()
        st.markdown(
            render_section_header_html(
                "Kiểm chứng toán học trên bộ đối chứng ngẫu nhiên Hillstrom RCT (64.000 khách — Đã biết đáp án thật)",
                "Thước đo chuẩn quốc tế cố định (chia ngẫu nhiên 50/50 từ đầu) dùng chứng minh khả năng khôi phục đáp án thật của thuật toán — doanh nghiệp SME không cần cung cấp bộ dữ liệu này.",
            ),
            unsafe_allow_html=True,
        )
        st.markdown(render_inline_term_chips_html(HILLSTROM_FIELD_CHIPS), unsafe_allow_html=True)

        hc1, hc2 = st.columns(2)
        with hc1:
            st.dataframe(
                hill_rec,
                width="stretch",
                hide_index=True,
                column_config={
                    "method": st.column_config.TextColumn("Phương pháp ước lượng"),
                    "estimated_ate": st.column_config.NumberColumn("Ước lượng trên tập nhiễu ($)", format="$%.4f"),
                    "ground_truth_ate": st.column_config.NumberColumn("Đáp án thật RCT trên spend ($)", format="$%.4f"),
                    "abs_error_vs_rct": st.column_config.NumberColumn("Sai số tuyệt đối ($)", format="$%.4f"),
                    "bias_reduction_pct": st.column_config.NumberColumn("Tỷ lệ khử nhiễu (%)", format="%.2f%%"),
                },
            )
            st.caption(
                f"Đáp án thật trên tập đối chứng độc lập (n = {hill_metrics['n_rct_holdout']:,}): "
                f"ATE = +${hill_metrics['ground_truth_ate']:.4f} → LinearDML khôi phục +${hill_rec.set_index('method').loc['LinearDML', 'estimated_ate']:.4f} "
                f"(khử {hill_rec.set_index('method').loc['LinearDML', 'bias_reduction_pct']:.1f}% sai lệch)."
            )
        with hc2:
            fig_hill = px.line(
                hill_curves,
                x="pct_targeted",
                y="cum_incremental_value",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                title="Đường cong Qini trên Tập Đối chứng Độc lập (Hillstrom Holdout)",
                labels={"pct_targeted": "% Khách hàng mục tiêu", "cum_incremental_value": "Doanh số tăng thêm tích lũy ($)"},
            )
            style_plotly_fig(fig_hill, height=320)
            st.plotly_chart(fig_hill, width="stretch", config=PLOTLY_CONFIG)

        if not hill_rct_profit.empty:
            st.markdown(
                render_section_header_html(
                    f"Bảng Lợi nhuận Thực tế Không Vòng vo trên Tập Đối chứng Độc lập (Realized RCT Holdout Profit · n = {hill_metrics['n_rct_holdout']:,})",
                    "Đo trực tiếp từ chênh lệch chi tiêu thực tế Y_hold[T=1] − Y_hold[T=0] của các nhóm ngẫu nhiên trên tập Holdout — hoàn toàn không dùng CATE tự dự đoán để tự chấm điểm.",
                ),
                unsafe_allow_html=True,
            )
            st.dataframe(
                hill_rct_profit,
                width="stretch",
                hide_index=True,
                column_config={
                    "pct_budget": st.column_config.NumberColumn("Ngân sách phát (% tệp)", format="%d%%"),
                    "strategy": st.column_config.TextColumn("Chiến lược chọn khách"),
                    "n_targeted": st.column_config.NumberColumn("Số khách mục tiêu"),
                    "realized_ate_lift": st.column_config.NumberColumn("Sức bật RCT Thực tế ($/khách)", format="$%.4f"),
                    "realized_inc_revenue": st.column_config.NumberColumn("Doanh thu Tăng thêm Thực tế ($)", format="$%,.2f"),
                    "total_cost": st.column_config.NumberColumn("Chi phí chiến dịch ($)", format="$%,.2f"),
                    "realized_net_profit": st.column_config.NumberColumn("Lãi ròng Thực tế trên Holdout ($)", format="$%+,.2f"),
                    "realized_roi_pct": st.column_config.NumberColumn("ROI Thực tế (%)", format="%+.1f%%"),
                },
            )

        if not hill_ablation.empty:
            with st.expander(
                "Xem Ma trận Thực nghiệm Ablation 5 Mô hình Nhân quả × 2 Nhánh RCT (Mens & Womens E-Mail) × 3 Bậc Chi phí ($0.15 · $1.50 · $3.00) kèm Paired Bootstrap 95% CI & p-value"
            ):
                st.dataframe(
                    hill_ablation,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "treatment_arm": st.column_config.TextColumn("Nhánh Chiến dịch RCT"),
                        "ground_truth_ate": st.column_config.NumberColumn("ATE Đáp án thật ($)", format="$%.4f"),
                        "promo_cost": st.column_config.NumberColumn("Chi phí Mã ($/khách)", format="$%.2f"),
                        "model": st.column_config.TextColumn("Mô hình / Chiến lược"),
                        "is_causal_model": st.column_config.CheckboxColumn("Mô hình Nhân quả?"),
                        "estimated_ate": st.column_config.NumberColumn("ATE Ước lượng ($)", format="$%.4f"),
                        "qini_coeff": st.column_config.NumberColumn("Hệ số Qini Holdout", format="%,.1f"),
                        "n_targeted": st.column_config.NumberColumn("Số khách chọn phát"),
                        "realized_net_profit": st.column_config.NumberColumn("Lãi ròng Thực tế RCT ($)", format="$%+,.2f"),
                        "profit_diff_vs_rfm": st.column_config.NumberColumn("Chênh lệch vượt RFM ($)", format="$%+,.2f"),
                        "diff_ci95_lower": st.column_config.NumberColumn("Bootstrap 95% CI Thấp ($)", format="$%+,.2f"),
                        "diff_ci95_upper": st.column_config.NumberColumn("Bootstrap 95% CI Cao ($)", format="$%+,.2f"),
                        "p_value_vs_rfm": st.column_config.NumberColumn("p-value (vs. RFM)", format="%.4f"),
                    },
                )

    # ------------------------------------------------------------------
    # TAB 3: FILTER-COUPLED WHAT-IF PROFIT OPTIMIZER
    # ------------------------------------------------------------------
    with tab3:
        st.markdown(
            render_section_header_html(
                "Tối ưu ngân sách: Gửi mã cho nhóm này có thêm lợi nhuận không?",
                "Kéo chi phí voucher, biên lãi gộp và ngân sách để ước tính lợi nhuận tăng thêm so với cách tặng VIP truyền thống (RFM), rồi tách sẵn nhóm đối chứng 80/20 để thử nhỏ thực tế.",
            ),
            unsafe_allow_html=True,
        )

        clusters = ["ALL"] + sorted(hh_cate["primary_store_cluster"].astype(str).unique().tolist())
        depts = ["ALL"] + sorted(hh_cate["primary_department"].astype(str).unique().tolist())
        if cluster_state_key not in st.session_state or st.session_state[cluster_state_key] not in clusters:
            st.session_state[cluster_state_key] = "ALL"
        if dept_state_key not in st.session_state or st.session_state[dept_state_key] not in depts:
            st.session_state[dept_state_key] = "ALL"

        f1, f2, f3, f4, f5 = st.columns(5)
        f_cluster = f1.selectbox(
            "Chi nhánh / Cụm (từ Tab 1)",
            clusters,
            key=cluster_state_key,
            help="Lọc riêng một chi nhánh/cụm cửa hàng (có thể chuyển tự động từ điểm cảnh báo sụt giảm ở Tab 1).",
        )
        f_dept = f2.selectbox(
            "Ngành hàng",
            depts,
            key=dept_state_key,
            help="Lọc nhóm khách hàng có mức chi tiêu chính thuộc ngành hàng này.",
        )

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
                f3.slider(
                    "Chi phí voucher/khách (VNĐ)",
                    min_value=5_000,
                    max_value=200_000,
                    value=min(max(default_vc, 5_000), 200_000),
                    step=5_000,
                    help="Tổng chi phí phát hành 1 mã khuyến mãi + gửi tin cho 1 khách hàng.",
                )
            )
            margin_rate = (
                float(
                    f4.slider(
                        "Biên lãi gộp (%)",
                        min_value=10,
                        max_value=80,
                        value=default_mg,
                        step=5,
                        key="tab3_margin_sme",
                        help="Lợi nhuận ròng = Doanh số tăng thêm thật (CATE) × Biên lãi gộp − Chi phí voucher.",
                    )
                )
                / 100.0
            )
            max_b = max(float(cohort_size * campaign_cost), campaign_cost * 5.0)
            default_b = min(float(st.session_state.get("sme_budget_vnd", 3_000_000)), float(max_b))
            step_b = float(max(campaign_cost, 50_000.0))
            budget = float(
                f5.slider(
                    "Ngân sách chiến dịch (VNĐ)",
                    min_value=0.0,
                    max_value=float(max_b),
                    value=float(default_b),
                    step=step_b,
                    help="Hệ thống tự dừng cấp mã ngay khi khách kế tiếp không còn mang lại lãi ròng dương, dù ngân sách vẫn còn dư.",
                )
            )
        else:
            campaign_cost = f3.slider(
                "Chi phí voucher/hộ ($)",
                min_value=1.0,
                max_value=25.0,
                value=5.0,
                step=1.0,
                help="Tổng chi phí phát hành 1 mã khuyến mãi + gửi tin cho 1 hộ gia đình.",
            )
            margin_rate = (
                f4.slider(
                    "Biên lãi gộp (%)",
                    min_value=10,
                    max_value=60,
                    value=30,
                    step=5,
                    help="Lợi nhuận ròng = Doanh số tăng thêm thật (CATE) × Biên lãi gộp − Chi phí voucher.",
                )
                / 100.0
            )
            max_b = max(float(cohort_size * campaign_cost), campaign_cost * 10.0)
            budget = f5.slider(
                "Ngân sách chiến dịch ($)",
                min_value=0.0,
                max_value=float(max_b),
                value=float(round(0.30 * max_b, 1)),
                step=float(campaign_cost),
                help="Hệ thống tự dừng cấp mã ngay khi hộ kế tiếp không còn mang lại lãi ròng dương, dù ngân sách vẫn còn dư.",
            )

        pol1, pol2 = st.columns([1.25, 1.35], vertical_alignment="center")
        with pol1:
            risk_mode = st.radio(
                "Mức độ an toàn khi chọn khách phát mã:",
                options=["expected", "conservative"],
                format_func=lambda m: (
                    "Cân bằng — Tối ưu lãi ước tính (Mean CATE)"
                    if m == "expected"
                    else "An toàn cao — Chỉ chọn khách chắc lời (LCB Cận dưới)"
                ),
                horizontal=True,
                key="tab3_risk_mode",
                help="Chế độ An toàn cao (Lower-Confidence-Bound) trừ đi biên bất định của từng khách hàng để chỉ gửi mã cho người có cận dưới khoảng tin cậy vẫn sinh lời chắc chắn.",
            )
        with pol2:
            enforce_fairness = st.checkbox(
                "Bật Ràng buộc Công bằng Quy tắc 4/5 (Disparate Impact ≥ 0.80 — tự cân bằng hạn ngạch)",
                value=bool(st.session_state.get("tab3_enforce_fairness", False)),
                key="tab3_enforce_fairness",
                help="Tự động tái phân bổ hạn ngạch ưu đãi giữa các phân khúc Độ tuổi & Thu nhập để nâng tỷ số Disparate Impact vượt chuẩn 0.80 (chuyển WARN → PASS ở Tab 4) và lượng hóa Chi phí đánh đổi công bằng (Price of Fairness).",
            )

        opt = optimize_promotion_budget(
            hh_cate,
            budget=budget,
            margin_rate=margin_rate,
            campaign_cost=campaign_cost,
            store_cluster=f_cluster,
            department=f_dept,
            risk_mode=risk_mode,
            enforce_fairness=enforce_fairness,
        )
        comp = opt["comparison"].set_index("strategy")
        f_sum = opt.get("fairness_summary", {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Lãi ròng tăng thêm (Ước tính)",
            _fmt_money(float(comp.loc["CausalShield", "net_incremental_profit"]), currency, signed=True),
            delta=f"ROI ước tính {comp.loc['CausalShield', 'roi_pct']:.1f}%",
            help="Lợi nhuận ròng ƯỚC TÍNH trước chiến dịch khi chỉ gửi mã cho nhóm khách mua thêm nhờ voucher (Persuadables). Khuyến nghị bấm Tách 20% Nhóm Đối chứng Pilot bên dưới để thử trên cửa hàng thật.",
        )
        m2.metric(
            "Nếu tặng theo VIP cũ (RFM)",
            _fmt_money(float(comp.loc["RFM", "net_incremental_profit"]), currency, signed=True),
            help="Cách truyền thống ưu tiên tặng khách chi tiêu cao nhất — thường rơi vào nhóm khách quen vốn tự mua (Sure Things) gây lỗ biên lãi.",
        )
        m3.metric(
            "Lợi nhuận vượt cách tặng VIP",
            _fmt_money(float(comp.loc["CausalShield", "savings_vs_rfm"]), currency, signed=True),
            help="Khoản lợi nhuận ròng ước tính tăng thêm so với phương pháp xếp hạng VIP truyền thống (RFM) ở cùng mức ngân sách.",
        )
        m4.metric(
            f"Số {unit_label} phát mã / Tập lọc",
            f"{int(comp.loc['CausalShield', 'n_targeted'])} / {opt['n_cohort']}",
            help="Số khách tối ưu nên gửi mã trong tập đang lọc.",
        )

        if enforce_fairness or risk_mode == "conservative":
            pof_val = float(f_sum.get("price_of_fairness", 0.0))
            pof_pct = float(f_sum.get("price_of_fairness_pct", 0.0))
            mode_tag = "LCB Thận trọng (Cận dưới CI)" if risk_mode == "conservative" else "Mean CATE Kỳ vọng"
            fair_tag = (
                f"Đã bật Ràng buộc Công bằng 4/5 · Chi phí đánh đổi công bằng (Price of Fairness): {_fmt_money(pof_val, currency)} ({pof_pct:.2f}% lãi tối đa)"
                if enforce_fairness
                else "Chưa bật ràng buộc hạn ngạch công bằng 4/5"
            )
            st.caption(f"Chế độ đang chạy: {mode_tag} · {fair_tag}.")

        p1, p2 = st.columns(2)
        with p1:
            if not opt["curve"].empty:
                profit_axis = "Lợi nhuận tăng thêm ròng (VNĐ)" if currency == "VND" else "Lợi nhuận tăng thêm ròng ($)"
                fig_curve = px.line(
                    opt["curve"],
                    x="pct_targeted",
                    y="net_incremental_profit",
                    color="strategy",
                    color_discrete_map=STRATEGY_COLORS,
                    title="Lợi nhuận Tăng thêm Ròng theo % Khách hàng Nhận Voucher",
                    labels={"pct_targeted": "% Khách hàng phát voucher", "net_incremental_profit": profit_axis},
                )
                fig_curve.add_hline(y=0, line_dash="dot", line_color=PALETTE["neutral"])
                style_plotly_fig(fig_curve, height=340)
                st.plotly_chart(fig_curve, width="stretch", config=PLOTLY_CONFIG)
        with p2:
            seg_counts = opt["selected_households"]["uplift_segment"].value_counts().reset_index()
            seg_counts.columns = ["Nhóm hành vi nhân quả", "Số lượng"]
            fig_seg = px.bar(
                seg_counts,
                x="Nhóm hành vi nhân quả",
                y="Số lượng",
                color="Nhóm hành vi nhân quả",
                title="Phân bố 4 Nhóm Phản ứng Nhân quả trong Tập Đang Xem",
                color_discrete_map=QUADRANT_COLORS,
            )
            style_plotly_fig(fig_seg, height=280, show_legend=False)
            st.plotly_chart(fig_seg, width="stretch", config=PLOTLY_CONFIG)
            st.markdown(render_quadrant_legend_html(), unsafe_allow_html=True)

        with st.expander(
            "Đối chiếu trực diện: Khách có khả năng mua cao (Sure Things — Ŷ₀ cao) vs. Khách thực sự tăng mua nhờ Voucher (Persuadables — CATE cao)"
        ):
            seg_base = opt["selected_households"].copy()
            if "treated_spend_pred" not in seg_base.columns:
                seg_base["treated_spend_pred"] = (
                    (seg_base["baseline_spend_pred"].astype(float) + seg_base["cate"].astype(float))
                    .clip(lower=0.0)
                    .round(4)
                )
            seg_summary = (
                seg_base.groupby("uplift_segment", as_index=False)
                .agg(
                    n_customers=("cate", "count"),
                    mean_pre_monetary=("pre_monetary", "mean"),
                    mean_y0_no_promo=("baseline_spend_pred", "mean"),
                    mean_y1_with_promo=("treated_spend_pred", "mean"),
                    mean_cate_uplift=("cate", "mean"),
                )
            )
            seg_summary["mean_net_profit_per_unit"] = seg_summary["mean_cate_uplift"] * margin_rate - campaign_cost
            seg_rank = {"Persuadables": 0, "Sure Things": 1, "Sleeping Dogs": 2, "Lost Causes": 3}
            seg_summary["_ord"] = seg_summary["uplift_segment"].map(lambda s: seg_rank.get(str(s), 9))
            seg_summary = seg_summary.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
            money_fmt_seg = "%,.0f đ" if currency == "VND" else "$%,.2f"
            signed_fmt_seg = "%+,.0f đ" if currency == "VND" else "$%+,.2f"
            st.dataframe(
                seg_summary,
                width="stretch",
                hide_index=True,
                column_config={
                    "uplift_segment": st.column_config.TextColumn("Nhóm hành vi nhân quả"),
                    "n_customers": st.column_config.NumberColumn(f"Số {unit_label}"),
                    "mean_pre_monetary": st.column_config.NumberColumn("Chi tiêu lịch sử TB (pre_monetary)", format=money_fmt_seg),
                    "mean_y0_no_promo": st.column_config.NumberColumn("Không gửi mã TB — Ŷ(0)", format=money_fmt_seg),
                    "mean_y1_with_promo": st.column_config.NumberColumn("Có gửi voucher TB — Ŷ(1)", format=money_fmt_seg),
                    "mean_cate_uplift": st.column_config.NumberColumn("Sức bật thật CATE = Ŷ(1) − Ŷ(0)", format=signed_fmt_seg),
                    "mean_net_profit_per_unit": st.column_config.NumberColumn(f"Lãi/Lỗ ròng TB mỗi {unit_label}", format=signed_fmt_seg),
                },
            )
            st.caption(
                "Khách có khả năng mua cao (Sure Things) có mức chi tiêu nền Ŷ(0) rất lớn ngay cả khi không cần khuyến mãi nên tặng mã gây lỗ biên lãi; "
                "ngược lại nhóm Persuadables có sức bật nhân quả CATE = Ŷ(1) − Ŷ(0) vượt ngưỡng hòa vốn, tạo ra doanh thu và lợi nhuận ròng tăng thêm thật sự."
            )

        st.markdown(
            render_section_header_html(
                "Kiểm tra từng khách: Gửi mã cho khách này có thêm lợi nhuận không? (Kịch bản 1 vs. 2)",
                "Chọn trực tiếp 1 khách hàng từ 4 nhóm để đối chiếu Kịch bản 1 (Nếu GỬI voucher Ŷ₁) với Kịch bản 2 (Nếu KHÔNG gửi Ŷ₀) và xem rõ nên tặng hay không.",
            ),
            unsafe_allow_html=True,
        )
        po_cohort = opt["selected_households"].copy()
        if po_cohort.empty:
            st.caption("Không có khách hàng nào trong bộ lọc Chi nhánh × Ngành hàng hiện tại để mô phỏng 2 kịch bản.")
        else:
            if "treated_spend_pred" not in po_cohort.columns:
                po_cohort["treated_spend_pred"] = (
                    (po_cohort["baseline_spend_pred"].astype(float) + po_cohort["cate"].astype(float))
                    .clip(lower=0.0)
                    .round(4)
                )
            seg_order = ["Persuadables", "Sure Things", "Sleeping Dogs", "Lost Causes"]
            seg_counts_map = po_cohort["uplift_segment"].value_counts().to_dict()
            avail_segs = [s for s in seg_order if seg_counts_map.get(s, 0) > 0]
            if not avail_segs:
                avail_segs = sorted(po_cohort["uplift_segment"].astype(str).unique().tolist())

            seg_labels_vi = {
                "Persuadables": "Persuadables (Chỉ mua thêm nhờ mã)",
                "Sure Things": "Sure Things (Khách VIP vốn tự mua)",
                "Sleeping Dogs": "Sleeping Dogs (Phản tác dụng khi gửi)",
                "Lost Causes": "Lost Causes (Không phản hồi mã)",
            }
            po_c1, po_c2 = st.columns([1.0, 1.4])
            with po_c1:
                sel_po_seg = st.selectbox(
                    "1. Chọn nhóm hành vi mẫu để soi kịch bản:",
                    avail_segs,
                    key="po_segment_filter_sme" if is_sme_mode else "po_segment_filter_bench",
                    format_func=lambda s: f"{seg_labels_vi.get(s, s)} ({int(seg_counts_map.get(s, 0))})",
                )
            seg_slice = po_cohort[po_cohort["uplift_segment"] == sel_po_seg].copy()
            if sel_po_seg == "Persuadables":
                seg_slice = seg_slice.sort_values("cate", ascending=False)
            elif sel_po_seg == "Sure Things":
                seg_slice = seg_slice.sort_values("baseline_spend_pred", ascending=False)
            elif sel_po_seg == "Sleeping Dogs":
                seg_slice = seg_slice.sort_values("cate", ascending=True)
            else:
                seg_slice = seg_slice.assign(_abs_cate=seg_slice["cate"].abs()).sort_values("_abs_cate", ascending=True)
            seg_candidates = seg_slice.head(40).reset_index(drop=True)

            def _fmt_po_customer(idx: int) -> str:
                row_i = seg_candidates.iloc[idx]
                cid = (
                    str(row_i["customer_display_id"])
                    if is_sme_mode and "customer_display_id" in row_i and pd.notna(row_i["customer_display_id"])
                    else f"Hộ #{int(row_i['household_key'])}"
                )
                return (
                    f"{cid} · Chi trước KM {_fmt_money(float(row_i['pre_monetary']), currency)} · "
                    f"CATE {_fmt_money(float(row_i['cate']), currency, signed=True)}"
                )

            with po_c2:
                sel_idx = st.selectbox(
                    f"2. Chọn {unit_label} cụ thể trong nhóm {sel_po_seg}:",
                    list(range(len(seg_candidates))),
                    key="po_customer_select_sme" if is_sme_mode else "po_customer_select_bench",
                    format_func=_fmt_po_customer,
                )

            row_sel = seg_candidates.iloc[int(sel_idx)]
            cust_title = (
                f"Khách hàng {row_sel['customer_display_id']}"
                if is_sme_mode and "customer_display_id" in row_sel and pd.notna(row_sel["customer_display_id"])
                else f"Hộ gia đình #{int(row_sel['household_key'])}"
            )
            y0_val = float(row_sel["baseline_spend_pred"])
            y1_val = float(row_sel["treated_spend_pred"])
            cate_val = float(row_sel["cate"])
            cate_lo = float(row_sel.get("cate_lower", cate_val))
            cate_hi = float(row_sel.get("cate_upper", cate_val))
            net_profit_val = cate_val * margin_rate - campaign_cost
            prev_status = "Đã nhận mã đợt trước (T=1)" if int(row_sel["treated"]) == 1 else "Chưa nhận đợt trước (T=0)"

            if sel_po_seg == "Sleeping Dogs" or cate_val < 0:
                act_label, act_tone = "Chặn gửi tin (Phản tác dụng)", "danger"
            elif net_profit_val > 0:
                act_label, act_tone = "Nên tặng Voucher (Lãi ròng dương)", "positive"
            elif sel_po_seg == "Sure Things":
                act_label, act_tone = "Không tốn mã (VIP vốn tự mua)", "caution"
            else:
                act_label, act_tone = "Không gửi mã (Chưa đạt hòa vốn)", "neutral"

            profile_chips = [
                ("Chi nhánh / Cụm", str(row_sel["primary_store_cluster"])),
                ("Ngành hàng chính", str(row_sel["primary_department"])),
                ("Chi tiêu trước KM", _fmt_money(float(row_sel["pre_monetary"]), currency)),
                ("Mua gần nhất", f"{int(round(float(row_sel['pre_recency_days'])))} ngày trước"),
                ("Đợt trước", prev_status),
            ]
            st.markdown(
                render_potential_outcomes_card_html(
                    customer_id=cust_title,
                    segment=str(sel_po_seg),
                    profile_chips=profile_chips,
                    y1_text=_fmt_money(y1_val, currency),
                    y0_text=_fmt_money(y0_val, currency),
                    cate_text=_fmt_money(cate_val, currency, signed=True),
                    ci_text=f"[{_fmt_money(cate_lo, currency, signed=True)}, {_fmt_money(cate_hi, currency, signed=True)}]",
                    net_profit_text=_fmt_money(net_profit_val, currency, signed=True),
                    action_label=act_label,
                    action_tone=act_tone,
                ),
                unsafe_allow_html=True,
            )

        st.dataframe(opt["comparison"], width="stretch", hide_index=True)

        # 1-Click Monday Executive Action Brief Export directly from Tab 3 active filters & policy
        t3_alert_lbl = f"{f_cluster} | {f_dept}"
        t3_n_alerts = int(fc_metrics.get("n_alerts", 0)) if fc_avail else 0
        t3_shap_lbl = "Chu kỳ mùa vụ & tần suất trưng bày kệ hàng"
        if fc_avail and not fc_preds.empty:
            al3 = fc_preds[fc_preds["is_decline_alert"]].sort_values("severity_score", ascending=False)
            if not al3.empty:
                r3_0 = al3.iloc[0]
                if f_cluster == "ALL" and f_dept == "ALL":
                    t3_alert_lbl = f"{r3_0['store_cluster']} | {r3_0['department']}"
                if not shap_df.empty:
                    sh3 = shap_df[
                        (shap_df["store_cluster"] == r3_0["store_cluster"])
                        & (shap_df["department"] == r3_0["department"])
                    ]
                    if not sh3.empty:
                        t3_shap_lbl = _format_feature_vi(str(sh3.iloc[0]["feature"]))
        t3_sel = opt["selected_households"]
        t3_n_sel = int(t3_sel["selected"].sum())
        t3_n_excl = int(t3_sel["uplift_segment"].isin(["Sure Things", "Sleeping Dogs"]).sum())
        t3_audit_now = run_fairness_audit(t3_sel, protected_cols=["age_desc", "income_desc"], min_group_size=5)
        t3_cannib_txt = (
            f"Mô hình Two-Way Fixed Effects ghi nhận tỷ lệ ăn mòn chéo trung bình {cannib_sum.get('avg_cannibalization_ratio_pct', 0.0):.1f}% "
            f"(ngành nhạy cảm nhất: {cannib_sum.get('worst_commodity') or 'N/A'})."
            if not is_sme_mode and not cannib_tbl.empty
            else "Khuyến nghị kiểm soát giá kệ chéo giữa các SKU cùng nhóm ngành hàng khi chạy voucher."
        )
        t3_brief_html = generate_monday_action_brief_html(
            business_name=sme_source_label if is_sme_mode else "Hệ thống Chuỗi Siêu thị Benchmark (2.500 hộ)",
            currency=currency,
            top_alert_label=t3_alert_lbl,
            n_alerts=t3_n_alerts,
            top_shap_driver=t3_shap_lbl,
            n_persuadables_selected=t3_n_sel,
            n_excluded_vips_dogs=t3_n_excl,
            budget_text=_fmt_money(float(comp.loc["CausalShield", "total_cost"]), currency),
            net_profit_text=_fmt_money(float(comp.loc["CausalShield", "net_incremental_profit"]), currency, signed=True),
            roi_text=f"{float(comp.loc['CausalShield', 'roi_pct']):+.1f}%",
            fairness_status=(
                f"{t3_audit_now['overall_status']} (Price of Fairness: {_fmt_money(float(f_sum.get('price_of_fairness', 0.0)), currency)})"
                if enforce_fairness
                else str(t3_audit_now["overall_status"])
            ),
            cannibalization_note=t3_cannib_txt,
        )
        act_t1, act_t2 = st.columns([1.35, 1.0])
        with act_t1:
            st.download_button(
                "Tải Bản tin Hành động Sáng Thứ 2 theo kịch bản đang chọn (1 Trang A4 HTML / In PDF)",
                data=t3_brief_html.encode("utf-8"),
                file_name="causalshield_monday_action_brief.html",
                mime="text/html",
                key="dl_tab3_monday_brief",
                help="Xuất báo cáo điều hành 1 trang A4 tiếng Việt tổng hợp 3 hành động tuần này (Cảnh báo sớm, Phân bổ Persuadables, Kiểm toán Công bằng).",
            )
        with act_t2:
            if st.button(
                "Tách sẵn 20% Nhóm Đối chứng Pilot",
                key="btn_pilot_split_tab3",
                help="Tự động chia phân tầng ngẫu nhiên danh sách khách được chọn thành 80% Nhóm A (Gửi voucher) và 20% Nhóm B (Đối chứng giữ lại không gửi) để kiểm chứng ROI tiền thật trên chuỗi cửa hàng nhỏ.",
            ):
                st.session_state["show_pilot_split_tab3"] = not bool(st.session_state.get("show_pilot_split_tab3", False))

        st.caption(
            "Lưu ý minh bạch: Lợi nhuận hiển thị ở trên là ước tính ngoại tuyến trước chiến dịch. "
            "Bước kiểm chứng tiếp theo là bấm «Tách sẵn 20% Nhóm Đối chứng Pilot» để thử nhỏ với 1 cửa hàng thật (có nhóm không nhận mã đối chứng) rồi đo lãi tiền thật."
        )

        if st.session_state.get("show_pilot_split_tab3", False):
            t3_targets_only = t3_sel[t3_sel["selected"]].reset_index(drop=True)
            _render_pilot_holdout_panel(
                targets_df=t3_targets_only,
                currency=currency,
                unit_label=unit_label,
                campaign_cost=float(campaign_cost),
                key_prefix="tab3",
            )

    # ------------------------------------------------------------------
    # TAB 4: DATA ETHICS, FAIRNESS AUDIT & TRANSPARENCY
    # ------------------------------------------------------------------
    with tab4:
        st.markdown(
            render_section_header_html(
                "Kiểm toán Đạo đức Dữ liệu & Công bằng phân bổ khuyến mãi (Fairness Audit)",
                "Kiểm tra chênh lệch tỷ lệ nhận ưu đãi theo quy tắc 4/5 (Disparate Impact ≥ 0.80) để phát hiện sớm thiên lệch thu nhập/độ tuổi và đảm bảo 100% không lộ PII.",
            ),
            unsafe_allow_html=True,
        )
        audit = run_fairness_audit(opt["selected_households"], protected_cols=["age_desc", "income_desc"], min_group_size=5)

        e1, e2, e3, e4 = st.columns(4)
        status_label = {
            "PASS": "ĐẠT (PASS)",
            "WARN": "CẢNH BÁO CHÊNH LỆCH (WARN)",
            "INSUFFICIENT_DATA": "KHÔNG ĐỦ DỮ LIỆU NHÂN KHẨU HỌC",
        }.get(audit["overall_status"], audit["overall_status"])
        e1.metric(
            "Trạng thái Công bằng (Quy tắc 4/5 ≥ 0.80)",
            status_label,
            help="Khi mô hình chỉ tối ưu lợi nhuận thuần túy, nó có thể ưu tiên nhóm thu nhập cao có giỏ hàng lớn. Bật ô Ràng buộc Công bằng 4/5 ở Tab 3 để tự động cân bằng hạn ngạch sang ĐẠT (PASS).",
        )
        e2.metric(
            "Chi phí đánh đổi công bằng (Price of Fairness)",
            _fmt_money(float(f_sum.get("price_of_fairness", 0.0)), currency),
            delta=(
                f"-{float(f_sum.get('price_of_fairness_pct', 0.0)):.2f}% lãi tối đa (Đã bật 4/5)"
                if enforce_fairness
                else "Chưa bật ràng buộc ở Tab 3"
            ),
            delta_color="off",
            help="Lượng lợi nhuận kỳ vọng đánh đổi để đảm bảo mọi nhóm tuổi và thu nhập đều đạt ngưỡng công bằng Disparate Impact ≥ 0.80.",
        )
        e3.metric(
            f"Số {unit_label} có tuổi/thu nhập được kiểm toán",
            f"{audit['n_audited']} / {audit['n_total']}",
            help="Số lượng khách có khai báo độ tuổi hoặc thu nhập hợp lệ (khác Unknown) trong tập dữ liệu đang xem.",
        )
        e4.metric(
            "Tỷ lệ thiếu tuổi/thu nhập (Unknown)",
            f"{audit['missing_demographics_pct']:.1f}%",
            help="Hệ thống luôn công khai tỷ lệ thiếu thông tin nhân khẩu học thay vì tự bịa hoặc loại bỏ khách hàng.",
        )

        for col_name, title_txt, note_txt in [
            (
                "age_desc",
                "Kiểm toán theo Độ tuổi nếu có (age_desc)",
                "Nhóm không khai báo tuổi được giữ nguyên là Unknown và loại trừ khỏi mẫu tính chênh lệch.",
            ),
            (
                "income_desc",
                "Kiểm toán theo Thu nhập nếu có (income_desc)",
                "Nhóm không khai báo thu nhập được giữ nguyên là Unknown để đảm bảo tính trung thực thống kê.",
            ),
        ]:
            if col_name in audit["group_tables"] and not audit["group_tables"][col_name].empty:
                st.markdown(render_section_header_html(title_txt, note_txt), unsafe_allow_html=True)
                st.dataframe(audit["group_tables"][col_name], width="stretch", hide_index=True)

        if is_sme_mode:
            st.divider()
            st.markdown(
                render_section_header_html(
                    "Kiểm toán Công bằng Phân bổ Khuyến mãi giữa các Chi nhánh & Ngành hàng SME",
                    "Hữu ích ngay cả khi doanh nghiệp không thu thập độ tuổi/thu nhập — đảm bảo không bỏ quên chi nhánh quy mô nhỏ.",
                ),
                unsafe_allow_html=True,
            )
            branch_audit = run_fairness_audit(
                opt["selected_households"],
                protected_cols=["primary_store_cluster", "primary_department"],
                min_group_size=3,
            )
            for col_name, label in [
                ("primary_store_cluster", "Phân bổ theo Chi nhánh hay mua (primary_store_cluster)"),
                ("primary_department", "Phân bổ theo Ngành hàng chính (primary_department)"),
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
