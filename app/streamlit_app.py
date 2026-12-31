"""CausalShield 4-Tab SME-First Analytics Workspace — Clean Light Editorial UI (Benchmark USD & Live SME POS VND)."""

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
from causalshield.optimizer import (
    evaluate_pilot_realized_roi,
    optimize_promotion_budget,
    simulate_post_pilot_invoices,
    split_pilot_holdout,
)
from causalshield.sme_adapter import (
    REAL_CAFE_VN_LABEL,
    SYNTHETIC_SME_BENCHMARK_LABEL,
    generate_sample_sme_csvs,
    load_sample_cafe_vn_csvs,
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
    render_pilot_verdict_card_html,
    render_potential_outcomes_card_html,
    render_quadrant_legend_html,
    render_section_header_html,
    render_sme_steps_html,
    render_top_header_html,
    render_weekly_action_board_html,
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
def _get_sample_cafe_vn_templates(pkg_sig_hash: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    _ = pkg_sig_hash
    return load_sample_cafe_vn_csvs()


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
    "norm_lag_1": "Doanh thu tuần liền trước (norm_lag_1)",
    "norm_lag_2": "Doanh thu cách 2 tuần (norm_lag_2)",
    "norm_lag_4": "Doanh thu cách 4 tuần (norm_lag_4)",
    "norm_lag_8": "Doanh thu cách 8 tuần (norm_lag_8)",
    "norm_lag_52": "Doanh thu cùng kỳ năm trước (norm_lag_52)",
    "norm_rolling_mean_4": "Mức bán trung bình 4 tuần gần đây (norm_rolling_mean_4)",
    "norm_rolling_mean_8": "Mức bán trung bình 8 tuần gần đây (norm_rolling_mean_8)",
    "discount_rate": "Tỷ lệ giảm giá trong tuần (discount_rate)",
    "display_rate": "Tần suất trưng bày nổi bật tại quầy (display_rate)",
    "mailer_rate": "Tần suất phát tờ rơi / tin khuyến mãi (mailer_rate)",
    "display_share": "Tần suất trưng bày nổi bật tại quầy (display_share)",
    "mailer_share": "Tần suất phát tờ rơi / tin khuyến mãi (mailer_share)",
    "cluster_code": "Đặc thù khu vực chi nhánh (cluster_code)",
    "dept_code": "Đặc thù riêng của nhóm hàng (dept_code)",
    "n_baskets": "Số lượng hóa đơn trong tuần (n_baskets)",
    "n_households": "Số khách ghé mua trong tuần (n_households)",
    "week_sin": "Chu kỳ mùa vụ trong năm — Pha đầu (week_sin)",
    "week_cos": "Chu kỳ mùa vụ trong năm — Pha cuối (week_cos)",
}

PLAIN_DRIVER_LABELS: dict[str, str] = {
    "norm_lag_1": "Đà doanh thu tuần liền trước",
    "norm_lag_2": "Đà doanh thu 2 tuần trước",
    "norm_lag_4": "Đà doanh thu 1 tháng trước (4 tuần)",
    "norm_lag_8": "Xu hướng doanh thu 2 tháng trước (8 tuần)",
    "norm_lag_52": "Mức bán cùng kỳ năm ngoái",
    "norm_rolling_mean_4": "Sức mua trung bình 4 tuần gần nhất",
    "norm_rolling_mean_8": "Sức mua trung bình 8 tuần gần nhất",
    "display_rate": "Mức độ trưng bày nổi bật tại quầy",
    "mailer_rate": "Tần suất gửi tin / phát mã khuyến mãi",
    "cluster_code": "Đặc thù sức mua riêng của chi nhánh",
    "dept_code": "Đặc thù sức mua riêng của nhóm hàng",
    "week_sin": "Biến động mùa vụ tự nhiên trong năm",
    "week_cos": "Chu kỳ cao điểm / thấp điểm theo mùa",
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


def _format_plain_driver_vi(feat: str) -> str:
    return PLAIN_DRIVER_LABELS.get(feat, _format_feature_vi(feat))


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
    pkg_sig_hash: int,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str, str | None]:
    """Read uploaded CSVs or active SME preset (Cafe VN 31.9K orders or Synthetic Retail 300 customers)."""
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
        preset_kind = st.session_state.get("sme_preset_kind", "synthetic_retail")
        if preset_kind == "cafe_vn":
            try:
                cafe_inv, cafe_camp = _get_sample_cafe_vn_templates(pkg_sig_hash)
                return cafe_inv, cafe_camp, REAL_CAFE_VN_LABEL, None
            except FileNotFoundError as exc:
                return None, None, "", str(exc)
        return sample_inv, sample_camp, SYNTHETIC_SME_BENCHMARK_LABEL, None
    return None, None, "", None


def _render_pilot_holdout_panel(
    targets_df: pd.DataFrame,
    fallback_pool_df: pd.DataFrame,
    currency: str,
    unit_label: str,
    campaign_cost: float,
    margin_rate: float,
    key_prefix: str,
    show_split_details: bool,
    run_simulated_eval: bool,
) -> None:
    """Render 80/20 Stratified Pilot Holdout splitter & Closed-Loop Realized ROI Evaluator (zero st.info boxes)."""
    pilot_pool = targets_df.copy()
    used_fallback_pool = False
    if len(pilot_pool) < 4 and len(fallback_pool_df) >= 4:
        pilot_pool = fallback_pool_df.sort_values("cate", ascending=False).head(min(40, len(fallback_pool_df))).reset_index(drop=True)
        used_fallback_pool = True

    pilot = split_pilot_holdout(
        targets_df=pilot_pool,
        holdout_ratio=0.20,
        stratify_col="primary_store_cluster",
        score_col="pre_monetary",
        campaign_cost=campaign_cost,
        random_state=42,
    )
    treat_df = pilot["treatment_df"]
    hold_df = pilot["holdout_df"]
    comb_df = pilot["combined_df"]
    summ = pilot["summary"]

    if summ["n_total"] < 2:
        st.caption(f"Tập đang chọn hiện có {summ['n_total']} {unit_label} (cần tối thiểu 2 {unit_label} để tách Nhóm A và Nhóm B).")
        return

    if show_split_details:
        abs_smd = abs(float(summ["pre_monetary_smd"]))
        smd_tag = "Hai nhóm có lịch sử chi tiêu tương đương nhau (|SMD| < 0.10)" if abs_smd < 0.10 else "Đã chia cân bằng theo Chi nhánh × Mức chi tiêu"
        mean_t_txt = _fmt_money(float(summ["mean_pre_monetary_treatment"]), currency)
        mean_h_txt = _fmt_money(float(summ["mean_pre_monetary_holdout"]), currency)
        saved_txt = _fmt_money(float(summ["pilot_cost_saved"]), currency)
        fallback_note = (
            f"<i>Lưu ý: Ở mức mệnh giá hiện tại chưa có nhóm khách vượt ngưỡng hòa vốn đại trà — hệ thống trích {summ['n_total']} {unit_label} tiềm năng nhất để bạn thử nhỏ 80/20 kiểm chứng thực tế.</i><br>"
            if used_fallback_pool
            else ""
        )
        st.markdown(
            f'<div class="cs-field-box">'
            f'<div class="cs-field-box-title">Bước 1 — Chia sẵn 2 nhóm chạy thử thực tế 80% / 20% ({summ["n_total"]} {unit_label})</div>'
            f'<div class="cs-sec-note">'
            f"{fallback_note}"
            f'• <b>Nhóm A — Gửi mã ưu đãi (80%):</b> <code>{summ["n_treatment"]} {unit_label}</code> (Chi tiêu trước đây TB: <code>{mean_t_txt}</code>) &nbsp;|&nbsp; '
            f'<b>Nhóm B — Giữ lại không gửi mã để làm mốc so sánh (20%):</b> <code>{summ["n_holdout"]} {unit_label}</code> (Chi tiêu trước đây TB: <code>{mean_h_txt}</code> · tiết kiệm ngay <code>{saved_txt}</code> tiền mã thử nghiệm).<br>'
            f'• <b>Độ cân bằng công bằng giữa 2 nhóm:</b> <code>|SMD| = {abs_smd:.3f}</code> ({smd_tag}). '
            f"Hãy gửi mã cho Nhóm A, giữ nguyên Nhóm B trong 2–4 tuần, sau đó nạp file hóa đơn mới vào Bước 2 ngay bên dưới để chốt lãi tiền thật."
            f"</div></div>",
            unsafe_allow_html=True,
        )
        dl_a, dl_b = st.columns(2)
        with dl_a:
            st.download_button(
                f"Tải CSV Nhóm A — Gửi mã (80% · {summ['n_treatment']} {unit_label})",
                data=treat_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"pilot_{key_prefix}_nhom_A_gui_voucher_80pct.csv",
                mime="text/csv",
                key=f"dl_pilot_a_{key_prefix}",
            )
        with dl_b:
            st.download_button(
                f"Tải CSV Nhóm B — Giữ lại so sánh (20% · {summ['n_holdout']} {unit_label})",
                data=hold_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"pilot_{key_prefix}_nhom_B_doi_chung_holdout_20pct.csv",
                mime="text/csv",
                key=f"dl_pilot_b_{key_prefix}",
            )

    post_up = st.session_state.get("pilot_post_inv_upload")
    post_inv_df: pd.DataFrame | None = None
    eval_source_txt = ""
    if post_up is not None:
        try:
            post_up.seek(0)
            post_inv_df = pd.read_csv(post_up)
            eval_source_txt = "File hóa đơn thực tế sau chạy thử vừa tải lên"
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            st.error(f"Không thể đọc file hóa đơn sau Pilot: {exc}")
            return
    elif run_simulated_eval:
        post_inv_df = simulate_post_pilot_invoices(
            comb_df,
            campaign_cost=campaign_cost,
            margin_rate=margin_rate,
            random_state=42,
        )
        eval_source_txt = "Dữ liệu mô phỏng 3 tuần hóa đơn sau chạy thử Pilot 80/20"

    if post_inv_df is not None:
        try:
            ev_res = evaluate_pilot_realized_roi(
                pilot_combined_df=comb_df,
                post_invoices_df=post_inv_df,
                margin_rate=margin_rate,
                campaign_cost=campaign_cost,
                n_bootstrap=800,
                random_state=42,
            )
        except ValueError as exc:
            st.error(str(exc))
            return

        ev_s = ev_res["summary"]
        verdict_str = str(ev_s["decision_verdict"])
        if "NHÂN RỘNG" in verdict_str:
            v_tone = "positive"
        elif "LÃI DƯƠNG" in verdict_str:
            v_tone = "caution"
        else:
            v_tone = "danger"

        st.markdown(
            render_pilot_verdict_card_html(
                verdict=verdict_str,
                detail=f"[{eval_source_txt}] {ev_s['decision_detail']}",
                lift_text=f"{_fmt_money(float(ev_s['observed_ate_lift']), currency, signed=True)}/{unit_label}",
                net_profit_text=_fmt_money(float(ev_s["realized_net_profit"]), currency, signed=True),
                ci_text=(
                    f"[{_fmt_money(float(ev_s['net_profit_ci95_lower']), currency, signed=True)}, "
                    f"{_fmt_money(float(ev_s['net_profit_ci95_upper']), currency, signed=True)}]"
                ),
                roi_text=f"{float(ev_s['realized_roi_pct']):+.1f}%",
                p_val_text=f"{float(ev_s['p_value']):.4f}",
                tone=v_tone,
            ),
            unsafe_allow_html=True,
        )
        pilot_money_fmt = "%,.0f đ" if currency == "VND" else "$%,.2f"
        st.dataframe(
            ev_res["group_comparison"],
            width="stretch",
            hide_index=True,
            column_config={
                "pilot_group": st.column_config.TextColumn("Nhóm thử nghiệm thực địa"),
                "n_customers": st.column_config.NumberColumn(f"Tổng số {unit_label}"),
                "n_buyers": st.column_config.NumberColumn(f"Số {unit_label} phát sinh đơn"),
                "conversion_rate_pct": st.column_config.NumberColumn("Tỷ lệ quay lại mua (%)", format="%.1f%%"),
                "mean_spend": st.column_config.NumberColumn(f"Chi tiêu TB / {unit_label}", format=pilot_money_fmt),
                "total_spend": st.column_config.NumberColumn("Tổng doanh thu thu về", format=pilot_money_fmt),
            },
        )


def _render_series_audit_dataframe(audit_df: pd.DataFrame) -> None:
    """Render formatted Per-Department Exact Binomial + Benjamini-Hochberg FDR audit table."""
    if audit_df.empty:
        st.caption("Chưa có bảng kiểm định báo nhầm từng ngành hàng cho tập dữ liệu này.")
        return
    disp = audit_df.copy()
    if "cal_false_alarm_rate" in disp.columns:
        disp["cal_false_alarm_rate"] = (disp["cal_false_alarm_rate"].astype(float) * 100.0).round(2)
    st.dataframe(
        disp,
        width="stretch",
        hide_index=True,
        column_config={
            "store_cluster": st.column_config.TextColumn("Chi nhánh / Cụm"),
            "department": st.column_config.TextColumn("Ngành hàng"),
            "n_cal_weeks": st.column_config.NumberColumn("Số tuần Hiệu chuẩn"),
            "n_cal_alerts": st.column_config.NumberColumn("Số lần chạm sàn Cal"),
            "cal_false_alarm_rate": st.column_config.NumberColumn("Tỷ lệ chạm sàn Cal (%)", format="%.2f%%"),
            "binom_p_value": st.column_config.NumberColumn("Exact Binomial p-value", format="%.4f"),
            "bh_fdr_q_value": st.column_config.NumberColumn("Benjamini-Hochberg q-value", format="%.4f"),
            "structural_shift_pct": st.column_config.NumberColumn("Biến động doanh số nền (%)", format="%+.2f%%"),
            "n_test_alerts": st.column_config.NumberColumn("Số cảnh báo kỳ Test"),
            "audit_verdict": st.column_config.TextColumn("Kết luận Kiểm định Thống kê"),
        },
    )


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

    # Synchronize data source triggers from Tab 1 BEFORE instantiating sidebar & parameter widgets
    st.session_state.setdefault("active_data_source", "benchmark")
    st.session_state.setdefault("sme_preset_kind", "synthetic_retail")
    st.session_state.setdefault("sme_voucher_vnd", 40_000)
    st.session_state.setdefault("sme_margin_pct", 35)
    st.session_state.setdefault("sme_budget_vnd", 3_000_000)
    st.session_state.setdefault("sme_anonymize", True)
    st.session_state.setdefault("tab3_enforce_fairness", False)

    def _reset_tab3_sme_controls(vc: int, mg: int, bg: int) -> None:
        st.session_state["sme_voucher_vnd"] = vc
        st.session_state["sme_margin_pct"] = mg
        st.session_state["sme_budget_vnd"] = bg
        st.session_state["tab3_voucher_sme"] = min(max(vc, 5_000), 200_000)
        st.session_state["tab3_margin_sme"] = mg
        st.session_state.pop("tab3_budget_sme", None)
        st.session_state.pop("tab3_cluster_sme", None)
        st.session_state.pop("tab3_dept_sme", None)
        st.session_state.pop("po_segment_filter_sme", None)
        st.session_state.pop("po_customer_select_sme", None)
        st.session_state["show_sim_post_pilot"] = False
        st.session_state["show_pilot_split_tab3"] = False

    if st.session_state.get("btn_cafe_vn_demo", False):
        st.session_state["sme_preset_kind"] = "cafe_vn"
        st.session_state["sme_use_sample"] = True
        st.session_state["active_data_source"] = "sme"
        _reset_tab3_sme_controls(15_000, 65, 1_500_000)

    if st.session_state.get("btn_sme_demo", False):
        st.session_state["sme_preset_kind"] = "synthetic_retail"
        st.session_state["sme_use_sample"] = True
        st.session_state["active_data_source"] = "sme"
        _reset_tab3_sme_controls(40_000, 35, 3_000_000)

    if st.session_state.get("btn_switch_benchmark", False):
        st.session_state["active_data_source"] = "benchmark"

    if st.session_state.get("btn_sim_post_pilot", False):
        st.session_state["show_pilot_split_tab3"] = True
        st.session_state["show_sim_post_pilot"] = True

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
    sme_inv_df, sme_camp_df, sme_source_label, sme_error = _resolve_sme_inputs_from_session(
        sample_inv, sample_camp, pkg_sig_hash
    )
    sme_bundle: dict | None = None

    if sme_inv_df is not None and sme_camp_df is not None and sme_error is None:
        voucher_vnd = float(st.session_state.get("sme_voucher_vnd", 40_000))
        margin_rate_sme = float(st.session_state.get("sme_margin_pct", 35)) / 100.0
        budget_vnd = float(st.session_state.get("sme_budget_vnd", 3_000_000))
        anonymize_sme = bool(st.session_state.get("sme_anonymize", True))
        try:
            with st.spinner("Đang phân tích dữ liệu cửa hàng (Theo dõi doanh thu + Khử nhiễu khuyến mãi + Lập danh sách phát mã)..."):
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
        st.markdown('<div class="cs-sb-kicker">Nguồn dữ liệu đang mở</div>', unsafe_allow_html=True)
        active_source = st.radio(
            "Chế độ dữ liệu (Tab 1 → 4):",
            options=["benchmark", "sme"],
            format_func=lambda mode: (
                "Benchmark Quốc tế ($)"
                if mode == "benchmark"
                else "Doanh nghiệp SME (VNĐ)"
            ),
            key="active_data_source",
            help="Chuyển đổi tức thì toàn bộ 4 Tab giữa bộ dữ liệu đối chứng quốc tế (USD) và dữ liệu cửa hàng SME Việt Nam (VNĐ).",
        )

        if active_source == "sme" and sme_bundle is None and sme_error is None:
            st.session_state["sme_use_sample"] = True
            sme_inv_df, sme_camp_df, sme_source_label, sme_error = _resolve_sme_inputs_from_session(
                sample_inv, sample_camp, pkg_sig_hash
            )
            if sme_inv_df is not None and sme_camp_df is not None:
                sme_bundle = _compute_cached_sme_bundle(
                    invoices_df=sme_inv_df,
                    campaign_df=sme_camp_df,
                    voucher_cost=float(st.session_state.get("sme_voucher_vnd", 40_000)),
                    margin_rate=float(st.session_state.get("sme_margin_pct", 35)) / 100.0,
                    budget=float(st.session_state.get("sme_budget_vnd", 3_000_000)),
                    anonymize_ids=bool(st.session_state.get("sme_anonymize", True)),
                    pkg_sig_hash=pkg_sig_hash,
                )

        st.markdown('<div class="cs-sb-divider"></div><div class="cs-sb-kicker">Quy mô dữ liệu</div>', unsafe_allow_html=True)
        if active_source == "sme" and sme_bundle is not None:
            psum_sb = sme_bundle["panel_summary"]
            st.metric("Tổng hóa đơn POS", f"{sme_bundle['n_invoices']:,}", help="Tổng số hóa đơn bán hàng đã nạp vào hệ thống.")
            st.metric("Khách định danh phân tích", f"{psum_sb['n_customers']:,}", help="Số khách hàng có lịch sử mua lặp lại trước ngày đánh giá chiến dịch.")
            st.metric(
                "Nhận mã / Đối chứng",
                f"{psum_sb['n_treated']} / {psum_sb['n_control']}",
                help="Số khách nhận ưu đãi so với nhóm khách đối chứng tự nhiên chưa nhận mã.",
            )
        else:
            etl_sum = data["etl_summary"]
            st.metric("Tổng bản ghi giao dịch", f"{etl_sum.get('total_raw_records', 0):,}", help="Tổng dòng giao dịch và trưng bày từ bộ Dunnhumby Complete Journey.")
            st.metric("Số hộ khách hàng", f"{etl_sum.get('n_households', 0):,}", help="Tổng hộ gia đình có lịch sử mua trước chiến dịch Campaign 18.")
            st.metric("Dung lượng Cache", f"{data['manifest'].get('total_size_mb', 0):.2f} MB", help="Dữ liệu tổng hợp nén gọn giúp ứng dụng mở tức thì trên đám mây.")

    is_sme_mode = active_source == "sme" and sme_bundle is not None
    currency = "VND" if is_sme_mode else "USD"
    unit_label = "khách" if is_sme_mode else "hộ"

    if is_sme_mode:
        fc_avail = bool(sme_bundle["forecast_available"])
        fc_unavail_msg = sme_bundle["forecast_unavailable_reason"]
        fc_metrics = sme_bundle["forecast"]["metrics"] if fc_avail else {}
        fc_preds = sme_bundle["forecast"]["predictions"] if fc_avail else pd.DataFrame()
        fc_ablation = sme_bundle["forecast"].get("ablation_table", pd.DataFrame()) if fc_avail else pd.DataFrame()
        fc_series_audit = sme_bundle["forecast"].get("series_audit_table", pd.DataFrame()) if fc_avail else pd.DataFrame()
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
        is_uploaded_csv = st.session_state.get("sme_inv_upload") is not None
        if is_uploaded_csv:
            source_badge = f"CSV Thực tế SME (VNĐ) · {sme_bundle['panel_summary']['n_customers']:,} khách"
        elif st.session_state.get("sme_preset_kind") == "cafe_vn":
            source_badge = f"POS Quán Cafe VN thật (VNĐ) · {sme_bundle['n_invoices']:,} đơn"
        else:
            source_badge = f"Synthetic Benchmark SME (VNĐ) · {sme_bundle['panel_summary']['n_customers']:,} khách"
    else:
        fc_avail = True
        fc_unavail_msg = ""
        fc_metrics = data["forecast_metrics"]
        fc_preds = data["forecast_preds"]
        fc_ablation = data.get("forecast_ablation", pd.DataFrame())
        fc_series_audit = data.get("forecast_series_audit", pd.DataFrame())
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

    # Top Header + Plain-Vietnamese 3-Card Executive Summary Strip
    st.markdown(render_top_header_html(is_sme_mode=is_sme_mode, source_badge=source_badge), unsafe_allow_html=True)

    ate_indexed = ate_df.set_index("method")
    naive_ate_val = float(ate_indexed.loc["Naive", "ate"])
    cf_ate_val = float(ate_indexed.loc["CausalForestDML", "ate"])

    if is_sme_mode:
        default_opt_exec = sme_bundle["optimization"]
        exec_comp = default_opt_exec["comparison"].set_index("strategy")
    else:
        default_opt_exec = optimize_promotion_budget(
            hh_cate,
            budget=round(0.30 * len(hh_cate) * 5.0, 1),
            margin_rate=0.30,
            campaign_cost=5.0,
        )
        exec_comp = default_opt_exec["comparison"].set_index("strategy")

    cs_profit_val = float(exec_comp.loc["CausalShield", "net_incremental_profit"])
    cs_roi_val = float(exec_comp.loc["CausalShield", "roi_pct"])
    savings_vs_rfm_val = float(exec_comp.loc["CausalShield", "savings_vs_rfm"])

    if fc_avail:
        card1 = {
            "label": "Điểm sụt giảm doanh thu cần chú ý",
            "tag": "Báo nhầm ≤ 5%",
            "value": f"{fc_metrics['n_alerts']} điểm cảnh báo",
            "sub": f"Tỷ lệ báo nhầm {fc_metrics['false_alarm_rate']*100:.2f}% · phát hiện sớm trung bình {fc_metrics['avg_lead_time_weeks']} tuần",
            "tone": "danger" if int(fc_metrics["n_alerts"]) > 0 else "teal",
        }
    else:
        card1 = {
            "label": "Điểm sụt giảm doanh thu cần chú ý",
            "tag": "Theo dõi tuần",
            "value": "Cần ≥ 8 tuần hóa đơn",
            "sub": f"File hiện có {sme_bundle['n_unique_weeks']} tuần lịch sử · Phân tích khách hàng đã hoàn tất",
            "tone": "neutral",
        }

    exec_cards = [
        card1,
        {
            "label": "Doanh số tăng thêm thật nhờ mã",
            "tag": "Đã lọc nhiễu VIP",
            "value": f"{_fmt_money(cf_ate_val, currency, signed=True)}/{unit_label}",
            "sub": f"Nếu chỉ trừ ngang báo cáo cũ sẽ lầm tưởng {_fmt_money(naive_ate_val, currency, signed=True)}/{unit_label}",
            "tone": "teal",
        },
        {
            "label": "Lợi nhuận tăng thêm (Ước tính)",
            "tag": f"ROI {cs_roi_val:.1f}%",
            "value": _fmt_money(cs_profit_val, currency, signed=True),
            "sub": f"Lời hơn cách tặng đại trà cho khách quen VIP {_fmt_money(savings_vs_rfm_val, currency, signed=True)}",
            "tone": "positive" if cs_profit_val >= 0 else "neutral",
        },
    ]
    st.markdown(render_executive_strip_html(exec_cards), unsafe_allow_html=True)

    # Pre-compute top hotspot & summary figures for Tab 1 Weekly Action Board
    top_alert_spot = "Toàn hệ thống cửa hàng"
    top_plain_driver = "Biến động sức mua 4–8 tuần gần đây"
    n_active_alerts = int(fc_metrics.get("n_alerts", 0)) if fc_avail else 0
    if fc_avail and not fc_preds.empty:
        al_sorted = fc_preds[fc_preds["is_decline_alert"]].sort_values("severity_score", ascending=False)
        if not al_sorted.empty:
            r_top = al_sorted.iloc[0]
            top_alert_spot = f"{r_top['store_cluster']} — {r_top['department']}"
            if not shap_df.empty:
                sh_top = shap_df[
                    (shap_df["store_cluster"] == r_top["store_cluster"])
                    & (shap_df["department"] == r_top["department"])
                ]
                if not sh_top.empty:
                    top_plain_driver = _format_plain_driver_vi(str(sh_top.iloc[0]["feature"]))

    exec_sel_df = default_opt_exec["selected_households"]
    exec_n_send = int(exec_sel_df["selected"].sum())
    exec_n_avoid = int(exec_sel_df["uplift_segment"].isin(["Sure Things", "Sleeping Dogs"]).sum())
    exec_budget_spent = float(exec_comp.loc["CausalShield", "total_cost"])

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Bắt đầu & Tóm tắt Tuần",
            "Theo dõi Sụt giảm",
            "Tặng Mã & Thử nghiệm 80/20",
            "Kiểm chứng Khoa học (BGK)",
        ]
    )

    # ==================================================================
    # TAB 1: BẮT ĐẦU & TÓM TẮT HÀNH ĐỘNG TUẦN NÀY (SME ONBOARDING FIRST)
    # ==================================================================
    with tab1:
        st.markdown(
            render_section_header_html(
                "3 Việc Cần Làm Tuần Này trên Dữ liệu Đang Mở",
                "Tóm tắt ngắn gọn bằng ngôn ngữ kinh doanh giúp chủ cửa hàng nắm ngay điểm đang tụt doanh thu, danh sách khách nên tặng mã và bước chạy thử an toàn.",
            ),
            unsafe_allow_html=True,
        )

        weekly_actions = [
            {
                "step": "VIỆC 01 · KIỂM TRA QUẦY HÀNG",
                "title": (
                    f"Rà soát ngay {top_alert_spot} ({n_active_alerts} điểm tụt dưới sàn an toàn)"
                    if n_active_alerts > 0
                    else "Doanh thu các quầy đang nằm trong vùng ổn định"
                ),
                "desc": (
                    f"Yếu tố kéo giảm chính: {top_plain_driver}. Kiểm tra tồn kho, trưng bày kệ hàng và chất lượng phục vụ tại điểm này trước khi doanh thu giảm sâu hơn."
                    if n_active_alerts > 0
                    else "Chưa ghi nhận nhóm hàng nào rơi thủng mức sàn an toàn tuần này. Tiếp tục theo dõi định kỳ mỗi sáng Thứ 2."
                ),
                "tab_hint": "Mở Tab «Theo dõi Sụt giảm» để xem biểu đồ từng tuần",
                "tone": "danger" if n_active_alerts > 0 else "teal",
            },
            {
                "step": "VIỆC 02 · PHÁT MÃ ĐÚNG NGƯỜI",
                "title": (
                    f"Chỉ gửi mã cho {exec_n_send:,} {unit_label} cần kích cầu · Giữ biên lãi ở {exec_n_avoid:,} {unit_label} quen"
                    if exec_n_send > 0
                    else f"Tạm dừng phát mã đại trà — Tiết kiệm ngân sách cho {exec_n_avoid:,} {unit_label} quen tự mua"
                ),
                "desc": (
                    f"Với ngân sách {_fmt_money(exec_budget_spent, currency)}, dự kiến mang về {_fmt_money(cs_profit_val, currency, signed=True)} lợi nhuận ròng (lời hơn tặng khách VIP {_fmt_money(savings_vs_rfm_val, currency, signed=True)})."
                ),
                "tab_hint": "Mở Tab «Tặng Mã & Thử nghiệm 80/20» để tải file CSV gửi Zalo / POS",
                "tone": "teal",
            },
            {
                "step": "VIỆC 03 · THỬ NHỎ 80/20 ĐO TIỀN THẬT",
                "title": "Giữ lại 20% khách tương đương không gửi mã trong 2–4 tuần đầu",
                "desc": "Đừng tung 100% ngân sách ngay từ ngày đầu. Tách 80% nhận mã và 20% giữ lại đối chứng, sau 2–4 tuần nạp hóa đơn mới vào hệ thống để đo chính xác lãi tiền thật rồi mới nhân rộng.",
                "tab_hint": "Dùng bộ «Chấm điểm Lãi Tiền Thật sau Pilot» ở cuối Tab 3",
                "tone": "positive",
            },
        ]
        st.markdown(render_weekly_action_board_html(weekly_actions), unsafe_allow_html=True)

        t1_fair_audit = run_fairness_audit(exec_sel_df, protected_cols=["age_desc", "income_desc"], min_group_size=5)
        t1_brief_html = generate_monday_action_brief_html(
            business_name=sme_source_label if is_sme_mode else "Hệ thống Chuỗi Siêu thị Benchmark (2.500 hộ)",
            currency=currency,
            top_alert_label=top_alert_spot,
            n_alerts=n_active_alerts,
            top_shap_driver=top_plain_driver,
            n_persuadables_selected=exec_n_send,
            n_excluded_vips_dogs=exec_n_avoid,
            budget_text=_fmt_money(exec_budget_spent, currency),
            net_profit_text=_fmt_money(cs_profit_val, currency, signed=True),
            roi_text=f"{cs_roi_val:+.1f}%",
            fairness_status=str(t1_fair_audit["overall_status"]),
            cannibalization_note="Khuyến nghị rà soát chéo giá kệ giữa các sản phẩm cùng nhóm hàng khi chạy ưu đãi.",
        )
        st.download_button(
            "Tải Bản tin Hành động Sáng Thứ 2 (1 Trang A4 HTML / Bấm Ctrl+P lưu PDF gửi Quản lý)",
            data=t1_brief_html.encode("utf-8"),
            file_name="ban_tin_hanh_dong_sang_thu_2.html",
            mime="text/html",
            key="dl_tab1_monday_brief",
        )

        st.divider()
        st.markdown(
            render_section_header_html(
                "Chọn Bộ Dữ liệu Mẫu 1 Chạm hoặc Nạp File Bán Hàng Của Cửa Hàng (KiotViet / Sapo / Haravan)",
                "Trải nghiệm ngay trên 31.900 hóa đơn POS Quán Cafe Việt Nam thật, Bộ Mô phỏng Chuẩn POS SME Việt Nam (Synthetic Benchmark · 300 khách), hoặc tải thẳng 2 file CSV từ phần mềm bán hàng.",
            ),
            unsafe_allow_html=True,
        )

        b_col1, b_col2, b_col3 = st.columns(3)
        with b_col1:
            st.button(
                "Mở dữ liệu Quán Cafe VN thật (31.900 đơn · VNĐ)",
                key="btn_cafe_vn_demo",
                type="primary",
                width="stretch",
                help="Nạp 31.900 hóa đơn POS thực tế từ một quán Cafe tại Việt Nam (đã mã hóa bảo mật SHA-256) để xem 8 cảnh báo sụt giảm nhóm món và kiểm tra hiệu quả tặng mã.",
            )
        with b_col2:
            st.button(
                "Chạy thử Chuỗi bán lẻ SME mẫu (300 khách · VNĐ)",
                key="btn_sme_demo",
                width="stretch",
                help="Kích hoạt Bộ Mô phỏng Chuẩn POS SME Việt Nam (Synthetic Benchmark · 3 chi nhánh TP.HCM · 24 tuần) và đồng bộ sang toàn bộ các Tab.",
            )
        with b_col3:
            st.button(
                "Xem chuẩn đối chứng Quốc tế (39,6M dòng · $)",
                key="btn_switch_benchmark",
                width="stretch",
                help="Chuyển về bộ dữ liệu nghiên cứu chuẩn quốc tế Dunnhumby 39,6 triệu bản ghi & Hillstrom 64.000 khách RCT.",
            )

        if sme_error:
            st.error(sme_error)
        elif is_sme_mode and sme_bundle is not None:
            psum = sme_bundle["panel_summary"]
            st.success(
                f"Đang mở {sme_source_label} ({sme_bundle['n_unique_weeks']} tuần hóa đơn · {sme_bundle['n_invoices']:,} đơn; "
                f"kỳ đánh giá {psum['campaign_start_date']} → {psum['post_end_date']}): "
                f"{psum['n_customers']} khách định danh gồm {psum['n_treated']} khách Nhận mã và tự động tách {psum['n_control']} khách vào Nhóm Đối chứng tự nhiên."
            )

        st.markdown(render_sme_steps_html(), unsafe_allow_html=True)

        with st.expander(
            "Tải lên 2 file CSV thực tế của cửa hàng & Tùy chỉnh thông số kinh doanh (Tự nhận diện cột KiotViet / Sapo)",
            expanded=bool(is_sme_mode),
        ):
            dl_t1, dl_t2 = st.columns(2)
            with dl_t1:
                st.download_button(
                    "Tải File mẫu 1: Hóa đơn bán hàng (.csv)",
                    data=sample_inv.to_csv(index=False).encode("utf-8-sig"),
                    file_name="hoa_don_ban_hang_mau.csv",
                    mime="text/csv",
                    help="Chỉ cần tối thiểu 3 cột: Mã khách/Số điện thoại, Ngày mua, Thành tiền (tùy chọn Chi nhánh, Nhóm hàng).",
                )
            with dl_t2:
                st.download_button(
                    "Tải File mẫu 2: Danh sách khách đã gửi mã (.csv)",
                    data=sample_camp.to_csv(index=False).encode("utf-8-sig"),
                    file_name="danh_sach_gui_khuyen_mai_mau.csv",
                    mime="text/csv",
                    help="Danh sách khách từng được gửi tin nhắn/voucher đợt trước; khách không nằm trong file này tự động làm nhóm so sánh.",
                )

            up1, up2 = st.columns(2)
            up1.file_uploader(
                "File 1 — Lịch sử Hóa đơn bán hàng (.csv)",
                type=["csv"],
                key="sme_inv_upload",
                help="Nhận trực tiếp file xuất từ KiotViet/Sapo (Số điện thoại, Ngày bán, Khách cần trả, Chi nhánh, Nhóm hàng). Khuyến nghị từ 8 tuần trở lên.",
            )
            up2.file_uploader(
                "File 2 — Danh sách khách từng gửi mã ưu đãi (.csv)",
                type=["csv"],
                key="sme_camp_upload",
                help="Chọn danh sách khách ĐƯỢC GỬI tin nhắn/voucher đợt trước để hệ thống đo xem mã đó có thực sự tạo thêm đơn hay không.",
            )

            p1, p2, p3, p4 = st.columns(4)
            p1.number_input(
                "Giá trị 1 mã + phí gửi tin (VNĐ)",
                min_value=5_000,
                max_value=500_000,
                step=5_000,
                key="sme_voucher_vnd",
                help="Tổng chi phí thực tế cửa hàng bỏ ra cho mỗi khách khi tặng ưu đãi.",
            )
            p2.slider(
                "Tỷ suất lãi gộp trung bình (%)",
                min_value=10,
                max_value=80,
                step=5,
                key="sme_margin_pct",
                help="Phần trăm lợi nhuận gộp trước khi trừ chi phí khuyến mãi (ví dụ: bán lẻ 30–40%, đồ uống F&B 60–70%).",
            )
            p3.number_input(
                "Ngân sách khuyến mãi dự kiến (VNĐ)",
                min_value=0,
                max_value=500_000_000,
                step=500_000,
                key="sme_budget_vnd",
                help="Tổng số tiền tối đa cửa hàng dự định chi cho đợt phát mã sắp tới.",
            )
            p4.checkbox(
                "Mã hóa bảo mật SĐT khách (SHA-256)",
                key="sme_anonymize",
                help="Tự động chuyển số điện thoại thành mã ẩn danh KH_XXXXXXXXXX ngay trên bộ nhớ theo Nghị định 13/2023/NĐ-CP.",
            )

    # ==================================================================
    # TAB 2: THEO DÕI SỤT GIẢM DOANH THU (JARGON-FREE FOR STORE OWNERS)
    # ==================================================================
    with tab2:
        st.markdown(
            render_section_header_html(
                "Theo dõi doanh thu từng chi nhánh & nhóm hàng — Báo sớm khi tụt bất thường",
                "Mỗi nhóm hàng có mức trồi sụt tự nhiên khác nhau; hệ thống tự co giãn vùng an toàn riêng để chỉ báo đỏ khi doanh thu tụt thật sự (giữ tỷ lệ báo nhầm từ 5% trở xuống).",
            ),
            unsafe_allow_html=True,
        )
        if not fc_avail:
            st.warning(fc_unavail_msg)
        else:
            c1, c2, c3, c4 = st.columns(4)
            wape_diff_pp = (float(fc_metrics["lgbm_wape"]) - float(fc_metrics["naive_wape"])) * 100.0
            c1.metric(
                "Sai số dự báo tuần",
                f"{fc_metrics['lgbm_wape']*100:.2f}%",
                delta=f"{wape_diff_pp:+.2f}% so với dự báo theo mùa ({fc_metrics['naive_wape']*100:.2f}%)",
                delta_color="inverse",
                help="Sai số dự báo tổng doanh thu (LightGBM WAPE) — càng thấp dự báo càng sát thực tế.",
            )
            c2.metric(
                "Tỷ lệ báo nhầm",
                f"{fc_metrics['false_alarm_rate']*100:.2f}%",
                delta=f"Độ phủ an toàn {fc_metrics.get('empirical_coverage', 0.90)*100:.1f}% · Chuẩn ≤ 5.0%",
                help="Tỷ lệ tuần bình thường bị báo động nhầm trên tập hiệu chuẩn (Lower-tail Conformal False-Alarm Rate).",
            )
            c3.metric(
                "Điểm sụt giảm cần kiểm tra",
                f"{fc_metrics['n_alerts']}",
                help="Số tuần có doanh thu thực tế rơi xuống dưới mức sàn an toàn 90% của riêng nhóm hàng đó.",
            )
            c4.metric(
                "Phát hiện sớm trung bình",
                f"{fc_metrics['avg_lead_time_weeks']} tuần",
                help="Số tuần báo trước trung bình trước khi doanh thu nhóm hàng chạm mức thấp nhất.",
            )

            series_pairs = (
                fc_preds.groupby(["store_cluster", "department"], as_index=False)["is_decline_alert"]
                .sum()
                .sort_values("is_decline_alert", ascending=False)
            )
            if series_pairs.empty:
                st.caption("Chưa có chuỗi dữ liệu doanh thu tuần trong kỳ kiểm tra.")
            else:
                pair_options = [(str(r.store_cluster), str(r.department), int(r.is_decline_alert)) for r in series_pairs.itertuples()]
                ctrl_l, ctrl_r = st.columns([1.75, 1.25], vertical_alignment="bottom")
                with ctrl_l:
                    sel_pair = st.selectbox(
                        "Chọn Chi nhánh / Kênh bán × Nhóm hàng để xem biểu đồ:",
                        pair_options,
                        key="tab1_pair_sme" if is_sme_mode else "tab1_pair_bench",
                        format_func=lambda p: f"{p[0]} | {p[1]} ({p[2]} điểm sụt giảm)",
                        help="Các nhóm hàng đang có điểm cảnh báo sụt giảm được đẩy lên đầu danh sách để bạn kiểm tra trước.",
                    )
                sel_cluster, sel_dept, sel_alert_cnt = sel_pair

                with ctrl_r:
                    handoff_clicked = st.button(
                        f"Chuyển sang Tab 3 lập danh sách mã ({sel_cluster} · {sel_dept})",
                        key="handoff_tab1_to_tab3",
                        type="primary",
                        width="stretch",
                        help="Điền sẵn chi nhánh và nhóm hàng này vào bộ lọc ở Tab 3 để lọc ngay danh sách khách cần tặng mã kích cầu.",
                    )
                if handoff_clicked:
                    st.session_state[cluster_state_key] = sel_cluster
                    st.session_state[dept_state_key] = sel_dept
                    st.success(
                        f"Đã chuyển bộ lọc sang Tab 3: {sel_cluster} | {sel_dept} ({sel_alert_cnt} điểm sụt giảm). Hãy bấm sang Tab «Tặng Mã & Thử nghiệm 80/20» để lấy danh sách khách."
                    )

                sub_fc = fc_preds[(fc_preds["store_cluster"] == sel_cluster) & (fc_preds["department"] == sel_dept)].sort_values("week_no")

                fig_fc = go.Figure()
                fig_fc.add_trace(
                    go.Scatter(
                        x=list(sub_fc["week_no"]) + list(sub_fc["week_no"])[::-1],
                        y=list(sub_fc["upper_bound"]) + list(sub_fc["lower_bound"])[::-1],
                        fill="toself",
                        fillcolor="rgba(15, 118, 110, 0.11)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Vùng dao động bình thường (90%)",
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=sub_fc["week_no"],
                        y=sub_fc["pred_sales"],
                        mode="lines",
                        name="Mức dự báo kỳ vọng",
                        line=dict(color=PALETTE["accent"], width=2.2),
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=sub_fc["week_no"],
                        y=sub_fc["actual_sales"],
                        mode="lines+markers",
                        name="Doanh thu thực tế",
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
                            name="Điểm tụt dưới sàn an toàn",
                            marker=dict(color=PALETTE["danger"], size=11, symbol="x", line=dict(width=1.5)),
                        )
                    )
                y_axis_label = "Doanh thu tuần (VNĐ)" if currency == "VND" else "Doanh thu tuần ($)"
                fig_fc.update_layout(
                    title=f"Diễn biến Doanh thu & Vùng An toàn: {sel_cluster} — {sel_dept}",
                    xaxis_title="Tuần theo dõi",
                    yaxis_title=y_axis_label,
                )
                style_plotly_fig(fig_fc, height=380)
                st.plotly_chart(fig_fc, width="stretch", config=PLOTLY_CONFIG)

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown(
                        render_section_header_html(
                            "Nguyên nhân chính tác động đến doanh thu nhóm này",
                            "Thanh đỏ chỉ yếu tố đang kéo doanh thu đi xuống; thanh xanh lá là yếu tố giúp giữ nhịp bán.",
                        ),
                        unsafe_allow_html=True,
                    )
                    sub_shap = shap_df[(shap_df["store_cluster"] == sel_cluster) & (shap_df["department"] == sel_dept)].head(8).copy()
                    if not sub_shap.empty:
                        sub_shap["feature_plain"] = sub_shap["feature"].astype(str).map(_format_plain_driver_vi)
                        fig_shap = px.bar(
                            sub_shap.sort_values("shap_value"),
                            x="shap_value",
                            y="feature_plain",
                            orientation="h",
                            color="direction",
                            labels={"shap_value": "Mức tác động tăng / giảm", "feature_plain": ""},
                            color_discrete_map={"positive": PALETTE["positive"], "negative": PALETTE["danger"]},
                        )
                        style_plotly_fig(fig_shap, height=310, margin_t=28)
                        st.plotly_chart(fig_shap, width="stretch", config=PLOTLY_CONFIG)
                    else:
                        st.caption("Nhóm hàng này đang bán ổn định, không phát sinh cảnh báo sụt giảm trong kỳ kiểm tra.")
                with col_r:
                    st.markdown(
                        render_section_header_html(
                            "Các tuần sụt giảm mạnh nhất cần ưu tiên kiểm tra",
                            "Sắp xếp từ điểm tụt sâu nhất dưới mức sàn an toàn trở xuống.",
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
                            "week_no": st.column_config.NumberColumn("Tuần"),
                            "store_cluster": st.column_config.TextColumn("Chi nhánh / Kênh"),
                            "department": st.column_config.TextColumn("Nhóm hàng"),
                            "actual_sales": st.column_config.NumberColumn("Doanh thu thực tế", format=money_fmt),
                            "lower_bound": st.column_config.NumberColumn("Mức sàn an toàn", format=money_fmt),
                            "severity_score": st.column_config.NumberColumn("Mức tụt vượt sàn", format="%.3f"),
                        },
                    )

                with st.expander(
                    "Xem kiểm chứng thống kê: Ablation 3 Phương pháp Cảnh báo sớm & Kiểm định Báo nhầm từng Ngành hàng (Exact Binomial + Benjamini-Hochberg FDR)"
                ):
                    if not fc_ablation.empty:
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
                    st.markdown("**Kiểm định Tỷ lệ Báo nhầm Từng Ngành hàng (One-sided Exact Binomial Test H₀: p ≤ 5% & Hiệu chỉnh Đa kiểm định Benjamini–Hochberg FDR):**")
                    _render_series_audit_dataframe(fc_series_audit)

    # ==================================================================
    # TAB 3: TẶNG MÃ & THỬ NGHIỆM 80/20 (ACTIONABLE PROMO + CLOSED-LOOP)
    # ==================================================================
    with tab3:
        st.markdown(
            render_section_header_html(
                "Phân bổ khuyến mãi: Gửi mã cho nhóm này có thêm lợi nhuận không?",
                "Chọn đúng nhóm khách chỉ mua thêm khi có ưu đãi, giữ lại biên lợi nhuận ở khách quen vốn tự mua, và chạy thử nhỏ 80/20 để đo lãi tiền thật trước khi phát đại trà.",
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
            "Chi nhánh / Kênh bán",
            clusters,
            key=cluster_state_key,
            help="Lọc riêng một chi nhánh (được điền tự động khi bấm nút chuyển từ điểm sụt giảm ở Tab 2).",
        )
        f_dept = f2.selectbox(
            "Nhóm hàng chính",
            depts,
            key=dept_state_key,
            help="Lọc nhóm khách thường mua mặt hàng thuộc danh mục này.",
        )

        cohort_mask = pd.Series(True, index=hh_cate.index)
        if f_cluster != "ALL":
            cohort_mask &= hh_cate["primary_store_cluster"] == f_cluster
        if f_dept != "ALL":
            cohort_mask &= hh_cate["primary_department"] == f_dept
        cohort_size = int(cohort_mask.sum())

        if is_sme_mode:
            default_vc = min(max(int(st.session_state.get("sme_voucher_vnd", 40_000)), 5_000), 200_000)
            default_mg = int(st.session_state.get("sme_margin_pct", 35))
            st.session_state.setdefault("tab3_voucher_sme", default_vc)
            st.session_state.setdefault("tab3_margin_sme", default_mg)
            campaign_cost = float(
                f3.slider(
                    "Chi phí 1 mã + tin nhắn (VNĐ)",
                    min_value=5_000,
                    max_value=200_000,
                    step=5_000,
                    key="tab3_voucher_sme",
                    help="Tổng chi phí thực tế khi tặng ưu đãi cho 1 khách hàng.",
                )
            )
            margin_rate = (
                float(
                    f4.slider(
                        "Tỷ suất lãi gộp (%)",
                        min_value=10,
                        max_value=80,
                        step=5,
                        key="tab3_margin_sme",
                        help="Lãi ròng mỗi khách = Doanh thu mua thêm thật × Tỷ suất lãi gộp − Chi phí mã.",
                    )
                )
                / 100.0
            )
            max_b = max(float(cohort_size * campaign_cost), campaign_cost * 5.0)
            default_b = min(float(st.session_state.get("sme_budget_vnd", 3_000_000)), float(max_b))
            step_b = float(max(campaign_cost, 50_000.0))
            if "tab3_budget_sme" not in st.session_state or float(st.session_state["tab3_budget_sme"]) > float(max_b):
                st.session_state["tab3_budget_sme"] = float(default_b)
            budget = float(
                f5.slider(
                    "Ngân sách đợt này (VNĐ)",
                    min_value=0.0,
                    max_value=float(max_b),
                    step=step_b,
                    key="tab3_budget_sme",
                    help="Hệ thống tự dừng phát mã ngay khi khách tiếp theo không còn mang lại thêm lợi nhuận, kể cả khi ngân sách vẫn còn dư.",
                )
            )
        else:
            campaign_cost = f3.slider(
                "Chi phí 1 mã + gửi tin ($)",
                min_value=1.0,
                max_value=25.0,
                value=5.0,
                step=1.0,
                help="Tổng chi phí phát hành ưu đãi cho 1 hộ khách hàng.",
            )
            margin_rate = (
                f4.slider(
                    "Tỷ suất lãi gộp (%)",
                    min_value=10,
                    max_value=60,
                    value=30,
                    step=5,
                    help="Lãi ròng mỗi hộ = Doanh thu mua thêm thật × Tỷ suất lãi gộp − Chi phí mã.",
                )
                / 100.0
            )
            max_b = max(float(cohort_size * campaign_cost), campaign_cost * 10.0)
            budget = f5.slider(
                "Ngân sách đợt này ($)",
                min_value=0.0,
                max_value=float(max_b),
                value=float(round(0.30 * max_b, 1)),
                step=float(campaign_cost),
                help="Hệ thống tự dừng phát mã ngay khi hộ tiếp theo không còn mang lại thêm lợi nhuận.",
            )

        pol1, pol2 = st.columns([1.25, 1.35], vertical_alignment="center")
        with pol1:
            risk_mode = st.radio(
                "Cách chọn danh sách khách:",
                options=["expected", "conservative"],
                format_func=lambda m: (
                    "Tối ưu lợi nhuận ước tính"
                    if m == "expected"
                    else "An toàn cao — Chỉ chọn khách chắc chắn có lời"
                ),
                horizontal=True,
                key="tab3_risk_mode",
                help="Chế độ An toàn cao dùng cận dưới khoảng tin cậy (Lower-Confidence-Bound) để chỉ giữ lại những khách có mức mua thêm chắc chắn vượt điểm hòa vốn.",
            )
        with pol2:
            enforce_fairness = st.checkbox(
                "Chia đều cơ hội ưu đãi giữa các nhóm khách / chi nhánh (Quy tắc công bằng 4/5)",
                key="tab3_enforce_fairness",
                help="Tự động cân bằng tỷ lệ nhận mã để không bỏ quên chi nhánh nhỏ hoặc nhóm thu nhập thấp (đạt chuẩn Disparate Impact ≥ 0.80).",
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
            "Lợi nhuận tăng thêm (Ước tính)",
            _fmt_money(float(comp.loc["CausalShield", "net_incremental_profit"]), currency, signed=True),
            delta=f"Tỷ suất ROI ước tính {comp.loc['CausalShield', 'roi_pct']:.1f}%",
            help="Lợi nhuận ròng ước tính trước chiến dịch sau khi trừ toàn bộ chi phí mã. Hãy dùng bước Thử nghiệm 80/20 ở dưới để xác nhận lãi tiền thật.",
        )
        m2.metric(
            "Nếu tặng khách VIP như cũ (RFM)",
            _fmt_money(float(comp.loc["RFM", "net_incremental_profit"]), currency, signed=True),
            help="Kết quả nếu phát mã theo thói quen cũ (ưu tiên khách chi nhiều tiền nhất — vốn tự mua đều không cần giảm giá).",
        )
        m3.metric(
            "Lời hơn cách tặng khách VIP",
            _fmt_money(float(comp.loc["CausalShield", "savings_vs_rfm"]), currency, signed=True),
            help="Khoản lợi nhuận giữ lại và tăng thêm được so với cách phát mã cho khách VIP ở cùng mức ngân sách.",
        )
        m4.metric(
            f"Số {unit_label} nên phát mã",
            f"{int(comp.loc['CausalShield', 'n_targeted'])} / {opt['n_cohort']}",
            help="Số lượng khách hàng thực sự mang lại lãi ròng dương được hệ thống chọn ra.",
        )

        if enforce_fairness or risk_mode == "conservative":
            pof_val = float(f_sum.get("price_of_fairness", 0.0))
            pof_pct = float(f_sum.get("price_of_fairness_pct", 0.0))
            mode_tag = "An toàn cao (Cận dưới LCB)" if risk_mode == "conservative" else "Tối ưu lợi nhuận kỳ vọng"
            fair_tag = (
                f"Đã bật cân bằng công bằng 4/5 · Chi phí đánh đổi công bằng (Price of Fairness): {_fmt_money(pof_val, currency)} ({pof_pct:.2f}% lãi tối đa)"
                if enforce_fairness
                else "Chưa bật ràng buộc cân bằng 4/5"
            )
            st.caption(f"Chế độ đang chọn: {mode_tag} · {fair_tag}.")

        p1, p2 = st.columns(2)
        with p1:
            if not opt["curve"].empty:
                profit_axis = "Lợi nhuận ròng tăng thêm (VNĐ)" if currency == "VND" else "Lợi nhuận ròng tăng thêm ($)"
                fig_curve = px.line(
                    opt["curve"],
                    x="pct_targeted",
                    y="net_incremental_profit",
                    color="strategy",
                    color_discrete_map=STRATEGY_COLORS,
                    title="So sánh Lợi nhuận Ròng giữa CausalShield và Cách Tặng Mã Cũ",
                    labels={"pct_targeted": "% Tệp khách hàng được phát mã", "net_incremental_profit": profit_axis},
                )
                fig_curve.add_hline(y=0, line_dash="dot", line_color=PALETTE["neutral"])
                style_plotly_fig(fig_curve, height=340)
                st.plotly_chart(fig_curve, width="stretch", config=PLOTLY_CONFIG)
        with p2:
            seg_counts = opt["selected_households"]["uplift_segment"].value_counts().reset_index()
            seg_counts.columns = ["Nhóm phản ứng khuyến mãi", "Số lượng"]
            fig_seg = px.bar(
                seg_counts,
                x="Nhóm phản ứng khuyến mãi",
                y="Số lượng",
                color="Nhóm phản ứng khuyến mãi",
                title="4 Nhóm Khách Hàng Trước Chương Trình Khuyến Mãi",
                color_discrete_map=QUADRANT_COLORS,
            )
            style_plotly_fig(fig_seg, height=280, show_legend=False)
            st.plotly_chart(fig_seg, width="stretch", config=PLOTLY_CONFIG)
            st.markdown(render_quadrant_legend_html(), unsafe_allow_html=True)

        # Actionable Send vs. Exclude Lists directly inside Tab 3
        t3_sel = opt["selected_households"].copy()
        id_col_t3 = "customer_display_id" if "customer_display_id" in t3_sel.columns else "household_key"
        rec_cols_t3 = [
            c
            for c in [
                id_col_t3,
                "primary_store_cluster",
                "primary_department",
                "pre_monetary",
                "pre_recency_days",
                "cate",
                "expected_net_profit",
            ]
            if c in t3_sel.columns
        ]
        t3_rec_df = (
            t3_sel[t3_sel["selected"]]
            .sort_values("expected_net_profit", ascending=False)[rec_cols_t3]
            .reset_index(drop=True)
        )
        t3_avoid_raw = t3_sel[t3_sel["uplift_segment"].isin(["Sure Things", "Sleeping Dogs"])].copy()
        t3_avoid_raw["ly_do_khong_gui_ma"] = np.where(
            t3_avoid_raw["uplift_segment"] == "Sure Things",
            "Khách quen vốn tự mua đều — không cần tốn mã vẫn ghé mua",
            "Khách nhạy cảm tin quảng cáo — gửi mã dễ làm giảm thiện cảm",
        )
        avoid_cols_t3 = [
            c
            for c in [id_col_t3, "primary_store_cluster", "pre_monetary", "cate", "ly_do_khong_gui_ma"]
            if c in t3_avoid_raw.columns
        ]
        t3_avoid_df = t3_avoid_raw.sort_values("uplift_segment")[avoid_cols_t3].reset_index(drop=True)

        t3_money_fmt = "%,.0f đ" if currency == "VND" else "$%,.2f"
        t3_signed_fmt = "%+,.0f đ" if currency == "VND" else "$%+,.2f"
        list_col_cfg = {
            "customer_display_id": st.column_config.TextColumn("Mã khách (Ẩn danh SHA-256)"),
            "household_key": st.column_config.NumberColumn("Mã hộ khách hàng"),
            "primary_store_cluster": st.column_config.TextColumn("Chi nhánh"),
            "primary_department": st.column_config.TextColumn("Nhóm hàng"),
            "pre_monetary": st.column_config.NumberColumn("Đã chi trước đây", format=t3_money_fmt),
            "pre_recency_days": st.column_config.NumberColumn("Lần mua cuối", format="%.0f ngày"),
            "cate": st.column_config.NumberColumn("Doanh thu mua thêm ước tính", format=t3_signed_fmt),
            "expected_net_profit": st.column_config.NumberColumn("Lãi ròng thêm ước tính", format=t3_signed_fmt),
            "ly_do_khong_gui_ma": st.column_config.TextColumn("Lý do giữ lại không gửi"),
        }

        lst1, lst2 = st.columns(2)
        with lst1:
            st.markdown(
                render_section_header_html(
                    f"Danh sách NÊN TẶNG MÃ ({len(t3_rec_df)} {unit_label} — Gửi mã có thêm lợi nhuận)",
                    "Xuất file này để nạp vào Zalo OA, SMS hoặc KiotViet / Sapo khi phát ưu đãi.",
                ),
                unsafe_allow_html=True,
            )
            st.download_button(
                f"Tải CSV {len(t3_rec_df)} {unit_label} Nên Tặng Mã",
                data=t3_rec_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="danh_sach_nen_tang_voucher.csv",
                mime="text/csv",
                key="dl_tab3_recommended_csv",
            )
            st.dataframe(t3_rec_df.head(10), width="stretch", hide_index=True, column_config=list_col_cfg)
        with lst2:
            st.markdown(
                render_section_header_html(
                    f"Danh sách KHÔNG NÊN TỐN MÃ ({len(t3_avoid_df)} {unit_label} — Giữ biên lợi nhuận)",
                    "Gồm khách quen vốn tự mua không cần giảm giá và khách không thích nhận tin nhắn quảng cáo.",
                ),
                unsafe_allow_html=True,
            )
            st.download_button(
                f"Tải CSV {len(t3_avoid_df)} {unit_label} Không Gửi Mã",
                data=t3_avoid_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="danh_sach_khong_gui_voucher.csv",
                mime="text/csv",
                key="dl_tab3_excluded_csv",
            )
            st.dataframe(t3_avoid_df.head(10), width="stretch", hide_index=True, column_config=list_col_cfg)

        st.markdown(
            render_section_header_html(
                "Soi chi tiết từng khách: Nếu gửi mã vs. Không gửi mã thì khác nhau thế nào?",
                "Chọn 1 khách hàng bất kỳ để xem đối chiếu trực quan giữa Kịch bản 1 (Có gửi mã) và Kịch bản 2 (Không gửi mã).",
            ),
            unsafe_allow_html=True,
        )
        po_cohort = opt["selected_households"].copy()
        if po_cohort.empty:
            st.caption("Không có khách hàng nào trong bộ lọc Chi nhánh × Nhóm hàng hiện tại.")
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
                "Persuadables": "Khách cần kích cầu — Nên tặng mã (Persuadables)",
                "Sure Things": "Khách quen vốn tự mua — Đừng tốn mã (Sure Things)",
                "Sleeping Dogs": "Khách nhạy cảm tin nhắn — Chặn gửi (Sleeping Dogs)",
                "Lost Causes": "Khách khó quay lại — Không ưu tiên (Lost Causes)",
            }
            po_c1, po_c2 = st.columns([1.05, 1.35])
            with po_c1:
                sel_po_seg = st.selectbox(
                    "1. Chọn nhóm khách hàng:",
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
                    f"{cid} · Đã chi {_fmt_money(float(row_i['pre_monetary']), currency)} · "
                    f"Mua thêm nhờ mã {_fmt_money(float(row_i['cate']), currency, signed=True)}"
                )

            with po_c2:
                sel_idx = st.selectbox(
                    f"2. Chọn {unit_label} cụ thể để xem 2 kịch bản:",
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
            prev_status = "Đã nhận mã đợt trước" if int(row_sel["treated"]) == 1 else "Chưa nhận mã đợt trước"

            if sel_po_seg == "Sleeping Dogs" or cate_val < 0:
                act_label, act_tone = "Chặn gửi tin (Dễ phản cảm)", "danger"
            elif net_profit_val > 0:
                act_label, act_tone = "Nên tặng mã (Có thêm lợi nhuận)", "positive"
            elif sel_po_seg == "Sure Things":
                act_label, act_tone = "Không tốn mã (Khách vốn tự mua)", "caution"
            else:
                act_label, act_tone = "Không ưu tiên (Chưa đủ bù chi phí mã)", "neutral"

            profile_chips = [
                ("Chi nhánh", str(row_sel["primary_store_cluster"])),
                ("Nhóm hàng hay mua", str(row_sel["primary_department"])),
                ("Tổng chi trước đây", _fmt_money(float(row_sel["pre_monetary"]), currency)),
                ("Lần ghé gần nhất", f"{int(round(float(row_sel['pre_recency_days'])))} ngày trước"),
                ("Lịch sử nhận mã", prev_status),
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
            st.dataframe(
                seg_summary,
                width="stretch",
                hide_index=True,
                column_config={
                    "uplift_segment": st.column_config.TextColumn("Nhóm khách hàng"),
                    "n_customers": st.column_config.NumberColumn(f"Số {unit_label}"),
                    "mean_pre_monetary": st.column_config.NumberColumn("Chi tiêu lịch sử TB", format=t3_money_fmt),
                    "mean_y0_no_promo": st.column_config.NumberColumn("Không gửi mã TB — Ŷ(0)", format=t3_money_fmt),
                    "mean_y1_with_promo": st.column_config.NumberColumn("Có gửi mã TB — Ŷ(1)", format=t3_money_fmt),
                    "mean_cate_uplift": st.column_config.NumberColumn("Doanh thu mua thêm thật", format=t3_signed_fmt),
                    "mean_net_profit_per_unit": st.column_config.NumberColumn(f"Lãi/Lỗ ròng TB mỗi {unit_label}", format=t3_signed_fmt),
                },
            )
            st.dataframe(opt["comparison"], width="stretch", hide_index=True)

        st.divider()
        st.markdown(
            render_section_header_html(
                "Vòng khép kín Thử nghiệm Thực địa 80/20 — Kiểm chứng Lãi Tiền Thật trước khi Nhân rộng",
                "Chia danh sách trên thành 80% gửi mã và 20% giữ lại làm nhóm so sánh trong 2–4 tuần, sau đó nạp hóa đơn mới vào để hệ thống tự tính lãi tiền thật.",
            ),
            unsafe_allow_html=True,
        )

        t3_n_sel = int(t3_sel["selected"].sum())
        t3_n_excl = int(t3_sel["uplift_segment"].isin(["Sure Things", "Sleeping Dogs"]).sum())
        t3_audit_now = run_fairness_audit(t3_sel, protected_cols=["age_desc", "income_desc"], min_group_size=5)
        t3_cannib_txt = (
            f"Mô hình Two-Way Fixed Effects ghi nhận tỷ lệ ăn mòn chéo trung bình {cannib_sum.get('avg_cannibalization_ratio_pct', 0.0):.1f}% "
            f"(ngành nhạy cảm nhất: {cannib_sum.get('worst_commodity') or 'N/A'})."
            if not is_sme_mode and not cannib_tbl.empty
            else "Khuyến nghị kiểm soát giá kệ chéo giữa các sản phẩm cùng nhóm hàng khi chạy voucher."
        )
        t3_brief_html = generate_monday_action_brief_html(
            business_name=sme_source_label if is_sme_mode else "Hệ thống Chuỗi Siêu thị Benchmark (2.500 hộ)",
            currency=currency,
            top_alert_label=f"{f_cluster} | {f_dept}" if (f_cluster != "ALL" or f_dept != "ALL") else top_alert_spot,
            n_alerts=n_active_alerts,
            top_shap_driver=top_plain_driver,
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

        act_t1, act_t2, act_t3 = st.columns([1.0, 1.15, 1.25])
        with act_t1:
            if st.button(
                "Tách sẵn 20% Nhóm Đối chứng Pilot",
                key="btn_pilot_split_tab3",
                type="primary",
                width="stretch",
                help="Chia phân tầng ngẫu nhiên danh sách thành 80% Nhóm A (Gửi mã) và 20% Nhóm B (Không gửi mã) có lịch sử mua tương đương nhau.",
            ):
                st.session_state["show_pilot_split_tab3"] = not bool(st.session_state.get("show_pilot_split_tab3", False))
        with act_t2:
            st.button(
                "Mô phỏng kết quả sau 3 tuần chạy thử (Demo)",
                key="btn_sim_post_pilot",
                width="stretch",
                help="Chạy thử quy trình chấm điểm lãi tiền thật sau 3 tuần triển khai Pilot 80/20 ngay trên dữ liệu đang mở.",
            )
        with act_t3:
            st.download_button(
                "Tải Bản tin Sáng Thứ 2 (1 Trang A4)",
                data=t3_brief_html.encode("utf-8"),
                file_name="causalshield_monday_action_brief.html",
                mime="text/html",
                key="dl_tab3_monday_brief",
                width="stretch",
            )

        st.file_uploader(
            "Bước 2 (Sau 2–4 tuần chạy thử thực tế) — Nạp file Hóa đơn bán hàng mới xuất từ KiotViet / Sapo (.csv) để tự động tính Lãi Tiền Thật:",
            type=["csv"],
            key="pilot_post_inv_upload",
            help="Tự động khớp cả Số điện thoại gốc lẫn mã ẩn danh KH_... với bảng phân nhóm A/B 80/20 để tính chênh lệch doanh thu thực tế và đưa ra khuyến nghị nhân rộng hay dừng.",
        )

        st.caption(
            "Lưu ý minh bạch: Lợi nhuận hiển thị phía trên là ước tính ngoại tuyến trước chiến dịch. "
            "Quy trình chuẩn là tách 20% nhóm đối chứng Pilot để thử nhỏ trên 1 cửa hàng thật trong 2–4 tuần rồi nạp hóa đơn mới vào ô trên để xác nhận lãi tiền thật."
        )

        show_split_now = bool(st.session_state.get("show_pilot_split_tab3", False)) or (
            st.session_state.get("pilot_post_inv_upload") is not None
        )
        run_sim_now = bool(st.session_state.get("show_sim_post_pilot", False))
        if show_split_now or run_sim_now:
            t3_targets_only = t3_sel[t3_sel["selected"]].reset_index(drop=True)
            _render_pilot_holdout_panel(
                targets_df=t3_targets_only,
                fallback_pool_df=t3_sel,
                currency=currency,
                unit_label=unit_label,
                campaign_cost=float(campaign_cost),
                margin_rate=float(margin_rate),
                key_prefix="tab3",
                show_split_details=True,
                run_simulated_eval=run_sim_now,
            )

    # ==================================================================
    # TAB 4: KIỂM CHỨNG KHOA HỌC & ĐẠO ĐỨC DỮ LIỆU (DÀNH CHO CHUYÊN GIA / BGK)
    # ==================================================================
    with tab4:
        if is_sme_mode:
            psum_t4 = sme_bundle["panel_summary"]
            t4_note = (
                f"Toàn bộ bằng chứng thuật toán Khoa học Dữ liệu và Kiểm toán Đạo đức đang chạy trực tiếp trên {sme_source_label} "
                f"({psum_t4['n_treated']} khách Nhận mã T=1 đối chiếu với {psum_t4['n_control']} khách Đối chứng tự nhiên T=0)."
            )
        else:
            t4_note = (
                "Trung tâm kiểm chứng toàn diện dành cho Hội đồng Giám khảo Bảng C: Khám phá Đồ thị Nhân quả, Double Machine Learning, "
                "5 Kiểm định Phản chứng, Đối chứng Hillstrom 64.000 khách RCT và Kiểm toán Công bằng Quy tắc 4/5."
            )

        st.markdown(
            render_section_header_html("Trung tâm Kiểm chứng Khoa học Dữ liệu & Đạo đức (Dành cho Chuyên gia / BGK)", t4_note),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_field_legend_grid_html(
                HOUSEHOLD_FIELD_GUIDE,
                title="Phần I — Hồ sơ Biến số & Khám phá Đồ thị Nhân quả (Causal Discovery)",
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
            help="Chế độ Khám phá tự động dùng Bất đối xứng Thời gian (Z → T → Y), Kiểm định Độc lập có điều kiện PC (Fisher-z) và Tìm kiếm Tham lam BIC.",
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
                    f"Cùng nằm trong 95% CI ({sens_chk.get('discovered_feature_count', 0)}/{sens_chk.get('full_feature_count', 0)} biến)"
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

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                render_section_header_html(
                    "Phần II.1 — Bóc trần ảo giác BI: Naive (nhiễu) vs. Đã khử nhiễu (LinearDML / CausalForestDML)",
                    "Thanh đỏ phản ánh sai số cộng gộp sức mua tự nhiên của VIP; thanh xanh lục lam là tác động thật sau khử nhiễu trực giao.",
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
            style_plotly_fig(fig_ate, height=380, show_legend=False, margin_t=24)
            st.plotly_chart(fig_ate, width="stretch", config=PLOTLY_CONFIG)

        with col_b:
            st.markdown(
                render_section_header_html(
                    "Phần II.2 — Bằng chứng cân bằng Hiệp biến giữa 2 nhóm (Chuẩn vàng |SMD| < 0.10)",
                    "Sau khi gán trọng số nhân quả IPW/Overlap, toàn bộ đặc trưng lịch sử mua của 2 nhóm hội tụ dưới ngưỡng 0.10.",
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
            style_plotly_fig(fig_smd, height=380, margin_t=36)
            st.plotly_chart(fig_smd, width="stretch", config=PLOTLY_CONFIG)

        st.markdown(
            render_section_header_html(
                "Phần II.3 — Phân rã 3 Hiệu ứng Nhân quả: ATE (Toàn tệp) · ATT (Đã gửi mã T=1) · ATC (Bị bỏ quên T=0)",
                "Chứng minh nghịch lý chiến dịch cũ: nhóm chưa được gửi mã (ATC) có sức bật tiềm năng vượt xa nhóm khách quen đã nhận mã (ATT).",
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
                    f"Phần II.4 — Độ chồng lấn Điểm xu hướng (Overlap: {diag['n_after_trim']}/{diag['n_total']} {unit_label})",
                    "Xác suất nhận chiến dịch P(T=1|Z) của 2 nhóm chồng lấn đảm bảo giả định Positivity.",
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
                    "Phần II.5 — Bộ 5 Kiểm định Phản chứng Nhân quả (DoWhy OLS & Orthogonalized LinearDML)",
                    "Placebo tráo nhãn ngẫu nhiên, thêm biến nhiễu giả và cắt 80% mẫu trên cả OLS lẫn phần dư trực giao DML.",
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
                    f"Phần II.6 — Độ nhạy Nhiễu Ẩn ngoại sinh (Cinelli-Hazlett Partial-R² · chuẩn: {bench_feat_name})",
                    "Đo biên sai lệch tối đa nếu có cú sốc ngoại sinh chưa quan sát mạnh gấp 0.25× đến 2.0× biến lịch sử chi tiêu mạnh nhất.",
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
                    "Phần II.7 — Hiệu ứng Tự ăn thịt Khuyến mãi giữa các Nhãn hàng (Two-Way Fixed Effects)",
                    "Tách bạch Sức bật trực tiếp với mức Ăn mòn doanh số sang nhãn cùng kệ (Store FE + Week FE).",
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
                    'Chuyển thanh bên trái sang <code>Benchmark Quốc tế ($)</code> để xem kết quả Two-Way Fixed Effects trên 39,6 triệu bản ghi siêu thị.</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        if not is_sme_mode and not multi_camp_tbl.empty:
            st.markdown(
                render_section_header_html(
                    "Phần II.8 — Thực nghiệm Tổng quát hóa Đa Chiến dịch Lịch sử (Multi-Campaign Generalization: Campaign 8 · 13 · 18)",
                    "Kiểm chứng lặp lại trên 3 chiến dịch TypeA độc lập theo thời gian (Day 412 · Day 504 · Day 587) chứng minh quy luật khử nhiễu VIP và ATC > ATT nhất quán 3/3 đợt.",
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
                "Phần III — Đối chứng Chuẩn vàng Quốc tế Hillstrom RCT (64.000 khách — Đã biết đáp án thật)",
                "Thước đo đối chứng ngẫu nhiên có kiểm soát dùng chứng minh khả năng khôi phục đáp án thật của thuật toán Double Machine Learning.",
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
                    "Đo trực tiếp từ chênh lệch chi tiêu thực tế Y_hold[T=1] − Y_hold[T=0] trên tập Holdout độc lập.",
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

        if fc_avail and not fc_series_audit.empty:
            with st.expander(
                "Xem Bảng Kiểm định Tỷ lệ Báo động giả Từng Ngành hàng (One-sided Exact Binomial Test & Benjamini-Hochberg FDR)"
            ):
                _render_series_audit_dataframe(fc_series_audit)

        st.divider()
        st.markdown(
            render_section_header_html(
                "Phần IV — Kiểm toán Đạo đức Dữ liệu, Công bằng Quy tắc 4/5 & Bảo vệ Dữ liệu Cá nhân",
                "Đánh giá tỷ số Disparate Impact ≥ 0.80 giữa các phân khúc nhân khẩu học / chi nhánh và tuân thủ ẩn danh SHA-256 theo Nghị định 13/2023/NĐ-CP.",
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
            help="Bật ô Chia đều cơ hội ưu đãi (Quy tắc 4/5) ở Tab 3 để tự động cân bằng hạn ngạch sang ĐẠT (PASS).",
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
        )
        e3.metric(
            f"Số {unit_label} có tuổi/thu nhập được kiểm toán",
            f"{audit['n_audited']} / {audit['n_total']}",
        )
        e4.metric(
            "Tỷ lệ thiếu tuổi/thu nhập (Unknown)",
            f"{audit['missing_demographics_pct']:.1f}%",
        )

        for col_name, title_txt, note_txt in [
            (
                "age_desc",
                "Kiểm toán theo Độ tuổi nếu có (age_desc)",
                "Nhóm không khai báo tuổi được giữ nguyên là Unknown và không tự suy diễn.",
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
            st.markdown(
                render_section_header_html(
                    "Kiểm toán Phân bổ Khuyến mãi giữa các Chi nhánh & Nhóm hàng SME",
                    "Đảm bảo không bỏ quên chi nhánh nhỏ ngay cả khi cửa hàng không thu thập tuổi/thu nhập.",
                ),
                unsafe_allow_html=True,
            )
            branch_audit = run_fairness_audit(
                opt["selected_households"],
                protected_cols=["primary_store_cluster", "primary_department"],
                min_group_size=3,
            )
            for col_name, label in [
                ("primary_store_cluster", "Phân bổ theo Chi nhánh (primary_store_cluster)"),
                ("primary_department", "Phân bổ theo Nhóm hàng chính (primary_department)"),
            ]:
                if col_name in branch_audit["group_tables"] and not branch_audit["group_tables"][col_name].empty:
                    st.markdown(f"**{label}**")
                    st.dataframe(branch_audit["group_tables"][col_name], width="stretch", hide_index=True)

        with st.expander("Model Card & Giới hạn Giả định Nhân quả (Minh bạch Khoa học)"):
            st.markdown(
                """
                - **Giả định nhận dạng nhân quả:** Không tồn tại biến gây nhiễu ẩn lớn chưa quan sát ngoài tập biến $Z$ tiền can thiệp (`Unconfoundedness` — được kiểm định độ nhạy qua đường cong Cinelli–Hazlett), tính dương (`Positivity` kiểm soát bởi cắt tỉa Propensity Score), và không can thiệp chéo giữa các hộ (`SUTVA`).
                - **Biến can thiệp $T$:** Thiết kế theo chuẩn **Intent-to-Treat (ITT)** từ danh sách khách được gửi chiến dịch — không dùng danh sách đã bấm dùng mã để tránh thiên lệch tự chọn.
                - **Giới hạn phạm vi:** Lợi nhuận trên dữ liệu lịch sử là ước tính ngoại tuyến; luôn khuyến nghị bước chạy thử đối chứng Pilot 80/20 trong 2–4 tuần trước khi nhân rộng toàn chuỗi.
                """
            )


if __name__ == "__main__":
    main()
