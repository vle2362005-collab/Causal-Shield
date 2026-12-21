"""CausalShield 4-Tab Interactive Dashboard (reads only precomputed UI cache <50 MB)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from causalshield.cache_builder import load_ui_cache
from causalshield.config import ProjectConfig
from causalshield.fairness import run_fairness_audit
from causalshield.optimizer import optimize_promotion_budget


st.set_page_config(
    page_title="CausalShield — Trí Tuệ Nhân Quả Dữ Liệu Bán Hàng cho SME",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_cached_artifacts(cache_dir_str: str) -> dict:
    return load_ui_cache(Path(cache_dir_str))


def _resolve_cache_dir() -> Path:
    env_dir = os.environ.get("CAUSALSHIELD_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    cfg = ProjectConfig()
    return cfg.resolve_path(cfg.cache_dir)


def _render_dag_figure(dag_spec: dict) -> go.Figure:
    confounders = dag_spec.get("confounders", [])
    n_c = max(len(confounders), 1)
    fig = go.Figure()

    # Positions: confounders on top arc, treated left-bottom, outcome right-bottom
    xs_c = np.linspace(0.08, 0.92, n_c)
    pos = {}
    for x, col in zip(xs_c, confounders):
        pos[col] = (float(x), 0.85)
    pos["treated"] = (0.25, 0.20)
    pos["outcome_sales"] = (0.75, 0.20)

    # Edges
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
            arrowwidth=3 if is_causal else 1.2,
            arrowcolor="#16a34a" if is_causal else "#94a3b8",
        )

    # Nodes
    for node, (x, y) in pos.items():
        if node == "treated":
            color, label = "#2563eb", "T: Chiến dịch (ITT)"
        elif node == "outcome_sales":
            color, label = "#16a34a", "Y: Doanh số Hậu chiến dịch"
        else:
            color, label = "#f59e0b", node.replace("pre_", "Z: ")
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(size=24 if node in ("treated", "outcome_sales") else 16, color=color),
                text=[label],
                textposition="bottom center" if y < 0.5 else "top center",
                hoverinfo="text",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Đồ thị Nhân quả (Causal DAG) — Nhận dạng Back-door cho Toán tử do(T)",
        xaxis=dict(visible=False, range=[-0.05, 1.05]),
        yaxis=dict(visible=False, range=[0.0, 1.08]),
        height=340,
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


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

    etl_sum = data["etl_summary"]
    fc_metrics = data["forecast_metrics"]
    fc_preds = data["forecast_preds"]
    shap_df = data["shap_drivers"]
    hh_cate = data["household_cate"]
    ate_df = data["ate_comparison"]
    bal_df = data["balance_table"]
    ref_df = data["refutations"]
    diag = data["diagnostics_summary"]
    dr_ope = data["dr_ope_summary"]
    hill_rec = data["hillstrom_recovery"]
    hill_curves = data["hillstrom_curves"]
    hill_metrics = data["hillstrom_metrics"]

    # Sidebar status strip
    with st.sidebar:
        st.header("Trạng thái Hệ thống")
        st.metric("Tổng bản ghi thô (Big Data)", f"{etl_sum.get('total_raw_records', 0):,}")
        st.metric("Số hộ gia đình phân tích", f"{etl_sum.get('n_households', 0):,}")
        st.metric("Dung lượng UI Cache", f"{data['manifest'].get('total_size_mb', 0):.2f} MB")
        st.info(
            "Dữ liệu minh bạch 100% không PII: **Dunnhumby Complete Journey** (Cụm Cửa hàng & Chu kỳ tuần `WEEK_NO`) "
            "+ **Hillstrom RCT** (kiểm chứng khử thiên lệch)."
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1️⃣ Cảnh báo sớm Conformal",
            "2️⃣ Phòng thí nghiệm Nhân quả",
            "3️⃣ Tối ưu Khuyến mãi & What-If",
            "4️⃣ Đạo đức Dữ liệu & Minh bạch",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: CONFORMAL EARLY-WARNING & SHAP
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Cảnh báo sớm Sụt giảm Doanh số có Bảo chứng Xác suất (Conformal Early-Warning)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("LightGBM WAPE", f"{fc_metrics['lgbm_wape']*100:.1f}%", delta=f"vs Naive {fc_metrics['naive_wape']*100:.1f}%", delta_color="inverse")
        c2.metric("Độ phủ Conformal thực tế", f"{fc_metrics['empirical_coverage']*100:.1f}%", delta=f"Mục tiêu {fc_metrics['target_coverage']*100:.0f}%")
        c3.metric("Số điểm cảnh báo sụt giảm", f"{fc_metrics['n_alerts']}")
        c4.metric("Thời gian cảnh báo sớm TB", f"{fc_metrics['avg_lead_time_weeks']} tuần")

        series_pairs = (
            fc_preds.groupby(["store_cluster", "department"], as_index=False)["is_decline_alert"]
            .sum()
            .sort_values("is_decline_alert", ascending=False)
        )
        if series_pairs.empty:
            st.info("Chưa có chuỗi dữ liệu dự báo trong cửa sổ kiểm thử.")
            sel_cluster, sel_dept = "ALL", "ALL"
        else:
            pair_options = [(str(r.store_cluster), str(r.department), int(r.is_decline_alert)) for r in series_pairs.itertuples()]
            sel_pair = st.selectbox(
                "Chọn Cụm Cửa hàng × Ngành hàng để kiểm tra:",
                pair_options,
                format_func=lambda p: f"{p[0]} | {p[1]} ({p[2]} cảnh báo)",
            )
            sel_cluster, sel_dept, sel_alert_cnt = sel_pair

            if st.button(
                f"🎯 Chuyển cụm/ngành hàng ({sel_cluster} · {sel_dept}) sang Tab 3 để tối ưu giải cứu",
                key="handoff_tab1_to_tab3",
            ):
                st.session_state["tab3_cluster"] = sel_cluster
                st.session_state["tab3_dept"] = sel_dept
                st.success(f"Đã đồng bộ bộ lọc sang Tab 3: **{sel_cluster} | {sel_dept}** ({sel_alert_cnt} cảnh báo).")

            sub_fc = fc_preds[(fc_preds["store_cluster"] == sel_cluster) & (fc_preds["department"] == sel_dept)].sort_values("week_no")

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=list(sub_fc["week_no"]) + list(sub_fc["week_no"])[::-1],
                    y=list(sub_fc["upper_bound"]) + list(sub_fc["lower_bound"])[::-1],
                    fill="toself",
                    fillcolor="rgba(37, 99, 235, 0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="Dải tin cậy Conformal (1 - α)",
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
            fig_fc.update_layout(
                title=f"Dự báo & Dải Conformal: {sel_cluster} — {sel_dept} (theo tuần tương đối WEEK_NO)",
                xaxis_title="Tuần (WEEK_NO)",
                yaxis_title="Doanh số ($)",
                height=380,
            )
            st.plotly_chart(fig_fc, width="stretch")

            col_l, col_r = st.columns(2)
            with col_l:
                st.markdown("**Top yếu tố giải thích nguyên nhân chuẩn hóa theo nền (SHAP Drivers)**")
                sub_shap = shap_df[(shap_df["store_cluster"] == sel_cluster) & (shap_df["department"] == sel_dept)].head(8)
                if not sub_shap.empty:
                    fig_shap = px.bar(
                        sub_shap.sort_values("shap_value"),
                        x="shap_value",
                        y="feature",
                        orientation="h",
                        color="direction",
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
                st.dataframe(alert_tbl, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: CAUSAL LAB (3 GIFTS + REFUTATIONS + HILLSTROM RCT PROOF)
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Phòng thí nghiệm Nhân quả — 3 Món quà Causal Inference & Kiểm chứng 4 tầng")
        st.plotly_chart(_render_dag_figure(data["dag_spec"]), width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**1. So sánh Tác động Trung bình (ATE): Nhiễu (Naive) vs. Đã Khử nhiễu (DML/CausalForest)**")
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
                    marker_color=["#dc2626", "#f59e0b", "#3b82f6", "#0ea5e9", "#16a34a"][: len(ate_df)],
                )
            )
            fig_ate.update_layout(yaxis_title="Ước lượng ATE ($/hộ)", height=320)
            st.plotly_chart(fig_ate, width="stretch")

        with col_b:
            st.markdown("**2. Cân bằng Biến gây nhiễu (Covariate Balance SMD < 0.10)**")
            fig_smd = go.Figure()
            fig_smd.add_trace(go.Scatter(x=bal_df["smd_before"], y=bal_df["feature"], mode="markers", name="Trước khử nhiễu", marker=dict(color="#dc2626", size=10)))
            fig_smd.add_trace(go.Scatter(x=bal_df["smd_after"], y=bal_df["feature"], mode="markers", name="Sau khử nhiễu IPW", marker=dict(color="#16a34a", size=10)))
            fig_smd.add_vline(x=0.10, line_dash="dash", line_color="#64748b", annotation_text="Ngưỡng cân bằng 0.10")
            fig_smd.update_layout(xaxis_title="Standardized Mean Difference (SMD)", height=320)
            st.plotly_chart(fig_smd, width="stretch")

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown(f"**3. Độ chồng lấn Propensity Score (Overlap: {diag['n_after_trim']}/{diag['n_total']} hộ đạt chuẩn)**")
            fig_ov = go.Figure()
            fig_ov.add_trace(go.Histogram(x=diag["propensity_treated"], name="Nhận chiến dịch (T=1)", opacity=0.6, marker_color="#2563eb"))
            fig_ov.add_trace(go.Histogram(x=diag["propensity_control"], name="Đối chứng (T=0)", opacity=0.6, marker_color="#94a3b8"))
            fig_ov.update_layout(barmode="overlay", xaxis_title="Điểm xu hướng P(T=1|Z)", height=290)
            st.plotly_chart(fig_ov, width="stretch")

        with col_d:
            st.markdown("**4. Bộ 3 Kiểm định Phản chứng (DoWhy Refutation Suite)**")
            st.dataframe(ref_df, width="stretch", hide_index=True)
            st.markdown("**Doubly Robust Off-Policy Evaluation (Dunnhumby):**")
            st.json(dr_ope)

        st.divider()
        st.markdown("### Kiểm chứng Khôi phục Đáp án Thật trên Hillstrom RCT (Cố ý gây thiên lệch chọn mẫu)")
        hc1, hc2 = st.columns(2)
        with hc1:
            st.dataframe(hill_rec, width="stretch", hide_index=True)
            st.caption(
                f"Đáp án thật trên tập đối chứng ngẫu nhiên Hillstrom RCT (`n = {hill_metrics['n_rct_holdout']:,}`): "
                f"**ATE = ${hill_metrics['ground_truth_ate']:.2f}** | Qini CausalShield = **{hill_metrics['qini_causal']:.1f}** "
                f"vs RFM = **{hill_metrics['qini_rfm']:.1f}**."
            )
        with hc2:
            fig_hill = px.line(
                hill_curves,
                x="pct_targeted",
                y="cum_incremental_value",
                color="strategy",
                title="Đường cong Qini trên Tập RCT Độc lập (Hillstrom Holdout)",
                labels={"pct_targeted": "% Khách hàng mục tiêu", "cum_incremental_value": "Doanh số tăng thêm tích lũy ($)"},
            )
            fig_hill.update_layout(height=320)
            st.plotly_chart(fig_hill, width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: FILTER-COUPLED WHAT-IF PROFIT OPTIMIZER
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Đầu tư Đúng Khách & Giả lập Lợi nhuận What-If (Filter-Coupled từ Tab 1)")
        clusters = ["ALL"] + sorted(hh_cate["primary_store_cluster"].astype(str).unique().tolist())
        depts = ["ALL"] + sorted(hh_cate["primary_department"].astype(str).unique().tolist())
        if "tab3_cluster" not in st.session_state or st.session_state["tab3_cluster"] not in clusters:
            st.session_state["tab3_cluster"] = "ALL"
        if "tab3_dept" not in st.session_state or st.session_state["tab3_dept"] not in depts:
            st.session_state["tab3_dept"] = "ALL"

        f1, f2, f3, f4, f5 = st.columns(5)
        f_cluster = f1.selectbox("Lọc Cụm Cửa hàng (từ Tab 1)", clusters, key="tab3_cluster")
        f_dept = f2.selectbox("Lọc Ngành hàng", depts, key="tab3_dept")
        campaign_cost = f3.slider("Chi phí voucher/hộ ($)", min_value=1.0, max_value=25.0, value=5.0, step=1.0)
        margin_rate = f4.slider("Biên lãi gộp (%)", min_value=10, max_value=60, value=30, step=5) / 100.0

        cohort_mask = pd.Series(True, index=hh_cate.index)
        if f_cluster != "ALL":
            cohort_mask &= hh_cate["primary_store_cluster"] == f_cluster
        if f_dept != "ALL":
            cohort_mask &= hh_cate["primary_department"] == f_dept
        cohort_size = int(cohort_mask.sum())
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
        m1.metric("Lãi ròng CausalShield", f"${comp.loc['CausalShield', 'net_incremental_profit']:,.2f}", delta=f"ROI {comp.loc['CausalShield', 'roi_pct']:.1f}%")
        m2.metric("Lãi ròng BI / RFM", f"${comp.loc['RFM', 'net_incremental_profit']:,.2f}")
        m3.metric("Chênh lệch vượt RFM", f"${comp.loc['CausalShield', 'savings_vs_rfm']:+,.2f}")
        m4.metric("Hộ được chọn / Tập lọc", f"{int(comp.loc['CausalShield', 'n_targeted'])} / {opt['n_cohort']}")

        p1, p2 = st.columns(2)
        with p1:
            if not opt["curve"].empty:
                fig_curve = px.line(
                    opt["curve"],
                    x="pct_targeted",
                    y="net_incremental_profit",
                    color="strategy",
                    title="Lợi nhuận Tăng thêm Ròng theo Tỷ lệ Khách hàng Nhận Voucher",
                    labels={"pct_targeted": "% Khách hàng phát voucher", "net_incremental_profit": "Lợi nhuận tăng thêm ròng ($)"},
                )
                fig_curve.add_hline(y=0, line_dash="dot", line_color="#64748b")
                fig_curve.update_layout(height=340)
                st.plotly_chart(fig_curve, width="stretch")
        with p2:
            seg_counts = opt["selected_households"]["uplift_segment"].value_counts().reset_index()
            seg_counts.columns = ["Nhóm hành vi nhân quả", "Số hộ"]
            fig_seg = px.bar(
                seg_counts,
                x="Nhóm hành vi nhân quả",
                y="Số hộ",
                color="Nhóm hành vi nhân quả",
                title="Phân bố 4 Nhóm Phản ứng Nhân quả trong Tập Lọc",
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
            "WARN": "CẢNH BÁO (WARN)",
            "INSUFFICIENT_DATA": "KHÔNG ĐỦ DỮ LIỆU",
        }.get(audit["overall_status"], audit["overall_status"])
        e1.metric("Trạng thái Công bằng (Quy tắc 4/5 ≥ 0.80)", status_label)
        e2.metric("Số hộ có nhân khẩu học được kiểm toán", f"{audit['n_audited']} / {audit['n_total']}")
        e3.metric("Tỷ lệ thiếu nhân khẩu học (Minh bạch)", f"{audit['missing_demographics_pct']:.1f}%")

        st.info(
            "**Minh bạch dữ liệu (Data Disclosure):** Bộ dữ liệu *Dunnhumby Complete Journey* hoàn toàn ẩn danh "
            "(không chứa tên, SĐT, địa chỉ hay PII). Bảng `hh_demographic` thực tế chỉ phủ khoảng 32% tổng số hộ gia đình "
            "(~801/2.500 hộ). Do đó mô hình CATE chạy trên toàn bộ hộ (mã hóa nhóm thiếu là `Unknown` để giữ cỡ mẫu), "
            "còn Kiểm toán Công bằng chạy riêng trên phân tập có nhân khẩu học đầy đủ và gắn cờ `INSUFFICIENT_DATA` với các nhóm nhỏ (< 5 hộ)."
        )

        for col_name, label in [("age_desc", "Kiểm toán theo Nhóm Tuổi (`age_desc`)"), ("income_desc", "Kiểm toán theo Nhóm Thu nhập (`income_desc`)")]:
            if col_name in audit["group_tables"]:
                st.markdown(f"**{label}**")
                st.dataframe(audit["group_tables"][col_name], width="stretch", hide_index=True)

        with st.expander("Model Card & Giới hạn Giả định Nhân quả (Minh bạch Khoa học)"):
            st.markdown(
                """
                - **Giả định nhận dạng nhân quả:** Không tồn tại biến gây nhiễu ẩn lớn chưa quan sát được ngoài tập biến $Z$ tiền can thiệp (`Unconfoundedness`), tính dương (`Positivity` kiểm soát bởi cắt tỉa Propensity Score), và không can thiệp chéo giữa các hộ (`SUTVA`).
                - **Biến can thiệp $T$:** Thiết kế theo chuẩn **Intent-to-Treat (ITT)** từ `campaign_table` — không dùng `coupon_redempt` để tránh thiên lệch tự chọn.
                - **Giới hạn phạm vi:** Không thay thế hệ thống POS/BI; không dự báo được các cú sốc ngoại sinh đột ngột nằm ngoài cơ sở dữ liệu (ví dụ đối thủ xả kho đột xuất hoặc khủng hoảng truyền thông).
                """
            )


if __name__ == "__main__":
    main()
