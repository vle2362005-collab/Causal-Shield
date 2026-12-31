"""Smoke tests for the 4-tab Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

from causalshield.cache_builder import run_full_pipeline

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_streamlit_renders_gracefully_when_cache_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(tmp_path / "missing_cache"))
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

    assert not at.exception
    assert any("run_pipeline.py" in w.value for w in at.warning)


def test_streamlit_renders_four_tabs_with_valid_cache(mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not at.exception
    assert len(at.tabs) == 4
    tab_labels = [t.label for t in at.tabs]
    assert "Bắt đầu & Tóm tắt Tuần" in tab_labels[0]
    assert "Theo dõi Sụt giảm" in tab_labels[1]
    assert "Tặng Mã & Thử nghiệm 80/20" in tab_labels[2]
    assert "Kiểm chứng Khoa học (BGK)" in tab_labels[3]


def test_streamlit_src_path_guard_and_tab1_to_tab3_filter_handoff(mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch):
    app_src = APP_PATH.read_text(encoding="utf-8")
    assert "sys.path" in app_src

    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    # Click the Tab 1 -> Tab 3 handoff button and confirm Tab 3 selectboxes receive the selected cluster/dept
    handoff_buttons = [b for b in at.button if "Tab 3" in b.label]
    assert len(handoff_buttons) == 1
    at = handoff_buttons[0].click().run()
    assert not at.exception
    assert at.session_state["tab3_cluster"] != "ALL"
    assert at.session_state["tab3_dept"] != "ALL"


def test_streamlit_tab5_sme_one_click_demo_runs_cleanly(mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at.exception
    sme_btn = [b for b in at.button if b.key == "btn_sme_demo"]
    assert len(sme_btn) == 1
    at = sme_btn[0].click().run(timeout=45)
    assert not at.exception
    assert any("Nhóm Đối chứng tự nhiên" in s.value for s in at.success)


def test_streamlit_hot_reload_evicts_stale_causalshield_modules_in_sys_modules(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    """Reproduce Streamlit Cloud hot-reload bug where sys.modules cached an older causal_core without breakeven_lift."""
    import importlib
    import inspect
    import sys
    import types
    import causalshield
    import causalshield.causal_core as real_cc

    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))

    # Simulate Streamlit Cloud worker RAM: old causal_core (no breakeven_lift) + poisoned sme_adapter bound to it
    stale_cc = types.ModuleType("causalshield.causal_core")

    def legacy_run_causal_analysis(hh_df, propensity_bounds=(0.05, 0.95), random_state=42):
        return real_cc.run_causal_analysis(hh_df, propensity_bounds=propensity_bounds, random_state=random_state)

    stale_cc.run_causal_analysis = legacy_run_causal_analysis
    monkeypatch.setitem(sys.modules, "causalshield.causal_core", stale_cc)
    monkeypatch.delattr(causalshield, "_CAUSALSHIELD_DISK_SIG", raising=False)
    monkeypatch.delitem(sys.modules, "causalshield.sme_adapter", raising=False)
    importlib.import_module("causalshield.sme_adapter")
    assert "breakeven_lift" not in inspect.signature(sys.modules["causalshield.sme_adapter"].run_causal_analysis).parameters

    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at.exception
    sme_btn = [b for b in at.button if b.key == "btn_sme_demo"]
    at = sme_btn[0].click().run(timeout=45)

    assert not at.exception
    assert any("Nhóm Đối chứng tự nhiên" in s.value for s in at.success)
    reloaded_sig = inspect.signature(sys.modules["causalshield.causal_core"].run_causal_analysis)
    assert "breakeven_lift" in reloaded_sig.parameters


def test_streamlit_removes_sidebar_promo_note_and_shows_direct_vietnamese_field_annotations(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not at.exception
    assert len(at.sidebar.info) == 0

    rendered_texts = "\n".join(
        [m.value for m in at.markdown]
        + [i.value for i in at.info]
        + [c.value for c in at.caption]
    )
    required_phrases = [
        "Mã khách hàng ẩn danh",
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
        "history",
        "recency",
        "channel",
        "zip_code",
        "spend",
    ]
    for phrase in required_phrases:
        assert phrase in rendered_texts, f"Missing expected UI annotation: {phrase}"


def test_streamlit_tab5_syncs_sme_data_across_all_tabs_with_sidebar_source_toggle(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at.exception
    assert at.session_state["active_data_source"] == "benchmark"

    # Clicking demo in Tab 5 automatically switches the global data source to SME (VND) across Tabs 1-5
    sme_btn = [b for b in at.button if b.key == "btn_sme_demo"]
    at = sme_btn[0].click().run(timeout=60)
    assert not at.exception
    assert at.session_state["active_data_source"] == "sme"

    sme_cluster_boxes = [sb for sb in at.selectbox if sb.key == "tab3_cluster_sme"]
    assert len(sme_cluster_boxes) == 1
    assert "CN_Quan1" in sme_cluster_boxes[0].options
    assert "CN_Quan7" in sme_cluster_boxes[0].options

    # Toggle sidebar radio back to international benchmark mode cleanly
    radios = [r for r in at.sidebar.radio if r.key == "active_data_source"]
    assert len(radios) == 1
    at = radios[0].set_value("benchmark").run(timeout=45)
    assert not at.exception
    assert at.session_state["active_data_source"] == "benchmark"


def test_streamlit_minimalist_light_redesign_has_zero_info_boxes_and_executive_strip(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()

    assert not at.exception
    assert len(at.info) == 0, "All blue st.info callout boxes must be removed in favor of inline annotations"
    assert len(at.tabs) == 4
    for tab in at.tabs:
        assert "1️⃣" not in tab.label
        assert "🏢" not in tab.label

    all_md = "\n".join(m.value for m in at.markdown)
    assert "cs-exec-strip" in all_md
    assert "cs-action-board" in all_md

    # Switch to SME mode and confirm zero st.info boxes and VND executive strip
    sme_btn = [b for b in at.button if b.key == "btn_sme_demo"]
    at = sme_btn[0].click().run(timeout=60)
    assert not at.exception
    assert len(at.info) == 0
    all_md_sme = "\n".join(m.value for m in at.markdown)
    assert "cs-exec-strip" in all_md_sme
    assert "đ" in all_md_sme


def test_streamlit_tab2_renders_causal_discovery_toggle_and_roles(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()

    assert not at.exception
    assert len(at.info) == 0

    dag_radios = [r for r in at.radio if r.key == "dag_view_mode"]
    assert len(dag_radios) == 1
    assert at.session_state["dag_view_mode"] == "discovered"

    all_md = "\n".join(m.value for m in at.markdown)
    assert "cs-disc-strip" in all_md
    assert "LiNGAM" in all_md

    # Toggle to Conservative Full Back-door DAG and verify clean render
    at = dag_radios[0].set_value("full").run(timeout=45)
    assert not at.exception
    assert at.session_state["dag_view_mode"] == "full"

    # Switch back to discovered and activate SME mode to confirm live SME Causal Discovery works cleanly
    dag_radios = [r for r in at.radio if r.key == "dag_view_mode"]
    at = dag_radios[0].set_value("discovered").run(timeout=45)
    sme_btn = [b for b in at.button if b.key == "btn_sme_demo"]
    at = sme_btn[0].click().run(timeout=60)
    assert not at.exception
    assert len(at.info) == 0


def test_streamlit_handles_stale_st_cache_data_missing_discovery_keys(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    """Reproduce Streamlit Cloud hot-reload bug where @st.cache_data served pre-git-pull cache after files updated on disk."""
    import json
    import time

    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))

    # Run 1: Prime Streamlit's @st.cache_data in-memory store
    etl_path = cache_dir / "etl_summary.json"
    etl_obj = json.loads(etl_path.read_text(encoding="utf-8"))
    etl_obj["total_raw_records"] = 11111
    etl_path.write_text(json.dumps(etl_obj), encoding="utf-8")

    at1 = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at1.exception
    assert any("11,111" in m.value for m in at1.sidebar.metric)

    # Simulate `git pull` on Streamlit Cloud updating artifacts/ui_cache/ files & manifest.json on disk in same process
    time.sleep(0.02)
    etl_obj["total_raw_records"] = 99999
    etl_path.write_text(json.dumps(etl_obj), encoding="utf-8")
    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")

    at2 = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at2.exception
    assert any("99,999" in m.value for m in at2.sidebar.metric), "@st.cache_data must invalidate when manifest.json mtime changes on disk"


def test_streamlit_renders_att_atc_breakdown_and_individual_potential_outcomes_inspector(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()

    assert not at.exception
    assert len(at.info) == 0
    all_md = "\n".join(m.value for m in at.markdown)
    assert "cs-effects-strip" in all_md
    assert "ATT" in all_md and "ATC" in all_md
    assert "cs-po-card" in all_md
    assert "Kịch bản 1" in all_md and "Kịch bản 2" in all_md

    # Switch to SME VND mode and confirm both ATE/ATT/ATC and Potential Outcomes Inspector render cleanly
    sme_btn = [b for b in at.button if b.key == "btn_sme_demo"]
    at = sme_btn[0].click().run(timeout=60)
    assert not at.exception
    assert len(at.info) == 0
    all_md_sme = "\n".join(m.value for m in at.markdown)
    assert "cs-effects-strip" in all_md_sme
    assert "cs-po-card" in all_md_sme


def test_streamlit_renders_phase1_phase2_controls_fairness_rebalance_and_brief_export(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()

    assert not at.exception
    assert len(at.info) == 0

    all_md = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])
    assert "Cinelli" in all_md
    assert "Two-Way Fixed Effects" in all_md
    assert "Synthetic Benchmark" in all_md

    # Toggle Tab 3 risk_mode to conservative LCB and enforce_fairness ON
    risk_widgets = [r for r in at.radio if r.key == "tab3_risk_mode"] + [s for s in at.selectbox if s.key == "tab3_risk_mode"]
    assert len(risk_widgets) == 1
    at = risk_widgets[0].set_value("conservative").run(timeout=45)
    assert not at.exception
    assert len(at.info) == 0

    fair_cbs = [cb for cb in at.checkbox if cb.key == "tab3_enforce_fairness"]
    assert len(fair_cbs) == 1
    at = fair_cbs[0].set_value(True).run(timeout=45)
    assert not at.exception
    assert len(at.info) == 0

    all_md_after = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])
    assert "Price of Fairness" in all_md_after or "Chi phí đánh đổi công bằng" in all_md_after


def test_streamlit_pilot_20pct_holdout_button_works_in_tab3_and_tab5(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at.exception

    # 1. Click "Tách sẵn 20% Nhóm Đối chứng Pilot" in Tab 3 (Benchmark USD mode)
    t3_btns = [b for b in at.button if b.key == "btn_pilot_split_tab3"]
    assert len(t3_btns) == 1
    assert "Tách sẵn 20% Nhóm Đối chứng Pilot" in t3_btns[0].label
    at = t3_btns[0].click().run(timeout=45)
    assert not at.exception
    assert len(at.info) == 0
    md_t3 = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])
    assert "Nhóm A" in md_t3 and "Nhóm B" in md_t3 and "SMD" in md_t3

    # 2. Activate SME VND mode and verify Pilot 80/20 + Closed-Loop Realized ROI simulation works cleanly
    sme_btn = [b for b in at.button if b.key == "btn_sme_demo"]
    at = sme_btn[0].click().run(timeout=60)
    assert not at.exception

    sim_btns = [b for b in at.button if b.key == "btn_sim_post_pilot"]
    assert len(sim_btns) == 1
    at = sim_btns[0].click().run(timeout=45)
    assert not at.exception
    assert len(at.info) == 0
    md_pilot = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])
    assert "cs-pilot-verdict" in md_pilot
    assert "80%" in md_pilot and "20%" in md_pilot and "SMD" in md_pilot


def test_streamlit_renders_tier1_forecast_ablation_multi_campaign_and_hillstrom_ablation(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()

    assert not at.exception
    assert len(at.info) == 0

    rendered = "\n".join(
        [m.value for m in at.markdown]
        + [c.value for c in at.caption]
        + [e.label for e in at.expander]
        + [j.value for j in at.json]
    )
    assert "Ablation 3 Phương pháp Cảnh báo sớm" in rendered
    assert "Benjamini" in rendered
    assert "Multi-Campaign Generalization" in rendered
    assert "Ablation 5 Mô hình Nhân quả" in rendered
    assert "ato_overlap_ate" in rendered
    assert "Sure Things — Ŷ₀ cao" in rendered
    assert "Gửi mã cho nhóm này có thêm lợi nhuận không?" in rendered
    assert "ước tính ngoại tuyến trước chiến dịch" in rendered


def test_streamlit_tab1_cafe_vn_preset_loads_real_31900_pos_orders(
    mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path, monkeypatch
):
    cache_dir = tmp_path / "ui_cache"
    run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    monkeypatch.setenv("CAUSALSHIELD_CACHE_DIR", str(cache_dir))
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at.exception
    assert at.session_state["active_data_source"] == "benchmark"

    cafe_btns = [b for b in at.button if b.key == "btn_cafe_vn_demo"]
    assert len(cafe_btns) == 1
    at = cafe_btns[0].click().run(timeout=60)
    assert not at.exception
    assert len(at.info) == 0
    assert at.session_state["active_data_source"] == "sme"
    assert any("31,900" in m.value for m in at.sidebar.metric)

    # Switching from Cafe VN (65% margin) to SME Retail (35% margin) must sync Tab 3 sliders cleanly to +4,301,218 đ
    sme_btns = [b for b in at.button if b.key == "btn_sme_demo"]
    at = sme_btns[0].click().run(timeout=60)
    assert not at.exception
    profit_metrics = [m.value for m in at.metric if m.label == "Lợi nhuận tăng thêm (Ước tính)"]
    assert profit_metrics == ["+4,301,218 đ"]













