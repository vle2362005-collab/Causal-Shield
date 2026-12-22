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
    assert len(at.tabs) == 5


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
