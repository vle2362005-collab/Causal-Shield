"""End-to-end integration test for offline pipeline orchestrator and compact UI cache builder."""

from __future__ import annotations

from causalshield.cache_builder import load_ui_cache, run_full_pipeline


def test_end_to_end_pipeline_builds_compact_ui_cache(mini_dunnhumby_dir, mini_hillstrom_csv, tmp_path):
    cache_dir = tmp_path / "ui_cache"
    manifest_path = run_full_pipeline(
        dunnhumby_dir=mini_dunnhumby_dir,
        hillstrom_csv=mini_hillstrom_csv,
        processed_dir=tmp_path / "processed",
        cache_dir=cache_dir,
        target_campaign=18,
        n_store_clusters=2,
    )
    loaded = load_ui_cache(cache_dir)

    assert manifest_path.exists()
    assert loaded["manifest"]["total_size_mb"] < 50.0
    for key in [
        "manifest",
        "etl_summary",
        "forecast_preds",
        "forecast_metrics",
        "shap_drivers",
        "dag_spec",
        "diagnostics_summary",
        "balance_table",
        "ate_comparison",
        "household_cate",
        "refutations",
        "dr_ope_summary",
        "hillstrom_recovery",
        "hillstrom_curves",
        "hillstrom_rct_profit",
        "hillstrom_metrics",
        "sensitivity_curve",
        "cannibalization_table",
        "cannibalization_summary",
        "default_fairness_summary",
        "forecast_ablation",
        "forecast_series_audit",
        "multi_campaign_table",
        "hillstrom_ablation",
    ]:
        assert key in loaded, f"Missing expected cache key: {key}"
    assert not loaded["forecast_series_audit"].empty
    assert "bh_fdr_q_value" in loaded["forecast_series_audit"].columns
    assert len(loaded["multi_campaign_table"]) >= 2
    assert {13, 18}.issubset(set(loaded["multi_campaign_table"]["campaign_id"].astype(int)))
