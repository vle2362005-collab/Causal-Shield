"""Tests for Layer 2: LightGBM forecasting, Split Conformal early-warning, and SHAP drivers."""

from __future__ import annotations

from causalshield.forecasting import run_conformal_early_warning


def test_conformal_flags_sudden_drop_and_preserves_coverage(synthetic_weekly_panel):
    res = run_conformal_early_warning(synthetic_weekly_panel, alpha=0.10, test_weeks=8, cal_weeks=10)
    preds = res["predictions"]
    dropped = preds[(preds["store_cluster"] == "CLUSTER_1") & (preds["department"] == "GROCERY")].tail(4)
    stable = preds[~((preds["store_cluster"] == "CLUSTER_1") & (preds["department"] == "GROCERY"))]

    assert dropped["is_decline_alert"].sum() >= 3
    stable_cov = ((stable["actual_sales"] >= stable["lower_bound"]) & (stable["actual_sales"] <= stable["upper_bound"])).mean()
    assert 0.70 <= stable_cov <= 1.0
    assert res["metrics"]["lgbm_wape"] < res["metrics"]["naive_wape"]
    assert res["metrics"]["n_alerts"] >= 3


def test_shap_drivers_returned_for_alerted_series(synthetic_weekly_panel):
    res = run_conformal_early_warning(synthetic_weekly_panel, alpha=0.10, test_weeks=8, cal_weeks=10)
    drivers = res["shap_drivers"]
    assert not drivers.empty
    assert {"store_cluster", "department", "feature", "shap_value", "direction"}.issubset(drivers.columns)
    assert any((drivers["store_cluster"] == "CLUSTER_1") & (drivers["department"] == "GROCERY"))
