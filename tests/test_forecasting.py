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


def test_forecasting_fills_zero_weeks_and_normalizes_shap_away_from_raw_scale(synthetic_weekly_panel):
    # Remove week 59 from CLUSTER_2/DRUG GM to simulate a zero-sales week missing from transaction aggregates
    df = synthetic_weekly_panel[
        ~((synthetic_weekly_panel["store_cluster"] == "CLUSTER_2") & (synthetic_weekly_panel["department"] == "DRUG GM") & (synthetic_weekly_panel["week_no"] == 59))
    ].copy()
    res = run_conformal_early_warning(df, alpha=0.10, test_weeks=8, cal_weeks=10)
    preds = res["predictions"]
    filled_row = preds[
        (preds["store_cluster"] == "CLUSTER_2") & (preds["department"] == "DRUG GM") & (preds["week_no"] == 59)
    ]
    assert len(filled_row) == 1
    assert float(filled_row["actual_sales"].iloc[0]) == 0.0
    assert bool(filled_row["is_decline_alert"].iloc[0]) is True
    # Normalized-ratio model must not rely on raw series_train_mean as a SHAP feature
    assert "series_train_mean" not in set(res["shap_drivers"]["feature"])
    assert "cal_miscoverage_rate" in res["metrics"]


def test_forecasting_locally_adaptive_conformal_isolates_noisy_small_series(synthetic_weekly_panel):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(999)
    # Add 2 tiny erratic niche series (>10% of calibration points spiking 4-5x) mimicking CHEF SHOPPE / RX
    noisy_rows = []
    for niche in ["NICHE_ERRATIC_A", "NICHE_ERRATIC_B"]:
        for w in range(1, 61):
            woy = ((w - 1) % 52) + 1
            spike = 95.0 if (w % 3 == 0) else 2.0
            noisy_rows.append(
                {
                    "week_no": w,
                    "week_of_year": woy,
                    "store_cluster": "CLUSTER_2",
                    "department": niche,
                    "sales_value": float(spike + rng.uniform(0.0, 3.0)),
                    "quantity": 2,
                    "active_households": 1,
                    "display_rate": 0.0,
                    "mailer_rate": 0.0,
                }
            )
    panel = pd.concat([synthetic_weekly_panel, pd.DataFrame(noisy_rows)], ignore_index=True)
    res = run_conformal_early_warning(panel, alpha=0.10, test_weeks=8, cal_weeks=10)
    preds = res["predictions"]
    grocery = preds[(preds["store_cluster"] == "CLUSTER_1") & (preds["department"] == "GROCERY")].tail(4)
    assert (grocery["lower_bound"] > 450.0).all()
    assert grocery["is_decline_alert"].sum() >= 3
