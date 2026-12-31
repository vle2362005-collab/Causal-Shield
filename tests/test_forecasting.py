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


def test_forecasting_returns_three_method_conformal_ablation_table(synthetic_weekly_panel):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(2027)
    # Add a high-volatility series alongside low-volatility series so Global Conformal suffers uneven series coverage
    high_vol = []
    for w in range(1, 61):
        woy = ((w - 1) % 52) + 1
        high_vol.append(
            {
                "week_no": w,
                "week_of_year": woy,
                "store_cluster": "CLUSTER_1",
                "department": "FLORAL_VOLATILE",
                "sales_value": max(20.0, float(350.0 + rng.normal(0.0, 115.0))),
                "quantity": 30,
                "active_households": 15,
                "display_rate": 0.2,
                "mailer_rate": 0.1,
            }
        )
    panel = pd.concat([synthetic_weekly_panel, pd.DataFrame(high_vol)], ignore_index=True)
    res = run_conformal_early_warning(panel, alpha=0.10, test_weeks=10, cal_weeks=12)

    assert "ablation_table" in res
    abl = res["ablation_table"]
    assert {
        "method",
        "false_alarm_rate",
        "empirical_coverage",
        "series_coverage_std",
        "mean_relative_width",
        "n_alerts",
    }.issubset(abl.columns)
    methods = set(abl["method"])
    assert {"Hard BI Threshold (-20%)", "Global Split Conformal", "Locally-Adaptive Weighted Conformal"}.issubset(methods)
    abl_idx = abl.set_index("method")
    # Global Conformal bloats width due to FLORAL_VOLATILE (missing real GROCERY crash alerts or inflating width),
    # whereas Locally-Adaptive Weighted Conformal maintains sharper relative width AND detects the GROCERY crash!
    assert abl_idx.loc["Locally-Adaptive Weighted Conformal", "mean_relative_width"] < (
        abl_idx.loc["Global Split Conformal", "mean_relative_width"]
    )
    assert abl_idx.loc["Locally-Adaptive Weighted Conformal", "n_alerts"] >= 3


def test_forecasting_outputs_per_series_binomial_bh_fdr_audit_table(synthetic_weekly_panel):
    import numpy as np
    import pandas as pd
    from causalshield.forecasting import _benjamini_hochberg_fdr

    # Direct check that unsorted p-values preserve exact BH-FDR step-up q-values regardless of input order
    q_direct = _benjamini_hochberg_fdr(np.array([1.0, 0.0022, 0.45, 1.0, 0.12]))
    assert np.isclose(q_direct[1], 0.0022 * 5.0, atol=1e-6)
    assert (q_direct >= np.array([1.0, 0.0022, 0.45, 1.0, 0.12])).all()

    # Build a 16-series multi-department retail panel (matching real retail department breadth)
    rng = np.random.default_rng(101)
    extra_rows = []
    for idx_d in range(12):
        dept_name = f"STATIONARY_DEPT_{idx_d + 1}"
        for w in range(1, 61):
            woy = ((w - 1) % 52) + 1
            seasonal = 1.0 + 0.12 * np.sin(2.0 * np.pi * woy / 52.0)
            extra_rows.append(
                {
                    "week_no": w,
                    "week_of_year": woy,
                    "store_cluster": "CLUSTER_1",
                    "department": dept_name,
                    "sales_value": float(700.0 * seasonal + rng.normal(0.0, 18.0)),
                    "quantity": 120,
                    "active_households": 30,
                    "display_rate": 0.2,
                    "mailer_rate": 0.1,
                }
            )
    df = pd.concat([synthetic_weekly_panel, pd.DataFrame(extra_rows)], ignore_index=True)

    # Inject a genuine -52% structural demand collapse during the second half of calibration (weeks 48..52) on CLUSTER_2 / GROCERY
    cal_drop_mask = (
        (df["store_cluster"] == "CLUSTER_2")
        & (df["department"] == "GROCERY")
        & (df["week_no"] >= 48)
        & (df["week_no"] <= 52)
    )
    df.loc[cal_drop_mask, "sales_value"] = df.loc[cal_drop_mask, "sales_value"] * 0.48

    res = run_conformal_early_warning(df, alpha=0.10, test_weeks=8, cal_weeks=10)
    assert "series_audit_table" in res
    audit = res["series_audit_table"]
    required_cols = {
        "store_cluster",
        "department",
        "n_cal_weeks",
        "n_cal_alerts",
        "cal_false_alarm_rate",
        "binom_p_value",
        "bh_fdr_q_value",
        "structural_shift_pct",
        "n_test_alerts",
        "audit_verdict",
    }
    assert required_cols.issubset(audit.columns)
    assert len(audit) == 16
    assert ((audit["binom_p_value"] >= 0.0) & (audit["binom_p_value"] <= 1.0)).all()
    assert ((audit["bh_fdr_q_value"] >= 0.0) & (audit["bh_fdr_q_value"] <= 1.0)).all()
    assert (audit["bh_fdr_q_value"] + 1e-9 >= audit["binom_p_value"]).all()

    c2_groc = audit[(audit["store_cluster"] == "CLUSTER_2") & (audit["department"] == "GROCERY")].iloc[0]
    assert float(c2_groc["structural_shift_pct"]) < -20.0
    assert int(c2_groc["n_cal_alerts"]) >= 4
    assert float(c2_groc["bh_fdr_q_value"]) < 0.05
    assert "Sụt giảm cấu trúc thật" in str(c2_groc["audit_verdict"])

    c1_drug = audit[(audit["store_cluster"] == "CLUSTER_1") & (audit["department"] == "DRUG GM")].iloc[0]
    assert float(c1_drug["cal_false_alarm_rate"]) <= 0.05 or float(c1_drug["bh_fdr_q_value"]) >= 0.05


