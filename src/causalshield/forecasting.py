"""Layer 2: Chronological LightGBM forecasting, Split Conformal early-warning, and SHAP drivers."""

from __future__ import annotations

from typing import Any
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap


FEATURE_COLS: list[str] = [
    "lag_4",
    "rolling_mean_8",
    "rolling_std_8",
    "series_train_mean",
    "week_sin",
    "week_cos",
    "display_rate",
    "mailer_rate",
    "cluster_code",
    "dept_code",
]


def _wape(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(actual)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(np.abs(actual - pred)) / denom)


def _smape(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = np.abs(actual) + np.abs(pred)
    mask = denom > 1e-12
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(actual[mask] - pred[mask]) / denom[mask]))


def run_conformal_early_warning(
    weekly_df: pd.DataFrame,
    alpha: float = 0.10,
    test_weeks: int = 12,
    cal_weeks: int = 12,
    min_series_weeks: int = 10,
    max_series: int = 40,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train chronological LightGBM forecaster with Split Conformal intervals and SHAP root-cause drivers.

    All lag/rolling features use strictly past observations (`shift >= 1`) and `series_train_mean`
    is computed strictly on the training window to prevent any temporal leakage.
    """
    df = weekly_df.copy()
    df = df.sort_values(["store_cluster", "department", "week_no"]).reset_index(drop=True)

    # Filter to series with enough history and keep top-revenue series if dataset has many tiny departments
    series_stats = (
        df.groupby(["store_cluster", "department"], as_index=False)
        .agg(n_weeks=("week_no", "nunique"), total_sales=("sales_value", "sum"))
    )
    valid_series = series_stats[series_stats["n_weeks"] >= min_series_weeks].sort_values("total_sales", ascending=False)
    if len(valid_series) > max_series:
        valid_series = valid_series.head(max_series)
    if valid_series.empty:
        valid_series = series_stats.sort_values("total_sales", ascending=False).head(max_series)

    df = df.merge(valid_series[["store_cluster", "department"]], on=["store_cluster", "department"], how="inner")

    unique_weeks = np.sort(df["week_no"].unique())
    n_weeks = len(unique_weeks)
    if n_weeks < 8:
        raise ValueError(f"Need at least 8 unique weeks for temporal train/cal/test split, got {n_weeks}")

    # Adapt split lengths cleanly when panel is shorter (e.g., miniature test fixtures)
    eff_test = min(test_weeks, max(2, n_weeks // 5))
    eff_cal = min(cal_weeks, max(2, n_weeks // 5))
    train_end_week = int(unique_weeks[-(eff_test + eff_cal) - 1])
    cal_end_week = int(unique_weeks[-eff_test - 1])

    # Strictly causal features per (store_cluster, department)
    grp = df.groupby(["store_cluster", "department"], sort=False)["sales_value"]
    df["lag_1"] = grp.shift(1)
    df["lag_4"] = grp.shift(4).fillna(df["lag_1"])
    df["rolling_mean_8"] = grp.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    df["rolling_std_8"] = grp.transform(lambda s: s.shift(1).rolling(8, min_periods=2).std()).fillna(0.0)
    df["naive_sales"] = df["lag_4"].fillna(df["lag_1"])

    df["week_sin"] = np.sin(2.0 * np.pi * df["week_of_year"] / 52.0)
    df["week_cos"] = np.cos(2.0 * np.pi * df["week_of_year"] / 52.0)

    # Compute series scale strictly on train window (zero leakage)
    train_scale = (
        df[df["week_no"] <= train_end_week]
        .groupby(["store_cluster", "department"], as_index=False)["sales_value"]
        .mean()
        .rename(columns={"sales_value": "series_train_mean"})
    )
    global_train_mean = float(df.loc[df["week_no"] <= train_end_week, "sales_value"].mean())
    df = df.merge(train_scale, on=["store_cluster", "department"], how="left")
    df["series_train_mean"] = df["series_train_mean"].fillna(global_train_mean).clip(lower=1.0)

    # Encode store_cluster and department deterministically
    cluster_cats = sorted(df["store_cluster"].astype(str).unique())
    dept_cats = sorted(df["department"].astype(str).unique())
    cluster_map = {c: i for i, c in enumerate(cluster_cats)}
    dept_map = {d: i for i, d in enumerate(dept_cats)}
    df["cluster_code"] = df["store_cluster"].astype(str).map(cluster_map).astype(int)
    df["dept_code"] = df["department"].astype(str).map(dept_map).astype(int)

    # Drop leading rows without lag_1
    model_df = df.dropna(subset=["lag_1", "lag_4", "rolling_mean_8"]).copy()

    train_df = model_df[model_df["week_no"] <= train_end_week]
    cal_df = model_df[(model_df["week_no"] > train_end_week) & (model_df["week_no"] <= cal_end_week)]
    test_df = model_df[model_df["week_no"] > cal_end_week].copy()

    model = lgb.LGBMRegressor(
        n_estimators=180,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=max(3, min(15, len(train_df) // 12)),
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_state,
        verbose=-1,
    )
    model.fit(train_df[FEATURE_COLS], train_df["sales_value"])

    # Split Conformal calibration using scale-normalized residuals |y - y_hat| / series_train_mean
    cal_preds = np.clip(model.predict(cal_df[FEATURE_COLS]), 0.0, None)
    cal_scales = cal_df["series_train_mean"].to_numpy(dtype=float)
    cal_scores = np.abs(cal_df["sales_value"].to_numpy(dtype=float) - cal_preds) / cal_scales

    n_cal = len(cal_scores)
    q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / max(n_cal, 1)))
    q_hat = float(np.quantile(cal_scores, q_level, method="higher")) if n_cal > 0 else 0.15

    # Predict on test window with conformal intervals
    test_preds = np.clip(model.predict(test_df[FEATURE_COLS]), 0.0, None)
    test_scales = test_df["series_train_mean"].to_numpy(dtype=float)
    half_width = q_hat * test_scales

    test_df["actual_sales"] = test_df["sales_value"].to_numpy(dtype=float)
    test_df["pred_sales"] = test_preds
    test_df["lower_bound"] = np.clip(test_preds - half_width, 0.0, None)
    test_df["upper_bound"] = test_preds + half_width
    test_df["is_decline_alert"] = test_df["actual_sales"] < test_df["lower_bound"]
    test_df["severity_score"] = np.where(
        test_df["is_decline_alert"],
        (test_df["lower_bound"] - test_df["actual_sales"]) / np.maximum(test_df["pred_sales"], 1.0),
        0.0,
    )

    in_interval = (test_df["actual_sales"] >= test_df["lower_bound"]) & (test_df["actual_sales"] <= test_df["upper_bound"])
    # Approximate false-alarm rate from calibration upper/lower excursion rate vs alpha
    cal_out = float(np.mean(cal_scores > q_hat)) if n_cal > 0 else 0.0

    # Lead time: for each series with alerts, how many weeks before end of test window the first alert fired
    max_test_week = int(test_df["week_no"].max())
    alerted_rows = test_df[test_df["is_decline_alert"]]
    if not alerted_rows.empty:
        first_alerts = alerted_rows.groupby(["store_cluster", "department"])["week_no"].min()
        avg_lead_time = float(np.mean(max_test_week - first_alerts + 1))
    else:
        avg_lead_time = 0.0

    metrics = {
        "lgbm_wape": round(_wape(test_df["actual_sales"].to_numpy(), test_df["pred_sales"].to_numpy()), 4),
        "lgbm_smape": round(_smape(test_df["actual_sales"].to_numpy(), test_df["pred_sales"].to_numpy()), 4),
        "naive_wape": round(_wape(test_df["actual_sales"].to_numpy(), test_df["naive_sales"].to_numpy()), 4),
        "naive_smape": round(_smape(test_df["actual_sales"].to_numpy(), test_df["naive_sales"].to_numpy()), 4),
        "empirical_coverage": round(float(in_interval.mean()), 4),
        "target_coverage": round(1.0 - alpha, 4),
        "conformal_q_hat": round(q_hat, 4),
        "false_alarm_rate": round(cal_out, 4),
        "n_alerts": int(test_df["is_decline_alert"].sum()),
        "n_alerted_series": int(alerted_rows[["store_cluster", "department"]].drop_duplicates().shape[0]),
        "avg_lead_time_weeks": round(avg_lead_time, 2),
        "train_end_week": train_end_week,
        "cal_end_week": cal_end_week,
    }

    # SHAP root-cause drivers for alerted series (or top-volume test series if no alerts triggered)
    shap_target = alerted_rows if not alerted_rows.empty else test_df.head(min(20, len(test_df)))
    driver_rows = []
    if not shap_target.empty:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(shap_target[FEATURE_COLS])
        shap_df = pd.DataFrame(shap_vals, columns=FEATURE_COLS, index=shap_target.index)
        shap_df["store_cluster"] = shap_target["store_cluster"].values
        shap_df["department"] = shap_target["department"].values

        grouped_shap = shap_df.groupby(["store_cluster", "department"], as_index=False)[FEATURE_COLS].mean()
        for _, row in grouped_shap.iterrows():
            for feat in FEATURE_COLS:
                val = float(row[feat])
                driver_rows.append(
                    {
                        "store_cluster": row["store_cluster"],
                        "department": row["department"],
                        "feature": feat,
                        "shap_value": round(val, 4),
                        "abs_shap": round(abs(val), 4),
                        "direction": "negative" if val < 0 else "positive",
                    }
                )

    shap_drivers = (
        pd.DataFrame(driver_rows)
        .sort_values(["store_cluster", "department", "abs_shap"], ascending=[True, True, False])
        .reset_index(drop=True)
        if driver_rows
        else pd.DataFrame(columns=["store_cluster", "department", "feature", "shap_value", "abs_shap", "direction"])
    )

    pred_cols = [
        "week_no",
        "week_of_year",
        "store_cluster",
        "department",
        "actual_sales",
        "pred_sales",
        "naive_sales",
        "lower_bound",
        "upper_bound",
        "is_decline_alert",
        "severity_score",
        "display_rate",
        "mailer_rate",
    ]
    return {
        "predictions": test_df[pred_cols].reset_index(drop=True),
        "metrics": metrics,
        "shap_drivers": shap_drivers,
    }
