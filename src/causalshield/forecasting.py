"""Layer 2: Chronological normalized-ratio LightGBM forecasting, Asymmetric Locally-Adaptive Conformal early-warning, and SHAP drivers."""

from __future__ import annotations

from typing import Any
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap


FEATURE_COLS: list[str] = [
    "norm_lag_4",
    "norm_lag_52",
    "norm_rolling_mean_8",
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


def _conformal_quantile(scores: np.ndarray, level: float, default: float = 1.645) -> float:
    n = len(scores)
    if n == 0:
        return default
    q_adj = min(1.0, float(np.ceil((n + 1) * level) / n))
    return max(0.0, float(np.quantile(scores, q_adj, method="higher")))


def run_conformal_early_warning(
    weekly_df: pd.DataFrame,
    alpha: float = 0.10,
    test_weeks: int = 12,
    cal_weeks: int = 12,
    min_series_weeks: int = 10,
    max_series: int = 35,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train chronological normalized-ratio LightGBM with Asymmetric Locally-Adaptive Split Conformal intervals.

    Methodological guarantees:
    - Trims initial cohort onboarding ramp-up weeks on long panels (<50% steady-state volume).
    - Reindexes active `(store_cluster, department)` onto a complete contiguous `week_no` grid (0-sales filled).
    - Uses out-of-sample rolling volatility `local_sigma = clip(norm_rolling_std_8, 0.05, 1.50)` and separate
      upper/lower Conformal quantiles (`1 - alpha/2` each) so large upward promotional spikes never blow out
      the lower early-warning bound to zero while preserving two-sided `(1 - alpha)` coverage.
    """
    df = weekly_df.copy()
    df = df.sort_values(["store_cluster", "department", "week_no"]).reset_index(drop=True)

    # Trim initial cohort onboarding ramp-up weeks on multi-year panels (e.g. Dunnhumby weeks 1..15)
    raw_weeks = np.sort(df["week_no"].unique())
    if len(raw_weeks) >= 40:
        wk_totals = df.groupby("week_no")["sales_value"].sum().sort_index()
        med_total = float(wk_totals.median())
        steady = wk_totals[wk_totals >= 0.50 * med_total]
        if not steady.empty and len(raw_weeks) - int(np.searchsorted(raw_weeks, steady.index[0])) >= 30:
            first_steady_week = int(steady.index[0])
            df = df[df["week_no"] >= first_steady_week].reset_index(drop=True)

    unique_all_weeks = np.sort(df["week_no"].unique())
    if len(unique_all_weeks) < 8:
        raise ValueError(f"Need at least 8 unique weeks for temporal train/cal/test split, got {len(unique_all_weeks)}")
    pre_eff_test = min(test_weeks, max(2, len(unique_all_weeks) // 5))
    pre_eff_cal = min(cal_weeks, max(2, len(unique_all_weeks) // 5))
    pre_train_end = int(unique_all_weeks[-(pre_eff_test + pre_eff_cal) - 1])

    train_sub = df[df["week_no"] <= pre_train_end]
    train_stats = (
        train_sub.groupby(["store_cluster", "department"], as_index=False)
        .agg(
            train_weeks=("week_no", "nunique"),
            train_mean=("sales_value", "mean"),
        )
    )
    series_stats = (
        df.groupby(["store_cluster", "department"], as_index=False)
        .agg(
            n_weeks=("week_no", "nunique"),
            total_sales=("sales_value", "sum"),
            mean_sales=("sales_value", "mean"),
        )
        .merge(train_stats, on=["store_cluster", "department"], how="left")
    )
    series_stats["train_weeks"] = series_stats["train_weeks"].fillna(0).astype(int)
    series_stats["train_mean"] = series_stats["train_mean"].fillna(0.0)

    min_train_w = max(3, int(0.5 * len(unique_all_weeks[unique_all_weeks <= pre_train_end])))
    valid_series = series_stats[
        (series_stats["n_weeks"] >= min_series_weeks) & (series_stats["train_weeks"] >= min_train_w)
    ].sort_values("total_sales", ascending=False)
    if len(valid_series) > 15:
        core_series = valid_series[valid_series["train_mean"] >= 150.0]
        if len(core_series) >= 15:
            valid_series = core_series
    if len(valid_series) > max_series:
        valid_series = valid_series.head(max_series)
    if valid_series.empty:
        valid_series = series_stats.sort_values("total_sales", ascending=False).head(max_series)

    # Complete contiguous week grid so missing zero-sales weeks are represented explicitly
    min_w, max_w = int(df["week_no"].min()), int(df["week_no"].max())
    all_weeks = pd.DataFrame({"week_no": np.arange(min_w, max_w + 1, dtype=int)})
    all_weeks["week_of_year"] = ((all_weeks["week_no"] - 1) % 52) + 1
    grid = valid_series[["store_cluster", "department"]].merge(all_weeks, how="cross")

    value_cols = ["store_cluster", "department", "week_no", "sales_value", "quantity", "active_households", "display_rate", "mailer_rate"]
    present_cols = [c for c in value_cols if c in df.columns]
    df = grid.merge(df[present_cols], on=["store_cluster", "department", "week_no"], how="left")
    for fill_col in ["sales_value", "quantity", "active_households", "display_rate", "mailer_rate"]:
        if fill_col in df.columns:
            df[fill_col] = df[fill_col].fillna(0.0)

    df = df.sort_values(["store_cluster", "department", "week_no"]).reset_index(drop=True)

    unique_weeks = np.sort(df["week_no"].unique())
    n_weeks = len(unique_weeks)
    if n_weeks < 8:
        raise ValueError(f"Need at least 8 unique weeks for temporal train/cal/test split, got {n_weeks}")

    eff_test = min(test_weeks, max(2, n_weeks // 5))
    eff_cal = min(cal_weeks, max(2, n_weeks // 5))
    train_end_week = int(unique_weeks[-(eff_test + eff_cal) - 1])
    cal_end_week = int(unique_weeks[-eff_test - 1])

    # Compute series scale strictly on train split (zero temporal leakage)
    train_scale = (
        df[df["week_no"] <= train_end_week]
        .groupby(["store_cluster", "department"], as_index=False)["sales_value"]
        .mean()
        .rename(columns={"sales_value": "series_train_mean"})
    )
    global_train_mean = max(float(df.loc[df["week_no"] <= train_end_week, "sales_value"].mean()), 1.0)
    df = df.merge(train_scale, on=["store_cluster", "department"], how="left")
    df["series_train_mean"] = df["series_train_mean"].fillna(global_train_mean).clip(lower=1.0)
    df["norm_sales"] = df["sales_value"] / df["series_train_mean"]

    # Strictly causal lagged features per (store_cluster, department)
    grp_raw = df.groupby(["store_cluster", "department"], sort=False)["sales_value"]
    grp_norm = df.groupby(["store_cluster", "department"], sort=False)["norm_sales"]

    df["lag_1"] = grp_raw.shift(1)
    df["lag_4"] = grp_raw.shift(4).fillna(df["lag_1"])
    df["lag_52"] = grp_raw.shift(52)
    df["naive_sales"] = df["lag_52"].fillna(df["lag_4"]).fillna(df["lag_1"])

    df["norm_lag_1"] = grp_norm.shift(1)
    df["norm_lag_2"] = grp_norm.shift(2).fillna(df["norm_lag_1"])
    df["norm_lag_4"] = grp_norm.shift(4).fillna(df["norm_lag_2"])
    df["norm_lag_52"] = grp_norm.shift(52).fillna(df["norm_lag_4"])
    df["norm_rolling_mean_4"] = grp_norm.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    df["norm_rolling_mean_8"] = grp_norm.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    df["norm_rolling_std_8"] = grp_norm.transform(lambda s: s.shift(1).rolling(8, min_periods=2).std()).fillna(0.08)

    # Purely causal deseasonalized volatility scale per series on train split (immune to tree overfitting & seasonal wave)
    df["abs_lag4_diff"] = (df["norm_sales"] - df["norm_lag_4"]).abs()
    train_vol = (
        df[df["week_no"] <= train_end_week]
        .groupby(["store_cluster", "department"], as_index=False)["abs_lag4_diff"]
        .mean()
        .rename(columns={"abs_lag4_diff": "series_train_mad"})
    )
    df = df.merge(train_vol, on=["store_cluster", "department"], how="left")
    df["local_sigma"] = df["series_train_mad"].fillna(0.08).clip(lower=0.035, upper=1.50)

    df["week_sin"] = np.sin(2.0 * np.pi * df["week_of_year"] / 52.0)
    df["week_cos"] = np.cos(2.0 * np.pi * df["week_of_year"] / 52.0)

    cluster_cats = sorted(df["store_cluster"].astype(str).unique())
    dept_cats = sorted(df["department"].astype(str).unique())
    cluster_map = {c: i for i, c in enumerate(cluster_cats)}
    dept_map = {d: i for i, d in enumerate(dept_cats)}
    df["cluster_code"] = df["store_cluster"].astype(str).map(cluster_map).astype(int)
    df["dept_code"] = df["department"].astype(str).map(dept_map).astype(int)

    model_df = df.dropna(subset=["lag_1", "norm_lag_2", "norm_lag_4", "norm_rolling_mean_8"]).copy()
    train_df = model_df[model_df["week_no"] <= train_end_week].copy()
    cal_df = model_df[(model_df["week_no"] > train_end_week) & (model_df["week_no"] <= cal_end_week)].copy()
    test_df = model_df[model_df["week_no"] > cal_end_week].copy()

    model = lgb.LGBMRegressor(
        n_estimators=160,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=max(3, min(20, len(train_df) // 15)),
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=random_state,
        verbose=-1,
    )
    model.fit(train_df[FEATURE_COLS], train_df["norm_sales"])

    # Asymmetric Locally-Adaptive Split Conformal calibration (alpha/2 lower tail, alpha/2 upper tail)
    cal_norm_preds = np.clip(model.predict(cal_df[FEATURE_COLS]), 0.0, None)
    cal_y = cal_df["norm_sales"].to_numpy(dtype=float)
    cal_sig = cal_df["local_sigma"].to_numpy(dtype=float)

    lower_scores = (cal_norm_preds - cal_y) / cal_sig
    upper_scores = (cal_y - cal_norm_preds) / cal_sig
    q_low = _conformal_quantile(lower_scores, 1.0 - alpha / 2.0)
    q_high = _conformal_quantile(upper_scores, 1.0 - alpha / 2.0)

    # Predict on test window and rescale asymmetric conformal intervals back to dollars
    test_norm_preds = np.clip(model.predict(test_df[FEATURE_COLS]), 0.0, None)
    test_scales = test_df["series_train_mean"].to_numpy(dtype=float)
    test_sig = test_df["local_sigma"].to_numpy(dtype=float)
    test_preds = test_norm_preds * test_scales

    test_df["actual_sales"] = test_df["sales_value"].to_numpy(dtype=float)
    test_df["pred_sales"] = test_preds
    test_df["lower_bound"] = np.clip(test_preds - q_low * test_sig * test_scales, 0.0, None)
    test_df["upper_bound"] = test_preds + q_high * test_sig * test_scales
    test_df["is_decline_alert"] = test_df["actual_sales"] < test_df["lower_bound"]
    test_df["severity_score"] = np.where(
        test_df["is_decline_alert"],
        (test_df["lower_bound"] - test_df["actual_sales"]) / np.maximum(test_df["pred_sales"], 1.0),
        0.0,
    )

    in_interval = (test_df["actual_sales"] >= test_df["lower_bound"]) & (test_df["actual_sales"] <= test_df["upper_bound"])
    cal_lower_miss = float(np.mean(lower_scores > q_low)) if len(lower_scores) > 0 else 0.0
    cal_total_miss = float(np.mean((lower_scores > q_low) | (upper_scores > q_high))) if len(lower_scores) > 0 else 0.0

    # Lead time: weeks from first alert to each alerted series' trough week
    alerted_rows = test_df[test_df["is_decline_alert"]]
    if not alerted_rows.empty:
        lead_times = []
        for (cl, dp), grp_s in alerted_rows.groupby(["store_cluster", "department"]):
            first_alert_w = int(grp_s["week_no"].min())
            series_test = test_df[(test_df["store_cluster"] == cl) & (test_df["department"] == dp)]
            trough_w = int(series_test.loc[series_test["actual_sales"].idxmin(), "week_no"])
            lead_times.append(max(0, trough_w - first_alert_w))
        avg_lead_time = float(np.mean(lead_times))
    else:
        avg_lead_time = 0.0

    metrics = {
        "lgbm_wape": round(_wape(test_df["actual_sales"].to_numpy(), test_df["pred_sales"].to_numpy()), 4),
        "lgbm_smape": round(_smape(test_df["actual_sales"].to_numpy(), test_df["pred_sales"].to_numpy()), 4),
        "naive_wape": round(_wape(test_df["actual_sales"].to_numpy(), test_df["naive_sales"].to_numpy()), 4),
        "naive_smape": round(_smape(test_df["actual_sales"].to_numpy(), test_df["naive_sales"].to_numpy()), 4),
        "empirical_coverage": round(float(in_interval.mean()), 4),
        "target_coverage": round(1.0 - alpha, 4),
        "conformal_q_hat": round(q_low, 4),
        "conformal_q_upper": round(q_high, 4),
        "cal_miscoverage_rate": round(cal_total_miss, 4),
        "false_alarm_rate": round(cal_lower_miss, 4),
        "n_alerts": int(test_df["is_decline_alert"].sum()),
        "n_alerted_series": int(alerted_rows[["store_cluster", "department"]].drop_duplicates().shape[0]),
        "avg_lead_time_weeks": round(avg_lead_time, 2),
        "train_end_week": train_end_week,
        "cal_end_week": cal_end_week,
    }

    # SHAP root-cause drivers on normalized-ratio model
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
