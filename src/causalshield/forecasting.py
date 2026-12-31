"""Layer 2: Seasonal-Residual LightGBM forecasting, Recency-Weighted Locally-Adaptive Conformal early-warning, SHAP drivers & 3-way Ablation."""

from __future__ import annotations

from typing import Any
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import shap


FEATURE_COLS: list[str] = [
    "norm_lag_4",
    "norm_lag_8",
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


def _weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    level: float,
    default: float = 1.645,
) -> float:
    """Barber et al. (2023, Annals of Statistics) non-exchangeable recency-weighted conformal quantile."""
    n = len(scores)
    if n == 0:
        return default
    ord_i = np.argsort(scores, kind="mergesort")
    v_s = scores[ord_i]
    w_s = np.maximum(weights[ord_i], 1e-9)
    w_tot = float(np.sum(w_s) + np.max(w_s))
    cdf = np.cumsum(w_s) / w_tot
    idx = int(np.searchsorted(cdf, level, side="left"))
    return max(0.0, float(v_s[min(idx, n - 1)]))


def _benjamini_hochberg_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg step-up False Discovery Rate adjusted q-values across M tested series."""
    m = len(p_values)
    if m == 0:
        return np.zeros(0, dtype=float)
    p = np.clip(np.asarray(p_values, dtype=float), 0.0, 1.0)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.arange(1.0, float(m) + 1.0, dtype=float)
    q_sorted = np.minimum(1.0, p_sorted * float(m) / ranks)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_out = np.empty(m, dtype=float)
    q_out[order] = np.clip(q_sorted, p_sorted, 1.0)
    return q_out


def run_conformal_early_warning(
    weekly_df: pd.DataFrame,
    alpha: float = 0.10,
    test_weeks: int = 12,
    cal_weeks: int = 12,
    min_series_weeks: int = 10,
    max_series: int = 35,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Seasonal-Residual LightGBM with Recency-Weighted Locally-Adaptive Split Conformal intervals & Ablation."""
    df_raw = weekly_df.copy()
    df_raw = df_raw.sort_values(["store_cluster", "department", "week_no"]).reset_index(drop=True)

    # Identify steady-state start week on long multi-year panels WITHOUT discarding weeks 1..52 before lag_52 computation!
    raw_weeks = np.sort(df_raw["week_no"].unique())
    if len(raw_weeks) < 8:
        raise ValueError(f"Need at least 8 unique weeks for temporal train/cal/test split, got {len(raw_weeks)}")

    first_steady_week = int(raw_weeks[0])
    if len(raw_weeks) >= 40:
        wk_totals = df_raw.groupby("week_no")["sales_value"].sum().sort_index()
        med_total = float(wk_totals.median())
        steady = wk_totals[wk_totals >= 0.75 * med_total]
        if not steady.empty and len(raw_weeks) - int(np.searchsorted(raw_weeks, steady.index[0])) >= 30:
            first_steady_week = int(steady.index[0])

    df_steady = df_raw[df_raw["week_no"] >= first_steady_week].reset_index(drop=True)
    unique_steady_weeks = np.sort(df_steady["week_no"].unique())
    if len(unique_steady_weeks) < 8:
        df_steady = df_raw.copy()
        first_steady_week = int(raw_weeks[0])
        unique_steady_weeks = raw_weeks

    pre_eff_test = min(test_weeks, max(2, len(unique_steady_weeks) // 5))
    pre_eff_cal = min(cal_weeks, max(2, len(unique_steady_weeks) // 5))
    pre_train_end = int(unique_steady_weeks[-(pre_eff_test + pre_eff_cal) - 1])

    train_sub = df_steady[df_steady["week_no"] <= pre_train_end]
    train_stats = (
        train_sub.groupby(["store_cluster", "department"], as_index=False)
        .agg(
            train_weeks=("week_no", "nunique"),
            train_mean=("sales_value", "mean"),
        )
    )
    series_stats = (
        df_steady.groupby(["store_cluster", "department"], as_index=False)
        .agg(
            n_weeks=("week_no", "nunique"),
            total_sales=("sales_value", "sum"),
            mean_sales=("sales_value", "mean"),
        )
        .merge(train_stats, on=["store_cluster", "department"], how="left")
    )
    series_stats["train_weeks"] = series_stats["train_weeks"].fillna(0).astype(int)
    series_stats["train_mean"] = series_stats["train_mean"].fillna(0.0)

    min_train_w = max(3, int(0.5 * len(unique_steady_weeks[unique_steady_weeks <= pre_train_end])))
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

    # Complete contiguous week grid starting at raw min_w so 52-week seasonal history is preserved before steady cut
    min_w, max_w = int(df_raw["week_no"].min()), int(df_raw["week_no"].max())
    all_weeks = pd.DataFrame({"week_no": np.arange(min_w, max_w + 1, dtype=int)})
    all_weeks["week_of_year"] = ((all_weeks["week_no"] - 1) % 52) + 1
    grid = valid_series[["store_cluster", "department"]].merge(all_weeks, how="cross")

    value_cols = ["store_cluster", "department", "week_no", "sales_value", "quantity", "active_households", "display_rate", "mailer_rate"]
    present_cols = [c for c in value_cols if c in df_raw.columns]
    df = grid.merge(df_raw[present_cols], on=["store_cluster", "department", "week_no"], how="left")
    for fill_col in ["sales_value", "quantity", "active_households", "display_rate", "mailer_rate"]:
        if fill_col in df.columns:
            df[fill_col] = df[fill_col].fillna(0.0)

    df = df.sort_values(["store_cluster", "department", "week_no"]).reset_index(drop=True)

    steady_grid_weeks = np.sort(df.loc[df["week_no"] >= first_steady_week, "week_no"].unique())
    n_weeks = len(steady_grid_weeks)
    if n_weeks < 8:
        raise ValueError(f"Need at least 8 unique weeks for temporal train/cal/test split, got {n_weeks}")

    eff_test = min(test_weeks, max(2, n_weeks // 5))
    eff_cal = min(cal_weeks, max(2, n_weeks // 5))
    train_end_week = int(steady_grid_weeks[-(eff_test + eff_cal) - 1])
    cal_end_week = int(steady_grid_weeks[-eff_test - 1])

    # Compute series scale strictly on steady-state train split (zero temporal leakage)
    train_scale = (
        df[(df["week_no"] >= first_steady_week) & (df["week_no"] <= train_end_week)]
        .groupby(["store_cluster", "department"], as_index=False)["sales_value"]
        .mean()
        .rename(columns={"sales_value": "series_train_mean"})
    )
    global_train_mean = max(
        float(df.loc[(df["week_no"] >= first_steady_week) & (df["week_no"] <= train_end_week), "sales_value"].mean()),
        1.0,
    )
    df = df.merge(train_scale, on=["store_cluster", "department"], how="left")
    df["series_train_mean"] = df["series_train_mean"].fillna(global_train_mean).clip(lower=1.0)
    df["norm_sales"] = df["sales_value"] / df["series_train_mean"]

    # Strictly causal lagged features (horizon >= 4 weeks prevents multi-week demand collapses from masking alerts)
    grp_raw = df.groupby(["store_cluster", "department"], sort=False)["sales_value"]
    grp_norm = df.groupby(["store_cluster", "department"], sort=False)["norm_sales"]

    df["lag_1"] = grp_raw.shift(1)
    df["lag_4"] = grp_raw.shift(4).fillna(df["lag_1"])
    df["lag_52"] = grp_raw.shift(52)
    df["naive_sales"] = df["lag_52"].fillna(df["lag_4"]).fillna(df["lag_1"])

    df["norm_lag_1"] = grp_norm.shift(1)
    df["norm_lag_4"] = grp_norm.shift(4).fillna(df["norm_lag_1"])
    df["norm_lag_8"] = grp_norm.shift(8).fillna(df["norm_lag_4"])
    raw_norm_lag52 = grp_norm.shift(52)
    df["has_true_lag52"] = raw_norm_lag52.notna()
    df["norm_lag_52"] = raw_norm_lag52.fillna(df["norm_lag_4"])
    df["norm_rolling_mean_8"] = grp_norm.transform(lambda s: s.shift(2).rolling(8, min_periods=1).mean()).fillna(df["norm_lag_4"])
    df["norm_rolling_std_8"] = grp_norm.transform(lambda s: s.shift(2).rolling(8, min_periods=2).std()).fillna(0.08)

    # Three horizon-aware regimes based purely on available temporal history:
    # 1. Multi-year (>=30% true lag_52 in train): YoY Seasonal-Rolling Residual Anchor (0.60*lag_52 + 0.40*rolling_8) + volume-weighted L1.
    # 2. Sub-annual SME (<52 unique weeks total, no YoY cycle exists): Rolling-8 Residual Anchor + regularized volume-weighted L1.
    # 3. Single-year boundary (>=52 weeks, <30% lag_52 in train): Direct normalized L2 GBDT with Fourier seasonality.
    tr_lag52_share = float(
        df.loc[(df["week_no"] >= first_steady_week) & (df["week_no"] <= train_end_week), "has_true_lag52"].mean()
    )
    use_seasonal_anchor = bool(tr_lag52_share >= 0.30)
    use_subannual_anchor = bool((not use_seasonal_anchor) and (int(df["week_no"].nunique()) < 52))
    if use_seasonal_anchor:
        df["seasonal_anchor"] = 0.60 * df["norm_lag_52"] + 0.40 * df["norm_rolling_mean_8"]
    elif use_subannual_anchor:
        df["seasonal_anchor"] = df["norm_rolling_mean_8"]
    else:
        df["seasonal_anchor"] = 0.0
    df["residual_target"] = df["norm_sales"] - df["seasonal_anchor"]
    df["abs_anchor_diff"] = (
        (df["norm_sales"] - (0.60 * df["norm_lag_52"] + 0.40 * df["norm_rolling_mean_8"])).abs()
        if use_seasonal_anchor
        else (df["norm_sales"] - df["norm_lag_4"]).abs()
    )

    train_vol = (
        df[(df["week_no"] >= first_steady_week) & (df["week_no"] <= train_end_week)]
        .groupby(["store_cluster", "department"], as_index=False)["abs_anchor_diff"]
        .mean()
        .rename(columns={"abs_anchor_diff": "series_train_mad"})
    )
    df = df.merge(train_vol, on=["store_cluster", "department"], how="left")
    df["local_sigma"] = (0.65 * df["series_train_mad"].fillna(0.08) + 0.35 * df["norm_rolling_std_8"]).clip(
        lower=0.035, upper=1.50
    )

    df["week_sin"] = np.sin(2.0 * np.pi * df["week_of_year"] / 52.0)
    df["week_cos"] = np.cos(2.0 * np.pi * df["week_of_year"] / 52.0)

    cluster_cats = sorted(df["store_cluster"].astype(str).unique())
    dept_cats = sorted(df["department"].astype(str).unique())
    cluster_map = {c: i for i, c in enumerate(cluster_cats)}
    dept_map = {d: i for i, d in enumerate(dept_cats)}
    df["cluster_code"] = df["store_cluster"].astype(str).map(cluster_map).astype(int)
    df["dept_code"] = df["department"].astype(str).map(dept_map).astype(int)

    # Now slice to steady-state window after all lag_52 features are safely populated
    model_df = df[df["week_no"] >= first_steady_week].dropna(
        subset=["lag_1", "norm_lag_4", "norm_rolling_mean_8"]
    ).copy()
    train_df = model_df[model_df["week_no"] <= train_end_week].copy()
    cal_df = model_df[(model_df["week_no"] > train_end_week) & (model_df["week_no"] <= cal_end_week)].copy()
    test_df = model_df[model_df["week_no"] > cal_end_week].copy()

    if use_seasonal_anchor:
        lgb_params = dict(objective="regression_l1", n_estimators=150, learning_rate=0.035, num_leaves=12, reg_alpha=1.0, reg_lambda=2.0)
        fit_weights: np.ndarray | None = train_df["series_train_mean"].to_numpy(dtype=float)
    elif use_subannual_anchor:
        lgb_params = dict(objective="regression_l1", n_estimators=80, learning_rate=0.035, num_leaves=8, reg_alpha=1.5, reg_lambda=3.0)
        fit_weights = train_df["series_train_mean"].to_numpy(dtype=float)
    else:
        lgb_params = dict(objective="regression", n_estimators=150, learning_rate=0.04, num_leaves=15, reg_alpha=0.5, reg_lambda=1.0)
        fit_weights = None

    model = lgb.LGBMRegressor(
        **lgb_params,
        min_child_samples=max(3, min(20, len(train_df) // 18)),
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        random_state=random_state,
        verbose=-1,
    )
    model.fit(
        train_df[FEATURE_COLS],
        train_df["residual_target"],
        sample_weight=fit_weights,
    )

    # Barber et al. (2023) Recency-Weighted Locally-Adaptive Split Conformal calibration
    cal_norm_preds = np.clip(cal_df["seasonal_anchor"].to_numpy(dtype=float) + model.predict(cal_df[FEATURE_COLS]), 0.0, None)
    cal_y = cal_df["norm_sales"].to_numpy(dtype=float)
    cal_sig = cal_df["local_sigma"].to_numpy(dtype=float)
    cal_weights = 0.90 ** (cal_end_week - cal_df["week_no"].to_numpy(dtype=float))

    lower_scores = (cal_norm_preds - cal_y) / cal_sig
    upper_scores = (cal_y - cal_norm_preds) / cal_sig
    joint_scores = np.maximum(lower_scores, upper_scores)
    q_low = _weighted_conformal_quantile(lower_scores, cal_weights, 1.0 - alpha / 2.0)
    q_high = max(
        _weighted_conformal_quantile(upper_scores, cal_weights, 1.0 - alpha / 2.0),
        _weighted_conformal_quantile(joint_scores, cal_weights, 1.0 - alpha),
    )

    # Predict on test window and rescale asymmetric conformal intervals back to currency
    test_norm_preds = np.clip(
        test_df["seasonal_anchor"].to_numpy(dtype=float) + model.predict(test_df[FEATURE_COLS]),
        0.0,
        None,
    )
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

    # --- 3-Way Early-Warning Ablation Study (Hard BI -20% vs Global Conformal vs Locally-Adaptive Weighted Conformal) ---
    cal_bi_floor = 0.80 * cal_df["norm_rolling_mean_8"].to_numpy(dtype=float) * cal_df["series_train_mean"].to_numpy(dtype=float)
    test_bi_floor = 0.80 * test_df["norm_rolling_mean_8"].to_numpy(dtype=float) * test_scales
    bi_cal_fa = float(np.mean(cal_df["sales_value"].to_numpy(dtype=float) < cal_bi_floor)) if len(cal_df) > 0 else 0.0
    bi_test_alerts = int(np.sum(test_df["actual_sales"].to_numpy(dtype=float) < test_bi_floor))

    g_low_s = cal_norm_preds - cal_y
    g_up_s = cal_y - cal_norm_preds
    gq_low = _conformal_quantile(g_low_s, 1.0 - alpha / 2.0)
    gq_high = max(_conformal_quantile(g_up_s, 1.0 - alpha / 2.0), _conformal_quantile(np.maximum(g_low_s, g_up_s), 1.0 - alpha))
    g_lb = np.clip(test_preds - gq_low * test_scales, 0.0, None)
    g_ub = test_preds + gq_high * test_scales
    g_cal_fa = float(np.mean(g_low_s > gq_low)) if len(g_low_s) > 0 else 0.0
    g_in = (test_df["actual_sales"].to_numpy(dtype=float) >= g_lb) & (test_df["actual_sales"].to_numpy(dtype=float) <= g_ub)
    g_alerts = int(np.sum(test_df["actual_sales"].to_numpy(dtype=float) < g_lb))

    cov_eval_df = test_df[["store_cluster", "department"]].copy()
    cov_eval_df["adapt_in"] = in_interval.astype(float)
    cov_eval_df["global_in"] = g_in.astype(float)
    per_ser = cov_eval_df.groupby(["store_cluster", "department"], as_index=False)[["adapt_in", "global_in"]].mean()
    adapt_ser_std = float(per_ser["adapt_in"].std(ddof=1)) if len(per_ser) > 1 else 0.0
    global_ser_std = float(per_ser["global_in"].std(ddof=1)) if len(per_ser) > 1 else 0.0

    adapt_rel_width = float(np.mean((test_df["upper_bound"].to_numpy(dtype=float) - test_df["lower_bound"].to_numpy(dtype=float)) / np.maximum(test_preds, 1.0)))
    global_rel_width = float(np.mean((g_ub - g_lb) / np.maximum(test_preds, 1.0)))

    ablation_table = pd.DataFrame(
        [
            {
                "method": "Hard BI Threshold (-20%)",
                "false_alarm_rate": round(bi_cal_fa, 4),
                "empirical_coverage": 0.0,
                "series_coverage_std": 0.0,
                "mean_relative_width": 0.0,
                "n_alerts": bi_test_alerts,
            },
            {
                "method": "Global Split Conformal",
                "false_alarm_rate": round(g_cal_fa, 4),
                "empirical_coverage": round(float(np.mean(g_in)), 4),
                "series_coverage_std": round(global_ser_std, 4),
                "mean_relative_width": round(global_rel_width, 4),
                "n_alerts": g_alerts,
            },
            {
                "method": "Locally-Adaptive Weighted Conformal",
                "false_alarm_rate": round(cal_lower_miss, 4),
                "empirical_coverage": round(float(in_interval.mean()), 4),
                "series_coverage_std": round(adapt_ser_std, 4),
                "mean_relative_width": round(adapt_rel_width, 4),
                "n_alerts": int(test_df["is_decline_alert"].sum()),
            },
        ]
    )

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
        "series_coverage_std": round(adapt_ser_std, 4),
        "global_series_coverage_std": round(global_ser_std, 4),
        "hard_bi_false_alarm_rate": round(bi_cal_fa, 4),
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

    # SHAP root-cause drivers on normalized-residual model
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

    # --- Per-Series Exact Binomial + Benjamini-Hochberg FDR False-Alarm Audit ---
    target_fa = float(alpha / 2.0)
    series_pairs = model_df[["store_cluster", "department"]].drop_duplicates().reset_index(drop=True)
    cal_cl_arr = cal_df["store_cluster"].astype(str).to_numpy()
    cal_dp_arr = cal_df["department"].astype(str).to_numpy()
    cal_sales_arr = cal_df["sales_value"].to_numpy(dtype=float)

    audit_rows: list[dict[str, Any]] = []
    for _, s_row in series_pairs.iterrows():
        cl_s = str(s_row["store_cluster"])
        dp_s = str(s_row["department"])
        c_mask = (cal_cl_arr == cl_s) & (cal_dp_arr == dp_s)
        n_cw = int(np.sum(c_mask))
        n_ca = int(np.sum(lower_scores[c_mask] > q_low)) if n_cw > 0 else 0
        fa_s = (float(n_ca) / float(n_cw)) if n_cw > 0 else 0.0
        p_bin = (
            float(binomtest(k=n_ca, n=n_cw, p=target_fa, alternative="greater").pvalue)
            if n_cw > 0
            else 1.0
        )
        tr_sub_s = train_df[(train_df["store_cluster"].astype(str) == cl_s) & (train_df["department"].astype(str) == dp_s)]
        tr_mean_s = float(tr_sub_s["sales_value"].mean()) if not tr_sub_s.empty else 0.0
        cal_mean_s = float(np.mean(cal_sales_arr[c_mask])) if n_cw > 0 else tr_mean_s
        shift_pct = (100.0 * (cal_mean_s - tr_mean_s) / max(tr_mean_s, 1.0)) if tr_mean_s > 0.0 else 0.0
        test_sub_s = test_df[(test_df["store_cluster"].astype(str) == cl_s) & (test_df["department"].astype(str) == dp_s)]
        n_ta = int(test_sub_s["is_decline_alert"].sum()) if not test_sub_s.empty else 0
        audit_rows.append(
            {
                "store_cluster": cl_s,
                "department": dp_s,
                "n_cal_weeks": n_cw,
                "n_cal_alerts": n_ca,
                "cal_false_alarm_rate": round(fa_s, 4),
                "binom_p_value": p_bin,
                "structural_shift_pct": round(shift_pct, 2),
                "n_test_alerts": n_ta,
            }
        )

    series_audit_table = pd.DataFrame(audit_rows)
    if not series_audit_table.empty:
        q_bh = _benjamini_hochberg_fdr(series_audit_table["binom_p_value"].to_numpy(dtype=float))
        series_audit_table["binom_p_value"] = np.round(series_audit_table["binom_p_value"].to_numpy(dtype=float), 4)
        series_audit_table["bh_fdr_q_value"] = np.round(q_bh, 4)
        verdicts: list[str] = []
        for _, a_row in series_audit_table.iterrows():
            fa_v = float(a_row["cal_false_alarm_rate"])
            q_v = float(a_row["bh_fdr_q_value"])
            sh_v = float(a_row["structural_shift_pct"])
            if fa_v <= target_fa + 1e-9:
                verdicts.append("Đạt chuẩn (≤ 5%)")
            elif q_v < 0.05 and sh_v <= -15.0:
                verdicts.append("Sụt giảm cấu trúc thật (Cảnh báo đúng)")
            elif q_v >= 0.05:
                verdicts.append("Dao động mẫu nhỏ (Không vượt có ý nghĩa BH-FDR)")
            else:
                verdicts.append("Vượt ngưỡng nhiễu (Khuyến nghị tách ngưỡng Mondrian)")
        series_audit_table["audit_verdict"] = verdicts
        series_audit_table = (
            series_audit_table[
                [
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
                ]
            ]
            .sort_values(
                ["cal_false_alarm_rate", "n_test_alerts", "store_cluster", "department"],
                ascending=[False, False, True, True],
            )
            .reset_index(drop=True)
        )
    else:
        series_audit_table = pd.DataFrame(
            columns=[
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
            ]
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
        "ablation_table": ablation_table,
        "series_audit_table": series_audit_table,
    }
