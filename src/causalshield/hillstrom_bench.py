"""Layer 3B: Hillstrom RCT induced selection-bias recovery benchmark (non-circular ground truth)."""

from __future__ import annotations

from typing import Any
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _prepare_hillstrom_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    num_df = df[["recency", "history", "mens", "womens", "newbie"]].astype(float).copy()
    cat_df = pd.get_dummies(df[["zip_code", "channel"]].astype(str), drop_first=True, dtype=float)
    feat_df = pd.concat([num_df, cat_df], axis=1)
    return feat_df.to_numpy(dtype=float), list(feat_df.columns)


def _rct_qini_curve(
    y_rct: np.ndarray,
    t_rct: np.ndarray,
    scores: np.ndarray,
    strategy_name: str,
    n_points: int = 20,
) -> tuple[pd.DataFrame, float, float, float, float]:
    """Compute unbiased ground-truth RCT Qini curve, Qini coeff, AUUC, Uplift@20%, Uplift@30%."""
    n = len(y_rct)
    order = np.argsort(-scores, kind="mergesort")
    y_ord = y_rct[order]
    t_ord = t_rct[order]

    total_t1 = max(int(np.sum(t_ord == 1)), 1)
    total_t0 = max(int(np.sum(t_ord == 0)), 1)
    overall_ate = float(np.mean(y_ord[t_ord == 1]) - np.mean(y_ord[t_ord == 0]))

    pct_grid = np.linspace(0.05, 1.0, n_points)
    rows = [{"pct_targeted": 0.0, "strategy": strategy_name, "cum_incremental_value": 0.0}]
    gains = [0.0]
    random_gains = [0.0]

    uplift_20 = 0.0
    uplift_30 = 0.0

    for pct in pct_grid:
        k = max(2, int(round(pct * n)))
        yk, tk = y_ord[:k], t_ord[:k]
        n1 = int(np.sum(tk == 1))
        n0 = int(np.sum(tk == 0))
        if n1 == 0 or n0 == 0:
            cum_val = 0.0
            ate_k = 0.0
        else:
            ate_k = float(np.mean(yk[tk == 1]) - np.mean(yk[tk == 0]))
            cum_val = ate_k * k
        if abs(pct - 0.20) < 0.03:
            uplift_20 = ate_k
        if abs(pct - 0.30) < 0.03:
            uplift_30 = ate_k
        rows.append(
            {
                "pct_targeted": round(float(pct * 100.0), 1),
                "strategy": strategy_name,
                "cum_incremental_value": round(cum_val, 2),
            }
        )
        gains.append(cum_val)
        random_gains.append(overall_ate * k)

    x_axis = np.concatenate([[0.0], pct_grid])
    gains_arr = np.asarray(gains, dtype=float)
    rand_arr = np.asarray(random_gains, dtype=float)
    dx = np.diff(x_axis)
    auuc = float(np.sum(0.5 * (gains_arr[1:] + gains_arr[:-1]) * dx))
    auuc_rand = float(np.sum(0.5 * (rand_arr[1:] + rand_arr[:-1]) * dx))
    qini_coeff = auuc - auuc_rand
    return pd.DataFrame(rows), qini_coeff, auuc, uplift_20, uplift_30


def _realized_rct_profit_table(
    y_rct: np.ndarray,
    t_rct: np.ndarray,
    scores_map: dict[str, np.ndarray],
    pct_budgets: tuple[int, ...] = (20, 30, 50),
    margin_rate: float = 0.40,
    promo_cost: float = 0.15,
) -> pd.DataFrame:
    """Evaluate targeting policies NON-CIRCULARLY using actual randomized holdout arm differences."""
    n = len(y_rct)
    t1_all = int(np.sum(t_rct == 1))
    t0_all = int(np.sum(t_rct == 0))
    overall_ate = float(np.mean(y_rct[t_rct == 1]) - np.mean(y_rct[t_rct == 0])) if (t1_all > 0 and t0_all > 0) else 0.0

    rows: list[dict[str, Any]] = []
    for pct in pct_budgets:
        k = max(2, int(round((pct / 100.0) * n)))
        cost_k = float(k * promo_cost)
        for strat, scores in scores_map.items():
            ord_idx = np.argsort(-scores, kind="mergesort")[:k]
            yk, tk = y_rct[ord_idx], t_rct[ord_idx]
            n1, n0 = int(np.sum(tk == 1)), int(np.sum(tk == 0))
            ate_k = float(np.mean(yk[tk == 1]) - np.mean(yk[tk == 0])) if (n1 > 0 and n0 > 0) else 0.0
            inc_rev = ate_k * k
            net_prof = inc_rev * margin_rate - cost_k
            roi = (100.0 * net_prof / cost_k) if cost_k > 1e-12 else 0.0
            rows.append(
                {
                    "pct_budget": int(pct),
                    "strategy": strat,
                    "n_targeted": int(k),
                    "realized_ate_lift": round(ate_k, 4),
                    "realized_inc_revenue": round(inc_rev, 2),
                    "total_cost": round(cost_k, 2),
                    "realized_net_profit": round(net_prof, 2),
                    "realized_roi_pct": round(roi, 2),
                }
            )
        rand_rev = overall_ate * k
        rand_prof = rand_rev * margin_rate - cost_k
        rows.append(
            {
                "pct_budget": int(pct),
                "strategy": "Random",
                "n_targeted": int(k),
                "realized_ate_lift": round(overall_ate, 4),
                "realized_inc_revenue": round(rand_rev, 2),
                "total_cost": round(cost_k, 2),
                "realized_net_profit": round(rand_prof, 2),
                "realized_roi_pct": round((100.0 * rand_prof / cost_k) if cost_k > 1e-12 else 0.0, 2),
            }
        )
    return pd.DataFrame(rows)


def _cross_fitted_ipw_ate(X: np.ndarray, T: np.ndarray, Y: np.ndarray, random_state: int) -> float:
    n_splits = min(5, max(2, int(min(np.sum(T == 1), np.sum(T == 0)) // 2)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    e_hat = np.zeros(len(T), dtype=float)
    for tr_idx, va_idx in skf.split(X, T):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state))
        clf.fit(X[tr_idx], T[tr_idx])
        e_hat[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
    e_clip = np.clip(e_hat, 0.05, 0.95)
    w1 = T / e_clip
    w0 = (1.0 - T) / (1.0 - e_clip)
    return float(np.sum(w1 * Y) / max(np.sum(w1), 1e-12) - np.sum(w0 * Y) / max(np.sum(w0), 1e-12))


def run_hillstrom_bias_recovery(
    hillstrom_df: pd.DataFrame,
    treatment_arm: str = "Mens E-Mail",
    bias_strength: float = 2.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Prove observational debiasing accuracy by injecting selection bias into a real RCT."""
    df = hillstrom_df[hillstrom_df["segment"].isin([treatment_arm, "No E-Mail"])].copy().reset_index(drop=True)
    df["treated"] = (df["segment"] == treatment_arm).astype(int)
    df["spend"] = pd.to_numeric(df["spend"], errors="coerce").fillna(0.0)

    X_all, feat_names = _prepare_hillstrom_features(df)
    T_all = df["treated"].to_numpy(dtype=int)
    Y_all = df["spend"].to_numpy(dtype=float)

    # Stratified 50/50 split: untouched RCT holdout provides true unbiased ground truth
    idx = np.arange(len(df))
    tr_pool_idx, holdout_idx = train_test_split(idx, test_size=0.5, stratify=T_all, random_state=random_state)

    X_hold, T_hold, Y_hold = X_all[holdout_idx], T_all[holdout_idx], Y_all[holdout_idx]
    gt_ate = float(np.mean(Y_hold[T_hold == 1]) - np.mean(Y_hold[T_hold == 0]))

    # Inject observational selection bias into train_pool (high-history customers far more likely treated)
    rng = np.random.default_rng(random_state)
    hist_pool = df.loc[tr_pool_idx, "history"].to_numpy(dtype=float)
    z_hist = (hist_pool - np.mean(hist_pool)) / max(float(np.std(hist_pool)), 1e-6)
    t_pool = T_all[tr_pool_idx]

    keep_prob = np.where(
        t_pool == 1,
        0.10 + 0.85 / (1.0 + np.exp(-bias_strength * z_hist)),
        0.10 + 0.85 / (1.0 + np.exp(bias_strength * z_hist)),
    )
    keep_mask = rng.random(len(tr_pool_idx)) < keep_prob
    biased_idx = tr_pool_idx[keep_mask]

    X_b, T_b, Y_b = X_all[biased_idx], T_all[biased_idx], Y_all[biased_idx]

    # 1. Naive Biased ATE
    naive_ate = float(np.mean(Y_b[T_b == 1]) - np.mean(Y_b[T_b == 0]))

    # 2. IPW Debiased ATE
    ipw_ate = _cross_fitted_ipw_ate(X_b, T_b, Y_b, random_state=random_state)

    # 3. LinearDML
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin_dml = LinearDML(
            model_y=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
            discrete_treatment=True,
            cv=3,
            random_state=random_state,
        )
        lin_dml.fit(Y_b, T_b, X=X_b)
        lin_ate = float(lin_dml.ate(X_hold))

    # 4. CausalForestDML (also produces CATE scores for holdout RCT Qini curve)
    min_leaf = max(5, min(30, len(X_b) // 40))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cf_dml = CausalForestDML(
            model_y=lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=min_leaf, random_state=random_state, verbose=-1),
            model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
            discrete_treatment=True,
            n_estimators=100,
            min_samples_leaf=min_leaf,
            cv=3,
            random_state=random_state,
        )
        cf_dml.fit(Y_b, T_b, X=X_b)
        cf_ate = float(cf_dml.ate(X_hold))
        cf_scores_hold = np.asarray(cf_dml.effect(X_hold)).reshape(-1)

    # Baseline targeting models fitted on the exact same biased training set
    pred_model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=min_leaf, random_state=random_state, verbose=-1)
    pred_model.fit(X_b, Y_b)
    pred_scores_hold = pred_model.predict(X_hold)
    rfm_scores_hold = df.loc[holdout_idx, "history"].to_numpy(dtype=float)

    naive_err = max(abs(naive_ate - gt_ate), 1e-9)
    recovery_rows = []
    for name, est in [
        ("Naive Biased", naive_ate),
        ("IPW Debiased", ipw_ate),
        ("LinearDML", lin_ate),
        ("CausalForestDML", cf_ate),
    ]:
        err = abs(est - gt_ate)
        reduction = 0.0 if name == "Naive Biased" else (1.0 - err / naive_err) * 100.0
        recovery_rows.append(
            {
                "method": name,
                "estimated_ate": round(est, 4),
                "ground_truth_ate": round(gt_ate, 4),
                "abs_error_vs_rct": round(err, 4),
                "bias_reduction_pct": round(reduction, 2),
            }
        )
    ate_recovery = pd.DataFrame(recovery_rows)

    # Unbiased ground-truth RCT Qini curves on untouched holdout
    curve_causal, qini_causal, auuc_causal, up20_causal, up30_causal = _rct_qini_curve(Y_hold, T_hold, cf_scores_hold, "CausalShield")
    curve_rfm, qini_rfm, auuc_rfm, _, _ = _rct_qini_curve(Y_hold, T_hold, rfm_scores_hold, "RFM")
    curve_pred, qini_pred, auuc_pred, _, _ = _rct_qini_curve(Y_hold, T_hold, pred_scores_hold, "PredictiveML")

    # Deterministic random baseline diagonal
    pct_grid = np.linspace(0.0, 1.0, 21)
    curve_rand = pd.DataFrame(
        {
            "pct_targeted": np.round(pct_grid * 100.0, 1),
            "strategy": "Random",
            "cum_incremental_value": np.round(pct_grid * len(Y_hold) * gt_ate, 2),
        }
    )
    uplift_curves = pd.concat([curve_causal, curve_rfm, curve_pred, curve_rand], ignore_index=True)

    rct_profit_table = _realized_rct_profit_table(
        y_rct=Y_hold,
        t_rct=T_hold,
        scores_map={
            "CausalShield": cf_scores_hold,
            "RFM": rfm_scores_hold,
            "PredictiveML": pred_scores_hold,
        },
    )

    summary_metrics = {
        "treatment_arm": treatment_arm,
        "bias_strength": bias_strength,
        "n_biased_train": int(len(biased_idx)),
        "n_rct_holdout": int(len(holdout_idx)),
        "ground_truth_ate": round(gt_ate, 4),
        "naive_biased_ate": round(naive_ate, 4),
        "qini_causal": round(qini_causal, 2),
        "qini_rfm": round(qini_rfm, 2),
        "qini_predictive": round(qini_pred, 2),
        "auuc_causal": round(auuc_causal, 2),
        "auuc_rfm": round(auuc_rfm, 2),
        "auuc_predictive": round(auuc_pred, 2),
        "uplift_at_20_causal": round(up20_causal, 4),
        "uplift_at_30_causal": round(up30_causal, 4),
        "feature_names": feat_names,
    }

    return {
        "ground_truth_ate": round(gt_ate, 4),
        "ate_recovery": ate_recovery,
        "uplift_curves": uplift_curves,
        "rct_profit_table": rct_profit_table,
        "summary_metrics": summary_metrics,
    }
