"""Layer 3B: Hillstrom RCT induced selection-bias recovery & 5-Model x 2-Arm x 3-Cost Paired Bootstrap Ablation."""

from __future__ import annotations

from typing import Any
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from econml.dr import DRLearner
from econml.metalearners import TLearner, XLearner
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

    overall_ate = (
        float(np.mean(y_ord[t_ord == 1]) - np.mean(y_ord[t_ord == 0]))
        if (np.any(t_ord == 1) and np.any(t_ord == 0))
        else 0.0
    )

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


def _paired_bootstrap_policy_eval(
    y_hold: np.ndarray,
    t_hold: np.ndarray,
    model_mask: np.ndarray,
    rfm_mask: np.ndarray,
    margin_rate: float,
    promo_cost: float,
    boot_indices: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Compute realized RCT net profit, diff vs RFM, 95% Bootstrap CI, and two-sided p-value."""

    def _realized_profit(yv: np.ndarray, tv: np.ndarray, mbool: np.ndarray) -> float:
        k = int(np.sum(mbool))
        if k == 0:
            return 0.0
        ys, ts = yv[mbool], tv[mbool]
        n1, n0 = int(np.sum(ts == 1)), int(np.sum(ts == 0))
        if n1 == 0 or n0 == 0:
            return -float(k * promo_cost)
        lift = float(np.mean(ys[ts == 1]) - np.mean(ys[ts == 0]))
        return lift * k * margin_rate - float(k * promo_cost)

    prof_m = _realized_profit(y_hold, t_hold, model_mask)
    prof_r = _realized_profit(y_hold, t_hold, rfm_mask)
    diff_obs = prof_m - prof_r

    if len(boot_indices) == 0 or np.array_equal(model_mask, rfm_mask):
        return round(prof_m, 2), round(diff_obs, 2), round(diff_obs, 2), round(diff_obs, 2), 1.0

    diffs = np.empty(len(boot_indices), dtype=float)
    for b_i, idx_b in enumerate(boot_indices):
        yb = y_hold[idx_b]
        tb = t_hold[idx_b]
        diffs[b_i] = _realized_profit(yb, tb, model_mask[idx_b]) - _realized_profit(yb, tb, rfm_mask[idx_b])

    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    p_val = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    return round(prof_m, 2), round(diff_obs, 2), round(ci_lo, 2), round(ci_hi, 2), round(p_val, 4)


def _run_hillstrom_ablation_matrix(
    hillstrom_df: pd.DataFrame,
    bias_strength: float,
    random_state: int,
    n_bootstrap: int,
    cost_tiers: tuple[float, ...] = (0.15, 1.50, 3.00),
    margin_rate: float = 0.40,
    max_budget_pct: float = 0.25,
) -> pd.DataFrame:
    """Run 5-Model x 2-Arm x 3-Cost non-circular RCT Holdout Ablation with Paired Bootstrap 95% CIs."""
    present_segments = set(hillstrom_df["segment"].astype(str).unique())
    arms = [a for a in ("Mens E-Mail", "Womens E-Mail") if a in present_segments and "No E-Mail" in present_segments]
    rows: list[dict[str, Any]] = []

    for arm_idx, arm in enumerate(arms):
        df = hillstrom_df[hillstrom_df["segment"].isin([arm, "No E-Mail"])].copy().reset_index(drop=True)
        if len(df) < 30:
            continue
        df["treated"] = (df["segment"] == arm).astype(int)
        df["spend"] = pd.to_numeric(df["spend"], errors="coerce").fillna(0.0)
        if df["treated"].sum() < 6 or (len(df) - df["treated"].sum()) < 6:
            continue

        X_all, _ = _prepare_hillstrom_features(df)
        T_all = df["treated"].to_numpy(dtype=int)
        Y_all = df["spend"].to_numpy(dtype=float)

        idx = np.arange(len(df))
        tr_pool_idx, hold_idx = train_test_split(idx, test_size=0.5, stratify=T_all, random_state=random_state)
        X_hold, T_hold, Y_hold = X_all[hold_idx], T_all[hold_idx], Y_all[hold_idx]
        gt_ate = float(np.mean(Y_hold[T_hold == 1]) - np.mean(Y_hold[T_hold == 0]))

        rng = np.random.default_rng(random_state + arm_idx * 17)
        hist_pool = df.loc[tr_pool_idx, "history"].to_numpy(dtype=float)
        z_hist = (hist_pool - np.mean(hist_pool)) / max(float(np.std(hist_pool)), 1e-6)
        t_pool = T_all[tr_pool_idx]
        keep_prob = np.where(
            t_pool == 1,
            0.10 + 0.85 / (1.0 + np.exp(-bias_strength * z_hist)),
            0.10 + 0.85 / (1.0 + np.exp(bias_strength * z_hist)),
        )
        biased_idx = tr_pool_idx[rng.random(len(tr_pool_idx)) < keep_prob]
        if np.sum(T_all[biased_idx] == 1) < 4 or np.sum(T_all[biased_idx] == 0) < 4:
            biased_idx = tr_pool_idx
        X_b, T_b, Y_b = X_all[biased_idx], T_all[biased_idx], Y_all[biased_idx]

        min_leaf = max(5, min(30, len(X_b) // 40))
        cv_f = 3 if min(int(np.sum(T_b == 1)), int(np.sum(T_b == 0))) >= 9 else 2

        def _base_lgb() -> lgb.LGBMRegressor:
            return lgb.LGBMRegressor(
                n_estimators=90,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=min_leaf,
                n_jobs=1,
                deterministic=True,
                force_col_wise=True,
                random_state=random_state,
                verbose=-1,
            )

        def _base_clf():
            return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tl = TLearner(models=_base_lgb())
            tl.fit(Y_b, T_b, X=X_b)
            s_tl = np.asarray(tl.effect(X_hold)).reshape(-1)

            xl = XLearner(models=_base_lgb(), propensity_model=_base_clf())
            xl.fit(Y_b, T_b, X=X_b)
            s_xl = np.asarray(xl.effect(X_hold)).reshape(-1)

            dr = DRLearner(
                model_propensity=_base_clf(),
                model_regression=_base_lgb(),
                model_final=make_pipeline(StandardScaler(), Ridge(alpha=50.0)),
                min_propensity=0.05,
                cv=cv_f,
                random_state=random_state,
            )
            dr.fit(Y_b, T_b, X=X_b)
            s_dr = np.asarray(dr.effect(X_hold)).reshape(-1)

            ld = LinearDML(
                model_y=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                model_t=_base_clf(),
                discrete_treatment=True,
                cv=cv_f,
                random_state=random_state,
            )
            ld.fit(Y_b, T_b, X=X_b)
            s_ld = np.asarray(ld.effect(X_hold)).reshape(-1)

            cf = CausalForestDML(
                model_y=_base_lgb(),
                model_t=_base_clf(),
                discrete_treatment=True,
                n_estimators=100,
                min_samples_leaf=min_leaf,
                cv=cv_f,
                n_jobs=1,
                random_state=random_state,
            )
            cf.fit(Y_b, T_b, X=X_b)
            s_cf = np.asarray(cf.effect(X_hold)).reshape(-1)

        pred_m = _base_lgb()
        pred_m.fit(X_b, Y_b)
        s_pred = pred_m.predict(X_hold)
        s_rfm = df.loc[hold_idx, "history"].to_numpy(dtype=float)

        model_specs: list[tuple[str, np.ndarray, bool, float | None]] = [
            ("T-Learner", s_tl, True, float(np.mean(s_tl))),
            ("X-Learner", s_xl, True, float(np.mean(s_xl))),
            ("DR-Learner", s_dr, True, float(np.mean(s_dr))),
            ("LinearDML", s_ld, True, float(np.mean(s_ld))),
            ("CausalForestDML", s_cf, True, float(np.mean(s_cf))),
            ("RFM", s_rfm, False, None),
            ("PredictiveML", s_pred, False, None),
        ]
        qini_cache: dict[str, float] = {}
        for m_name, m_sc, _, _ in model_specs:
            _, q_val, _, _, _ = _rct_qini_curve(Y_hold, T_hold, m_sc, m_name)
            qini_cache[m_name] = round(q_val, 2)

        n_h = len(Y_hold)
        k_cap = max(2, int(round(max_budget_pct * n_h)))
        rfm_mask = np.zeros(n_h, dtype=bool)
        rfm_mask[np.argsort(-s_rfm, kind="mergesort")[:k_cap]] = True

        rng_boot = np.random.default_rng(random_state + 900 + arm_idx)
        eff_boot = max(0, int(n_bootstrap))
        boot_indices = (
            rng_boot.integers(0, n_h, size=(eff_boot, n_h))
            if eff_boot > 0
            else np.empty((0, n_h), dtype=int)
        )

        for cost in cost_tiers:
            for m_name, m_sc, is_causal, est_ate in model_specs:
                m_mask = np.zeros(n_h, dtype=bool)
                if is_causal:
                    pos = np.where(m_sc * margin_rate - cost > 0.0)[0]
                    if len(pos) > 0:
                        sel = pos[np.argsort(-m_sc[pos], kind="mergesort")[:k_cap]]
                        m_mask[sel] = True
                else:
                    m_mask[np.argsort(-m_sc, kind="mergesort")[:k_cap]] = True

                prof_m, diff_r, ci_lo, ci_hi, p_val = _paired_bootstrap_policy_eval(
                    y_hold=Y_hold,
                    t_hold=T_hold,
                    model_mask=m_mask,
                    rfm_mask=rfm_mask,
                    margin_rate=margin_rate,
                    promo_cost=float(cost),
                    boot_indices=boot_indices,
                )
                rows.append(
                    {
                        "treatment_arm": arm,
                        "ground_truth_ate": round(gt_ate, 4),
                        "promo_cost": round(float(cost), 2),
                        "model": m_name,
                        "is_causal_model": bool(is_causal),
                        "estimated_ate": round(est_ate, 4) if est_ate is not None else np.nan,
                        "qini_coeff": qini_cache[m_name],
                        "n_targeted": int(np.sum(m_mask)),
                        "realized_net_profit": prof_m,
                        "profit_diff_vs_rfm": diff_r,
                        "diff_ci95_lower": ci_lo,
                        "diff_ci95_upper": ci_hi,
                        "p_value_vs_rfm": p_val,
                    }
                )
    return pd.DataFrame(rows)


def run_hillstrom_bias_recovery(
    hillstrom_df: pd.DataFrame,
    treatment_arm: str = "Mens E-Mail",
    bias_strength: float = 2.0,
    random_state: int = 42,
    n_bootstrap: int = 200,
) -> dict[str, Any]:
    """Prove observational debiasing accuracy by injecting selection bias into a real RCT + Multi-Arm/Cost Ablation."""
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
            model_y=lgb.LGBMRegressor(
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=min_leaf,
                n_jobs=1,
                deterministic=True,
                force_col_wise=True,
                random_state=random_state,
                verbose=-1,
            ),
            model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
            discrete_treatment=True,
            n_estimators=100,
            min_samples_leaf=min_leaf,
            cv=3,
            n_jobs=1,
            random_state=random_state,
        )
        cf_dml.fit(Y_b, T_b, X=X_b)
        cf_ate = float(cf_dml.ate(X_hold))
        cf_scores_hold = np.asarray(cf_dml.effect(X_hold)).reshape(-1)

    # Baseline targeting models fitted on the exact same biased training set
    pred_model = lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=min_leaf,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        random_state=random_state,
        verbose=-1,
    )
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

    ablation_table = _run_hillstrom_ablation_matrix(
        hillstrom_df=hillstrom_df,
        bias_strength=bias_strength,
        random_state=random_state,
        n_bootstrap=n_bootstrap,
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
        "ablation_table": ablation_table,
        "summary_metrics": summary_metrics,
    }
