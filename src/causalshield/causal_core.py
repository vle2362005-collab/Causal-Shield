"""Layer 3A: Causal Inference core (DoWhy Back-door DAG, Deconfounding, EconML CATE, Refutations, DR-OPE)."""

from __future__ import annotations

from typing import Any
import warnings
import dowhy
import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CONFOUNDER_COLS: list[str] = [
    "pre_recency_days",
    "pre_frequency",
    "pre_monetary",
    "pre_avg_basket",
    "pre_coupon_redemptions",
    "pre_prior_campaigns",
    "pre_display_exposure",
    "pre_mailer_exposure",
]


def _build_dot_graph(confounders: list[str]) -> tuple[str, dict[str, Any]]:
    edges = []
    dot_lines = ["digraph {"]
    for col in confounders:
        dot_lines.append(f'  "{col}" -> "treated";')
        dot_lines.append(f'  "{col}" -> "outcome_sales";')
        edges.append({"source": col, "target": "treated"})
        edges.append({"source": col, "target": "outcome_sales"})
    dot_lines.append('  "treated" -> "outcome_sales";')
    dot_lines.append("}")
    edges.append({"source": "treated", "target": "outcome_sales"})
    spec = {
        "nodes": confounders + ["treated", "outcome_sales"],
        "edges": edges,
        "confounders": confounders,
        "treatment": "treated",
        "outcome": "outcome_sales",
    }
    return "\n".join(dot_lines), spec


def _cross_fitted_propensity(
    X: np.ndarray,
    T: np.ndarray,
    random_state: int = 42,
) -> np.ndarray:
    """Estimate out-of-fold propensity scores P(T=1|Z) using regularized LogisticRegression."""
    n_splits = min(5, max(2, int(min(np.sum(T == 1), np.sum(T == 0)) // 2)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    e_hat = np.zeros(len(T), dtype=float)
    for tr_idx, va_idx in skf.split(X, T):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state))
        clf.fit(X[tr_idx], T[tr_idx])
        e_hat[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
    return e_hat


def _compute_smd_table(
    df: pd.DataFrame,
    confounders: list[str],
    t_col: str,
    weights: np.ndarray,
    overlap_mask: np.ndarray,
) -> pd.DataFrame:
    """Compute Standardized Mean Difference (SMD) before and after IPW deconfounding."""
    rows = []
    t_all = df[t_col].to_numpy(dtype=int)
    df_ov = df.loc[overlap_mask]
    t_ov = df_ov[t_col].to_numpy(dtype=int)
    w_ov = weights[overlap_mask]

    for col in confounders:
        x = df[col].to_numpy(dtype=float)
        x1, x0 = x[t_all == 1], x[t_all == 0]
        pooled_sd = float(np.sqrt(0.5 * (np.var(x1, ddof=1) + np.var(x0, ddof=1))))
        if pooled_sd <= 1e-12:
            smd_before = 0.0
            smd_after = 0.0
        else:
            smd_before = float(abs(np.mean(x1) - np.mean(x0)) / pooled_sd)
            x_ov = df_ov[col].to_numpy(dtype=float)
            m1 = np.average(x_ov[t_ov == 1], weights=w_ov[t_ov == 1]) if np.any(t_ov == 1) else 0.0
            m0 = np.average(x_ov[t_ov == 0], weights=w_ov[t_ov == 0]) if np.any(t_ov == 0) else 0.0
            smd_after = float(abs(m1 - m0) / pooled_sd)
        rows.append(
            {
                "feature": col,
                "smd_before": round(smd_before, 4),
                "smd_after": round(smd_after, 4),
                "balanced_after": smd_after < 0.10,
            }
        )
    return pd.DataFrame(rows).sort_values("smd_before", ascending=False).reset_index(drop=True)


def _hajek_ipw_ate(Y: np.ndarray, T: np.ndarray, e_clipped: np.ndarray) -> tuple[float, float, float]:
    """Stabilized Hájek IPW ATE estimator with analytic influence-function 95% CI."""
    w1 = T / e_clipped
    w0 = (1.0 - T) / (1.0 - e_clipped)
    mu1 = float(np.sum(w1 * Y) / max(np.sum(w1), 1e-12))
    mu0 = float(np.sum(w0 * Y) / max(np.sum(w0), 1e-12))
    ate = mu1 - mu0
    psi = (w1 * (Y - mu1) / max(np.mean(w1), 1e-12)) - (w0 * (Y - mu0) / max(np.mean(w0), 1e-12))
    se = float(np.std(psi, ddof=1) / np.sqrt(max(len(Y), 1)))
    return ate, ate - 1.96 * se, ate + 1.96 * se


def _dr_qini_score(dr_scores: np.ndarray, ranking_values: np.ndarray) -> float:
    """Compute Doubly Robust Off-Policy Qini coefficient (area above random diagonal)."""
    n = len(dr_scores)
    if n < 2:
        return 0.0
    order = np.argsort(-ranking_values, kind="mergesort")
    cum_gain = np.cumsum(dr_scores[order])
    random_line = np.linspace(cum_gain[-1] / n, cum_gain[-1], n)
    return float(np.mean(cum_gain - random_line))


def _segment_quadrants(cate: np.ndarray, baseline_pred: np.ndarray, y_std: float) -> np.ndarray:
    """Classify households into the 4 Rubin causal uplift behavioral quadrants."""
    pos_thresh = max(1.0, min(5.0, 0.05 * y_std))
    neg_thresh = -pos_thresh
    med_base = float(np.median(baseline_pred))
    segments = np.where(
        cate > pos_thresh,
        "Persuadables",
        np.where(
            cate < neg_thresh,
            "Sleeping Dogs",
            np.where(baseline_pred >= med_base, "Sure Things", "Lost Causes"),
        ),
    )
    return segments


def _extract_p_value(refutation: Any) -> float | None:
    res = getattr(refutation, "refutation_result", None)
    if isinstance(res, dict) and "p_value" in res and res["p_value"] is not None:
        return float(res["p_value"])
    return None


def run_causal_analysis(
    hh_df: pd.DataFrame,
    propensity_bounds: tuple[float, float] = (0.05, 0.95),
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full DoWhy + EconML debiased causal inference, CATE uplift, refutations, and DR-OPE."""
    df = hh_df.copy().reset_index(drop=True)
    confounders = [c for c in CONFOUNDER_COLS if c in df.columns]
    for col in confounders:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["treated"] = df["treated"].astype(int)
    df["outcome_sales"] = pd.to_numeric(df["outcome_sales"], errors="coerce").fillna(0.0)

    X_all = df[confounders].to_numpy(dtype=float)
    T_all = df["treated"].to_numpy(dtype=int)
    Y_all = df["outcome_sales"].to_numpy(dtype=float)

    lo, hi = propensity_bounds
    e_raw = _cross_fitted_propensity(X_all, T_all, random_state=random_state)
    in_overlap = (e_raw >= lo) & (e_raw <= hi)
    # Guard: if aggressive trimming leaves too few treated or control units, fall back to [0.01, 0.99]
    if np.sum(in_overlap & (T_all == 1)) < 10 or np.sum(in_overlap & (T_all == 0)) < 10:
        lo_eff, hi_eff = 0.01, 0.99
        in_overlap = (e_raw >= lo_eff) & (e_raw <= hi_eff)
    else:
        lo_eff, hi_eff = lo, hi

    e_clipped = np.clip(e_raw, lo_eff, hi_eff)
    p_treat = float(np.mean(T_all[in_overlap])) if np.any(in_overlap) else float(np.mean(T_all))
    ipw_weights = np.where(T_all == 1, p_treat / e_clipped, (1.0 - p_treat) / (1.0 - e_clipped))

    # Balance diagnostics (SMD before vs after IPW)
    balance_table = _compute_smd_table(df, confounders, "treated", ipw_weights, in_overlap)

    # Trim dataset for debiased estimation
    df_ov = df.loc[in_overlap].reset_index(drop=True)
    X_ov = X_all[in_overlap]
    T_ov = T_all[in_overlap]
    Y_ov = Y_all[in_overlap]
    e_ov = e_clipped[in_overlap]

    # 1. Gift 1: DoWhy Back-door DAG identification
    dot_graph, dag_spec = _build_dot_graph(confounders)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dowhy_model = dowhy.CausalModel(
            data=df_ov[confounders + ["treated", "outcome_sales"]],
            treatment="treated",
            outcome="outcome_sales",
            graph=dot_graph,
        )
        identified_estimand = dowhy_model.identify_effect(proceed_when_unidentifiable=True)
    dag_spec["backdoor_estimand"] = str(identified_estimand)

    # 2. Estimators comparison
    # 2a. Naive observational difference (on full confounded sample)
    y1_all, y0_all = Y_all[T_all == 1], Y_all[T_all == 0]
    naive_ate = float(np.mean(y1_all) - np.mean(y0_all))
    naive_se = float(np.sqrt(np.var(y1_all, ddof=1) / max(len(y1_all), 1) + np.var(y0_all, ddof=1) / max(len(y0_all), 1)))

    # 2b. Stabilized IPW ATE on overlap sample
    ipw_ate, ipw_lo, ipw_hi = _hajek_ipw_ate(Y_ov, T_ov, e_ov)

    # 2c. T-Learner (also gives baseline control prediction mu0 for PredictiveML comparison & quadrants)
    min_leaf = max(3, min(15, len(df_ov) // 25))
    mu1_model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=min_leaf, random_state=random_state, verbose=-1)
    mu0_model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=min_leaf, random_state=random_state, verbose=-1)
    mu1_model.fit(X_ov[T_ov == 1], Y_ov[T_ov == 1])
    mu0_model.fit(X_ov[T_ov == 0], Y_ov[T_ov == 0])
    mu1_all = mu1_model.predict(X_all)
    mu0_all = np.clip(mu0_model.predict(X_all), 0.0, None)
    t_learner_cate = mu1_all - mu0_all
    t_ate = float(np.mean(t_learner_cate[in_overlap]))
    t_se = float(np.std(t_learner_cate[in_overlap], ddof=1) / np.sqrt(max(len(df_ov), 1)))

    # 2d. LinearDML (EconML)
    cv_folds = 3 if len(df_ov) >= 60 else 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin_dml = LinearDML(
            model_y=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
            discrete_treatment=True,
            cv=cv_folds,
            random_state=random_state,
        )
        lin_dml.fit(Y_ov, T_ov, X=X_ov)
        lin_ate = float(lin_dml.ate(X_ov))
        lin_ci = lin_dml.ate_interval(X_ov, alpha=0.05)
        lin_lo, lin_hi = float(lin_ci[0]), float(lin_ci[1])
        lin_cate_all = np.asarray(lin_dml.effect(X_all)).reshape(-1)
        lin_lo_all, lin_hi_all = lin_dml.effect_interval(X_all, alpha=0.10)
        lin_lo_all = np.asarray(lin_lo_all).reshape(-1)
        lin_hi_all = np.asarray(lin_hi_all).reshape(-1)

    # 2e. CausalForestDML (EconML) — primary individualized CATE estimator when sample allows
    use_forest = len(df_ov) >= 80
    if use_forest:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cf_dml = CausalForestDML(
                model_y=lgb.LGBMRegressor(n_estimators=80, learning_rate=0.05, num_leaves=15, min_child_samples=min_leaf, random_state=random_state, verbose=-1),
                model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
                discrete_treatment=True,
                n_estimators=100,
                min_samples_leaf=max(5, len(df_ov) // 40),
                cv=cv_folds,
                random_state=random_state,
            )
            cf_dml.fit(Y_ov, T_ov, X=X_ov)
            cf_ate = float(cf_dml.ate(X_ov))
            cf_ci = cf_dml.ate_interval(X_ov, alpha=0.05)
            cf_lo, cf_hi = float(cf_ci[0]), float(cf_ci[1])
            cate_all = np.asarray(cf_dml.effect(X_all)).reshape(-1)
            cate_lo_all, cate_hi_all = cf_dml.effect_interval(X_all, alpha=0.10)
            cate_lo_all = np.asarray(cate_lo_all).reshape(-1)
            cate_hi_all = np.asarray(cate_hi_all).reshape(-1)
    else:
        cf_ate, cf_lo, cf_hi = lin_ate, lin_lo, lin_hi
        cate_all, cate_lo_all, cate_hi_all = lin_cate_all, lin_lo_all, lin_hi_all

    # Guard against any non-finite edge case
    cate_all = np.nan_to_num(cate_all, nan=lin_ate, posinf=lin_ate, neginf=lin_ate)
    cate_lo_all = np.nan_to_num(cate_lo_all, nan=lin_lo, posinf=lin_lo, neginf=lin_lo)
    cate_hi_all = np.nan_to_num(cate_hi_all, nan=lin_hi, posinf=lin_hi, neginf=lin_hi)

    ate_comparison = pd.DataFrame(
        [
            {"method": "Naive", "ate": round(naive_ate, 4), "ci_lower": round(naive_ate - 1.96 * naive_se, 4), "ci_upper": round(naive_ate + 1.96 * naive_se, 4)},
            {"method": "IPW", "ate": round(ipw_ate, 4), "ci_lower": round(ipw_lo, 4), "ci_upper": round(ipw_hi, 4)},
            {"method": "T-Learner", "ate": round(t_ate, 4), "ci_lower": round(t_ate - 1.96 * t_se, 4), "ci_upper": round(t_ate + 1.96 * t_se, 4)},
            {"method": "LinearDML", "ate": round(lin_ate, 4), "ci_lower": round(lin_lo, 4), "ci_upper": round(lin_hi, 4)},
            {"method": "CausalForestDML", "ate": round(cf_ate, 4), "ci_lower": round(cf_lo, 4), "ci_upper": round(cf_hi, 4)},
        ]
    )

    # 3. Three DoWhy Refutation Tests (Placebo, Random Common Cause, Data Subset)
    refutation_rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dowhy_est = dowhy_model.estimate_effect(
            identified_estimand,
            method_name="backdoor.linear_regression",
        )
        base_val = float(dowhy_est.value)

        ref_configs = [
            ("Placebo Treatment", "placebo_treatment_refuter", {"placebo_type": "permute", "num_simulations": 20, "random_seed": random_state}),
            ("Random Common Cause", "random_common_cause", {"num_simulations": 20, "random_seed": random_state}),
            ("Data Subset", "data_subset_refuter", {"subset_fraction": 0.8, "num_simulations": 20, "random_seed": random_state}),
        ]
        for label, method_name, kwargs in ref_configs:
            ref = dowhy_model.refute_estimate(identified_estimand, dowhy_est, method_name=method_name, **kwargs)
            new_val = float(ref.new_effect)
            p_val = _extract_p_value(ref)
            if label == "Placebo Treatment":
                passed = bool((abs(new_val) < max(abs(base_val) * 0.5, 1.5)) or (p_val is not None and p_val > 0.05))
            else:
                passed = bool((abs(new_val - base_val) <= max(abs(base_val) * 0.25, 2.0)) or (p_val is not None and p_val > 0.05))
            refutation_rows.append(
                {
                    "test_name": label,
                    "estimated_effect": round(base_val, 4),
                    "new_effect": round(new_val, 4),
                    "p_value": round(p_val, 4) if p_val is not None else None,
                    "passed": passed,
                }
            )
    refutations = pd.DataFrame(refutation_rows)

    # 4. Doubly Robust Off-Policy Evaluation (non-circular observational uplift evaluation on overlap sample)
    mu1_ov = mu1_all[in_overlap]
    mu0_ov = mu0_all[in_overlap]
    dr_scores = (mu1_ov - mu0_ov) + (T_ov * (Y_ov - mu1_ov) / e_ov) - ((1.0 - T_ov) * (Y_ov - mu0_ov) / (1.0 - e_ov))

    # Compare targeting top 30% under DR scores for CausalShield vs RFM vs PredictiveML
    top_k = max(1, int(0.30 * len(dr_scores)))
    idx_causal = np.argsort(-cate_all[in_overlap])[:top_k]
    idx_rfm = np.argsort(-df_ov["pre_monetary"].to_numpy(dtype=float))[:top_k]
    idx_pred = np.argsort(-mu0_ov)[:top_k]

    dr_ope_summary = {
        "qini_causal_dr": round(_dr_qini_score(dr_scores, cate_all[in_overlap]), 4),
        "qini_rfm_dr": round(_dr_qini_score(dr_scores, df_ov["pre_monetary"].to_numpy(dtype=float)), 4),
        "qini_predictive_dr": round(_dr_qini_score(dr_scores, mu0_ov), 4),
        "top30_dr_avg_lift_causal": round(float(np.mean(dr_scores[idx_causal])), 4),
        "top30_dr_avg_lift_rfm": round(float(np.mean(dr_scores[idx_rfm])), 4),
        "top30_dr_avg_lift_predictive": round(float(np.mean(dr_scores[idx_pred])), 4),
        "overall_dr_ate": round(float(np.mean(dr_scores)), 4),
    }

    # 5. Assemble household_cate table
    hh_cate = df.copy()
    hh_cate["propensity_score"] = np.round(e_raw, 4)
    hh_cate["in_overlap"] = in_overlap
    hh_cate["cate"] = np.round(cate_all, 4)
    hh_cate["cate_lower"] = np.round(cate_lo_all, 4)
    hh_cate["cate_upper"] = np.round(cate_hi_all, 4)
    hh_cate["baseline_spend_pred"] = np.round(mu0_all, 4)
    hh_cate["uplift_segment"] = _segment_quadrants(cate_all, mu0_all, float(np.std(Y_all)))

    diagnostics = {
        "n_total": int(len(df)),
        "n_after_trim": int(np.sum(in_overlap)),
        "propensity_bounds": [lo_eff, hi_eff],
        "propensity_treated": np.round(e_raw[T_all == 1], 4).tolist(),
        "propensity_control": np.round(e_raw[T_all == 0], 4).tolist(),
        "balance_table": balance_table,
        "max_smd_before": round(float(balance_table["smd_before"].max()), 4),
        "max_smd_after": round(float(balance_table["smd_after"].max()), 4),
        "used_causal_forest": use_forest,
    }

    return {
        "dag_spec": dag_spec,
        "diagnostics": diagnostics,
        "ate_comparison": ate_comparison,
        "household_cate": hh_cate,
        "refutations": refutations,
        "dr_ope_summary": dr_ope_summary,
    }
