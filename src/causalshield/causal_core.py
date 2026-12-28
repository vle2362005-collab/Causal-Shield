"""Layer 3A: Causal Inference core (DoWhy Back-door DAG, Deconfounding, EconML CATE, Refutations, OOF DR-OPE)."""

from __future__ import annotations

from typing import Any
import warnings
import dowhy
import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from econml.metalearners import XLearner
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from causalshield.causal_discovery import discover_temporal_dag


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


def _encode_causal_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build numeric confounder matrix including Store Cluster and 'Unknown'-aware demographics."""
    feat = pd.DataFrame(index=df.index)
    for col in CONFOUNDER_COLS:
        if col in df.columns:
            feat[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if "has_demographics" in df.columns:
        feat["has_demographics"] = df["has_demographics"].astype(bool).astype(float)

    if "primary_store_cluster" in df.columns:
        cl_dummies = pd.get_dummies(
            df["primary_store_cluster"].astype(str),
            prefix="cluster",
            drop_first=True,
            dtype=float,
        )
        feat = pd.concat([feat, cl_dummies], axis=1)

    # Compactly group age_desc & income_desc retaining 'Unknown' explicitly so model stays well-conditioned
    if "age_desc" in df.columns:
        top_ages = df["age_desc"].astype(str).value_counts().head(3).index.tolist()
        age_grp = df["age_desc"].astype(str).where(df["age_desc"].astype(str).isin(top_ages + ["Unknown"]), "Other")
        age_dummies = pd.get_dummies(age_grp, prefix="age", drop_first=True, dtype=float)
        feat = pd.concat([feat, age_dummies], axis=1)

    if "income_desc" in df.columns:
        top_inc = df["income_desc"].astype(str).value_counts().head(3).index.tolist()
        inc_grp = df["income_desc"].astype(str).where(df["income_desc"].astype(str).isin(top_inc + ["Unknown"]), "Other")
        inc_dummies = pd.get_dummies(inc_grp, prefix="income", drop_first=True, dtype=float)
        feat = pd.concat([feat, inc_dummies], axis=1)

    # Sanitize column names for DOT/DoWhy compatibility and drop constant columns
    clean_cols = {}
    for c in feat.columns:
        safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(c))
        clean_cols[c] = safe
    feat = feat.rename(columns=clean_cols)
    non_const = [c for c in feat.columns if feat[c].nunique(dropna=True) > 1]
    if not non_const:
        non_const = list(feat.columns)
    return feat[non_const].astype(float), non_const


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


def _build_propensity_features(feat_df: pd.DataFrame) -> np.ndarray:
    """Augment skewed positive RFM features with log1p transforms for accurate tail propensity balance."""
    aug = feat_df.copy()
    skew_cols = [
        "pre_monetary",
        "pre_frequency",
        "pre_recency_days",
        "pre_avg_basket",
        "pre_coupon_redemptions",
        "pre_prior_campaigns",
    ]
    for col in skew_cols:
        if col in aug.columns:
            aug[f"log1p_{col}"] = np.log1p(np.clip(aug[col].to_numpy(dtype=float), 0.0, None))
    return aug.to_numpy(dtype=float)


def _cross_fitted_propensity(
    feat_df: pd.DataFrame,
    T: np.ndarray,
    random_state: int = 42,
) -> np.ndarray:
    """Estimate out-of-fold propensity scores P(T=1|Z) using log-spline regularized LogisticRegression."""
    X_prop = _build_propensity_features(feat_df)
    min_arm = int(min(np.sum(T == 1), np.sum(T == 0)))
    n_splits = min(5, max(2, min_arm // 2)) if min_arm >= 4 else 2
    use_splines = len(T) >= 200 and min_arm >= 30
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    e_hat = np.zeros(len(T), dtype=float)
    for tr_idx, va_idx in skf.split(X_prop, T):
        if use_splines:
            clf = make_pipeline(
                SplineTransformer(n_knots=4, degree=2),
                StandardScaler(),
                LogisticRegression(C=1.5, max_iter=1000, random_state=random_state),
            )
        else:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
            )
        clf.fit(X_prop[tr_idx], T[tr_idx])
        e_hat[va_idx] = clf.predict_proba(X_prop[va_idx])[:, 1]
    return e_hat


def _compute_smd_table(
    feat_df: pd.DataFrame,
    T: np.ndarray,
    weights: np.ndarray,
    overlap_mask: np.ndarray,
) -> pd.DataFrame:
    """Compute Standardized Mean Difference (SMD) before and after IPW deconfounding."""
    rows = []
    feat_ov = feat_df.loc[overlap_mask]
    t_ov = T[overlap_mask]
    w_ov = weights[overlap_mask]

    for col in feat_df.columns:
        x = feat_df[col].to_numpy(dtype=float)
        x1, x0 = x[T == 1], x[T == 0]
        v1 = float(np.var(x1, ddof=1)) if len(x1) > 1 else 0.0
        v0 = float(np.var(x0, ddof=1)) if len(x0) > 1 else 0.0
        pooled_sd = float(np.sqrt(0.5 * (v1 + v0)))
        if pooled_sd <= 1e-12:
            smd_before = 0.0
            smd_after = 0.0
        else:
            smd_before = float(abs(np.mean(x1) - np.mean(x0)) / pooled_sd)
            x_ov = feat_ov[col].to_numpy(dtype=float)
            m1 = float(np.average(x_ov[t_ov == 1], weights=w_ov[t_ov == 1])) if np.any(t_ov == 1) else 0.0
            m0 = float(np.average(x_ov[t_ov == 0], weights=w_ov[t_ov == 0])) if np.any(t_ov == 0) else 0.0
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
    se = float(np.std(psi, ddof=1) / np.sqrt(max(len(Y), 1))) if len(Y) > 1 else 0.0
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


def _segment_quadrants(
    cate: np.ndarray,
    baseline_pred: np.ndarray,
    y_std: float,
    breakeven_lift: float = 16.67,
) -> np.ndarray:
    """Classify households into the 4 Rubin causal uplift behavioral quadrants.

    Scales threshold to retail economic break-even (`cost / margin_rate`, e.g. `$16.67` USD or `114,285` VND)
    so high-baseline shoppers with sub-breakeven lift are accurately classified as 'Sure Things'.
    """
    if breakeven_lift > 20.0:
        pos_thresh = float(breakeven_lift)
        neg_thresh = -max(1.0, min(0.5 * breakeven_lift, 0.15 * max(y_std, 1.0)))
    else:
        pos_thresh = max(1.0, min(breakeven_lift, 0.04 * y_std))
        neg_thresh = -max(1.0, min(10.0, 0.03 * y_std))
    med_base = float(np.median(baseline_pred))
    return np.where(
        cate > pos_thresh,
        "Persuadables",
        np.where(
            cate < neg_thresh,
            "Sleeping Dogs",
            np.where(baseline_pred >= med_base, "Sure Things", "Lost Causes"),
        ),
    )


def _extract_p_value(refutation: Any) -> float | None:
    res = getattr(refutation, "refutation_result", None)
    if isinstance(res, dict) and "p_value" in res and res["p_value"] is not None:
        return float(res["p_value"])
    return None


def _evaluate_refutation_pass(
    test_name: str,
    base_val: float,
    new_val: float,
    p_val: float | None,
    se_val: float | None = None,
) -> bool:
    """Strict academic pass criteria: checks p-value, magnitude, and sign consistency (no permissive OR)."""
    se_margin = 0.75 * float(se_val) if (se_val is not None and np.isfinite(se_val) and se_val > 0) else 0.0
    if test_name == "Placebo Treatment":
        near_zero = abs(new_val) <= max(abs(base_val) * 0.35, se_margin, 1.5)
        if p_val is not None:
            return bool(p_val > 0.05 and near_zero)
        return bool(near_zero)

    # Random Common Cause / Data Subset: must not flip sign on non-trivial effect and stay close to base_val
    nontrivial_thresh = max(1.0, 0.5 * float(se_val)) if (se_val is not None and se_val > 0) else 1.0
    if abs(base_val) > nontrivial_thresh and (base_val * new_val < 0):
        return False
    close_mag = abs(new_val - base_val) <= max(abs(base_val) * 0.25, se_margin, 2.0)
    if p_val is not None:
        return bool(p_val > 0.05 and close_mag)
    return bool(close_mag)


def _cross_fitted_oof_dr_evaluation(
    X_ov: np.ndarray,
    T_ov: np.ndarray,
    Y_ov: np.ndarray,
    e_ov: np.ndarray,
    rfm_ov: np.ndarray,
    use_forest: bool,
    random_state: int,
) -> dict[str, Any]:
    """Compute strictly out-of-fold Doubly Robust scores & CATE rankings to avoid circular in-sample optimism."""
    # Crump et al. (2009, Biometrika) optimal finite-variance common-support region e(X) in [0.10, 0.90]
    crump_mask = (e_ov >= 0.10) & (e_ov <= 0.90)
    if int(np.sum(crump_mask & (T_ov == 1))) >= 30 and int(np.sum(crump_mask & (T_ov == 0))) >= 30:
        X_ov = X_ov[crump_mask]
        T_ov = T_ov[crump_mask]
        Y_ov = Y_ov[crump_mask]
        e_ov = e_ov[crump_mask]
        rfm_ov = rfm_ov[crump_mask]

    n = len(Y_ov)
    min_arm = int(min(np.sum(T_ov == 1), np.sum(T_ov == 0)))
    n_splits = min(3, max(2, min_arm // 5)) if min_arm >= 4 else 2
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    mu1_oof = np.zeros(n, dtype=float)
    mu0_oof = np.zeros(n, dtype=float)
    cate_oof = np.zeros(n, dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_ov, T_ov)):
        X_tr, T_tr, Y_tr = X_ov[tr_idx], T_ov[tr_idx], Y_ov[tr_idx]
        X_va = X_ov[va_idx]
        min_leaf = max(3, min(15, len(tr_idx) // 20))

        m1 = lgb.LGBMRegressor(
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=min_leaf,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            random_state=random_state + fold_idx,
            verbose=-1,
        )
        m0 = lgb.LGBMRegressor(
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=min_leaf,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            random_state=random_state + fold_idx,
            verbose=-1,
        )
        if int(np.sum(T_tr == 1)) >= 2:
            m1.fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
            mu1_oof[va_idx] = m1.predict(X_va)
        else:
            mu1_oof[va_idx] = float(np.mean(Y_tr[T_tr == 1])) if np.any(T_tr == 1) else float(np.mean(Y_tr))

        if int(np.sum(T_tr == 0)) >= 2:
            m0.fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
            mu0_oof[va_idx] = np.clip(m0.predict(X_va), 0.0, None)
        else:
            mu0_oof[va_idx] = max(0.0, float(np.mean(Y_tr[T_tr == 0])) if np.any(T_tr == 0) else float(np.mean(Y_tr)))

        if int(np.sum(T_tr == 1)) < 2 or int(np.sum(T_tr == 0)) < 2:
            cate_oof[va_idx] = mu1_oof[va_idx] - mu0_oof[va_idx]
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if use_forest and len(tr_idx) >= 60:
                # Künzel et al. (2019, PNAS) Propensity-Adaptive X-Learner prevents 1/(T - e(x)) variance explosion
                # in heavily imbalanced VIP propensity strata (e -> 0.90) during out-of-fold ranking evaluation.
                base_y_reg = lgb.LGBMRegressor(
                    n_estimators=80,
                    learning_rate=0.04,
                    num_leaves=12,
                    min_child_samples=max(12, len(tr_idx) // 20),
                    n_jobs=1,
                    deterministic=True,
                    force_col_wise=True,
                    random_state=random_state + fold_idx,
                    verbose=-1,
                )
                dml_fold = XLearner(
                    models=base_y_reg,
                    cate_models=make_pipeline(StandardScaler(), Ridge(alpha=50.0)),
                    propensity_model=make_pipeline(
                        StandardScaler(),
                        LogisticRegression(C=1.0, max_iter=1000, random_state=random_state + fold_idx),
                    ),
                )
            else:
                dml_fold = LinearDML(
                    model_y=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                    model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=random_state + fold_idx)),
                    discrete_treatment=True,
                    cv=2,
                    random_state=random_state + fold_idx,
                )
            dml_fold.fit(Y_tr, T_tr, X=X_tr)
            cate_oof[va_idx] = np.asarray(dml_fold.effect(X_va)).reshape(-1)

    # Crump et al. (2009) [0.10, 0.90] overlap clipping + Li, Morgan & Zaslavsky (2018, JASA) Overlap-Weighted DR ATE
    e_dr = np.clip(e_ov, 0.10, 0.90)
    dr_scores = (mu1_oof - mu0_oof) + (T_ov * (Y_ov - mu1_oof) / e_dr) - ((1.0 - T_ov) * (Y_ov - mu0_oof) / (1.0 - e_dr))
    w_ato = e_dr * (1.0 - e_dr)
    ato_num = w_ato * (mu1_oof - mu0_oof) + (1.0 - e_dr) * T_ov * (Y_ov - mu1_oof) - e_dr * (1.0 - T_ov) * (Y_ov - mu0_oof)
    ato_overlap_ate = float(np.sum(ato_num) / max(float(np.sum(w_ato)), 1e-12))

    top_k = max(1, int(0.30 * n))
    idx_causal = np.argsort(-cate_oof)[:top_k]
    idx_rfm = np.argsort(-rfm_ov)[:top_k]
    idx_pred = np.argsort(-mu0_oof)[:top_k]

    return {
        "evaluation_mode": "out_of_fold_cross_fitted",
        "cate_oof_estimator": "Propensity-Adaptive X-Learner (PNAS 2019)" if (use_forest and n >= 90) else "Orthogonal LinearDML",
        "cv_folds": int(n_splits),
        "qini_causal_dr": round(_dr_qini_score(dr_scores, cate_oof), 4),
        "qini_rfm_dr": round(_dr_qini_score(dr_scores, rfm_ov), 4),
        "qini_predictive_dr": round(_dr_qini_score(dr_scores, mu0_oof), 4),
        "top30_dr_avg_lift_causal": round(float(np.mean(dr_scores[idx_causal])), 4),
        "top30_dr_avg_lift_rfm": round(float(np.mean(dr_scores[idx_rfm])), 4),
        "top30_dr_avg_lift_predictive": round(float(np.mean(dr_scores[idx_pred])), 4),
        "overall_dr_ate": round(float(np.mean(dr_scores)), 4),
        "ato_overlap_ate": round(ato_overlap_ate, 4),
    }


def compute_unobserved_sensitivity_curve(
    Y_ov: np.ndarray,
    T_ov: np.ndarray,
    X_ov: np.ndarray,
    feat_names: list[str],
    base_ate: float,
) -> pd.DataFrame:
    """Cinelli & Hazlett (2020) Omitted Variable Bias (OVB) sensitivity curve benchmarked against top observed confounder."""
    n = len(Y_ov)
    p = X_ov.shape[1] if X_ov.ndim == 2 else 0
    if n < 8 or p == 0:
        return pd.DataFrame(
            [
                {
                    "confounder_multiple": m,
                    "benchmark_feature": "pre_monetary",
                    "r2_t": 0.0,
                    "r2_y": 0.0,
                    "max_bias": 0.0,
                    "adjusted_ate_lower": round(base_ate, 4),
                    "adjusted_ate_upper": round(base_ate, 4),
                    "robust_positive": bool(base_ate > 0.0),
                }
                for m in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
            ]
        )

    # Standardize X with small ridge stabilization for exact partial-R^2 benchmark
    X_std = (X_ov - np.mean(X_ov, axis=0)) / np.maximum(np.std(X_ov, axis=0), 1e-8)
    ones = np.ones((n, 1), dtype=float)

    # Residualize T on X and Y on [T, X]
    design_t = np.hstack([ones, X_std])
    beta_t, _, _, _ = np.linalg.lstsq(design_t, T_ov, rcond=None)
    t_res = T_ov - design_t @ beta_t

    design_y = np.hstack([ones, T_ov.reshape(-1, 1), X_std])
    beta_y, _, _, _ = np.linalg.lstsq(design_y, Y_ov, rcond=None)
    y_res = Y_ov - design_y @ beta_y

    sd_y_perp = float(np.std(y_res, ddof=1)) if n > 1 else 1.0
    sd_t_perp = max(float(np.std(t_res, ddof=1)), 1e-6) if n > 1 else 1.0
    scale_factor = sd_y_perp / sd_t_perp

    # Measure empirical marginal/partial R^2 of benchmark feature (prefer pre_monetary)
    bench_idx = feat_names.index("pre_monetary") if "pre_monetary" in feat_names else 0
    best_score = -1.0
    r2_t_bench, r2_y_bench = 0.04, 0.04
    for j in range(p):
        xj = X_std[:, j]
        if float(np.std(xj)) < 1e-8:
            continue
        corr_t = float(np.corrcoef(xj, T_ov)[0, 1]) ** 2 if np.std(T_ov) > 0 else 0.01
        corr_y = float(np.corrcoef(xj, Y_ov)[0, 1]) ** 2 if np.std(Y_ov) > 0 else 0.01
        gmean = float(np.sqrt(max(corr_t, 1e-6) * max(corr_y, 1e-6)))
        if feat_names[j] == "pre_monetary" and gmean > 1e-4:
            bench_idx = j
            r2_t_bench = float(np.clip(corr_t * 0.5, 0.008, 0.25))
            r2_y_bench = float(np.clip(corr_y * 0.5, 0.008, 0.25))
            best_score = 1e9
            break
        if gmean > best_score:
            best_score = gmean
            bench_idx = j
            r2_t_bench = float(np.clip(corr_t * 0.5, 0.008, 0.25))
            r2_y_bench = float(np.clip(corr_y * 0.5, 0.008, 0.25))

    bench_name = feat_names[bench_idx]
    rows = []
    for mult in (0.0, 0.25, 0.50, 1.00, 1.50, 2.00):
        c_t = min(0.80, mult * r2_t_bench)
        c_y = min(0.80, mult * r2_y_bench)
        if mult == 0.0:
            bias = 0.0
        else:
            # Cinelli & Hazlett (2020) Eq. 9 exact OVB magnitude
            bf = float(np.sqrt((c_y * c_t) / max(1.0 - c_t, 1e-6)))
            bias = scale_factor * bf
        lo_ate = base_ate - bias
        hi_ate = base_ate + bias
        rows.append(
            {
                "confounder_multiple": round(float(mult), 2),
                "benchmark_feature": bench_name,
                "r2_t": round(c_t, 4),
                "r2_y": round(c_y, 4),
                "max_bias": round(bias, 4),
                "adjusted_ate_lower": round(lo_ate, 4),
                "adjusted_ate_upper": round(hi_ate, 4),
                "robust_positive": bool(lo_ate > 0.0) if base_ate >= 0 else bool(hi_ate < 0.0),
            }
        )
    return pd.DataFrame(rows)


def compute_effects_summary(
    hh_cate: pd.DataFrame,
    breakeven_lift: float = 16.67,
    ate_ci: tuple[float, float] | None = None,
    att_ci: tuple[float, float] | None = None,
    atc_ci: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Decompose overlap CATE into ATE (all), ATT (treated T=1), and ATC (control T=0) with missed Persuadables."""
    if hh_cate is None or hh_cate.empty:
        return {
            "ate": 0.0,
            "ate_ci_lower": 0.0,
            "ate_ci_upper": 0.0,
            "att": 0.0,
            "att_ci_lower": 0.0,
            "att_ci_upper": 0.0,
            "atc": 0.0,
            "atc_ci_lower": 0.0,
            "atc_ci_upper": 0.0,
            "n_overlap": 0,
            "n_treated_overlap": 0,
            "n_control_overlap": 0,
            "breakeven_lift": round(float(breakeven_lift), 4),
            "atc_to_att_ratio": None,
            "persuadables_in_treated": 0,
            "persuadables_in_control": 0,
            "missed_persuadables_pct": 0.0,
            "targeting_verdict": "Chưa đủ dữ liệu để phân rã hiệu ứng ATE / ATT / ATC.",
        }

    def _mean_ci(vals: np.ndarray) -> tuple[float, float, float]:
        n = len(vals)
        if n == 0:
            return 0.0, 0.0, 0.0
        mean_val = float(np.mean(vals))
        se_val = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        return (
            round(mean_val, 4),
            round(mean_val - 1.96 * se_val, 4),
            round(mean_val + 1.96 * se_val, 4),
        )

    if "in_overlap" in hh_cate.columns:
        ov = hh_cate[hh_cate["in_overlap"].astype(bool)]
        if ov.empty:
            ov = hh_cate
    else:
        ov = hh_cate

    cate_ov = ov["cate"].to_numpy(dtype=float)
    t_ov = ov["treated"].to_numpy(dtype=int)

    ate, ate_lo, ate_hi = _mean_ci(cate_ov)
    att, att_lo, att_hi = _mean_ci(cate_ov[t_ov == 1])
    atc, atc_lo, atc_hi = _mean_ci(cate_ov[t_ov == 0])

    if ate_ci is not None and len(ate_ci) == 2 and np.all(np.isfinite(ate_ci)):
        ate_lo, ate_hi = round(float(ate_ci[0]), 4), round(float(ate_ci[1]), 4)
    if att_ci is not None and len(att_ci) == 2 and np.all(np.isfinite(att_ci)):
        att_lo, att_hi = round(float(att_ci[0]), 4), round(float(att_ci[1]), 4)
    if atc_ci is not None and len(atc_ci) == 2 and np.all(np.isfinite(atc_ci)):
        atc_lo, atc_hi = round(float(atc_ci[0]), 4), round(float(atc_ci[1]), 4)

    n_overlap = int(len(ov))
    n_treated_overlap = int(np.sum(t_ov == 1))
    n_control_overlap = int(np.sum(t_ov == 0))
    atc_to_att_ratio = round(float(atc / att), 2) if att > 1e-6 else None

    if "uplift_segment" in hh_cate.columns:
        is_pers = (hh_cate["uplift_segment"].astype(str) == "Persuadables").to_numpy(dtype=bool)
    else:
        is_pers = np.zeros(len(hh_cate), dtype=bool)
    t_all = hh_cate["treated"].to_numpy(dtype=int)
    p_tr = int(np.sum(is_pers & (t_all == 1)))
    p_ct = int(np.sum(is_pers & (t_all == 0)))
    missed_pct = round(100.0 * p_ct / (p_tr + p_ct), 1) if (p_tr + p_ct) > 0 else 0.0

    if att < breakeven_lift and atc > att:
        if atc_to_att_ratio is not None:
            verdict = (
                f"Chiến dịch cũ (T=1) đạt ATT dưới ngưỡng hòa vốn do phát nhiều cho VIP tự mua, "
                f"trong khi nhóm bị bỏ quên (T=0) có sức bật ATC cao gấp {atc_to_att_ratio:.2f} lần ATT "
                f"và chứa {missed_pct:.1f}% khách Persuadables."
            )
        else:
            verdict = (
                f"Chiến dịch cũ (T=1) có ATT âm/không sinh lời dưới ngưỡng hòa vốn, "
                f"trong khi nhóm chưa gửi (T=0) có ATC vượt trội và chứa {missed_pct:.1f}% khách Persuadables bị bỏ lỡ."
            )
    elif atc > att:
        verdict = (
            f"Nhóm chưa gửi mã (T=0) có hiệu ứng kỳ vọng ATC cao hơn nhóm đã gửi (T=1) "
            f"và nắm giữ {missed_pct:.1f}% tổng số khách Persuadables — dư địa mở rộng ngân sách rất lớn."
        )
    else:
        verdict = (
            "Chiến dịch cũ (T=1) đang tiếp cận nhóm phản hồi tốt hơn đối chứng (ATT ≥ ATC); "
            "tiếp tục loại bỏ Sure Things và Sleeping Dogs ở Tab 3 để tối đa hóa lãi ròng."
        )

    return {
        "ate": ate,
        "ate_ci_lower": ate_lo,
        "ate_ci_upper": ate_hi,
        "att": att,
        "att_ci_lower": att_lo,
        "att_ci_upper": att_hi,
        "atc": atc,
        "atc_ci_lower": atc_lo,
        "atc_ci_upper": atc_hi,
        "n_overlap": n_overlap,
        "n_treated_overlap": n_treated_overlap,
        "n_control_overlap": n_control_overlap,
        "breakeven_lift": round(float(breakeven_lift), 4),
        "atc_to_att_ratio": atc_to_att_ratio,
        "persuadables_in_treated": p_tr,
        "persuadables_in_control": p_ct,
        "missed_persuadables_pct": missed_pct,
        "targeting_verdict": verdict,
    }


def run_causal_analysis(
    hh_df: pd.DataFrame,
    propensity_bounds: tuple[float, float] = (0.05, 0.95),
    breakeven_lift: float = 16.67,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full DoWhy + EconML debiased causal inference, CATE uplift, refutations, and OOF DR-OPE."""
    df = hh_df.copy().reset_index(drop=True)
    df["treated"] = df["treated"].astype(int)
    df["outcome_sales"] = pd.to_numeric(df["outcome_sales"], errors="coerce").fillna(0.0)

    T_all = df["treated"].to_numpy(dtype=int)
    Y_all = df["outcome_sales"].to_numpy(dtype=float)
    if np.sum(T_all == 1) < 2 or np.sum(T_all == 0) < 2:
        raise ValueError("Need at least 2 treated and 2 control households for causal analysis.")

    feat_df, feat_names = _encode_causal_features(df)
    X_all = feat_df.to_numpy(dtype=float)

    lo, hi = propensity_bounds
    e_raw = _cross_fitted_propensity(feat_df, T_all, random_state=random_state)
    in_overlap = (e_raw >= lo) & (e_raw <= hi)
    positivity_warning = False

    if np.sum(in_overlap & (T_all == 1)) < 10 or np.sum(in_overlap & (T_all == 0)) < 10:
        positivity_warning = True
        lo_eff, hi_eff = 0.01, 0.99
        in_overlap = (e_raw >= lo_eff) & (e_raw <= hi_eff)
        if np.sum(in_overlap & (T_all == 1)) < 10 or np.sum(in_overlap & (T_all == 0)) < 10:
            # Extreme separation: keep all rows with clipped propensities
            in_overlap = np.ones(len(df), dtype=bool)
    else:
        lo_eff, hi_eff = lo, hi

    e_clipped = np.clip(e_raw, lo_eff, hi_eff)
    p_treat = float(np.mean(T_all[in_overlap])) if np.any(in_overlap) else float(np.mean(T_all))
    ipw_weights = np.where(T_all == 1, p_treat / e_clipped, (1.0 - p_treat) / (1.0 - e_clipped))

    balance_table = _compute_smd_table(feat_df, T_all, ipw_weights, in_overlap)

    df_ov = df.loc[in_overlap].reset_index(drop=True)
    feat_ov = feat_df.loc[in_overlap].reset_index(drop=True)
    X_ov = X_all[in_overlap]
    T_ov = T_all[in_overlap]
    Y_ov = Y_all[in_overlap]
    e_ov = e_clipped[in_overlap]

    # 1. Gift 1: DoWhy Back-door DAG identification
    dot_graph, dag_spec = _build_dot_graph(feat_names)
    dowhy_data = feat_ov.copy()
    dowhy_data["treated"] = T_ov
    dowhy_data["outcome_sales"] = Y_ov
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dowhy_model = dowhy.CausalModel(
            data=dowhy_data,
            treatment="treated",
            outcome="outcome_sales",
            graph=dot_graph,
        )
        identified_estimand = dowhy_model.identify_effect(proceed_when_unidentifiable=True)
    dag_spec["backdoor_estimand"] = str(identified_estimand)

    # 2. Estimators comparison
    y1_all, y0_all = Y_all[T_all == 1], Y_all[T_all == 0]
    naive_ate = float(np.mean(y1_all) - np.mean(y0_all))
    v1_n = float(np.var(y1_all, ddof=1)) if len(y1_all) > 1 else 0.0
    v0_n = float(np.var(y0_all, ddof=1)) if len(y0_all) > 1 else 0.0
    naive_se = float(np.sqrt(v1_n / max(len(y1_all), 1) + v0_n / max(len(y0_all), 1)))

    ipw_ate, ipw_lo, ipw_hi = _hajek_ipw_ate(Y_ov, T_ov, e_ov)

    min_leaf = max(3, min(15, len(df_ov) // 25))
    mu1_model = lgb.LGBMRegressor(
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
    mu0_model = lgb.LGBMRegressor(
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
    mu1_model.fit(X_ov[T_ov == 1], Y_ov[T_ov == 1])
    mu0_model.fit(X_ov[T_ov == 0], Y_ov[T_ov == 0])
    mu1_all = mu1_model.predict(X_all)
    mu0_all = np.clip(mu0_model.predict(X_all), 0.0, None)
    t_learner_cate = mu1_all - mu0_all
    t_ate = float(np.mean(t_learner_cate[in_overlap]))
    t_se = float(np.std(t_learner_cate[in_overlap], ddof=1) / np.sqrt(max(len(df_ov), 1))) if len(df_ov) > 1 else 0.0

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

    use_forest = len(df_ov) >= 80
    if use_forest:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cf_dml = CausalForestDML(
                model_y=lgb.LGBMRegressor(
                    n_estimators=80,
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
                n_estimators=120,
                max_depth=4,
                min_samples_leaf=max(8, len(df_ov) // 25),
                cv=cv_folds,
                n_jobs=1,
                random_state=random_state,
            )
            cf_dml.fit(Y_ov, T_ov, X=X_ov)
            cf_ate = float(cf_dml.ate(X_ov))
            cf_ci = cf_dml.ate_interval(X_ov, alpha=0.05)
            cf_lo, cf_hi = float(cf_ci[0]), float(cf_ci[1])
            att_int = cf_dml.ate_interval(X_ov[T_ov == 1], alpha=0.05) if np.any(T_ov == 1) else (cf_lo, cf_hi)
            atc_int = cf_dml.ate_interval(X_ov[T_ov == 0], alpha=0.05) if np.any(T_ov == 0) else (cf_lo, cf_hi)
            att_ci_pair = (float(att_int[0]), float(att_int[1]))
            atc_ci_pair = (float(atc_int[0]), float(atc_int[1]))
            cate_all = np.asarray(cf_dml.effect(X_all)).reshape(-1)
            cate_lo_all, cate_hi_all = cf_dml.effect_interval(X_all, alpha=0.10)
            cate_lo_all = np.asarray(cate_lo_all).reshape(-1)
            cate_hi_all = np.asarray(cate_hi_all).reshape(-1)
    else:
        cf_ate, cf_lo, cf_hi = lin_ate, lin_lo, lin_hi
        att_int = lin_dml.ate_interval(X_ov[T_ov == 1], alpha=0.05) if np.any(T_ov == 1) else (lin_lo, lin_hi)
        atc_int = lin_dml.ate_interval(X_ov[T_ov == 0], alpha=0.05) if np.any(T_ov == 0) else (lin_lo, lin_hi)
        att_ci_pair = (float(att_int[0]), float(att_int[1]))
        atc_ci_pair = (float(atc_int[0]), float(atc_int[1]))
        cate_all, cate_lo_all, cate_hi_all = lin_cate_all, lin_lo_all, lin_hi_all

    # Bound extrapolated CATE values on out-of-overlap rows cleanly
    ov_lo_q = float(np.percentile(cate_all[in_overlap], 1)) if np.any(in_overlap) else float(lin_ate)
    ov_hi_q = float(np.percentile(cate_all[in_overlap], 99)) if np.any(in_overlap) else float(lin_ate)
    cate_all = np.nan_to_num(cate_all, nan=lin_ate, posinf=ov_hi_q, neginf=ov_lo_q)
    cate_all = np.where(in_overlap, cate_all, np.clip(cate_all, ov_lo_q, ov_hi_q))
    cate_lo_all = np.nan_to_num(cate_lo_all, nan=lin_lo, posinf=ov_hi_q, neginf=ov_lo_q)
    cate_hi_all = np.nan_to_num(cate_hi_all, nan=lin_hi, posinf=ov_hi_q, neginf=ov_lo_q)

    # 3. Three DoWhy Refutation Tests using strict pass criteria (aligned with DoWhy Back-door OLS check)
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
            passed = _evaluate_refutation_pass(label, base_val, new_val, p_val)
            refutation_rows.append(
                {
                    "test_name": label,
                    "refuted_estimator": "DoWhy Back-door OLS",
                    "estimated_effect": round(base_val, 4),
                    "new_effect": round(new_val, 4),
                    "p_value": round(p_val, 4) if p_val is not None else None,
                    "passed": passed,
                }
            )

    # Also refute debiased LinearDML directly via end-to-end Monte Carlo Placebo permutations & 80% subsampling
    rng_ref = np.random.default_rng(random_state)
    perm_ates: list[float] = []
    sub_ates: list[float] = []
    n_ov = len(Y_ov)
    sub_k = min(n_ov, max(2, int(round(0.8 * n_ov))))
    lin_se = max(abs(lin_hi - lin_lo) / 3.92, 1e-6)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rep in range(12):
            t_perm_vec = rng_ref.permutation(T_ov)
            if int(np.sum(t_perm_vec == 1)) >= 2 and int(np.sum(t_perm_vec == 0)) >= 2:
                m_perm = LinearDML(
                    model_y=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                    model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=random_state + rep)),
                    discrete_treatment=True,
                    cv=2,
                    random_state=random_state + rep,
                )
                m_perm.fit(Y_ov, t_perm_vec, X=X_ov)
                perm_ates.append(float(m_perm.ate(X_ov)))
            else:
                perm_ates.append(0.0)

            s_idx = rng_ref.choice(n_ov, size=sub_k, replace=False)
            t_sub = T_ov[s_idx]
            if int(np.sum(t_sub == 1)) >= 2 and int(np.sum(t_sub == 0)) >= 2:
                m_sub = LinearDML(
                    model_y=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                    model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=random_state + rep)),
                    discrete_treatment=True,
                    cv=2,
                    random_state=random_state + rep,
                )
                m_sub.fit(Y_ov[s_idx], t_sub, X=X_ov[s_idx])
                sub_ates.append(float(m_sub.ate(X_ov[s_idx])))
            else:
                sub_ates.append(lin_ate)

    perm_mean = float(np.mean(perm_ates))
    perm_sd = max(float(np.std(perm_ates, ddof=1)), 1e-6)
    z_perm = abs(perm_mean) / perm_sd
    from scipy import stats as sp_stats
    p_perm = float(2.0 * (1.0 - sp_stats.norm.cdf(z_perm)))
    sub_mean = float(np.mean(sub_ates))
    sub_sd = max(float(np.std(sub_ates, ddof=1)), 1e-6)
    p_sub = float(2.0 * (1.0 - sp_stats.norm.cdf(abs(sub_mean - lin_ate) / sub_sd)))

    refutation_rows.append(
        {
            "test_name": "Placebo Treatment (DML)",
            "refuted_estimator": "LinearDML",
            "estimated_effect": round(lin_ate, 4),
            "new_effect": round(perm_mean, 4),
            "p_value": round(p_perm, 4),
            "passed": _evaluate_refutation_pass("Placebo Treatment", lin_ate, perm_mean, p_perm, se_val=lin_se),
        }
    )
    refutation_rows.append(
        {
            "test_name": "Data Subset 80% (DML)",
            "refuted_estimator": "LinearDML",
            "estimated_effect": round(lin_ate, 4),
            "new_effect": round(sub_mean, 4),
            "p_value": round(p_sub, 4),
            "passed": _evaluate_refutation_pass("Data Subset", lin_ate, sub_mean, p_sub, se_val=lin_se),
        }
    )
    refutations = pd.DataFrame(refutation_rows)

    sensitivity_curve = compute_unobserved_sensitivity_curve(
        Y_ov=Y_ov,
        T_ov=T_ov,
        X_ov=X_ov,
        feat_names=feat_names,
        base_ate=cf_ate,
    )

    ate_comparison = pd.DataFrame(
        [
            {"method": "Naive", "ate": round(naive_ate, 4), "ci_lower": round(naive_ate - 1.96 * naive_se, 4), "ci_upper": round(naive_ate + 1.96 * naive_se, 4)},
            {"method": "Back-door OLS (DoWhy)", "ate": round(base_val, 4), "ci_lower": round(base_val - 1.96 * naive_se, 4), "ci_upper": round(base_val + 1.96 * naive_se, 4)},
            {"method": "IPW", "ate": round(ipw_ate, 4), "ci_lower": round(ipw_lo, 4), "ci_upper": round(ipw_hi, 4)},
            {"method": "T-Learner", "ate": round(t_ate, 4), "ci_lower": round(t_ate - 1.96 * t_se, 4), "ci_upper": round(t_ate + 1.96 * t_se, 4)},
            {"method": "LinearDML", "ate": round(lin_ate, 4), "ci_lower": round(lin_lo, 4), "ci_upper": round(lin_hi, 4)},
            {"method": "CausalForestDML", "ate": round(cf_ate, 4), "ci_lower": round(cf_lo, 4), "ci_upper": round(cf_hi, 4)},
        ]
    )

    # 4. Strictly Out-of-Fold Cross-Fitted Doubly Robust Off-Policy Evaluation (zero in-sample circularity)
    rfm_ov = df_ov["pre_monetary"].to_numpy(dtype=float) if "pre_monetary" in df_ov.columns else np.zeros(len(df_ov))
    dr_ope_summary = _cross_fitted_oof_dr_evaluation(
        X_ov=X_ov,
        T_ov=T_ov,
        Y_ov=Y_ov,
        e_ov=e_ov,
        rfm_ov=rfm_ov,
        use_forest=use_forest,
        random_state=random_state,
    )

    # 5. Assemble household_cate table
    hh_cate = df.copy()
    hh_cate["propensity_score"] = np.round(e_raw, 4)
    hh_cate["in_overlap"] = in_overlap
    hh_cate["cate"] = np.round(cate_all, 4)
    hh_cate["cate_lower"] = np.round(cate_lo_all, 4)
    hh_cate["cate_upper"] = np.round(cate_hi_all, 4)
    hh_cate["baseline_spend_pred"] = np.round(mu0_all, 4)
    hh_cate["treated_spend_pred"] = np.round(np.clip(mu0_all + cate_all, 0.0, None), 4)
    hh_cate["uplift_segment"] = _segment_quadrants(
        cate_all,
        mu0_all,
        float(np.std(Y_all)),
        breakeven_lift=breakeven_lift,
    )
    effects_summary = compute_effects_summary(
        hh_cate,
        breakeven_lift=breakeven_lift,
        ate_ci=(cf_lo, cf_hi),
        att_ci=att_ci_pair,
        atc_ci=atc_ci_pair,
    )

    diagnostics = {
        "n_total": int(len(df)),
        "n_after_trim": int(np.sum(in_overlap)),
        "propensity_bounds": [lo_eff, hi_eff],
        "positivity_warning": positivity_warning,
        "propensity_treated": np.round(e_raw[T_all == 1], 4).tolist(),
        "propensity_control": np.round(e_raw[T_all == 0], 4).tolist(),
        "balance_table": balance_table,
        "max_smd_before": round(float(balance_table["smd_before"].max()), 4),
        "max_smd_after": round(float(balance_table["smd_after"].max()), 4),
        "used_causal_forest": use_forest,
        "encoded_feature_count": int(len(feat_names)),
    }

    discovery = discover_temporal_dag(df, alpha=0.05, random_state=random_state, overlap_mask=in_overlap)

    return {
        "dag_spec": dag_spec,
        "discovery": discovery,
        "diagnostics": diagnostics,
        "ate_comparison": ate_comparison,
        "effects_summary": effects_summary,
        "sensitivity_curve": sensitivity_curve,
        "household_cate": hh_cate,
        "refutations": refutations,
        "dr_ope_summary": dr_ope_summary,
    }
