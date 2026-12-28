"""Temporal-Constrained Causal Discovery (Time Asymmetry + PC Conditional Independence + Greedy BIC Search)."""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations
from typing import Any
import warnings
from econml.dml import CausalForestDML, LinearDML
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CORE_CONFOUNDER_COLS: list[str] = [
    "pre_recency_days",
    "pre_frequency",
    "pre_monetary",
    "pre_avg_basket",
    "pre_coupon_redemptions",
    "pre_prior_campaigns",
    "pre_display_exposure",
    "pre_mailer_exposure",
]

ROLE_LABELS_VI: dict[str, str] = {
    "true_confounder": "Biến gây nhiễu thật (Z → T & Z → Y)",
    "outcome_driver": "Yếu tố dẫn dắt doanh số (chỉ Z → Y)",
    "selection_only": "Biến chỉ tác động gửi mã (chỉ Z → T)",
    "pruned": "Biến độc lập / Gián tiếp (Cắt cạnh trực tiếp)",
}

LINGAM_REJECTION_REASON: str = (
    "Không sử dụng LiNGAM tuyến tính thuần túy vì biến can thiệp `treated` là biến nhị phân (0/1) "
    "và doanh số bán lẻ lệch phải mạnh có nhiều điểm 0 — vi phạm giả định nhiễu cộng liên tục tuyến tính của LiNGAM "
    "(dễ sinh mũi tên ngược chiều vô lý `outcome_sales → treated`). Thay vào đó, CausalShield kết hợp "
    "Khóa 3 tầng Bất đối xứng Thời gian (Time Asymmetry) + Kiểm định Độc lập có Điều kiện (PC) + Tìm kiếm Tham lam tối ưu BIC (GES)."
)


def encode_discovery_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Encode pre-campaign features consistently with causal_core without circular imports."""
    feat = pd.DataFrame(index=df.index)
    for col in CORE_CONFOUNDER_COLS:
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

    clean_cols = {c: "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(c)) for c in feat.columns}
    feat = feat.rename(columns=clean_cols)
    non_const = [c for c in feat.columns if feat[c].nunique(dropna=True) > 1]
    if not non_const:
        non_const = list(feat.columns)
    return feat[non_const].astype(float), non_const


def _stabilize_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Apply selective log1p to heavy-tailed skewed columns (skew > 1.5) and standardize to unit variance."""
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        arr = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        uniq = np.unique(arr)
        if len(uniq) > 4 and np.min(arr) >= 0.0:
            sk = float(stats.skew(arr)) if np.std(arr) > 1e-12 else 0.0
            if sk > 1.5:
                arr = np.log1p(arr)
        sd = float(np.std(arr))
        if sd > 1e-12:
            arr = (arr - float(np.mean(arr))) / sd
        else:
            arr = np.zeros_like(arr)
        out[col] = arr
    return out


def _partial_corr_pvalue(x: np.ndarray, y: np.ndarray, cond: np.ndarray | None = None) -> tuple[float, float]:
    """Compute regularized partial correlation and two-sided Fisher-z p-value safely."""
    n = len(x)
    k = 0 if cond is None else (1 if cond.ndim == 1 else cond.shape[1])
    if n <= 3:
        return 0.0, 1.0

    if cond is not None and k > 0:
        c_mat = cond.reshape(n, -1)
        design = np.column_stack([np.ones(n), c_mat])
        gram = design.T @ design + 1e-7 * np.eye(design.shape[1])
        beta_x = np.linalg.solve(gram, design.T @ x)
        beta_y = np.linalg.solve(gram, design.T @ y)
        rx = x - design @ beta_x
        ry = y - design @ beta_y
    else:
        rx = x - float(np.mean(x))
        ry = y - float(np.mean(y))

    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-8 or sy < 1e-8:
        return 0.0, 1.0

    r = float(np.dot(rx, ry) / (n * sx * sy))
    r_clipped = float(np.clip(r, -0.99999, 0.99999))
    dof = max(1.0, float(n - k - 3))
    z_stat = 0.5 * np.log((1.0 + abs(r_clipped)) / (1.0 - abs(r_clipped))) * np.sqrt(dof)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(z_stat)))
    return r_clipped, p_val


def _intra_z_subtier(col: str) -> int:
    """Generative sub-tier inside pre-campaign Z to break Markov equivalence without cycles."""
    if col.startswith(("age_", "income_", "cluster_")) or col == "has_demographics":
        return 0
    if col in {"pre_display_exposure", "pre_mailer_exposure", "pre_prior_campaigns"}:
        return 1
    if col in {"pre_recency_days", "pre_frequency", "pre_avg_basket", "pre_coupon_redemptions"}:
        return 2
    if col == "pre_monetary":
        return 3
    return 2


def _creates_cycle(edges: set[tuple[str, str]], u: str, v: str) -> bool:
    """Return True if adding directed edge u -> v creates a directed cycle."""
    if u == v:
        return True
    adj: dict[str, list[str]] = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
    q = deque([v])
    seen = {v}
    while q:
        cur = q.popleft()
        if cur == u:
            return True
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return False


def _gaussian_bic(y: np.ndarray, X_parents: np.ndarray | None) -> float:
    n = max(len(y), 1)
    if X_parents is None or X_parents.shape[1] == 0:
        rss = float(np.sum((y - float(np.mean(y))) ** 2))
        k_params = 1
    else:
        design = np.column_stack([np.ones(n), X_parents])
        gram = design.T @ design + 1e-6 * np.eye(design.shape[1])
        beta = np.linalg.solve(gram, design.T @ y)
        resid = y - design @ beta
        rss = float(np.sum(resid ** 2))
        k_params = design.shape[1]
    mse = max(rss / n, 1e-10)
    return float(n * np.log(mse) + k_params * np.log(max(n, 2)))


def _binary_bic(t: np.ndarray, X_parents: np.ndarray | None) -> float:
    n = max(len(t), 1)
    p_bar = float(np.clip(np.mean(t), 1e-6, 1.0 - 1e-6))
    if X_parents is None or X_parents.shape[1] == 0 or n < 12 or np.sum(t == 1) < 3 or np.sum(t == 0) < 3:
        if X_parents is not None and X_parents.shape[1] > 0 and n < 12:
            return _gaussian_bic(t.astype(float), X_parents)
        ll = float(np.sum(t * np.log(p_bar) + (1.0 - t) * np.log(1.0 - p_bar)))
        return float(-2.0 * ll + 1.0 * np.log(max(n, 2)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(C=10.0, max_iter=400, solver="lbfgs")
        clf.fit(X_parents, t.astype(int))
        probs = np.clip(clf.predict_proba(X_parents)[:, 1], 1e-6, 1.0 - 1e-6)
    ll = float(np.sum(t * np.log(probs) + (1.0 - t) * np.log(1.0 - probs)))
    k_params = X_parents.shape[1] + 1
    return float(-2.0 * ll + k_params * np.log(max(n, 2)))


def _greedy_bic_select_parents(
    target_vec: np.ndarray,
    cand_df: pd.DataFrame,
    candidates: list[str],
    is_binary: bool = False,
) -> tuple[list[str], dict[str, float], float]:
    """Forward-Backward Greedy BIC parent selection (Trick 2: GES + Occam's Razor)."""
    scorer = _binary_bic if is_binary else _gaussian_bic
    base_bic = scorer(target_vec, None)
    selected: list[str] = []
    cur_bic = base_bic

    # Forward addition phase
    remaining = list(candidates)
    while remaining:
        best_col = None
        best_bic = cur_bic
        for col in remaining:
            trial = selected + [col]
            b_val = scorer(target_vec, cand_df[trial].to_numpy(dtype=float))
            if b_val < best_bic - 1e-6:
                best_bic = b_val
                best_col = col
        if best_col is None:
            break
        selected.append(best_col)
        remaining.remove(best_col)
        cur_bic = best_bic

    # Backward pruning phase
    improved = True
    while improved and len(selected) > 0:
        improved = False
        for col in list(selected):
            trial = [c for c in selected if c != col]
            X_tr = cand_df[trial].to_numpy(dtype=float) if trial else None
            b_val = scorer(target_vec, X_tr)
            if b_val <= cur_bic + 1e-6:
                selected.remove(col)
                cur_bic = b_val
                improved = True
                break

    # Compute individual edge contribution (delta BIC when edge is added vs omitted from final model)
    deltas: dict[str, float] = {}
    full_X = cand_df[selected].to_numpy(dtype=float) if selected else None
    final_bic = scorer(target_vec, full_X)
    for col in candidates:
        if col in selected:
            without = [c for c in selected if c != col]
            X_wo = cand_df[without].to_numpy(dtype=float) if without else None
            deltas[col] = float(final_bic - scorer(target_vec, X_wo))  # Negative = edge improves (lowers) BIC
        else:
            with_col = selected + [col]
            deltas[col] = float(scorer(target_vec, cand_df[with_col].to_numpy(dtype=float)) - final_bic)

    return selected, deltas, float(base_bic - final_bic)


def _discover_intra_z_edges(
    z_stab: pd.DataFrame,
    z_cols: list[str],
    alpha: float,
    max_cond_size: int,
) -> tuple[list[dict[str, Any]], int]:
    """Run PC skeleton pruning + collider/sub-tier orientation + BIC verification inside pre-campaign Tier 1."""
    # Focus intra-Z structure discovery on primary behavioral & top contextual nodes (<= 12) for instant speed
    active_z = z_cols[:12]
    m = len(active_z)
    n_cand = m * (m - 1) // 2
    if m < 2 or len(z_stab) < 10:
        return [], n_cand

    undirected: set[frozenset[str]] = {frozenset((a, b)) for a, b in combinations(active_z, 2)}
    sep_sets: dict[frozenset[str], tuple[str, ...]] = {}
    edge_stats: dict[frozenset[str], tuple[float, float]] = {}

    def _neighbors(node: str) -> list[str]:
        return [o for o in active_z if o != node and frozenset((node, o)) in undirected]

    for cond_sz in range(0, max_cond_size + 1):
        for a, b in list(combinations(active_z, 2)):
            pair = frozenset((a, b))
            if pair not in undirected:
                continue
            adj_pool = [c for c in _neighbors(a) if c != b]
            if len(adj_pool) < cond_sz:
                continue
            pruned = False
            for cond_cols in combinations(adj_pool, cond_sz):
                cond_arr = z_stab[list(cond_cols)].to_numpy(dtype=float) if cond_cols else None
                r_val, p_val = _partial_corr_pvalue(
                    z_stab[a].to_numpy(dtype=float),
                    z_stab[b].to_numpy(dtype=float),
                    cond_arr,
                )
                edge_stats[pair] = (r_val, p_val)
                if p_val > alpha:
                    undirected.discard(pair)
                    sep_sets[pair] = cond_cols
                    pruned = True
                    break
            if pruned:
                continue

    directed: set[tuple[str, str]] = set()

    # Step 1: Orient unshielded colliders i -> k <- j when k not in sep_set(i, j)
    for k in active_z:
        nbrs = [u for u in active_z if u != k and frozenset((u, k)) in undirected]
        for i, j in combinations(nbrs, 2):
            if frozenset((i, j)) not in undirected:
                sep = sep_sets.get(frozenset((i, j)), ())
                if k not in sep:
                    if not _creates_cycle(directed, i, k) and not _creates_cycle(directed, j, k):
                        directed.add((i, k))
                        directed.add((j, k))

    # Step 2: Orient remaining undirected edges by generative sub-tier & BIC tie-break without cycles
    for pair in sorted(undirected, key=lambda fs: sorted(fs)):
        a, b = sorted(pair)
        if (a, b) in directed or (b, a) in directed:
            continue
        ta, tb = _intra_z_subtier(a), _intra_z_subtier(b)
        if ta < tb:
            src, dst = a, b
        elif tb < ta:
            src, dst = b, a
        else:
            src, dst = (a, b) if a < b else (b, a)
        if _creates_cycle(directed, src, dst):
            src, dst = dst, src
        if not _creates_cycle(directed, src, dst):
            # Keep edge only if it also reduces Gaussian BIC of dst (Occam's Razor filter)
            bic_0 = _gaussian_bic(z_stab[dst].to_numpy(dtype=float), None)
            bic_1 = _gaussian_bic(z_stab[dst].to_numpy(dtype=float), z_stab[[src]].to_numpy(dtype=float))
            if bic_1 < bic_0:
                directed.add((src, dst))

    out_edges = []
    for src, dst in sorted(directed):
        r_val, p_val = edge_stats.get(frozenset((src, dst)), (0.0, 0.0))
        out_edges.append(
            {
                "source": src,
                "target": dst,
                "edge_type": "intra_confounder",
                "weight": round(float(r_val), 4),
                "p_value": round(float(p_val), 5),
            }
        )
    return out_edges, n_cand


def _compute_ate_sensitivity(
    X_full: pd.DataFrame,
    T: np.ndarray,
    Y: np.ndarray,
    adj_cols: list[str],
    random_state: int,
    overlap_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare LinearDML ATE on discovered adjustment set vs conservative full back-door set."""
    n = len(Y)
    if n < 12 or np.sum(T == 1) < 3 or np.sum(T == 0) < 3:
        diff_means = float(np.mean(Y[T == 1]) - np.mean(Y[T == 0])) if (np.any(T == 1) and np.any(T == 0)) else 0.0
        return {
            "ate_discovered": round(diff_means, 4),
            "ate_full_backdoor": round(diff_means, 4),
            "abs_diff": 0.0,
            "discovered_feature_count": len(adj_cols),
            "full_feature_count": X_full.shape[1],
            "consistent": True,
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_f_all = X_full.to_numpy(dtype=float)
        if overlap_mask is not None and len(overlap_mask) == n:
            ov_mask = np.asarray(overlap_mask, dtype=bool)
        else:
            prop_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=random_state))
            prop_clf.fit(X_f_all, T)
            e_hat = prop_clf.predict_proba(X_f_all)[:, 1]
            ov_mask = (e_hat >= 0.05) & (e_hat <= 0.95)
            if int(np.sum(ov_mask & (T == 1))) < 10 or int(np.sum(ov_mask & (T == 0))) < 10:
                ov_mask = (e_hat >= 0.01) & (e_hat <= 0.99)
            if int(np.sum(ov_mask & (T == 1))) < 6 or int(np.sum(ov_mask & (T == 0))) < 6:
                ov_mask = np.ones(n, dtype=bool)

        X_f = X_f_all[ov_mask]
        T_ov = T[ov_mask]
        Y_ov = Y[ov_mask]
        eff_folds = 3 if len(Y_ov) >= 60 else 2

        use_cf = len(Y_ov) >= 80
        min_leaf = max(3, min(15, len(Y_ov) // 25))
        if use_cf:
            est_full = CausalForestDML(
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
                min_samples_leaf=max(8, len(Y_ov) // 25),
                cv=eff_folds,
                n_jobs=1,
                random_state=random_state,
            )
        else:
            est_full = LinearDML(
                model_y=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=random_state)),
                discrete_treatment=True,
                cv=eff_folds,
                random_state=random_state,
            )
        est_full.fit(Y_ov, T_ov, X=X_f)
        ate_full = float(est_full.ate(X_f))
        ci_full = est_full.ate_interval(X_f, alpha=0.05)
        ci_half = max(abs(float(ci_full[1]) - float(ci_full[0])) * 0.5, 1e-6)

        if len(adj_cols) == 0:
            ate_disc = float(np.mean(Y_ov[T_ov == 1]) - np.mean(Y_ov[T_ov == 0]))
        else:
            if use_cf:
                est_disc = CausalForestDML(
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
                    min_samples_leaf=max(8, len(Y_ov) // 25),
                    cv=eff_folds,
                    n_jobs=1,
                    random_state=random_state,
                )
            else:
                est_disc = LinearDML(
                    model_y=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                    model_t=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=random_state)),
                    discrete_treatment=True,
                    cv=eff_folds,
                    random_state=random_state,
                )
            X_d = X_full.loc[ov_mask, adj_cols].to_numpy(dtype=float)
            est_disc.fit(Y_ov, T_ov, X=X_d)
            ate_disc = float(est_disc.ate(X_d))

    abs_diff = abs(ate_disc - ate_full)
    tol = max(0.35 * abs(ate_full), 1.25 * ci_half, 1.0)
    return {
        "ate_discovered": round(ate_disc, 4),
        "ate_full_backdoor": round(ate_full, 4),
        "abs_diff": round(abs_diff, 4),
        "discovered_feature_count": int(len(adj_cols)),
        "full_feature_count": int(X_full.shape[1]),
        "consistent": bool(abs_diff <= tol),
    }


def discover_temporal_dag(
    hh_df: pd.DataFrame,
    alpha: float = 0.05,
    max_cond_size: int = 2,
    random_state: int = 42,
    overlap_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Discover data-driven retail causal DAG combining Time Asymmetry, PC CI tests, and Greedy BIC search."""
    df = hh_df.copy().reset_index(drop=True)
    T = pd.to_numeric(df["treated"], errors="coerce").fillna(0).astype(int).to_numpy()
    Y_raw = pd.to_numeric(df["outcome_sales"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    feat_df, z_cols = encode_discovery_features(df)
    z_stab = _stabilize_matrix(feat_df)
    y_sd = float(np.std(Y_raw))
    y_stab = (Y_raw - float(np.mean(Y_raw))) / y_sd if y_sd > 1e-12 else np.zeros_like(Y_raw)
    t_float = T.astype(float)

    # 1. Intra-Tier-1 PC + sub-tier + BIC discovery
    intra_edges, n_intra_cand = _discover_intra_z_edges(z_stab, z_cols, alpha=alpha, max_cond_size=max_cond_size)

    # 2. Trick 2 + Trick 1 Hybrid: Forward-Backward Greedy BIC parent search followed by PC Markov-blanket Fisher-z pruning.
    # Running GES BIC first prevents 3-way multiplicative RFM collinearity (log(M) = log(F) + log(B)) from canceling all 3 parents!
    bic_parents_T, delta_bic_T, bic_gain_T = _greedy_bic_select_parents(t_float, z_stab, z_cols, is_binary=True)

    z_plus_t = z_stab.copy()
    z_plus_t["treated"] = t_float
    raw_bic_parents_Y, delta_bic_Y, bic_gain_Y = _greedy_bic_select_parents(
        y_stab,
        z_plus_t,
        ["treated"] + z_cols,
        is_binary=False,
    )
    bic_parents_Y = [c for c in raw_bic_parents_Y if c != "treated"]

    p_t_map: dict[str, float] = {}
    r_t_map: dict[str, float] = {}
    p_y_map: dict[str, float] = {}
    r_y_map: dict[str, float] = {}

    for col in z_cols:
        # Condition on the selected sparse non-collinear parent blanket P_T^* \ {col}
        blanket_t = [c for c in bic_parents_T if c != col]
        cond_t = z_stab[blanket_t].to_numpy(dtype=float) if (blanket_t and len(df) > len(blanket_t) + 5) else None
        rk_t, pk_t = _partial_corr_pvalue(z_stab[col].to_numpy(dtype=float), t_float, cond_t)
        p_t_map[col] = pk_t
        r_t_map[col] = rk_t

        # Condition on (T, P_Y^* \ {col})
        blanket_y = [c for c in bic_parents_Y if c != col]
        if blanket_y and len(df) > len(blanket_y) + 6:
            cond_yk = np.column_stack([t_float, z_stab[blanket_y].to_numpy(dtype=float)])
        else:
            cond_yk = t_float.reshape(-1, 1)
        rk_y, pk_y = _partial_corr_pvalue(z_stab[col].to_numpy(dtype=float), y_stab, cond_yk)
        p_y_map[col] = pk_y
        r_y_map[col] = rk_y

    parents_T = [c for c in bic_parents_T if p_t_map[c] <= alpha]
    parents_Y = [c for c in bic_parents_Y if p_y_map[c] <= alpha]

    r_ty, p_ty = _partial_corr_pvalue(
        t_float,
        y_stab,
        z_stab[parents_Y].to_numpy(dtype=float) if (parents_Y and len(df) > len(parents_Y) + 5) else None,
    )

    # 4. Classify every pre-campaign feature into its discovered causal role
    set_T = set(parents_T)
    set_Y = set(parents_Y)
    true_confounders = [c for c in z_cols if c in set_T and c in set_Y]
    outcome_drivers = [c for c in z_cols if c not in set_T and c in set_Y]
    selection_only = [c for c in z_cols if c in set_T and c not in set_Y]
    pruned_features = [c for c in z_cols if c not in set_T and c not in set_Y]

    role_rows = []
    for col in z_cols:
        in_t = col in set_T
        in_y = col in set_Y
        if in_t and in_y:
            r_code = "true_confounder"
        elif in_y:
            r_code = "outcome_driver"
        elif in_t:
            r_code = "selection_only"
        else:
            r_code = "pruned"
        role_rows.append(
            {
                "feature": col,
                "role_code": r_code,
                "role_vi": ROLE_LABELS_VI[r_code],
                "has_edge_to_T": bool(in_t),
                "has_edge_to_Y": bool(in_y),
                "partial_r_T": round(float(r_t_map[col]), 4),
                "p_value_T": round(float(p_t_map[col]), 5),
                "partial_r_Y": round(float(r_y_map[col]), 4),
                "p_value_Y": round(float(p_y_map[col]), 5),
                "delta_bic_T": round(float(delta_bic_T.get(col, 0.0)), 2),
                "delta_bic_Y": round(float(delta_bic_Y.get(col, 0.0)), 2),
            }
        )

    role_priority = {"true_confounder": 0, "outcome_driver": 1, "selection_only": 2, "pruned": 3}
    variable_roles = pd.DataFrame(role_rows)
    if not variable_roles.empty:
        variable_roles["_ord"] = variable_roles["role_code"].map(role_priority)
        variable_roles = (
            variable_roles.sort_values(["_ord", "p_value_Y", "p_value_T"])
            .drop(columns=["_ord"])
            .reset_index(drop=True)
        )

    # 5. Assemble complete discovered acyclic DAG specification
    edges: list[dict[str, Any]] = list(intra_edges)
    for col in parents_T:
        edges.append(
            {
                "source": col,
                "target": "treated",
                "edge_type": "to_treatment",
                "weight": round(float(r_t_map[col]), 4),
                "p_value": round(float(p_t_map[col]), 5),
            }
        )
    for col in parents_Y:
        edges.append(
            {
                "source": col,
                "target": "outcome_sales",
                "edge_type": "to_outcome",
                "weight": round(float(r_y_map[col]), 4),
                "p_value": round(float(p_y_map[col]), 5),
            }
        )
    edges.append(
        {
            "source": "treated",
            "target": "outcome_sales",
            "edge_type": "causal_treatment",
            "weight": round(float(r_ty), 4),
            "p_value": round(float(p_ty), 5),
        }
    )

    n_candidate_edges = int(n_intra_cand + 2 * len(z_cols) + 1)
    adj_cols = true_confounders + outcome_drivers
    sensitivity = _compute_ate_sensitivity(
        X_full=feat_df,
        T=T,
        Y=Y_raw,
        adj_cols=adj_cols,
        random_state=random_state,
        overlap_mask=overlap_mask,
    )

    discovered_dag_spec = {
        "mode": "temporal_pc_ges_bic",
        "nodes": z_cols + ["treated", "outcome_sales"],
        "edges": edges,
        "confounders": z_cols,
        "true_confounders": true_confounders,
        "outcome_drivers": outcome_drivers,
        "selection_only": selection_only,
        "pruned_features": pruned_features,
        "treatment": "treated",
        "outcome": "outcome_sales",
        "n_candidate_edges": n_candidate_edges,
        "n_retained_edges": int(len(edges)),
        "n_intra_z_edges": int(len(intra_edges)),
        "bic_improvement": round(float(max(0.0, bic_gain_T) + max(0.0, bic_gain_Y)), 2),
        "treatment_outcome_p_value": round(float(p_ty), 5),
        "method_summary": "Temporal Tier Asymmetry (Z → T → Y) + PC Fisher-z Conditional Independence + Forward-Backward BIC Greedy Search",
        "lingam_rejection_reason": LINGAM_REJECTION_REASON,
        "sensitivity_check": sensitivity,
    }

    return {
        "discovered_dag_spec": discovered_dag_spec,
        "variable_roles": variable_roles,
    }
