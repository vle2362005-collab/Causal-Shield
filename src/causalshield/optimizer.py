"""Layer 4A: Filter-coupled budget-constrained Profit Optimizer with LCB Risk Control & Fairness Rebalancing."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from causalshield.fairness import run_fairness_audit


def _eval_strategy(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
    margin_rate: float,
    campaign_cost: float,
    strategy: str,
) -> dict[str, Any]:
    n_targeted = int(np.sum(selected_mask))
    total_cost = float(n_targeted * campaign_cost)
    inc_rev = float(np.sum(df.loc[selected_mask, "cate"].to_numpy(dtype=float))) if n_targeted > 0 else 0.0
    net_profit = inc_rev * margin_rate - total_cost
    roi_pct = (100.0 * net_profit / total_cost) if total_cost > 1e-12 else 0.0
    return {
        "strategy": strategy,
        "n_targeted": n_targeted,
        "total_cost": round(total_cost, 2),
        "expected_incremental_revenue": round(inc_rev, 2),
        "net_incremental_profit": round(net_profit, 2),
        "roi_pct": round(roi_pct, 2),
    }


def _rebalance_for_fairness(
    df: pd.DataFrame,
    base_mask: np.ndarray,
    eff_net_profit: np.ndarray,
    max_units: int,
    protected_cols: list[str],
    min_group_size: int,
    threshold: float,
) -> np.ndarray:
    """Minimize Price of Fairness while driving Disparate Impact >= threshold across all eligible subgroups.

    Uses an exact two-level Lyapunov potential (Phi = total DI shortfall below threshold,
    Psi = total selection-rate excess above min_rate / threshold) so multi-attribute ties never stall or cycle.
    """
    mask = base_mask.copy()
    n = len(df)
    if max_units <= 0 or n == 0:
        return mask

    is_aud = df["has_demographics"].astype(bool).to_numpy() if "has_demographics" in df.columns else np.ones(n, dtype=bool)
    exp_net = df["expected_net_profit"].to_numpy(dtype=float)

    # Pre-encode eligible subgroups per protected column for O(n) vectorized evaluations
    col_specs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for col in protected_cols:
        if col not in df.columns:
            continue
        vals = df[col].astype(str).to_numpy()
        valid = is_aud & (vals != "Unknown")
        if not np.any(valid):
            continue
        uniq, counts = np.unique(vals[valid], return_counts=True)
        elig_names = uniq[counts >= int(min_group_size)]
        if len(elig_names) == 0:
            continue
        name_to_id = {g: idx for idx, g in enumerate(elig_names)}
        codes = np.array([name_to_id.get(vals[i], -1) if valid[i] else -1 for i in range(n)], dtype=int)
        totals = np.array([int(np.sum(codes == idx)) for idx in range(len(elig_names))], dtype=float)
        col_specs.append((col, codes, totals))

    if not col_specs:
        return mask

    def _potential(m: np.ndarray) -> tuple[float, float, list[tuple[np.ndarray, np.ndarray, float, float]]]:
        phi_tot = 0.0
        psi_tot = 0.0
        details: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        for _, codes, totals in col_specs:
            active_codes = codes[m & (codes >= 0)]
            sel_counts = np.bincount(active_codes, minlength=len(totals)).astype(float)
            rates = sel_counts / totals
            max_r = float(np.max(rates))
            min_r = float(np.min(rates))
            if max_r <= 1e-12:
                di = np.ones_like(rates)
                phi_c = 0.0
                psi_c = 0.0
            else:
                # Match fairness.py round(round(rate, 4) / round(max_rate, 4), 4) semantics safely with tiny safety margin
                di = rates / max_r
                eff_thr = min(0.999, threshold + 5e-4)
                phi_c = float(np.sum(np.maximum(0.0, eff_thr - di)))
                psi_c = float(np.sum(np.maximum(0.0, rates - (min_r / eff_thr))))
            phi_tot += phi_c
            psi_tot += psi_c
            details.append((rates, di, max_r, min_r))
        return phi_tot, psi_tot, details

    max_iters = max(400, min(2000, n * 3))
    for _ in range(max_iters):
        if run_fairness_audit(
            df.assign(selected=mask),
            protected_cols=protected_cols,
            min_group_size=min_group_size,
            disparate_impact_threshold=threshold,
        )["overall_pass"]:
            break

        phi, psi, details = _potential(mask)
        if phi <= 1e-9:
            break

        cur_profit = float(np.sum(exp_net[mask]))
        cand_moves: list[tuple[bool, float, float, float, np.ndarray]] = []
        eff_thr = min(0.999, threshold + 5e-4)

        # Pre-identify over-represented leader rows across all columns for smart budget swaps
        over_cap_mask = np.zeros(n, dtype=bool)
        for (_, codes, _), (rates, _, _, min_r) in zip(col_specs, details):
            cap_r = min_r / eff_thr
            over_ids = np.where(rates > cap_r + 1e-9)[0]
            if len(over_ids) > 0:
                over_cap_mask |= np.isin(codes, over_ids)

        for (_, codes, _), (rates, di, max_r, min_r) in zip(col_specs, details):
            # 1. Boost top-3 unselected candidates in every violating subgroup (discovers intersectional wins)
            viol_groups = np.where(di < eff_thr)[0]
            for g_id in viol_groups:
                pool = np.where((codes == g_id) & (~mask))[0]
                if len(pool) == 0:
                    continue
                # Only boost rows whose expected net profit isn't severely destructive unless needed
                top_pool = pool[np.argsort(-eff_net_profit[pool])[:3]]
                for i_add in top_pool:
                    m_boost = mask.copy()
                    m_boost[int(i_add)] = True
                    if int(m_boost.sum()) > max_units:
                        # Swap out lowest-profit selected non-audited Unknown row or over-cap leader row
                        drop_pool = np.where(mask & (~is_aud))[0]
                        if len(drop_pool) == 0:
                            drop_pool = np.where(mask & over_cap_mask & (codes != g_id))[0]
                        if len(drop_pool) == 0:
                            continue
                        i_drop = int(drop_pool[np.argmin(eff_net_profit[drop_pool])])
                        m_boost[i_drop] = False
                    n_phi, n_psi, _ = _potential(m_boost)
                    d_prog = (phi - n_phi) + 0.20 * (psi - n_psi)
                    if (n_phi < phi - 1e-7) or (abs(n_phi - phi) <= 1e-7 and n_psi < psi - 1e-7):
                        n_prof = float(np.sum(exp_net[m_boost]))
                        loss = max(0.0, cur_profit - n_prof)
                        eff_score = (n_prof - cur_profit) if loss == 0.0 else (-loss / max(d_prog, 1e-5))
                        cand_moves.append((n_phi <= 1e-9, eff_score, -n_phi, n_prof, m_boost))

            # 2. Trim bottom-2 lowest-profit selected rows in every over-cap subgroup (resolves tied leaders cleanly)
            cap_r = min_r / eff_thr
            over_groups = np.where(rates > cap_r + 1e-9)[0]
            if len(over_groups) == 0 and max_r > 0:
                over_groups = np.where(rates >= max_r - 1e-7)[0]
            for g_id in over_groups:
                t_pool = np.where((codes == g_id) & mask)[0]
                if len(t_pool) == 0 or int(np.sum(mask & is_aud)) <= 1:
                    continue
                bot_pool = t_pool[np.argsort(eff_net_profit[t_pool])[:2]]
                for i_trim in bot_pool:
                    m_trim = mask.copy()
                    m_trim[int(i_trim)] = False
                    n_phi, n_psi, _ = _potential(m_trim)
                    d_prog = (phi - n_phi) + 0.20 * (psi - n_psi)
                    if (n_phi < phi - 1e-7) or (abs(n_phi - phi) <= 1e-7 and n_psi < psi - 1e-7):
                        n_prof = float(np.sum(exp_net[m_trim]))
                        loss = max(0.0, cur_profit - n_prof)
                        eff_score = (n_prof - cur_profit) if loss == 0.0 else (-loss / max(d_prog, 1e-5))
                        cand_moves.append((n_phi <= 1e-9, eff_score, -n_phi, n_prof, m_trim))

        if not cand_moves:
            break

        # Prioritize moves that immediately finish (n_phi == 0) with highest profit, else best fairness-per-dollar
        finished = [c for c in cand_moves if c[0]]
        if finished:
            finished.sort(key=lambda t: t[3], reverse=True)
            mask = finished[0][4]
            break
        cand_moves.sort(key=lambda t: (t[1], t[2], t[3]), reverse=True)
        mask = cand_moves[0][4]

    return mask


def optimize_promotion_budget(
    hh_cate: pd.DataFrame,
    budget: float,
    margin_rate: float = 0.30,
    campaign_cost: float = 5.0,
    store_cluster: str | None = None,
    department: str | None = None,
    risk_mode: str = "expected",
    conservatism_weight: float = 0.5,
    enforce_fairness: bool = False,
    fairness_cols: list[str] | None = None,
    disparate_impact_threshold: float = 0.80,
    min_group_size: int = 5,
) -> dict[str, Any]:
    """Allocate promotion budget across filtered households to maximize net incremental profit.

    Supports:
    - `risk_mode="expected"` (mean CATE) vs `"conservative"` (Lower-Confidence-Bound LCB policy).
    - `enforce_fairness=True` (Disparate Impact >= 0.80 quota rebalancing with Price of Fairness metric).
    """
    df = hh_cate.copy().reset_index(drop=True)
    if store_cluster and store_cluster != "ALL" and "primary_store_cluster" in df.columns:
        df = df[df["primary_store_cluster"] == store_cluster].reset_index(drop=True)
    if department and department != "ALL" and "primary_department" in df.columns:
        df = df[df["primary_department"] == department].reset_index(drop=True)

    n = len(df)
    cate_vec = df["cate"].to_numpy(dtype=float) if n > 0 else np.zeros(0, dtype=float)
    if risk_mode == "conservative" and n > 0 and "cate_lower" in df.columns:
        cate_lo = df["cate_lower"].to_numpy(dtype=float)
        eff_cate = cate_vec - float(conservatism_weight) * np.maximum(cate_vec - cate_lo, 0.0)
    else:
        eff_cate = cate_vec.copy()

    df["effective_cate"] = np.round(eff_cate, 4)
    df["expected_net_profit"] = cate_vec * margin_rate - campaign_cost
    eff_net_profit = eff_cate * margin_rate - campaign_cost

    max_units = int(np.floor(max(budget, 0.0) / campaign_cost)) if (budget > 0.0 and campaign_cost > 0.0) else 0
    max_units = min(max_units, n)

    # 1. Unconstrained CausalShield selection (positive effective net marginal profit only)
    unconstrained_mask = np.zeros(n, dtype=bool)
    if max_units > 0 and n > 0:
        pos_idx = np.where(eff_net_profit > 0.0)[0]
        if len(pos_idx) > 0:
            ranked_pos = pos_idx[np.argsort(-eff_net_profit[pos_idx], kind="mergesort")]
            unconstrained_mask[ranked_pos[:max_units]] = True

    unconstrained_eval = _eval_strategy(df, unconstrained_mask, margin_rate, campaign_cost, "CausalShield")
    unconstrained_profit = float(unconstrained_eval["net_incremental_profit"])

    if fairness_cols is None:
        probe = run_fairness_audit(
            df.assign(selected=unconstrained_mask),
            protected_cols=["age_desc", "income_desc"],
            min_group_size=min_group_size,
            disparate_impact_threshold=disparate_impact_threshold,
        )
        if probe["n_eligible_groups"] > 0:
            eff_fair_cols = ["age_desc", "income_desc"]
        else:
            eff_fair_cols = ["primary_store_cluster", "primary_department"]
    else:
        eff_fair_cols = list(fairness_cols)

    if enforce_fairness and max_units > 0 and n > 0:
        causal_mask = _rebalance_for_fairness(
            df=df,
            base_mask=unconstrained_mask,
            eff_net_profit=eff_net_profit,
            max_units=max_units,
            protected_cols=eff_fair_cols,
            min_group_size=min_group_size,
            threshold=disparate_impact_threshold,
        )
    else:
        causal_mask = unconstrained_mask

    # 2. RFM baseline: spend budget on highest historical pre_monetary customers
    rfm_mask = np.zeros(n, dtype=bool)
    if max_units > 0 and n > 0:
        rfm_order = np.argsort(-df["pre_monetary"].to_numpy(dtype=float), kind="mergesort")
        rfm_mask[rfm_order[:max_units]] = True

    # 3. PredictiveML baseline: spend budget on highest predicted baseline spend
    pred_mask = np.zeros(n, dtype=bool)
    if max_units > 0 and n > 0:
        pred_order = np.argsort(-df["baseline_spend_pred"].to_numpy(dtype=float), kind="mergesort")
        pred_mask[pred_order[:max_units]] = True

    row_causal = _eval_strategy(df, causal_mask, margin_rate, campaign_cost, "CausalShield")
    row_rfm = _eval_strategy(df, rfm_mask, margin_rate, campaign_cost, "RFM")
    row_pred = _eval_strategy(df, pred_mask, margin_rate, campaign_cost, "PredictiveML")

    # 4. Expected deterministic Random baseline at same unit count
    avg_cate = float(df["cate"].mean()) if n > 0 else 0.0
    rand_cost = float(max_units * campaign_cost)
    rand_rev = float(max_units * avg_cate)
    rand_profit = rand_rev * margin_rate - rand_cost
    row_rand = {
        "strategy": "Random",
        "n_targeted": max_units,
        "total_cost": round(rand_cost, 2),
        "expected_incremental_revenue": round(rand_rev, 2),
        "net_incremental_profit": round(rand_profit, 2),
        "roi_pct": round((100.0 * rand_profit / rand_cost) if rand_cost > 1e-12 else 0.0, 2),
    }

    rfm_profit = row_rfm["net_incremental_profit"]
    rows = [row_causal, row_rfm, row_pred, row_rand]
    for r in rows:
        r["savings_vs_rfm"] = round(r["net_incremental_profit"] - rfm_profit, 2)
    comparison = pd.DataFrame(rows)

    # Full 0%..100% trajectory curve for visual comparison
    curve_rows = []
    if n > 0:
        exp_net_vec = df["expected_net_profit"].to_numpy(dtype=float)
        ord_causal = np.argsort(-eff_net_profit, kind="mergesort")
        ord_rfm = np.argsort(-df["pre_monetary"].to_numpy(dtype=float), kind="mergesort")
        ord_pred = np.argsort(-df["baseline_spend_pred"].to_numpy(dtype=float), kind="mergesort")
        mean_net = float(np.mean(exp_net_vec))

        for pct in range(0, 105, 5):
            k = int(round((pct / 100.0) * n))
            for strat, order in [("CausalShield", ord_causal), ("RFM", ord_rfm), ("PredictiveML", ord_pred)]:
                prof = float(np.sum(exp_net_vec[order[:k]])) if k > 0 else 0.0
                curve_rows.append({"pct_targeted": pct, "strategy": strat, "net_incremental_profit": round(prof, 2)})
            curve_rows.append({"pct_targeted": pct, "strategy": "Random", "net_incremental_profit": round(k * mean_net, 2)})

    selected_df = df.copy()
    selected_df["selected"] = causal_mask

    constrained_profit = float(row_causal["net_incremental_profit"])
    price_of_fairness = round(max(0.0, unconstrained_profit - constrained_profit), 2) if enforce_fairness else 0.0
    pof_pct = round(100.0 * price_of_fairness / max(abs(unconstrained_profit), 1e-6), 2) if (enforce_fairness and unconstrained_profit > 0) else 0.0

    fairness_summary = {
        "enforce_fairness": bool(enforce_fairness),
        "risk_mode": risk_mode,
        "protected_cols": eff_fair_cols,
        "unconstrained_profit": round(unconstrained_profit, 2),
        "constrained_profit": round(constrained_profit, 2),
        "price_of_fairness": price_of_fairness,
        "price_of_fairness_pct": pof_pct,
    }

    return {
        "comparison": comparison,
        "selected_households": selected_df,
        "curve": pd.DataFrame(curve_rows),
        "n_cohort": n,
        "max_affordable_units": max_units,
        "fairness_summary": fairness_summary,
    }


def split_pilot_holdout(
    targets_df: pd.DataFrame,
    holdout_ratio: float = 0.20,
    stratify_col: str = "primary_store_cluster",
    score_col: str = "pre_monetary",
    campaign_cost: float = 0.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Split recommended Persuadables into an 80/20 Stratified Block A/B Pilot (Group A vs. Group B Holdout).

    Stratifies by `(stratify_col, -score_col)` into `n_holdout` balanced blocks and draws 1 holdout unit
    uniformly per block so even small SME store chains achieve near-zero pre-treatment imbalance (|SMD| < 0.10).
    """
    df = targets_df.copy().reset_index(drop=True)
    n = len(df)
    if n == 0:
        empty_comb = df.assign(
            pilot_group=pd.Series(dtype="object"),
            pilot_send_voucher=pd.Series(dtype="int64"),
        )
        return {
            "treatment_df": empty_comb.copy(),
            "holdout_df": empty_comb.copy(),
            "combined_df": empty_comb,
            "summary": {
                "n_total": 0,
                "n_treatment": 0,
                "n_holdout": 0,
                "holdout_ratio_actual": 0.0,
                "mean_pre_monetary_treatment": 0.0,
                "mean_pre_monetary_holdout": 0.0,
                "pre_monetary_smd": 0.0,
                "pilot_cost_saved": 0.0,
            },
        }

    ratio = float(np.clip(holdout_ratio, 0.05, 0.50))
    n_holdout = 0 if n == 1 else min(n - 1, max(1, int(round(n * ratio))))

    holdout_mask = np.zeros(n, dtype=bool)
    if n_holdout > 0:
        sort_frame = pd.DataFrame({"_orig_idx": np.arange(n)})
        sort_frame["_strata"] = (
            df[stratify_col].astype(str).to_numpy() if stratify_col in df.columns else np.repeat("ALL", n)
        )
        sort_frame["_neg_score"] = (
            -df[score_col].to_numpy(dtype=float) if score_col in df.columns else np.zeros(n, dtype=float)
        )
        ordered_idx = sort_frame.sort_values(["_strata", "_neg_score", "_orig_idx"], kind="mergesort")[
            "_orig_idx"
        ].to_numpy(dtype=int)

        rng = np.random.default_rng(random_state)
        blocks = [blk for blk in np.array_split(ordered_idx, n_holdout) if len(blk) > 0]
        score_vec = df[score_col].to_numpy(dtype=float) if score_col in df.columns else None
        cate_vec = df["cate"].to_numpy(dtype=float) if "cate" in df.columns else None

        def _abs_smd(vec: np.ndarray | None, h_mask: np.ndarray) -> float:
            if vec is None:
                return 0.0
            xt = vec[~h_mask]
            xh = vec[h_mask]
            if len(xt) == 0 or len(xh) == 0:
                return 0.0
            vt = float(np.var(xt, ddof=1)) if len(xt) > 1 else 0.0
            vh = float(np.var(xh, ddof=1)) if len(xh) > 1 else 0.0
            psd = float(np.sqrt(0.5 * (vt + vh)))
            return abs(float(np.mean(xt) - np.mean(xh)) / psd) if psd > 1e-9 else 0.0

        # Morgan & Rubin (2012) Stratified Block Rerandomization: prevents small-sample unlucky draws in SME pilots
        best_mask = np.zeros(n, dtype=bool)
        best_obj = float("inf")
        for _ in range(128):
            cand_mask = np.zeros(n, dtype=bool)
            chosen = [int(rng.choice(blk)) for blk in blocks]
            cand_mask[chosen] = True
            smd_score = _abs_smd(score_vec, cand_mask)
            smd_cate = _abs_smd(cate_vec, cand_mask)
            obj = smd_score + 0.35 * smd_cate
            if obj < best_obj:
                best_obj = obj
                best_mask = cand_mask
                if smd_score <= 0.015 and smd_cate <= 0.03:
                    break
        holdout_mask = best_mask

    treat_mask = ~holdout_mask
    combined = df.copy()
    combined["pilot_group"] = np.where(treat_mask, "A_Send_Voucher", "B_Holdout_Control")
    combined["pilot_send_voucher"] = np.where(treat_mask, 1, 0)

    treatment_df = combined[treat_mask].reset_index(drop=True)
    holdout_df = combined[holdout_mask].reset_index(drop=True)

    mean_t = 0.0
    mean_h = 0.0
    smd = 0.0
    if score_col in df.columns:
        if len(treatment_df) > 0:
            x_t = treatment_df[score_col].to_numpy(dtype=float)
            mean_t = float(np.mean(x_t))
        else:
            x_t = np.zeros(0, dtype=float)
        if len(holdout_df) > 0:
            x_h = holdout_df[score_col].to_numpy(dtype=float)
            mean_h = float(np.mean(x_h))
        else:
            x_h = np.zeros(0, dtype=float)
        if len(x_t) > 0 and len(x_h) > 0:
            var_t = float(np.var(x_t, ddof=1)) if len(x_t) > 1 else 0.0
            var_h = float(np.var(x_h, ddof=1)) if len(x_h) > 1 else 0.0
            pooled_sd = float(np.sqrt(0.5 * (var_t + var_h)))
            smd = (mean_t - mean_h) / pooled_sd if pooled_sd > 1e-9 else 0.0

    return {
        "treatment_df": treatment_df,
        "holdout_df": holdout_df,
        "combined_df": combined,
        "summary": {
            "n_total": n,
            "n_treatment": int(len(treatment_df)),
            "n_holdout": int(len(holdout_df)),
            "holdout_ratio_actual": round(float(len(holdout_df)) / float(n), 4),
            "mean_pre_monetary_treatment": round(mean_t, 2),
            "mean_pre_monetary_holdout": round(mean_h, 2),
            "pre_monetary_smd": round(float(smd), 4),
            "pilot_cost_saved": round(float(len(holdout_df) * max(campaign_cost, 0.0)), 2),
        },
    }

