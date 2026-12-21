"""Layer 4A: Filter-coupled budget-constrained Profit Optimizer (CausalShield vs RFM vs PredictiveML)."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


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


def optimize_promotion_budget(
    hh_cate: pd.DataFrame,
    budget: float,
    margin_rate: float = 0.30,
    campaign_cost: float = 5.0,
    store_cluster: str | None = None,
    department: str | None = None,
) -> dict[str, Any]:
    """Allocate promotion budget across filtered households to maximize net incremental profit.

    CausalShield only targets households with strictly positive expected net marginal profit
    `cate * margin_rate - campaign_cost > 0`, stopping early before wasting budget on
    Sure Things, Lost Causes, or Sleeping Dogs.
    """
    df = hh_cate.copy().reset_index(drop=True)
    if store_cluster and store_cluster != "ALL" and "primary_store_cluster" in df.columns:
        df = df[df["primary_store_cluster"] == store_cluster].reset_index(drop=True)
    if department and department != "ALL" and "primary_department" in df.columns:
        df = df[df["primary_department"] == department].reset_index(drop=True)

    n = len(df)
    df["expected_net_profit"] = df["cate"].to_numpy(dtype=float) * margin_rate - campaign_cost

    max_units = int(np.floor(max(budget, 0.0) / campaign_cost)) if (budget > 0.0 and campaign_cost > 0.0) else 0
    max_units = min(max_units, n)

    # 1. CausalShield: positive net marginal profit only, ranked descending by CATE
    causal_mask = np.zeros(n, dtype=bool)
    if max_units > 0 and n > 0:
        pos_idx = np.where(df["expected_net_profit"].to_numpy(dtype=float) > 0.0)[0]
        if len(pos_idx) > 0:
            ranked_pos = pos_idx[np.argsort(-df["expected_net_profit"].to_numpy(dtype=float)[pos_idx], kind="mergesort")]
            causal_mask[ranked_pos[:max_units]] = True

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
        net_vec = df["expected_net_profit"].to_numpy(dtype=float)
        ord_causal = np.argsort(-net_vec, kind="mergesort")
        ord_rfm = np.argsort(-df["pre_monetary"].to_numpy(dtype=float), kind="mergesort")
        ord_pred = np.argsort(-df["baseline_spend_pred"].to_numpy(dtype=float), kind="mergesort")
        mean_net = float(np.mean(net_vec))

        for pct in range(0, 105, 5):
            k = int(round((pct / 100.0) * n))
            for strat, order in [("CausalShield", ord_causal), ("RFM", ord_rfm), ("PredictiveML", ord_pred)]:
                prof = float(np.sum(net_vec[order[:k]])) if k > 0 else 0.0
                curve_rows.append({"pct_targeted": pct, "strategy": strat, "net_incremental_profit": round(prof, 2)})
            curve_rows.append({"pct_targeted": pct, "strategy": "Random", "net_incremental_profit": round(k * mean_net, 2)})

    selected_df = df.copy()
    selected_df["selected"] = causal_mask

    return {
        "comparison": comparison,
        "selected_households": selected_df,
        "curve": pd.DataFrame(curve_rows),
        "n_cohort": n,
        "max_affordable_units": max_units,
    }
