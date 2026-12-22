"""Tests for Temporal-Constrained Causal Discovery (Time Asymmetry + PC Conditional Independence + GES BIC)."""

from __future__ import annotations

from collections import defaultdict, deque
import numpy as np
import pandas as pd


def _build_ground_truth_dgp(n: int = 650, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pre_frequency = rng.uniform(1.0, 20.0, size=n)
    # Intra-Z causal edge: pre_frequency -> pre_monetary
    pre_monetary = 35.0 * pre_frequency + rng.normal(120.0, 45.0, size=n)
    pre_monetary = np.clip(pre_monetary, 15.0, None)

    # Pure outcome driver (Z -> Y only, independent of T)
    pre_avg_basket = rng.uniform(20.0, 140.0, size=n)
    # Pure selection/instrument variable (Z -> T only, zero direct effect on Y)
    pre_mailer_exposure = rng.uniform(0.0, 1.0, size=n)
    # Pure independent noise (neither -> T nor -> Y)
    pre_coupon_redemptions = rng.integers(0, 4, size=n).astype(float)
    pre_recency_days = rng.uniform(5.0, 60.0, size=n)

    # Binary treatment T depends ONLY on pre_monetary (True Confounder) and pre_mailer_exposure (Instrument)
    z_m = (pre_monetary - np.mean(pre_monetary)) / np.std(pre_monetary)
    z_inst = (pre_mailer_exposure - np.mean(pre_mailer_exposure)) / np.std(pre_mailer_exposure)
    logits = 1.15 * z_m + 1.10 * z_inst
    prob_t = 1.0 / (1.0 + np.exp(-logits))
    treated = (rng.random(size=n) < prob_t).astype(int)

    # Post-campaign outcome Y depends on pre_monetary, pre_avg_basket, and binary T (+45 true causal effect)
    outcome_sales = (
        40.0
        + 0.42 * pre_monetary
        + 1.35 * pre_avg_basket
        + 45.0 * treated
        + rng.normal(0.0, 22.0, size=n)
    )
    outcome_sales = np.clip(outcome_sales, 0.0, None)

    return pd.DataFrame(
        {
            "household_key": np.arange(1, n + 1),
            "pre_frequency": pre_frequency,
            "pre_monetary": pre_monetary,
            "pre_avg_basket": pre_avg_basket,
            "pre_mailer_exposure": pre_mailer_exposure,
            "pre_coupon_redemptions": pre_coupon_redemptions,
            "pre_recency_days": pre_recency_days,
            "primary_store_cluster": "CLUSTER_1",
            "age_desc": "Unknown",
            "income_desc": "Unknown",
            "has_demographics": False,
            "treated": treated,
            "outcome_sales": outcome_sales,
        }
    )


def _is_acyclic_dag(nodes: list[str], edges: list[dict[str, str]]) -> bool:
    indeg = {u: 0 for u in nodes}
    adj: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        u, v = e["source"], e["target"]
        if u not in indeg:
            indeg[u] = 0
        if v not in indeg:
            indeg[v] = 0
        adj[u].append(v)
        indeg[v] += 1
    q = deque([u for u, d in indeg.items() if d == 0])
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for nxt in adj[u]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    return visited == len(indeg)


def test_discover_temporal_dag_distinguishes_confounder_outcome_driver_instrument_and_noise():
    from causalshield.causal_discovery import discover_temporal_dag

    df = _build_ground_truth_dgp(n=650, seed=42)
    res = discover_temporal_dag(df, alpha=0.05, random_state=42)

    spec = res["discovered_dag_spec"]
    roles = res["variable_roles"].set_index("feature")

    assert roles.loc["pre_monetary", "role_code"] == "true_confounder"
    assert roles.loc["pre_avg_basket", "role_code"] == "outcome_driver"
    assert roles.loc["pre_mailer_exposure", "role_code"] == "selection_only"
    assert roles.loc["pre_coupon_redemptions", "role_code"] == "pruned"

    edge_pairs = {(e["source"], e["target"]) for e in spec["edges"]}
    assert ("treated", "outcome_sales") in edge_pairs
    assert ("pre_frequency", "pre_monetary") in edge_pairs
    assert spec["n_retained_edges"] < spec["n_candidate_edges"]


def test_discover_temporal_dag_enforces_strict_time_asymmetry_and_acyclicity():
    from causalshield.causal_discovery import discover_temporal_dag

    df = _build_ground_truth_dgp(n=400, seed=7)
    res = discover_temporal_dag(df, alpha=0.05, random_state=7)
    spec = res["discovered_dag_spec"]

    for edge in spec["edges"]:
        src, dst = edge["source"], edge["target"]
        assert src != "outcome_sales", "Outcome Y (Tier 3) can never cause earlier tiers"
        if src == "treated":
            assert dst == "outcome_sales", "Treatment T (Tier 2) can only point to future outcome Y"

    assert _is_acyclic_dag(spec["nodes"], spec["edges"]) is True
    assert "LiNGAM" in spec["lingam_rejection_reason"]
    assert "nhị phân" in spec["lingam_rejection_reason"]


def test_discover_temporal_dag_ate_sensitivity_matches_full_backdoor():
    from causalshield.causal_discovery import discover_temporal_dag

    df = _build_ground_truth_dgp(n=650, seed=42)
    res = discover_temporal_dag(df, alpha=0.05, random_state=42)
    sens = res["discovered_dag_spec"]["sensitivity_check"]

    assert sens["consistent"] is True
    assert 30.0 <= sens["ate_discovered"] <= 60.0
    assert 30.0 <= sens["ate_full_backdoor"] <= 60.0


def test_discover_temporal_dag_handles_tiny_4_row_sample_and_collinear_columns_safely():
    from causalshield.causal_discovery import discover_temporal_dag

    tiny = pd.DataFrame(
        {
            "household_key": [1, 2, 3, 4],
            "pre_monetary": [100.0, 200.0, 150.0, 300.0],
            "pre_avg_basket": [50.0, 100.0, 75.0, 150.0],  # 100% collinear with pre_monetary!
            "pre_recency_days": [5.0, 10.0, 12.0, 4.0],
            "pre_frequency": [2.0, 2.0, 3.0, 4.0],
            "treated": [0, 1, 0, 1],
            "outcome_sales": [80.0, 240.0, 90.0, 310.0],
        }
    )
    res = discover_temporal_dag(tiny, alpha=0.05, random_state=42)
    assert not res["variable_roles"].empty
    assert _is_acyclic_dag(res["discovered_dag_spec"]["nodes"], res["discovered_dag_spec"]["edges"]) is True


def test_discover_temporal_dag_recovers_true_confounder_under_multiplicative_rfm_collinearity():
    """In real retail POS data, pre_monetary == pre_frequency * pre_avg_basket (exact log-space collinearity)."""
    from causalshield.causal_discovery import discover_temporal_dag

    rng = np.random.default_rng(123)
    n = 700
    pre_frequency = np.exp(rng.normal(2.2, 0.85, size=n))
    pre_avg_basket = np.exp(rng.normal(3.4, 0.65, size=n))
    # Exact multiplicative identity -> heavy-tailed skewed spend!
    pre_monetary = pre_frequency * pre_avg_basket
    pre_recency_days = rng.exponential(20.0, size=n) + 1.0
    has_demographics = rng.random(size=n) < 0.35
    age_desc = np.where(has_demographics, "35-44", "Unknown")
    income_desc = np.where(has_demographics, "50-74K", "Unknown")

    log_m = (np.log1p(pre_monetary) - np.mean(np.log1p(pre_monetary))) / np.std(np.log1p(pre_monetary))
    treated = (rng.random(size=n) < (1.0 / (1.0 + np.exp(-1.25 * log_m)))).astype(int)
    outcome_sales = 0.25 * pre_monetary + 12.0 * treated + rng.normal(0.0, 25.0, size=n)
    outcome_sales = np.clip(outcome_sales, 0.0, None)

    df = pd.DataFrame(
        {
            "household_key": np.arange(1, n + 1),
            "pre_frequency": pre_frequency,
            "pre_avg_basket": pre_avg_basket,
            "pre_monetary": pre_monetary,
            "pre_recency_days": pre_recency_days,
            "has_demographics": has_demographics,
            "age_desc": age_desc,
            "income_desc": income_desc,
            "treated": treated,
            "outcome_sales": outcome_sales,
        }
    )
    res = discover_temporal_dag(df, alpha=0.05, random_state=123)
    spec = res["discovered_dag_spec"]
    assert len(spec["true_confounders"]) >= 1
    assert any(c in spec["true_confounders"] for c in ("pre_monetary", "pre_frequency", "pre_avg_basket"))
    assert spec["sensitivity_check"]["consistent"] is True

