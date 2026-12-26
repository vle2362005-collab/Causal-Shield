"""Offline pipeline orchestrator and compact (<50 MB) UI cache serializer."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import pandas as pd

from causalshield.cannibalization import CANNIBALIZATION_COLS, build_dunnhumby_cannibalization
from causalshield.causal_core import (
    compute_effects_summary,
    compute_unobserved_sensitivity_curve,
    run_causal_analysis,
)
from causalshield.causal_discovery import discover_temporal_dag
from causalshield.config import ProjectConfig
from causalshield.data_check import ensure_hillstrom_csv
from causalshield.etl import build_dunnhumby_panels
from causalshield.fairness import run_fairness_audit
from causalshield.forecasting import run_conformal_early_warning
from causalshield.hillstrom_bench import run_hillstrom_bias_recovery
from causalshield.optimizer import optimize_promotion_budget

MAX_CACHE_MB = 50.0

PARQUET_KEYS: tuple[str, ...] = (
    "forecast_preds",
    "shap_drivers",
    "balance_table",
    "ate_comparison",
    "household_cate",
    "refutations",
    "sensitivity_curve",
    "discovery_roles",
    "hillstrom_recovery",
    "hillstrom_curves",
    "hillstrom_rct_profit",
    "cannibalization_table",
)

JSON_KEYS: tuple[str, ...] = (
    "etl_summary",
    "forecast_metrics",
    "dag_spec",
    "discovered_dag_spec",
    "diagnostics_summary",
    "effects_summary",
    "dr_ope_summary",
    "hillstrom_metrics",
    "cannibalization_summary",
    "default_fairness_summary",
)


def save_ui_cache(cache_dir: Path, payload: dict[str, Any], max_size_mb: float = MAX_CACHE_MB) -> Path:
    """Serialize pipeline outputs into compact Parquet/JSON artifacts guaranteed under max_size_mb."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    written_files: list[Path] = []
    for key in PARQUET_KEYS:
        df = payload[key]
        out_path = cache_dir / f"{key}.parquet"
        df.to_parquet(out_path, index=False, compression="snappy")
        written_files.append(out_path)

    for key in JSON_KEYS:
        out_path = cache_dir / f"{key}.json"
        out_path.write_text(json.dumps(payload[key], indent=2, ensure_ascii=False), encoding="utf-8")
        written_files.append(out_path)

    total_bytes = sum(p.stat().st_size for p in written_files)
    manifest = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parquet_keys": list(PARQUET_KEYS),
        "json_keys": list(JSON_KEYS),
        "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "dataset_stats": {
            "total_raw_records": payload["etl_summary"].get("total_raw_records", 0),
            "n_households": payload["etl_summary"].get("n_households", 0),
            "missing_demographics_pct": payload["etl_summary"].get("missing_demographics_pct", 0.0),
            "target_campaign": payload["etl_summary"].get("target_campaign", 18),
        },
    }
    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    final_mb = (total_bytes + manifest_path.stat().st_size) / (1024.0 * 1024.0)
    if final_mb >= max_size_mb:
        raise RuntimeError(f"UI cache size {final_mb:.2f} MB exceeded limit of {max_size_mb:.2f} MB")
    return manifest_path


def load_ui_cache(cache_dir: Path) -> dict[str, Any]:
    """Load precomputed UI artifacts from cache_dir without running any model training."""
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"UI cache manifest not found at {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result: dict[str, Any] = {"manifest": manifest}

    for key in manifest.get("parquet_keys", PARQUET_KEYS):
        result[key] = pd.read_parquet(cache_dir / f"{key}.parquet")

    for key in manifest.get("json_keys", JSON_KEYS):
        result[key] = json.loads((cache_dir / f"{key}.json").read_text(encoding="utf-8"))

    # Backward-compatible fallback for older cache folders created before Causal Discovery / Effects Summary were added
    if "discovered_dag_spec" not in result or "discovery_roles" not in result:
        disc = discover_temporal_dag(result["household_cate"])
        result["discovered_dag_spec"] = disc["discovered_dag_spec"]
        result["discovery_roles"] = disc["variable_roles"]

    if "treated_spend_pred" not in result["household_cate"].columns:
        hh_tmp = result["household_cate"].copy()
        hh_tmp["treated_spend_pred"] = (
            (hh_tmp["baseline_spend_pred"].astype(float) + hh_tmp["cate"].astype(float))
            .clip(lower=0.0)
            .round(4)
        )
        result["household_cate"] = hh_tmp

    if "effects_summary" not in result:
        result["effects_summary"] = compute_effects_summary(result["household_cate"])

    if "sensitivity_curve" not in result:
        ate_idx = result["ate_comparison"].set_index("method")
        base_ate = float(ate_idx.loc["CausalForestDML", "ate"]) if "CausalForestDML" in ate_idx.index else 0.0
        hh_ov = result["household_cate"]
        if "in_overlap" in hh_ov.columns and hh_ov["in_overlap"].any():
            hh_ov = hh_ov[hh_ov["in_overlap"].astype(bool)]
        num_cols = [c for c in ["pre_monetary", "pre_frequency", "pre_recency_days", "pre_avg_basket"] if c in hh_ov.columns]
        X_fb = hh_ov[num_cols].to_numpy(dtype=float) if num_cols else pd.DataFrame().to_numpy()
        result["sensitivity_curve"] = compute_unobserved_sensitivity_curve(
            Y_ov=hh_ov["outcome_sales"].to_numpy(dtype=float),
            T_ov=hh_ov["treated"].to_numpy(dtype=float),
            X_ov=X_fb,
            feat_names=num_cols,
            base_ate=base_ate,
        )

    if "hillstrom_rct_profit" not in result:
        result["hillstrom_rct_profit"] = pd.DataFrame(
            columns=[
                "pct_budget",
                "strategy",
                "n_targeted",
                "realized_ate_lift",
                "realized_inc_revenue",
                "total_cost",
                "realized_net_profit",
                "realized_roi_pct",
            ]
        )

    if "cannibalization_table" not in result:
        result["cannibalization_table"] = pd.DataFrame(columns=CANNIBALIZATION_COLS)

    if "cannibalization_summary" not in result:
        result["cannibalization_summary"] = {
            "n_commodities_analyzed": 0,
            "n_cannibalized_commodities": 0,
            "avg_cannibalization_ratio_pct": 0.0,
            "worst_commodity": None,
            "estimator": "Two-Way Fixed Effects (Store FE + Week FE)",
        }

    return result


def run_full_pipeline(
    dunnhumby_dir: Path,
    hillstrom_csv: Path,
    processed_dir: Path,
    cache_dir: Path,
    target_campaign: int = 18,
    n_store_clusters: int = 5,
    conformal_alpha: float = 0.10,
    propensity_bounds: tuple[float, float] = (0.05, 0.95),
    default_margin_rate: float = 0.30,
    default_campaign_cost: float = 5.0,
    random_state: int = 42,
) -> Path:
    """Execute Layers 1 -> 2 -> 3A -> 3B -> 4 end-to-end and write compact UI cache."""
    # Layer 1: DuckDB out-of-core ETL
    etl_paths = build_dunnhumby_panels(
        raw_dir=dunnhumby_dir,
        out_dir=processed_dir,
        target_campaign=target_campaign,
        n_store_clusters=n_store_clusters,
    )
    etl_summary = json.loads(etl_paths["etl_summary"].read_text(encoding="utf-8"))
    weekly_df = pd.read_parquet(etl_paths["weekly_panel"])
    hh_df = pd.read_parquet(etl_paths["household_panel"])

    # Layer 2: Conformal Early-Warning & SHAP
    fc_res = run_conformal_early_warning(
        weekly_df,
        alpha=conformal_alpha,
        random_state=random_state,
    )

    # Layer 3A: Causal Inference Core (DoWhy + EconML + Refutations + DR-OPE)
    breakeven_lift = float(default_campaign_cost / max(default_margin_rate, 0.01))
    causal_res = run_causal_analysis(
        hh_df,
        propensity_bounds=propensity_bounds,
        breakeven_lift=breakeven_lift,
        random_state=random_state,
    )

    # Layer 3B: Hillstrom RCT Induced-Bias Recovery Benchmark
    h_path = ensure_hillstrom_csv(hillstrom_csv)
    hillstrom_df = pd.read_csv(h_path)
    hill_res = run_hillstrom_bias_recovery(hillstrom_df, random_state=random_state)

    # Layer 3C: Store-Week Two-Way Fixed Effects Promo Cannibalization
    cannib_res = build_dunnhumby_cannibalization(raw_dir=dunnhumby_dir)

    # Layer 4: Default optimization snapshot (30% of cohort) + Fairness Audit summary
    hh_cate = causal_res["household_cate"]
    default_budget = max(default_campaign_cost * max(1, int(0.30 * len(hh_cate))), default_campaign_cost)
    opt_default = optimize_promotion_budget(
        hh_cate,
        budget=default_budget,
        margin_rate=default_margin_rate,
        campaign_cost=default_campaign_cost,
    )
    fair_default = run_fairness_audit(opt_default["selected_households"])

    diagnostics_summary = {
        k: v for k, v in causal_res["diagnostics"].items() if k != "balance_table"
    }
    default_fairness_summary = {
        "missing_demographics_pct": fair_default["missing_demographics_pct"],
        "n_audited": fair_default["n_audited"],
        "n_total": fair_default["n_total"],
        "overall_pass": fair_default["overall_pass"],
        "default_budget": round(default_budget, 2),
    }

    payload = {
        "etl_summary": etl_summary,
        "forecast_preds": fc_res["predictions"],
        "forecast_metrics": fc_res["metrics"],
        "shap_drivers": fc_res["shap_drivers"],
        "dag_spec": causal_res["dag_spec"],
        "discovered_dag_spec": causal_res["discovery"]["discovered_dag_spec"],
        "discovery_roles": causal_res["discovery"]["variable_roles"],
        "diagnostics_summary": diagnostics_summary,
        "effects_summary": causal_res["effects_summary"],
        "balance_table": causal_res["diagnostics"]["balance_table"],
        "ate_comparison": causal_res["ate_comparison"],
        "household_cate": hh_cate,
        "refutations": causal_res["refutations"],
        "sensitivity_curve": causal_res["sensitivity_curve"],
        "dr_ope_summary": causal_res["dr_ope_summary"],
        "hillstrom_recovery": hill_res["ate_recovery"],
        "hillstrom_curves": hill_res["uplift_curves"],
        "hillstrom_rct_profit": hill_res["rct_profit_table"],
        "hillstrom_metrics": hill_res["summary_metrics"],
        "cannibalization_table": cannib_res["commodity_table"],
        "cannibalization_summary": cannib_res["summary"],
        "default_fairness_summary": default_fairness_summary,
    }
    return save_ui_cache(cache_dir, payload)
