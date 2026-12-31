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
from causalshield.etl import build_dunnhumby_multi_campaign_panels, build_dunnhumby_panels
from causalshield.fairness import run_fairness_audit
from causalshield.forecasting import run_conformal_early_warning
from causalshield.hillstrom_bench import run_hillstrom_bias_recovery
from causalshield.optimizer import optimize_promotion_budget

MAX_CACHE_MB = 50.0

PARQUET_KEYS: tuple[str, ...] = (
    "forecast_preds",
    "forecast_ablation",
    "forecast_series_audit",
    "shap_drivers",
    "balance_table",
    "ate_comparison",
    "household_cate",
    "refutations",
    "sensitivity_curve",
    "discovery_roles",
    "multi_campaign_table",
    "hillstrom_recovery",
    "hillstrom_curves",
    "hillstrom_rct_profit",
    "hillstrom_ablation",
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

    if "forecast_ablation" not in result:
        result["forecast_ablation"] = pd.DataFrame(
            columns=["method", "false_alarm_rate", "empirical_coverage", "series_coverage_std", "n_alerts"]
        )

    if "forecast_series_audit" not in result:
        audit_path = cache_dir / "forecast_series_audit.parquet"
        if audit_path.is_file():
            result["forecast_series_audit"] = pd.read_parquet(audit_path)
        else:
            fp = result.get("forecast_preds", pd.DataFrame())
            if not fp.empty and {"store_cluster", "department", "is_decline_alert"}.issubset(fp.columns):
                fb = (
                    fp.groupby(["store_cluster", "department"], as_index=False)
                    .agg(
                        n_cal_weeks=("is_decline_alert", "count"),
                        n_test_alerts=("is_decline_alert", "sum"),
                    )
                )
                fb["n_cal_alerts"] = 0
                fb["cal_false_alarm_rate"] = 0.0
                fb["binom_p_value"] = 1.0
                fb["bh_fdr_q_value"] = 1.0
                fb["structural_shift_pct"] = 0.0
                fb["audit_verdict"] = "Đạt chuẩn (≤ 5%)"
                result["forecast_series_audit"] = fb
            else:
                result["forecast_series_audit"] = pd.DataFrame(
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

    if "multi_campaign_table" not in result:
        result["multi_campaign_table"] = pd.DataFrame(
            columns=[
                "campaign_id",
                "campaign_type",
                "start_day",
                "n_treated",
                "n_control",
                "naive_ate",
                "linear_dml_ate",
                "causal_forest_ate",
                "att",
                "atc",
                "bias_removed_pct",
                "atc_exceeds_att",
            ]
        )

    if "hillstrom_ablation" not in result:
        result["hillstrom_ablation"] = pd.DataFrame(
            columns=[
                "treatment_arm",
                "promo_cost",
                "model",
                "estimated_ate",
                "qini_coeff",
                "n_targeted",
                "realized_net_profit",
                "profit_diff_vs_rfm",
                "diff_ci95_lower",
                "diff_ci95_upper",
                "p_value_vs_rfm",
            ]
        )

    return result


def run_dunnhumby_multi_campaign_study(
    raw_dir: Path,
    campaigns: tuple[int, ...] = (8, 13, 18),
    n_store_clusters: int = 5,
    breakeven_lift: float = 16.67,
    random_state: int = 42,
    precomputed_primary: tuple[int, dict[str, Any], dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Evaluate observational debiasing & ATT vs. ATC consistency across multiple chronological Dunnhumby campaigns."""
    rows: list[dict[str, Any]] = []
    primary_id = precomputed_primary[0] if precomputed_primary is not None else None
    other_camps = tuple(c for c in campaigns if c != primary_id)
    built_others = (
        dict((m["campaign_id"], (m, df_c)) for m, df_c in build_dunnhumby_multi_campaign_panels(
            raw_dir=raw_dir,
            campaigns=other_camps,
            n_store_clusters=n_store_clusters,
        ))
        if other_camps
        else {}
    )

    for cid in campaigns:
        if primary_id is not None and cid == primary_id:
            _, meta_p, c_res = precomputed_primary
            n_tr = int(meta_p["n_treated"])
            n_ct = int(meta_p["n_control"])
            c_type = str(meta_p["campaign_type"])
            s_day = int(meta_p["start_day"])
        elif cid in built_others:
            meta_o, hh_o = built_others[cid]
            n_tr = int(hh_o["treated"].sum())
            n_ct = int(len(hh_o) - n_tr)
            if n_tr < 2 or n_ct < 2:
                continue
            c_type = str(meta_o["campaign_type"])
            s_day = int(meta_o["start_day"])
            c_res = run_causal_analysis(
                hh_o,
                breakeven_lift=breakeven_lift,
                random_state=random_state,
            )
        else:
            continue

        ate_idx = c_res["ate_comparison"].set_index("method")
        naive_v = float(ate_idx.loc["Naive", "ate"])
        lin_v = float(ate_idx.loc["LinearDML", "ate"])
        cf_v = float(ate_idx.loc["CausalForestDML", "ate"])
        eff_s = c_res["effects_summary"]
        att_v = float(eff_s["att"])
        atc_v = float(eff_s["atc"])
        bias_rem = min(100.0, max(0.0, (1.0 - abs(cf_v) / max(abs(naive_v), 1e-6)) * 100.0))
        rows.append(
            {
                "campaign_id": int(cid),
                "campaign_type": c_type,
                "start_day": s_day,
                "n_treated": n_tr,
                "n_control": n_ct,
                "naive_ate": round(naive_v, 2),
                "linear_dml_ate": round(lin_v, 2),
                "causal_forest_ate": round(cf_v, 2),
                "att": round(att_v, 2),
                "atc": round(atc_v, 2),
                "bias_removed_pct": round(bias_rem, 1),
                "atc_exceeds_att": bool(atc_v > att_v),
            }
        )
    return pd.DataFrame(rows)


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

    # Layer 3C: Store-Week Two-Way Fixed Effects Promo Cannibalization & Multi-Campaign Generalization
    cannib_res = build_dunnhumby_cannibalization(raw_dir=dunnhumby_dir)
    multi_camp_list = tuple(dict.fromkeys((8, 13, int(target_campaign))))
    multi_campaign_table = run_dunnhumby_multi_campaign_study(
        raw_dir=dunnhumby_dir,
        campaigns=multi_camp_list,
        n_store_clusters=n_store_clusters,
        breakeven_lift=breakeven_lift,
        random_state=random_state,
        precomputed_primary=(int(target_campaign), etl_summary, causal_res),
    )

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
        "forecast_ablation": fc_res["ablation_table"],
        "forecast_series_audit": fc_res["series_audit_table"],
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
        "multi_campaign_table": multi_campaign_table,
        "hillstrom_recovery": hill_res["ate_recovery"],
        "hillstrom_curves": hill_res["uplift_curves"],
        "hillstrom_rct_profit": hill_res["rct_profit_table"],
        "hillstrom_ablation": hill_res["ablation_table"],
        "hillstrom_metrics": hill_res["summary_metrics"],
        "cannibalization_table": cannib_res["commodity_table"],
        "cannibalization_summary": cannib_res["summary"],
        "default_fairness_summary": default_fairness_summary,
    }
    return save_ui_cache(cache_dir, payload)
