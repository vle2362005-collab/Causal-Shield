"""One-command offline runner for the entire CausalShield Data Science pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from causalshield.cache_builder import run_full_pipeline
from causalshield.config import ProjectConfig


def main() -> int:
    cfg = ProjectConfig()
    parser = argparse.ArgumentParser(description="Run CausalShield offline pipeline and build compact UI cache.")
    parser.add_argument("--dunnhumby-dir", type=Path, default=cfg.resolve_path(cfg.raw_dunnhumby_dir))
    parser.add_argument("--hillstrom-csv", type=Path, default=cfg.resolve_path(cfg.raw_hillstrom_path))
    parser.add_argument("--processed-dir", type=Path, default=cfg.resolve_path(cfg.processed_dir))
    parser.add_argument("--cache-dir", type=Path, default=cfg.resolve_path(cfg.cache_dir))
    parser.add_argument("--target-campaign", type=int, default=cfg.target_campaign)
    parser.add_argument("--n-store-clusters", type=int, default=cfg.n_store_clusters)
    args = parser.parse_args()

    try:
        manifest_path = run_full_pipeline(
            dunnhumby_dir=args.dunnhumby_dir,
            hillstrom_csv=args.hillstrom_csv,
            processed_dir=args.processed_dir,
            cache_dir=args.cache_dir,
            target_campaign=args.target_campaign,
            n_store_clusters=args.n_store_clusters,
            conformal_alpha=cfg.conformal_alpha,
            propensity_bounds=cfg.propensity_bounds,
            default_margin_rate=cfg.default_margin_rate,
            default_campaign_cost=cfg.default_campaign_cost,
            random_state=cfg.random_state,
        )
    except FileNotFoundError as exc:
        print(f"[CausalShield] Missing input data: {exc}")
        print("Run `python scripts/fetch_datasets.py` first to download Hillstrom and verify Dunnhumby CSVs.")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"[CausalShield] Pipeline complete! UI cache written to: {args.cache_dir}")
    print(f"  Total cache size: {manifest['total_size_mb']} MB (limit: 50 MB)")
    print(f"  Raw records processed: {manifest['dataset_stats']['total_raw_records']:,}")
    print(f"  Households analyzed: {manifest['dataset_stats']['n_households']:,}")
    print("Launch dashboard with: streamlit run app/streamlit_app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
