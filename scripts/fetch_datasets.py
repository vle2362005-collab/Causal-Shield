"""Download Hillstrom RCT CSV automatically and verify Dunnhumby 8-table CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

from causalshield.config import ProjectConfig
from causalshield.data_check import ensure_hillstrom_csv, validate_dunnhumby_dir, validate_hillstrom_csv


def main() -> int:
    cfg = ProjectConfig()
    parser = argparse.ArgumentParser(description="Fetch Hillstrom RCT and verify Dunnhumby CSVs.")
    parser.add_argument("--dunnhumby-dir", type=Path, default=cfg.resolve_path(cfg.raw_dunnhumby_dir))
    parser.add_argument("--hillstrom-csv", type=Path, default=cfg.resolve_path(cfg.raw_hillstrom_path))
    args = parser.parse_args()

    print(f"[1/2] Checking Hillstrom RCT dataset at {args.hillstrom_csv} ...")
    h_path = ensure_hillstrom_csv(args.hillstrom_csv)
    h_rows = validate_hillstrom_csv(h_path)
    print(f"  OK: Hillstrom RCT ready ({h_rows:,} rows).")

    print(f"[2/2] Checking Dunnhumby 8 CSVs at {args.dunnhumby_dir} ...")
    try:
        counts = validate_dunnhumby_dir(args.dunnhumby_dir)
        total = sum(counts.values())
        print(f"  OK: All 8 Dunnhumby CSVs verified ({total:,} total rows across 8 tables).")
        for fname, cnt in counts.items():
            print(f"      - {fname}: {cnt:,} rows")
        return 0
    except FileNotFoundError as exc:
        print(f"  ACTION NEEDED: {exc}")
        print("  Steps:")
        print("    1. Open https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey")
        print(f"    2. Download & unzip the 8 CSV files into: {args.dunnhumby_dir}")
        print("    3. Re-run: python scripts/fetch_datasets.py")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
