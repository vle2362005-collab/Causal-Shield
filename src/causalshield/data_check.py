"""Dataset validation and public Hillstrom RCT download helpers."""

from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd
import requests

DUNNHUMBY_REQUIRED_FILES: dict[str, set[str]] = {
    "transaction_data.csv": {"household_key", "BASKET_ID", "DAY", "PRODUCT_ID", "QUANTITY", "SALES_VALUE", "STORE_ID", "WEEK_NO"},
    "product.csv": {"PRODUCT_ID", "DEPARTMENT", "COMMODITY_DESC"},
    "hh_demographic.csv": {"household_key", "AGE_DESC", "INCOME_DESC", "HOUSEHOLD_SIZE_DESC"},
    "campaign_table.csv": {"DESCRIPTION", "household_key", "CAMPAIGN"},
    "campaign_desc.csv": {"DESCRIPTION", "CAMPAIGN", "START_DAY", "END_DAY"},
    "coupon.csv": {"COUPON_UPC", "PRODUCT_ID", "CAMPAIGN"},
    "coupon_redempt.csv": {"household_key", "DAY", "COUPON_UPC", "CAMPAIGN"},
    "causal_data.csv": {"PRODUCT_ID", "STORE_ID", "WEEK_NO", "display", "mailer"},
}

HILLSTROM_REQUIRED_COLS: set[str] = {
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
    "segment",
    "visit",
    "conversion",
    "spend",
}

HILLSTROM_URLS: list[str] = [
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://raw.githubusercontent.com/maks-sh/scikit-uplift/master/sklift/datasets/data/hillstrom.csv",
]


def validate_dunnhumby_dir(raw_dir: Path) -> dict[str, int]:
    """Verify all 8 Dunnhumby CSV files exist and expose required columns; return row counts."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Dunnhumby directory not found: {raw_dir}. "
            "Missing required files starting with transaction_data.csv. "
            "Download Dunnhumby 'The Complete Journey' from Kaggle and place the 8 CSVs there."
        )

    missing = [fname for fname in DUNNHUMBY_REQUIRED_FILES if not (raw_dir / fname).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing Dunnhumby CSV file(s) in {raw_dir}: {', '.join(missing)}. "
            "Download all 8 CSV files of Dunnhumby 'The Complete Journey' into this directory."
        )

    counts: dict[str, int] = {}
    con = duckdb.connect()
    try:
        for fname, req_cols in DUNNHUMBY_REQUIRED_FILES.items():
            fpath = (raw_dir / fname).as_posix().replace("'", "''")
            header_cols = set(pd.read_csv(raw_dir / fname, nrows=0).columns)
            missing_cols = req_cols - header_cols
            if missing_cols:
                raise ValueError(f"{fname} is missing required column(s): {sorted(missing_cols)}")
            row_count = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{fpath}', all_varchar=true)").fetchone()[0]
            counts[fname] = int(row_count)
    finally:
        con.close()
    return counts


def validate_hillstrom_csv(csv_path: Path) -> int:
    """Validate Hillstrom CSV schema and return row count."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Hillstrom CSV not found at {csv_path}")
    df_head = pd.read_csv(csv_path, nrows=5)
    missing_cols = HILLSTROM_REQUIRED_COLS - set(df_head.columns)
    if missing_cols:
        raise ValueError(f"Hillstrom CSV missing columns: {sorted(missing_cols)}")
    con = duckdb.connect()
    try:
        safe_path = csv_path.as_posix().replace("'", "''")
        return int(con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{safe_path}', all_varchar=true)").fetchone()[0])
    finally:
        con.close()


def ensure_hillstrom_csv(dest: Path, timeout_sec: int = 30) -> Path:
    """Download the public Hillstrom MineThatData RCT CSV if not already present."""
    dest = Path(dest)
    if dest.is_file():
        validate_hillstrom_csv(dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for url in HILLSTROM_URLS:
        try:
            resp = requests.get(url, timeout=timeout_sec)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            validate_hillstrom_csv(dest)
            return dest
        except Exception as exc:  # pragma: no cover - network fallback path
            errors.append(f"{url}: {exc}")
            if dest.exists():
                dest.unlink()

    raise RuntimeError("Failed to download Hillstrom RCT CSV from public sources: " + " | ".join(errors))
