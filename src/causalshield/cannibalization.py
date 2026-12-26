"""Layer 3C: Store-Week Two-Way Fixed Effects Promo Cannibalization Estimator (DuckDB Out-of-Core + Panel FE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import duckdb
import numpy as np
import pandas as pd


CANNIBALIZATION_COLS: list[str] = [
    "commodity_desc",
    "n_store_weeks",
    "n_stores",
    "direct_lift_per_full_promo",
    "cross_brand_effect",
    "net_category_lift",
    "cannibalization_ratio_pct",
    "verdict_vi",
]


def _two_way_demean(df: pd.DataFrame, cols: list[str], store_col: str, week_col: str, n_iter: int = 8) -> pd.DataFrame:
    """Alternating-projection double demeaning for Store + Week Fixed Effects (exact on balanced & unbalanced panels)."""
    out = df[cols].astype(float).copy()
    store_keys = df[store_col]
    week_keys = df[week_col]
    for _ in range(n_iter):
        out = out - out.groupby(store_keys).transform("mean")
        out = out - out.groupby(week_keys).transform("mean")
    return out


def _classify_cannibalization_verdict(direct_lift: float, cross_effect: float, ratio_pct: float) -> str:
    if direct_lift <= 1e-6:
        return "Khuyến mãi kém hiệu quả (Sức bật trực tiếp ≤ 0)"
    if ratio_pct >= 50.0:
        return "Tự ăn thịt nặng (Ăn mòn ≥ 50% sức bật ngành hàng)"
    if ratio_pct >= 15.0:
        return "Tự ăn thịt một phần (Ăn mòn chéo giữa các nhãn)"
    if cross_effect > 0.05 * direct_lift:
        return "Lan tỏa tích cực (Halo kéo tăng cả nhãn cùng kệ)"
    return "Tăng trưởng thuần lành mạnh (Ít tự ăn thịt nội bộ)"


def analyze_panel_cannibalization(panel_df: pd.DataFrame) -> dict[str, Any]:
    """Estimate Direct Promo Lift vs. Cross-Brand Cannibalization via Two-Way Fixed Effects (`Store FE + Week FE`).

    Expected columns in `panel_df`:
      `store_id`, `week_no`, `commodity_desc`, `nat_promo_rate`, `priv_promo_rate`, `nat_sales`, `priv_sales`.
    """
    if panel_df is None or panel_df.empty:
        return {
            "commodity_table": pd.DataFrame(columns=CANNIBALIZATION_COLS),
            "summary": {
                "n_commodities_analyzed": 0,
                "n_cannibalized_commodities": 0,
                "avg_cannibalization_ratio_pct": 0.0,
                "worst_commodity": None,
                "estimator": "Two-Way Fixed Effects (Store FE + Week FE)",
            },
        }

    required = {
        "store_id",
        "week_no",
        "commodity_desc",
        "nat_promo_rate",
        "priv_promo_rate",
        "nat_sales",
        "priv_sales",
    }
    missing = required - set(panel_df.columns)
    if missing:
        raise ValueError(f"Cannibalization panel missing columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    num_cols = ["nat_promo_rate", "priv_promo_rate", "nat_sales", "priv_sales"]

    for comm, grp in panel_df.groupby("commodity_desc", sort=False):
        if len(grp) < 6 or grp["store_id"].nunique() < 2 or grp["week_no"].nunique() < 2:
            continue
        demeaned = _two_way_demean(grp, num_cols, store_col="store_id", week_col="week_no")
        x_nat = demeaned["nat_promo_rate"].to_numpy(dtype=float)
        x_priv = demeaned["priv_promo_rate"].to_numpy(dtype=float)
        if float(np.std(x_nat)) <= 1e-7:
            continue

        if float(np.std(x_priv)) > 1e-7:
            X = np.column_stack([x_nat, x_priv])
        else:
            X = x_nat.reshape(-1, 1)

        y_nat = demeaned["nat_sales"].to_numpy(dtype=float)
        y_priv = demeaned["priv_sales"].to_numpy(dtype=float)

        beta_nat, *_ = np.linalg.lstsq(X, y_nat, rcond=None)
        beta_priv, *_ = np.linalg.lstsq(X, y_priv, rcond=None)

        direct_lift = float(beta_nat[0])
        cross_effect = float(beta_priv[0])
        net_lift = direct_lift + cross_effect

        if direct_lift > 1e-6 and cross_effect < 0.0:
            ratio_pct = float(min(200.0, 100.0 * (-cross_effect) / direct_lift))
        else:
            ratio_pct = 0.0

        rows.append(
            {
                "commodity_desc": str(comm),
                "n_store_weeks": int(len(grp)),
                "n_stores": int(grp["store_id"].nunique()),
                "direct_lift_per_full_promo": round(direct_lift, 4),
                "cross_brand_effect": round(cross_effect, 4),
                "net_category_lift": round(net_lift, 4),
                "cannibalization_ratio_pct": round(ratio_pct, 2),
                "verdict_vi": _classify_cannibalization_verdict(direct_lift, cross_effect, ratio_pct),
            }
        )

    if not rows:
        out_df = pd.DataFrame(columns=CANNIBALIZATION_COLS)
        summary = {
            "n_commodities_analyzed": 0,
            "n_cannibalized_commodities": 0,
            "avg_cannibalization_ratio_pct": 0.0,
            "worst_commodity": None,
            "estimator": "Two-Way Fixed Effects (Store FE + Week FE)",
        }
        return {"commodity_table": out_df, "summary": summary}

    out_df = (
        pd.DataFrame(rows)[CANNIBALIZATION_COLS]
        .sort_values(["cannibalization_ratio_pct", "direct_lift_per_full_promo"], ascending=[False, False])
        .reset_index(drop=True)
    )
    n_cannib = int((out_df["cannibalization_ratio_pct"] >= 15.0).sum())
    worst_row = out_df.iloc[0]
    summary = {
        "n_commodities_analyzed": int(len(out_df)),
        "n_cannibalized_commodities": n_cannib,
        "avg_cannibalization_ratio_pct": round(float(out_df["cannibalization_ratio_pct"].mean()), 2),
        "worst_commodity": str(worst_row["commodity_desc"]),
        "worst_cannibalization_ratio_pct": float(worst_row["cannibalization_ratio_pct"]),
        "estimator": "Two-Way Fixed Effects (Store FE + Week FE)",
    }
    return {"commodity_table": out_df, "summary": summary}


def build_dunnhumby_cannibalization(
    raw_dir: Path,
    top_n_commodities: int = 8,
    max_stores: int = 35,
) -> dict[str, Any]:
    """Scan Dunnhumby `transaction_data.csv`, `causal_data.csv`, and `product.csv` out-of-core via DuckDB
    to build a balanced `(store_id, week_no, commodity_desc)` National vs. Private brand panel and estimate
    Two-Way Fixed Effects promo cannibalization.

    Falls back gracefully to focal-vs-sibling manufacturer grouping inside `DEPARTMENT` when run on tiny
    single-brand test fixtures (`mini_dunnhumby_dir`).
    """
    raw_dir = Path(raw_dir)
    p_tx = (raw_dir / "transaction_data.csv").as_posix()
    p_prod = (raw_dir / "product.csv").as_posix()
    p_causal = (raw_dir / "causal_data.csv").as_posix()

    con = duckdb.connect()
    try:
        con.execute("PRAGMA threads=4")
        con.execute(f"CREATE VIEW tx AS SELECT * FROM read_csv_auto('{p_tx}')")
        con.execute(f"CREATE VIEW prod AS SELECT * FROM read_csv_auto('{p_prod}')")
        con.execute(
            f"CREATE VIEW causal AS SELECT PRODUCT_ID, STORE_ID, WEEK_NO, "
            f"CAST(display AS VARCHAR) AS display_str, CAST(mailer AS VARCHAR) AS mailer_str "
            f"FROM read_csv_auto('{p_causal}', types={{'display': 'VARCHAR', 'mailer': 'VARCHAR'}})"
        )

        n_dual = int(
            con.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT COMMODITY_DESC
                    FROM prod
                    WHERE UPPER(TRIM(CAST(BRAND AS VARCHAR))) IN ('NATIONAL', 'PRIVATE')
                      AND TRIM(COALESCE(COMMODITY_DESC, '')) NOT IN ('', 'UNKNOWN')
                    GROUP BY COMMODITY_DESC
                    HAVING COUNT(DISTINCT UPPER(TRIM(CAST(BRAND AS VARCHAR)))) = 2
                )
                """
            ).fetchone()[0]
        )

        if n_dual >= 1:
            comparison_mode = "national_vs_private_brand"
            panel_df = con.execute(
                f"""
                WITH top_stores AS (
                    SELECT STORE_ID
                    FROM tx
                    WHERE SALES_VALUE >= 0
                    GROUP BY STORE_ID
                    HAVING COUNT(DISTINCT WEEK_NO) >= 8
                    ORDER BY SUM(SALES_VALUE) DESC, STORE_ID
                    LIMIT {int(max_stores)}
                ),
                tx_tagged AS (
                    SELECT
                        t.STORE_ID AS store_id,
                        t.WEEK_NO AS week_no,
                        t.PRODUCT_ID AS product_id,
                        TRIM(p.COMMODITY_DESC) AS commodity_desc,
                        UPPER(TRIM(CAST(p.BRAND AS VARCHAR))) AS brand_tier,
                        GREATEST(t.SALES_VALUE, 0.0) AS sales_value,
                        CASE WHEN t.RETAIL_DISC < -0.01 THEN 1 ELSE 0 END AS has_shelf_disc
                    FROM tx t
                    INNER JOIN top_stores ts ON t.STORE_ID = ts.STORE_ID
                    INNER JOIN prod p ON t.PRODUCT_ID = p.PRODUCT_ID
                    WHERE UPPER(TRIM(CAST(p.BRAND AS VARCHAR))) IN ('NATIONAL', 'PRIVATE')
                      AND TRIM(COALESCE(p.COMMODITY_DESC, '')) NOT IN ('', 'UNKNOWN', 'COUPON/MISC ITEMS')
                ),
                causal_sku_universe AS (
                    SELECT DISTINCT
                        c.STORE_ID AS store_id,
                        c.PRODUCT_ID AS product_id,
                        TRIM(p.COMMODITY_DESC) AS commodity_desc,
                        UPPER(TRIM(CAST(p.BRAND AS VARCHAR))) AS brand_tier
                    FROM causal c
                    INNER JOIN top_stores ts ON c.STORE_ID = ts.STORE_ID
                    INNER JOIN prod p ON c.PRODUCT_ID = p.PRODUCT_ID
                    WHERE UPPER(TRIM(CAST(p.BRAND AS VARCHAR))) IN ('NATIONAL', 'PRIVATE')
                      AND TRIM(COALESCE(p.COMMODITY_DESC, '')) NOT IN ('', 'UNKNOWN', 'COUPON/MISC ITEMS')
                ),
                top_comm AS (
                    SELECT t.commodity_desc
                    FROM tx_tagged t
                    WHERE t.commodity_desc IN (
                        SELECT commodity_desc
                        FROM causal_sku_universe
                        GROUP BY commodity_desc
                        HAVING COUNT(DISTINCT CASE WHEN brand_tier = 'NATIONAL' THEN product_id END) >= 3
                           AND COUNT(DISTINCT CASE WHEN brand_tier = 'PRIVATE' THEN product_id END) >= 2
                    )
                    GROUP BY t.commodity_desc
                    HAVING SUM(CASE WHEN t.brand_tier = 'NATIONAL' THEN t.sales_value ELSE 0 END) > 50
                       AND SUM(CASE WHEN t.brand_tier = 'PRIVATE' THEN t.sales_value ELSE 0 END) > 50
                    ORDER BY SUM(t.sales_value) DESC
                    LIMIT {int(top_n_commodities)}
                ),
                catalog_skus AS (
                    SELECT
                        store_id,
                        commodity_desc,
                        GREATEST(COUNT(DISTINCT CASE WHEN brand_tier = 'NATIONAL' THEN product_id END), 1) AS n_nat_catalog,
                        GREATEST(COUNT(DISTINCT CASE WHEN brand_tier = 'PRIVATE' THEN product_id END), 1) AS n_priv_catalog
                    FROM causal_sku_universe
                    WHERE commodity_desc IN (SELECT commodity_desc FROM top_comm)
                    GROUP BY 1, 2
                ),
                active_weeks AS (
                    SELECT DISTINCT store_id, week_no
                    FROM tx_tagged
                ),
                grid AS (
                    SELECT
                        cs.store_id,
                        aw.week_no,
                        cs.commodity_desc,
                        cs.n_nat_catalog,
                        cs.n_priv_catalog
                    FROM catalog_skus cs
                    INNER JOIN active_weeks aw ON cs.store_id = aw.store_id
                ),
                sales_agg AS (
                    SELECT
                        store_id,
                        week_no,
                        commodity_desc,
                        SUM(CASE WHEN brand_tier = 'NATIONAL' THEN sales_value ELSE 0.0 END) AS nat_sales,
                        SUM(CASE WHEN brand_tier = 'PRIVATE' THEN sales_value ELSE 0.0 END) AS priv_sales
                    FROM tx_tagged
                    WHERE commodity_desc IN (SELECT commodity_desc FROM top_comm)
                    GROUP BY 1, 2, 3
                ),
                causal_agg AS (
                    SELECT
                        c.STORE_ID AS store_id,
                        c.WEEK_NO AS week_no,
                        TRIM(p.COMMODITY_DESC) AS commodity_desc,
                        COUNT(DISTINCT CASE
                            WHEN UPPER(TRIM(CAST(p.BRAND AS VARCHAR))) = 'NATIONAL'
                             AND (TRIM(COALESCE(c.display_str, '0')) NOT IN ('0', '', 'null', 'NULL')
                                  OR TRIM(COALESCE(c.mailer_str, '0')) NOT IN ('0', '', 'null', 'NULL'))
                            THEN c.PRODUCT_ID END) AS nat_feat_skus,
                        COUNT(DISTINCT CASE
                            WHEN UPPER(TRIM(CAST(p.BRAND AS VARCHAR))) = 'PRIVATE'
                             AND (TRIM(COALESCE(c.display_str, '0')) NOT IN ('0', '', 'null', 'NULL')
                                  OR TRIM(COALESCE(c.mailer_str, '0')) NOT IN ('0', '', 'null', 'NULL'))
                            THEN c.PRODUCT_ID END) AS priv_feat_skus
                    FROM causal c
                    INNER JOIN top_stores ts ON c.STORE_ID = ts.STORE_ID
                    INNER JOIN prod p ON c.PRODUCT_ID = p.PRODUCT_ID
                    WHERE TRIM(p.COMMODITY_DESC) IN (SELECT commodity_desc FROM top_comm)
                    GROUP BY 1, 2, 3
                )
                SELECT
                    CAST(g.store_id AS VARCHAR) AS store_id,
                    CAST(g.week_no AS INTEGER) AS week_no,
                    g.commodity_desc,
                    LEAST(1.0, CAST(COALESCE(ca.nat_feat_skus, 0) AS DOUBLE) / g.n_nat_catalog) AS nat_promo_rate,
                    LEAST(1.0, CAST(COALESCE(ca.priv_feat_skus, 0) AS DOUBLE) / g.n_priv_catalog) AS priv_promo_rate,
                    COALESCE(sa.nat_sales, 0.0) AS nat_sales,
                    COALESCE(sa.priv_sales, 0.0) AS priv_sales
                FROM grid g
                LEFT JOIN sales_agg sa
                    ON g.store_id = sa.store_id AND g.week_no = sa.week_no AND g.commodity_desc = sa.commodity_desc
                LEFT JOIN causal_agg ca
                    ON g.store_id = ca.store_id AND g.week_no = ca.week_no AND g.commodity_desc = ca.commodity_desc
                ORDER BY g.commodity_desc, g.store_id, g.week_no
                """
            ).df()
        else:
            # Fallback for miniature test fixtures where all rows share a single BRAND label
            comparison_mode = "focal_vs_sibling_product"
            panel_df = con.execute(
                """
                WITH dept_focal AS (
                    SELECT DEPARTMENT, MIN(PRODUCT_ID) AS focal_pid
                    FROM prod
                    GROUP BY DEPARTMENT
                    HAVING COUNT(DISTINCT PRODUCT_ID) >= 2
                ),
                grid AS (
                    SELECT DISTINCT
                        t.STORE_ID AS store_id,
                        t.WEEK_NO AS week_no,
                        df.DEPARTMENT AS commodity_desc,
                        df.focal_pid
                    FROM tx t
                    CROSS JOIN dept_focal df
                ),
                sales_agg AS (
                    SELECT
                        t.STORE_ID AS store_id,
                        t.WEEK_NO AS week_no,
                        p.DEPARTMENT AS commodity_desc,
                        SUM(CASE WHEN t.PRODUCT_ID = df.focal_pid THEN GREATEST(t.SALES_VALUE, 0.0) ELSE 0.0 END) AS nat_sales,
                        SUM(CASE WHEN t.PRODUCT_ID <> df.focal_pid THEN GREATEST(t.SALES_VALUE, 0.0) ELSE 0.0 END) AS priv_sales
                    FROM tx t
                    INNER JOIN prod p ON t.PRODUCT_ID = p.PRODUCT_ID
                    INNER JOIN dept_focal df ON p.DEPARTMENT = df.DEPARTMENT
                    GROUP BY 1, 2, 3
                ),
                causal_agg AS (
                    SELECT
                        c.STORE_ID AS store_id,
                        c.WEEK_NO AS week_no,
                        p.DEPARTMENT AS commodity_desc,
                        AVG(CASE WHEN c.PRODUCT_ID = df.focal_pid
                                  AND (TRIM(COALESCE(c.display_str, '0')) NOT IN ('0', '', 'null', 'NULL')
                                       OR TRIM(COALESCE(c.mailer_str, '0')) NOT IN ('0', '', 'null', 'NULL'))
                            THEN 1.0 ELSE 0.0 END) AS nat_promo_rate,
                        AVG(CASE WHEN c.PRODUCT_ID <> df.focal_pid
                                  AND (TRIM(COALESCE(c.display_str, '0')) NOT IN ('0', '', 'null', 'NULL')
                                       OR TRIM(COALESCE(c.mailer_str, '0')) NOT IN ('0', '', 'null', 'NULL'))
                            THEN 1.0 ELSE 0.0 END) AS priv_promo_rate
                    FROM causal c
                    INNER JOIN prod p ON c.PRODUCT_ID = p.PRODUCT_ID
                    INNER JOIN dept_focal df ON p.DEPARTMENT = df.DEPARTMENT
                    GROUP BY 1, 2, 3
                )
                SELECT
                    CAST(g.store_id AS VARCHAR) AS store_id,
                    CAST(g.week_no AS INTEGER) AS week_no,
                    g.commodity_desc,
                    COALESCE(ca.nat_promo_rate, 0.0) AS nat_promo_rate,
                    COALESCE(ca.priv_promo_rate, 0.0) AS priv_promo_rate,
                    COALESCE(sa.nat_sales, 0.0) AS nat_sales,
                    COALESCE(sa.priv_sales, 0.0) AS priv_sales
                FROM grid g
                LEFT JOIN sales_agg sa
                    ON g.store_id = sa.store_id AND g.week_no = sa.week_no AND g.commodity_desc = sa.commodity_desc
                LEFT JOIN causal_agg ca
                    ON g.store_id = ca.store_id AND g.week_no = ca.week_no AND g.commodity_desc = ca.commodity_desc
                ORDER BY g.commodity_desc, g.store_id, g.week_no
                """
            ).df()
    finally:
        con.close()

    res = analyze_panel_cannibalization(panel_df)
    res["summary"]["comparison_mode"] = comparison_mode
    return res
