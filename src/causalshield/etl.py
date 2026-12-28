"""Layer 1: DuckDB out-of-core ETL for Dunnhumby (~39.4M rows across 8 tables)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import duckdb
import pandas as pd

from causalshield.data_check import validate_dunnhumby_dir


def build_dunnhumby_panels(
    raw_dir: Path,
    out_dir: Path,
    target_campaign: int = 18,
    n_store_clusters: int = 5,
    post_window_buffer_days: int = 28,
) -> dict[str, Path]:
    """Process 8 Dunnhumby CSVs out-of-core with DuckDB into weekly and household panels.

    Strict causal hygiene guarantees:
    - All pre-treatment confounders (Z) strictly filter `DAY < campaign_start_day`.
    - Treatment (T) is Intent-to-Treat (ITT) from `campaign_table`, never `coupon_redempt`.
    - Prior campaigns (`START_DAY < target_start_day`) are explicitly tracked in `pre_prior_campaigns`.
    - Missing `hh_demographic` records (~68% in Dunnhumby) are preserved and labeled `"Unknown"`
      with `has_demographics = False`.
    - Store clusters and `week_of_year = ((week_no - 1) % 52) + 1` stay 100% faithful to the schema.
    """
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    file_counts = validate_dunnhumby_dir(raw_dir)

    p_tx = (raw_dir / "transaction_data.csv").as_posix()
    p_prod = (raw_dir / "product.csv").as_posix()
    p_demo = (raw_dir / "hh_demographic.csv").as_posix()
    p_ctab = (raw_dir / "campaign_table.csv").as_posix()
    p_cdesc = (raw_dir / "campaign_desc.csv").as_posix()
    p_credem = (raw_dir / "coupon_redempt.csv").as_posix()
    p_causal = (raw_dir / "causal_data.csv").as_posix()

    weekly_out = out_dir / "weekly_panel.parquet"
    hh_out = out_dir / "household_panel.parquet"
    summary_out = out_dir / "etl_summary.json"

    con = duckdb.connect()
    try:
        con.execute("PRAGMA threads=4")
        # Register views for out-of-core scanning
        con.execute(f"CREATE VIEW tx AS SELECT * FROM read_csv_auto('{p_tx}')")
        con.execute(f"CREATE VIEW prod AS SELECT * FROM read_csv_auto('{p_prod}')")
        con.execute(f"CREATE VIEW demo AS SELECT * FROM read_csv_auto('{p_demo}')")
        con.execute(f"CREATE VIEW ctab AS SELECT * FROM read_csv_auto('{p_ctab}')")
        con.execute(f"CREATE VIEW cdesc AS SELECT * FROM read_csv_auto('{p_cdesc}')")
        con.execute(f"CREATE VIEW credem AS SELECT * FROM read_csv_auto('{p_credem}')")
        con.execute(
            f"CREATE VIEW causal AS SELECT PRODUCT_ID, STORE_ID, WEEK_NO, "
            f"CAST(display AS VARCHAR) AS display_str, CAST(mailer AS VARCHAR) AS mailer_str "
            f"FROM read_csv_auto('{p_causal}', types={{'display': 'VARCHAR', 'mailer': 'VARCHAR'}})"
        )

        # Look up target campaign boundaries
        row = con.execute(
            "SELECT START_DAY, END_DAY, DESCRIPTION FROM cdesc WHERE CAMPAIGN = ?",
            [int(target_campaign)],
        ).fetchone()
        if row is None:
            raise ValueError(f"Campaign {target_campaign} not found in campaign_desc.csv")
        start_day, end_day, campaign_type = int(row[0]), int(row[1]), str(row[2])
        post_end_day = end_day + int(post_window_buffer_days)
        sw_row = con.execute(
            f"SELECT MIN(WEEK_NO) FROM tx WHERE DAY >= {start_day}"
        ).fetchone()
        start_week = int(sw_row[0]) if (sw_row is not None and sw_row[0] is not None) else ((start_day - 1) // 7 + 1)

        # Deterministic store clusters from pre-treatment store revenue quantiles (prevents leakage)
        con.execute(
            f"""
            CREATE TEMP TABLE store_clusters AS
            WITH store_rev AS (
                SELECT STORE_ID, SUM(SALES_VALUE) AS pre_store_sales
                FROM tx
                WHERE DAY < {start_day} AND SALES_VALUE >= 0
                GROUP BY STORE_ID
            ),
            all_stores AS (
                SELECT DISTINCT STORE_ID FROM tx
            ),
            ranked AS (
                SELECT
                    a.STORE_ID,
                    COALESCE(s.pre_store_sales, 0.0) AS pre_store_sales,
                    NTILE({int(n_store_clusters)}) OVER (ORDER BY COALESCE(s.pre_store_sales, 0.0) DESC, a.STORE_ID) AS tile
                FROM all_stores a
                LEFT JOIN store_rev s ON a.STORE_ID = s.STORE_ID
            )
            SELECT STORE_ID, 'CLUSTER_' || CAST(tile AS VARCHAR) AS store_cluster
            FROM ranked
            """
        )

        # Out-of-core aggregation of ~36.8M-row causal_data using exact BIGINT counts (100% associative under threads=4)
        con.execute(
            """
            CREATE TEMP TABLE causal_weekly_agg AS
            SELECT
                c.WEEK_NO AS week_no,
                COALESCE(sc.store_cluster, 'CLUSTER_1') AS store_cluster,
                COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER') AS department,
                CAST(SUM(CASE WHEN TRIM(COALESCE(c.display_str, '0')) NOT IN ('0', '', 'null', 'NULL') THEN 1 ELSE 0 END) AS DOUBLE)
                    / NULLIF(COUNT(*), 0) AS display_rate,
                CAST(SUM(CASE WHEN TRIM(COALESCE(c.mailer_str, '0')) NOT IN ('0', '', 'null', 'NULL') THEN 1 ELSE 0 END) AS DOUBLE)
                    / NULLIF(COUNT(*), 0) AS mailer_rate
            FROM causal c
            LEFT JOIN store_clusters sc ON c.STORE_ID = sc.STORE_ID
            LEFT JOIN prod p ON c.PRODUCT_ID = p.PRODUCT_ID
            GROUP BY 1, 2, 3
            """
        )

        # Lock single-threaded deterministic execution for remaining transaction aggregations
        con.execute("PRAGMA threads=1")

        # Detect whether panel has complete 7-day calendar weeks (excludes truncated boundary weeks like Week 1 & 102 on Dunnhumby)
        wk_day_stats = con.execute(
            """
            WITH wd AS (
                SELECT WEEK_NO, COUNT(DISTINCT DAY) AS n_days
                FROM tx
                GROUP BY 1
            )
            SELECT COALESCE(MAX(n_days), 0), COALESCE(AVG(CASE WHEN n_days >= 7 THEN 1.0 ELSE 0.0 END), 0.0)
            FROM wd
            """
        ).fetchone()
        enforce_full_7day_weeks = bool(wk_day_stats and int(wk_day_stats[0]) >= 7 and float(wk_day_stats[1]) >= 0.70)
        full_week_clause = (
            "WHERE t.WEEK_NO IN (SELECT WEEK_NO FROM tx GROUP BY 1 HAVING COUNT(DISTINCT DAY) >= 7)"
            if enforce_full_7day_weeks
            else ""
        )

        # Panel 1: Weekly forecasting & early-warning panel (WEEK_NO x store_cluster x department)
        con.execute(
            f"""
            COPY (
                WITH tx_weekly AS (
                    SELECT
                        t.WEEK_NO AS week_no,
                        ((t.WEEK_NO - 1) % 52) + 1 AS week_of_year,
                        COALESCE(sc.store_cluster, 'CLUSTER_1') AS store_cluster,
                        COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER') AS department,
                        SUM(GREATEST(t.SALES_VALUE, 0.0)) AS sales_value,
                        SUM(GREATEST(t.QUANTITY, 0)) AS quantity,
                        COUNT(DISTINCT t.household_key) AS active_households
                    FROM tx t
                    LEFT JOIN store_clusters sc ON t.STORE_ID = sc.STORE_ID
                    LEFT JOIN prod p ON t.PRODUCT_ID = p.PRODUCT_ID
                    {full_week_clause}
                    GROUP BY 1, 2, 3, 4
                )
                SELECT
                    w.week_no,
                    w.week_of_year,
                    w.store_cluster,
                    w.department,
                    w.sales_value,
                    w.quantity,
                    w.active_households,
                    COALESCE(c.display_rate, 0.0) AS display_rate,
                    COALESCE(c.mailer_rate, 0.0) AS mailer_rate
                FROM tx_weekly w
                LEFT JOIN causal_weekly_agg c
                    ON w.week_no = c.week_no
                    AND w.store_cluster = c.store_cluster
                    AND w.department = c.department
                ORDER BY w.store_cluster, w.department, w.week_no
            ) TO '{weekly_out.as_posix()}' (FORMAT PARQUET, COMPRESSION SNAPPY)
            """
        )

        # Panel 2: Household-level causal panel with strict DAY < start_day pre-treatment cutoff
        con.execute(
            f"""
            COPY (
                WITH all_hh AS (
                    SELECT DISTINCT household_key FROM tx
                    UNION
                    SELECT DISTINCT household_key FROM ctab
                    UNION
                    SELECT DISTINCT household_key FROM demo
                ),
                pre_tx AS (
                    SELECT
                        t.household_key,
                        {start_day} - MAX(t.DAY) AS pre_recency_days,
                        COUNT(DISTINCT t.BASKET_ID) AS pre_frequency,
                        SUM(GREATEST(t.SALES_VALUE, 0.0)) AS pre_monetary,
                        SUM(GREATEST(t.SALES_VALUE, 0.0)) / NULLIF(COUNT(DISTINCT t.BASKET_ID), 0) AS pre_avg_basket
                    FROM tx t
                    WHERE t.DAY < {start_day} AND t.WEEK_NO < {start_week}
                    GROUP BY t.household_key
                ),
                pre_primary_cluster AS (
                    SELECT household_key, store_cluster AS primary_store_cluster
                    FROM (
                        SELECT
                            t.household_key,
                            COALESCE(sc.store_cluster, 'CLUSTER_1') AS store_cluster,
                            SUM(GREATEST(t.SALES_VALUE, 0.0)) AS spend,
                            ROW_NUMBER() OVER (PARTITION BY t.household_key ORDER BY SUM(GREATEST(t.SALES_VALUE, 0.0)) DESC, COALESCE(sc.store_cluster, 'CLUSTER_1')) AS rn
                        FROM tx t
                        LEFT JOIN store_clusters sc ON t.STORE_ID = sc.STORE_ID
                        WHERE t.DAY < {start_day}
                        GROUP BY 1, 2
                    )
                    WHERE rn = 1
                ),
                pre_primary_dept AS (
                    SELECT household_key, department AS primary_department
                    FROM (
                        SELECT
                            t.household_key,
                            COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER') AS department,
                            SUM(GREATEST(t.SALES_VALUE, 0.0)) AS spend,
                            ROW_NUMBER() OVER (PARTITION BY t.household_key ORDER BY SUM(GREATEST(t.SALES_VALUE, 0.0)) DESC, COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER')) AS rn
                        FROM tx t
                        LEFT JOIN prod p ON t.PRODUCT_ID = p.PRODUCT_ID
                        WHERE t.DAY < {start_day}
                        GROUP BY 1, 2
                    )
                    WHERE rn = 1
                ),
                pre_redempt AS (
                    SELECT
                        household_key,
                        COUNT(*) AS pre_coupon_redemptions
                    FROM credem
                    WHERE DAY < {start_day}
                    GROUP BY household_key
                ),
                pre_prior_camp AS (
                    SELECT
                        ct.household_key,
                        COUNT(DISTINCT ct.CAMPAIGN) AS pre_prior_campaigns
                    FROM ctab ct
                    INNER JOIN cdesc cd ON ct.CAMPAIGN = cd.CAMPAIGN
                    WHERE cd.START_DAY < {start_day}
                    GROUP BY ct.household_key
                ),
                pre_causal_exposure AS (
                    SELECT
                        t.household_key,
                        AVG(COALESCE(cw.display_rate, 0.0)) AS pre_display_exposure,
                        AVG(COALESCE(cw.mailer_rate, 0.0)) AS pre_mailer_exposure
                    FROM tx t
                    LEFT JOIN store_clusters sc ON t.STORE_ID = sc.STORE_ID
                    LEFT JOIN prod p ON t.PRODUCT_ID = p.PRODUCT_ID
                    LEFT JOIN causal_weekly_agg cw
                        ON t.WEEK_NO = cw.week_no
                        AND COALESCE(sc.store_cluster, 'CLUSTER_1') = cw.store_cluster
                        AND COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER') = cw.department
                    WHERE t.DAY < {start_day} AND t.WEEK_NO < {start_week}
                    GROUP BY t.household_key
                ),
                itt_target AS (
                    SELECT DISTINCT household_key, 1 AS treated
                    FROM ctab
                    WHERE CAMPAIGN = {int(target_campaign)}
                ),
                post_tx AS (
                    SELECT
                        household_key,
                        SUM(GREATEST(SALES_VALUE, 0.0)) AS outcome_sales,
                        CASE WHEN COUNT(DISTINCT BASKET_ID) > 0 THEN 1 ELSE 0 END AS outcome_retained
                    FROM tx
                    WHERE DAY >= {start_day} AND DAY <= {post_end_day}
                    GROUP BY household_key
                )
                SELECT
                    h.household_key,
                    COALESCE(itt.treated, 0) AS treated,
                    COALESCE(post.outcome_sales, 0.0) AS outcome_sales,
                    COALESCE(post.outcome_retained, 0) AS outcome_retained,
                    COALESCE(pre.pre_recency_days, {start_day}) AS pre_recency_days,
                    COALESCE(pre.pre_frequency, 0) AS pre_frequency,
                    COALESCE(pre.pre_monetary, 0.0) AS pre_monetary,
                    COALESCE(pre.pre_avg_basket, 0.0) AS pre_avg_basket,
                    COALESCE(cr.pre_coupon_redemptions, 0) AS pre_coupon_redemptions,
                    COALESCE(pc.pre_prior_campaigns, 0) AS pre_prior_campaigns,
                    COALESCE(pce.pre_display_exposure, 0.0) AS pre_display_exposure,
                    COALESCE(pce.pre_mailer_exposure, 0.0) AS pre_mailer_exposure,
                    COALESCE(cl.primary_store_cluster, 'CLUSTER_1') AS primary_store_cluster,
                    COALESCE(dp.primary_department, 'OTHER') AS primary_department,
                    COALESCE(NULLIF(TRIM(CAST(d.AGE_DESC AS VARCHAR)), ''), 'Unknown') AS age_desc,
                    COALESCE(NULLIF(TRIM(CAST(d.INCOME_DESC AS VARCHAR)), ''), 'Unknown') AS income_desc,
                    COALESCE(NULLIF(TRIM(CAST(d.HOUSEHOLD_SIZE_DESC AS VARCHAR)), ''), 'Unknown') AS household_size_desc,
                    CASE WHEN d.household_key IS NOT NULL THEN TRUE ELSE FALSE END AS has_demographics
                FROM all_hh h
                LEFT JOIN itt_target itt ON h.household_key = itt.household_key
                LEFT JOIN post_tx post ON h.household_key = post.household_key
                LEFT JOIN pre_tx pre ON h.household_key = pre.household_key
                LEFT JOIN pre_redempt cr ON h.household_key = cr.household_key
                LEFT JOIN pre_prior_camp pc ON h.household_key = pc.household_key
                LEFT JOIN pre_causal_exposure pce ON h.household_key = pce.household_key
                LEFT JOIN pre_primary_cluster cl ON h.household_key = cl.household_key
                LEFT JOIN pre_primary_dept dp ON h.household_key = dp.household_key
                LEFT JOIN demo d ON h.household_key = d.household_key
                ORDER BY h.household_key
            ) TO '{hh_out.as_posix()}' (FORMAT PARQUET, COMPRESSION SNAPPY)
            """
        )

        hh_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_households,
                SUM(treated) AS n_treated,
                SUM(CASE WHEN has_demographics THEN 1 ELSE 0 END) AS n_with_demographics
            FROM read_parquet('{hh_out.as_posix()}')
            """
        ).fetchone()
        n_hh, n_tr, n_demo = int(hh_stats[0]), int(hh_stats[1]), int(hh_stats[2])
        summary = {
            "raw_file_counts": file_counts,
            "total_raw_records": int(sum(file_counts.values())),
            "target_campaign": int(target_campaign),
            "campaign_type": campaign_type,
            "start_day": start_day,
            "end_day": end_day,
            "post_end_day": post_end_day,
            "n_store_clusters": int(n_store_clusters),
            "n_households": n_hh,
            "n_treated": n_tr,
            "n_control": n_hh - n_tr,
            "n_with_demographics": n_demo,
            "missing_demographics_pct": round(100.0 * (1.0 - n_demo / max(n_hh, 1)), 2),
        }
        summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        con.close()

    return {
        "weekly_panel": weekly_out,
        "household_panel": hh_out,
        "etl_summary": summary_out,
    }


def build_dunnhumby_multi_campaign_panels(
    raw_dir: Path,
    campaigns: tuple[int, ...] = (8, 13, 18),
    n_store_clusters: int = 5,
    post_window_buffer_days: int = 28,
) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    """Build strictly pre-treatment household panels across multiple chronological campaigns in a single DuckDB session."""
    raw_dir = Path(raw_dir)
    p_tx = (raw_dir / "transaction_data.csv").as_posix()
    p_prod = (raw_dir / "product.csv").as_posix()
    p_demo = (raw_dir / "hh_demographic.csv").as_posix()
    p_ctab = (raw_dir / "campaign_table.csv").as_posix()
    p_cdesc = (raw_dir / "campaign_desc.csv").as_posix()
    p_credem = (raw_dir / "coupon_redempt.csv").as_posix()
    p_causal = (raw_dir / "causal_data.csv").as_posix()

    results: list[tuple[dict[str, Any], pd.DataFrame]] = []
    con = duckdb.connect()
    try:
        con.execute("PRAGMA threads=4")
        con.execute(f"CREATE VIEW tx AS SELECT * FROM read_csv_auto('{p_tx}')")
        con.execute(f"CREATE VIEW prod AS SELECT * FROM read_csv_auto('{p_prod}')")
        con.execute(f"CREATE VIEW demo AS SELECT * FROM read_csv_auto('{p_demo}')")
        con.execute(f"CREATE VIEW ctab AS SELECT * FROM read_csv_auto('{p_ctab}')")
        con.execute(f"CREATE VIEW cdesc AS SELECT * FROM read_csv_auto('{p_cdesc}')")
        con.execute(f"CREATE VIEW credem AS SELECT * FROM read_csv_auto('{p_credem}')")
        con.execute(
            f"CREATE VIEW causal AS SELECT PRODUCT_ID, STORE_ID, WEEK_NO, "
            f"CAST(display AS VARCHAR) AS display_str, CAST(mailer AS VARCHAR) AS mailer_str "
            f"FROM read_csv_auto('{p_causal}', types={{'display': 'VARCHAR', 'mailer': 'VARCHAR'}})"
        )

        # Scan 36.8M-row causal_data ONCE with exact BIGINT sums (100% associative under threads=4)
        con.execute(
            """
            CREATE TEMP TABLE causal_store_dept_wk AS
            SELECT
                c.WEEK_NO AS week_no,
                c.STORE_ID AS store_id,
                COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER') AS department,
                COUNT(*) AS n_rows,
                SUM(CASE WHEN TRIM(COALESCE(c.display_str, '0')) NOT IN ('0', '', 'null', 'NULL') THEN 1 ELSE 0 END) AS disp_sum,
                SUM(CASE WHEN TRIM(COALESCE(c.mailer_str, '0')) NOT IN ('0', '', 'null', 'NULL') THEN 1 ELSE 0 END) AS mail_sum
            FROM causal c
            LEFT JOIN prod p ON c.PRODUCT_ID = p.PRODUCT_ID
            GROUP BY 1, 2, 3
            """
        )

        # Lock single-threaded deterministic execution for all per-campaign transaction aggregations
        con.execute("PRAGMA threads=1")

        for camp_id in campaigns:
            row = con.execute(
                "SELECT START_DAY, END_DAY, DESCRIPTION FROM cdesc WHERE CAMPAIGN = ?",
                [int(camp_id)],
            ).fetchone()
            if row is None:
                continue
            start_day, end_day, c_type = int(row[0]), int(row[1]), str(row[2])
            post_end_day = end_day + int(post_window_buffer_days)
            sw_row = con.execute(f"SELECT MIN(WEEK_NO) FROM tx WHERE DAY >= {start_day}").fetchone()
            start_week = int(sw_row[0]) if (sw_row is not None and sw_row[0] is not None) else ((start_day - 1) // 7 + 1)

            hh_df = con.execute(
                f"""
                WITH store_clusters_c AS (
                    WITH store_rev AS (
                        SELECT STORE_ID, SUM(SALES_VALUE) AS pre_store_sales
                        FROM tx WHERE DAY < {start_day} AND SALES_VALUE >= 0 GROUP BY STORE_ID
                    ),
                    all_stores AS (SELECT DISTINCT STORE_ID FROM tx),
                    ranked AS (
                        SELECT a.STORE_ID,
                               NTILE({int(n_store_clusters)}) OVER (ORDER BY COALESCE(s.pre_store_sales, 0.0) DESC, a.STORE_ID) AS tile
                        FROM all_stores a LEFT JOIN store_rev s ON a.STORE_ID = s.STORE_ID
                    )
                    SELECT STORE_ID, 'CLUSTER_' || CAST(tile AS VARCHAR) AS store_cluster FROM ranked
                ),
                causal_wk_c AS (
                    SELECT
                        cw.week_no,
                        COALESCE(sc.store_cluster, 'CLUSTER_1') AS store_cluster,
                        cw.department,
                        CAST(SUM(cw.disp_sum) AS DOUBLE) / NULLIF(SUM(cw.n_rows), 0) AS display_rate,
                        CAST(SUM(cw.mail_sum) AS DOUBLE) / NULLIF(SUM(cw.n_rows), 0) AS mailer_rate
                    FROM causal_store_dept_wk cw
                    LEFT JOIN store_clusters_c sc ON cw.store_id = sc.STORE_ID
                    WHERE cw.week_no < {start_week}
                    GROUP BY 1, 2, 3
                ),
                all_hh AS (
                    SELECT DISTINCT household_key FROM tx
                    UNION SELECT DISTINCT household_key FROM ctab
                    UNION SELECT DISTINCT household_key FROM demo
                ),
                pre_tx AS (
                    SELECT
                        t.household_key,
                        {start_day} - MAX(t.DAY) AS pre_recency_days,
                        COUNT(DISTINCT t.BASKET_ID) AS pre_frequency,
                        SUM(GREATEST(t.SALES_VALUE, 0.0)) AS pre_monetary,
                        SUM(GREATEST(t.SALES_VALUE, 0.0)) / NULLIF(COUNT(DISTINCT t.BASKET_ID), 0) AS pre_avg_basket
                    FROM tx t WHERE t.DAY < {start_day} AND t.WEEK_NO < {start_week} GROUP BY t.household_key
                ),
                pre_primary_cluster AS (
                    SELECT household_key, store_cluster AS primary_store_cluster FROM (
                        SELECT t.household_key, COALESCE(sc.store_cluster, 'CLUSTER_1') AS store_cluster,
                               ROW_NUMBER() OVER (PARTITION BY t.household_key ORDER BY SUM(GREATEST(t.SALES_VALUE, 0.0)) DESC, COALESCE(sc.store_cluster, 'CLUSTER_1')) AS rn
                        FROM tx t LEFT JOIN store_clusters_c sc ON t.STORE_ID = sc.STORE_ID
                        WHERE t.DAY < {start_day} GROUP BY 1, 2
                    ) WHERE rn = 1
                ),
                pre_primary_dept AS (
                    SELECT household_key, department AS primary_department FROM (
                        SELECT t.household_key, COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER') AS department,
                               ROW_NUMBER() OVER (PARTITION BY t.household_key ORDER BY SUM(GREATEST(t.SALES_VALUE, 0.0)) DESC, COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER')) AS rn
                        FROM tx t LEFT JOIN prod p ON t.PRODUCT_ID = p.PRODUCT_ID
                        WHERE t.DAY < {start_day} GROUP BY 1, 2
                    ) WHERE rn = 1
                ),
                pre_redempt AS (
                    SELECT household_key, COUNT(*) AS pre_coupon_redemptions
                    FROM credem WHERE DAY < {start_day} GROUP BY household_key
                ),
                pre_prior_camp AS (
                    SELECT ct.household_key, COUNT(DISTINCT ct.CAMPAIGN) AS pre_prior_campaigns
                    FROM ctab ct INNER JOIN cdesc cd ON ct.CAMPAIGN = cd.CAMPAIGN
                    WHERE cd.START_DAY < {start_day} GROUP BY ct.household_key
                ),
                pre_causal_exp AS (
                    SELECT t.household_key,
                           AVG(COALESCE(cw.display_rate, 0.0)) AS pre_display_exposure,
                           AVG(COALESCE(cw.mailer_rate, 0.0)) AS pre_mailer_exposure
                    FROM tx t
                    LEFT JOIN store_clusters_c sc ON t.STORE_ID = sc.STORE_ID
                    LEFT JOIN prod p ON t.PRODUCT_ID = p.PRODUCT_ID
                    LEFT JOIN causal_wk_c cw
                        ON t.WEEK_NO = cw.week_no
                        AND COALESCE(sc.store_cluster, 'CLUSTER_1') = cw.store_cluster
                        AND COALESCE(NULLIF(TRIM(p.DEPARTMENT), ''), 'OTHER') = cw.department
                    WHERE t.DAY < {start_day} AND t.WEEK_NO < {start_week}
                    GROUP BY t.household_key
                ),
                itt_target AS (
                    SELECT DISTINCT household_key, 1 AS treated FROM ctab WHERE CAMPAIGN = {int(camp_id)}
                ),
                post_tx AS (
                    SELECT household_key,
                           SUM(GREATEST(SALES_VALUE, 0.0)) AS outcome_sales,
                           CASE WHEN COUNT(DISTINCT BASKET_ID) > 0 THEN 1 ELSE 0 END AS outcome_retained
                    FROM tx WHERE DAY >= {start_day} AND DAY <= {post_end_day} GROUP BY household_key
                )
                SELECT
                    h.household_key,
                    COALESCE(itt.treated, 0) AS treated,
                    COALESCE(post.outcome_sales, 0.0) AS outcome_sales,
                    COALESCE(post.outcome_retained, 0) AS outcome_retained,
                    COALESCE(pre.pre_recency_days, {start_day}) AS pre_recency_days,
                    COALESCE(pre.pre_frequency, 0) AS pre_frequency,
                    COALESCE(pre.pre_monetary, 0.0) AS pre_monetary,
                    COALESCE(pre.pre_avg_basket, 0.0) AS pre_avg_basket,
                    COALESCE(cr.pre_coupon_redemptions, 0) AS pre_coupon_redemptions,
                    COALESCE(pc.pre_prior_campaigns, 0) AS pre_prior_campaigns,
                    COALESCE(pce.pre_display_exposure, 0.0) AS pre_display_exposure,
                    COALESCE(pce.pre_mailer_exposure, 0.0) AS pre_mailer_exposure,
                    COALESCE(cl.primary_store_cluster, 'CLUSTER_1') AS primary_store_cluster,
                    COALESCE(dp.primary_department, 'OTHER') AS primary_department,
                    COALESCE(NULLIF(TRIM(CAST(d.AGE_DESC AS VARCHAR)), ''), 'Unknown') AS age_desc,
                    COALESCE(NULLIF(TRIM(CAST(d.INCOME_DESC AS VARCHAR)), ''), 'Unknown') AS income_desc,
                    COALESCE(NULLIF(TRIM(CAST(d.HOUSEHOLD_SIZE_DESC AS VARCHAR)), ''), 'Unknown') AS household_size_desc,
                    CASE WHEN d.household_key IS NOT NULL THEN TRUE ELSE FALSE END AS has_demographics
                FROM all_hh h
                LEFT JOIN itt_target itt ON h.household_key = itt.household_key
                LEFT JOIN post_tx post ON h.household_key = post.household_key
                LEFT JOIN pre_tx pre ON h.household_key = pre.household_key
                LEFT JOIN pre_redempt cr ON h.household_key = cr.household_key
                LEFT JOIN pre_prior_camp pc ON h.household_key = pc.household_key
                LEFT JOIN pre_causal_exp pce ON h.household_key = pce.household_key
                LEFT JOIN pre_primary_cluster cl ON h.household_key = cl.household_key
                LEFT JOIN pre_primary_dept dp ON h.household_key = dp.household_key
                LEFT JOIN demo d ON h.household_key = d.household_key
                ORDER BY h.household_key
                """
            ).df()
            meta = {
                "campaign_id": int(camp_id),
                "campaign_type": c_type,
                "start_day": start_day,
                "end_day": end_day,
                "post_end_day": post_end_day,
            }
            results.append((meta, hh_df))
    finally:
        con.close()
    return results

