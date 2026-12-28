"""Tests for Layer 1: dataset validation and DuckDB out-of-core ETL."""

from __future__ import annotations

import pandas as pd
import pytest

from causalshield.data_check import validate_dunnhumby_dir
from causalshield.etl import build_dunnhumby_multi_campaign_panels, build_dunnhumby_panels


def test_validate_dunnhumby_dir_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="transaction_data.csv"):
        validate_dunnhumby_dir(tmp_path)


def test_etl_builds_weekly_and_household_panels(mini_dunnhumby_dir, tmp_path):
    out = build_dunnhumby_panels(mini_dunnhumby_dir, tmp_path, target_campaign=18, n_store_clusters=2)
    weekly = pd.read_parquet(out["weekly_panel"])
    hh = pd.read_parquet(out["household_panel"])

    assert {
        "week_no",
        "week_of_year",
        "store_cluster",
        "department",
        "sales_value",
        "quantity",
        "active_households",
        "display_rate",
        "mailer_rate",
    }.issubset(weekly.columns)
    assert {
        "household_key",
        "treated",
        "outcome_sales",
        "outcome_retained",
        "pre_recency_days",
        "pre_frequency",
        "pre_monetary",
        "pre_avg_basket",
        "pre_coupon_redemptions",
        "pre_prior_campaigns",
        "pre_display_exposure",
        "pre_mailer_exposure",
        "primary_store_cluster",
        "primary_department",
        "age_desc",
        "income_desc",
        "household_size_desc",
        "has_demographics",
    }.issubset(hh.columns)
    assert len(hh) == 60
    assert (hh.loc[~hh["has_demographics"], "age_desc"] == "Unknown").all()
    assert (hh.loc[~hh["has_demographics"], "income_desc"] == "Unknown").all()
    assert hh["treated"].sum() == 25
    assert (hh["pre_prior_campaigns"] > 0).any()


def test_etl_excludes_post_treatment_transactions_from_confounders(mini_dunnhumby_dir, tmp_path):
    # Fixture puts a $9999.0 transaction on DAY == campaign_start_day (140) and coupon redempt on DAY == 150 for hh 1
    out = build_dunnhumby_panels(mini_dunnhumby_dir, tmp_path, target_campaign=18, n_store_clusters=2)
    hh = pd.read_parquet(out["household_panel"]).set_index("household_key")

    assert hh.loc[1, "pre_monetary"] < 500.0
    assert hh.loc[1, "pre_coupon_redemptions"] == 0
    assert hh.loc[1, "outcome_sales"] >= 9999.0


def test_validate_dunnhumby_handles_mixed_alphanumeric_causal_data_past_sniff_window(mini_dunnhumby_dir):
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "src" / "causalshield" / "data_check.py").read_text(encoding="utf-8")
    assert "all_varchar=true" in src
    # Write 25,000 numeric '0' rows before alphanumeric 'A' to exceed DuckDB's 20,480-row sniff window
    n_num = 25000
    causal = pd.DataFrame(
        {
            "PRODUCT_ID": [101] * (n_num + 5),
            "STORE_ID": [301] * (n_num + 5),
            "WEEK_NO": [1] * (n_num + 5),
            "display": ["0"] * n_num + ["A"] * 5,
            "mailer": ["0"] * n_num + ["A"] * 5,
        }
    )
    causal.to_csv(mini_dunnhumby_dir / "causal_data.csv", index=False)
    counts = validate_dunnhumby_dir(mini_dunnhumby_dir)
    assert counts["causal_data.csv"] == n_num + 5


def test_etl_excludes_launch_week_causal_exposure(mini_dunnhumby_dir, tmp_path):
    # Campaign 18 starts on DAY=140 (WEEK_NO=20). Put display/mailer ONLY in WEEK_NO=20 and 0 before.
    causal = pd.read_csv(mini_dunnhumby_dir / "causal_data.csv")
    causal["display"] = causal["WEEK_NO"].apply(lambda w: "A" if w == 20 else "0")
    causal["mailer"] = causal["WEEK_NO"].apply(lambda w: "A" if w == 20 else "0")
    causal.to_csv(mini_dunnhumby_dir / "causal_data.csv", index=False)

    # Ensure household 2 has a transaction on DAY=138 (same launch week WEEK_NO=20, DAY < 140)
    tx = pd.read_csv(mini_dunnhumby_dir / "transaction_data.csv")
    extra = tx.iloc[[0]].copy()
    extra["household_key"] = 2
    extra["BASKET_ID"] = 999999
    extra["DAY"] = 138
    extra["WEEK_NO"] = 20
    pd.concat([tx, extra], ignore_index=True).to_csv(mini_dunnhumby_dir / "transaction_data.csv", index=False)

    out = build_dunnhumby_panels(mini_dunnhumby_dir, tmp_path, target_campaign=18, n_store_clusters=2)
    hh = pd.read_parquet(out["household_panel"]).set_index("household_key")
    assert hh.loc[2, "pre_display_exposure"] == 0.0
    assert hh.loc[2, "pre_mailer_exposure"] == 0.0


def test_etl_multi_campaign_panels_are_sorted_by_household_key_and_deterministic(mini_dunnhumby_dir, tmp_path):
    res1 = build_dunnhumby_multi_campaign_panels(mini_dunnhumby_dir, campaigns=(18,), n_store_clusters=2)
    res2 = build_dunnhumby_multi_campaign_panels(mini_dunnhumby_dir, campaigns=(18,), n_store_clusters=2)
    out_single = build_dunnhumby_panels(mini_dunnhumby_dir, tmp_path, target_campaign=18, n_store_clusters=2)
    hh_single = pd.read_parquet(out_single["household_panel"])

    assert len(res1) == 1 and len(res2) == 1
    meta1, df1 = res1[0]
    _, df2 = res2[0]
    assert meta1["campaign_id"] == 18
    assert df1["household_key"].is_monotonic_increasing
    pd.testing.assert_frame_equal(df1, df2, check_exact=True)
    pd.testing.assert_frame_equal(df1, hh_single, rtol=1e-12, atol=1e-12)
