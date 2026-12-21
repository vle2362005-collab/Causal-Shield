"""Tests for Layer 1: dataset validation and DuckDB out-of-core ETL."""

from __future__ import annotations

import pandas as pd
import pytest

from causalshield.data_check import validate_dunnhumby_dir
from causalshield.etl import build_dunnhumby_panels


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
