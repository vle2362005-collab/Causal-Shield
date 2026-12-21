"""Deterministic schema-faithful fixtures for CausalShield tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def mini_dunnhumby_dir(tmp_path: Path) -> Path:
    """Create miniature 8-table Dunnhumby CSV dataset with authentic schema."""
    raw = tmp_path / "dunnhumby"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. product.csv
    products = pd.DataFrame(
        {
            "PRODUCT_ID": [101, 102, 103, 104, 201, 202],
            "MANUFACTURER": [1, 1, 2, 2, 3, 3],
            "DEPARTMENT": ["GROCERY", "GROCERY", "GROCERY", "PRODUCE", "DRUG GM", "DRUG GM"],
            "BRAND": ["National"] * 6,
            "COMMODITY_DESC": ["SOFT DRINKS", "BAKED BREAD", "SNACKS", "FRUIT", "PERSONAL CARE", "VITAMINS"],
            "SUB_COMMODITY_DESC": ["SUB"] * 6,
            "CURR_SIZE_OF_PRODUCT": ["12 OZ"] * 6,
        }
    )
    products.to_csv(raw / "product.csv", index=False)

    # 2. campaign_desc.csv (prior Campaign 13 + target Campaign 18)
    campaign_desc = pd.DataFrame(
        {
            "DESCRIPTION": ["TypeA", "TypeA"],
            "CAMPAIGN": [13, 18],
            "START_DAY": [35, 140],
            "END_DAY": [75, 180],
        }
    )
    campaign_desc.to_csv(raw / "campaign_desc.csv", index=False)

    # 3. campaign_table.csv (households 1..60; ~40% treated in campaign 18, some in prior 13)
    hh_ids = np.arange(1, 61)
    camp_rows = []
    for hh in hh_ids:
        if hh % 3 == 0:
            camp_rows.append({"DESCRIPTION": "TypeA", "household_key": int(hh), "CAMPAIGN": 13})
        if hh <= 25:
            camp_rows.append({"DESCRIPTION": "TypeA", "household_key": int(hh), "CAMPAIGN": 18})
    pd.DataFrame(camp_rows).to_csv(raw / "campaign_table.csv", index=False)

    # 4. hh_demographic.csv (only 22 of 60 households -> mimics ~63% missing demographics)
    demo_hhs = list(range(1, 12)) + list(range(26, 37))
    demo = pd.DataFrame(
        {
            "AGE_DESC": [rng.choice(["25-34", "35-44", "45-54"]) for _ in demo_hhs],
            "MARITAL_STATUS_CODE": ["A"] * len(demo_hhs),
            "INCOME_DESC": [rng.choice(["25-34K", "50-74K", "75-99K"]) for _ in demo_hhs],
            "HOMEOWNER_DESC": ["Homeowner"] * len(demo_hhs),
            "HH_COMP_DESC": ["2 Adults Kids"] * len(demo_hhs),
            "HOUSEHOLD_SIZE_DESC": [rng.choice(["1", "2", "3", "4"]) for _ in demo_hhs],
            "KID_CATEGORY_DESC": ["None/Unknown"] * len(demo_hhs),
            "household_key": demo_hhs,
        }
    )
    demo.to_csv(raw / "hh_demographic.csv", index=False)

    # 5. coupon.csv & 6. coupon_redempt.csv
    pd.DataFrame(
        {"COUPON_UPC": [9001, 9002], "PRODUCT_ID": [101, 201], "CAMPAIGN": [13, 18]}
    ).to_csv(raw / "coupon.csv", index=False)

    redempt_rows = [
        {"household_key": int(hh), "DAY": 50, "COUPON_UPC": 9001, "CAMPAIGN": 13}
        for hh in hh_ids
        if hh % 4 == 0
    ]
    # Also include post-treatment redemption on DAY=150 that must NOT leak into pre_coupon_redemptions
    redempt_rows.append({"household_key": 1, "DAY": 150, "COUPON_UPC": 9002, "CAMPAIGN": 18})
    pd.DataFrame(redempt_rows).to_csv(raw / "coupon_redempt.csv", index=False)

    # 7. transaction_data.csv (days 1..210 => weeks 1..30 across 4 stores)
    tx_rows = []
    basket_id = 10000
    stores = [301, 302, 401, 402]
    prod_ids = products["PRODUCT_ID"].tolist()
    for hh in hh_ids:
        store = stores[hh % len(stores)]
        # Pre-treatment transactions (days 5..135)
        n_pre = 10 if hh <= 25 else 7
        pre_days = np.sort(rng.integers(5, 136, size=n_pre))
        for d in pre_days:
            basket_id += 1
            pid = int(rng.choice(prod_ids))
            sales = float(np.round(rng.uniform(8.0, 22.0) + (5.0 if hh <= 25 else 0.0), 2))
            tx_rows.append(
                {
                    "household_key": int(hh),
                    "BASKET_ID": basket_id,
                    "DAY": int(d),
                    "PRODUCT_ID": pid,
                    "QUANTITY": int(rng.integers(1, 4)),
                    "SALES_VALUE": sales,
                    "STORE_ID": store,
                    "RETAIL_DISC": -1.0,
                    "TRANS_TIME": 1200,
                    "WEEK_NO": int((d - 1) // 7 + 1),
                    "COUPON_DISC": 0.0,
                    "COUPON_MATCH_DISC": 0.0,
                }
            )
        # Post-treatment transactions (days 141..205)
        n_post = 6 if hh <= 25 else 4
        post_days = np.sort(rng.integers(141, 206, size=n_post))
        for d in post_days:
            basket_id += 1
            pid = int(rng.choice(prod_ids))
            lift = 10.0 if (hh <= 25 and hh % 2 == 0) else 0.0
            sales = float(np.round(rng.uniform(10.0, 20.0) + lift, 2))
            tx_rows.append(
                {
                    "household_key": int(hh),
                    "BASKET_ID": basket_id,
                    "DAY": int(d),
                    "PRODUCT_ID": pid,
                    "QUANTITY": int(rng.integers(1, 3)),
                    "SALES_VALUE": sales,
                    "STORE_ID": store,
                    "RETAIL_DISC": -0.5,
                    "TRANS_TIME": 1500,
                    "WEEK_NO": int((d - 1) // 7 + 1),
                    "COUPON_DISC": 0.0,
                    "COUPON_MATCH_DISC": 0.0,
                }
            )

    # Boundary-leakage sentinel: household 1 spends $9999.0 strictly ON campaign_start_day (DAY=140)
    basket_id += 1
    tx_rows.append(
        {
            "household_key": 1,
            "BASKET_ID": basket_id,
            "DAY": 140,
            "PRODUCT_ID": 101,
            "QUANTITY": 10,
            "SALES_VALUE": 9999.0,
            "STORE_ID": stores[1 % len(stores)],
            "RETAIL_DISC": 0.0,
            "TRANS_TIME": 1000,
            "WEEK_NO": 20,
            "COUPON_DISC": 0.0,
            "COUPON_MATCH_DISC": 0.0,
        }
    )
    pd.DataFrame(tx_rows).to_csv(raw / "transaction_data.csv", index=False)

    # 8. causal_data.csv
    causal_rows = []
    for week in range(1, 31):
        for store in stores:
            for pid in prod_ids:
                causal_rows.append(
                    {
                        "PRODUCT_ID": pid,
                        "STORE_ID": store,
                        "WEEK_NO": week,
                        "display": str(1 if (week + pid) % 3 == 0 else 0),
                        "mailer": "A" if (week + store) % 4 == 0 else "0",
                    }
                )
    pd.DataFrame(causal_rows).to_csv(raw / "causal_data.csv", index=False)
    return raw


@pytest.fixture
def synthetic_weekly_panel() -> pd.DataFrame:
    """60-week seasonal weekly panel with an abrupt 50% drop in CLUSTER_1/GROCERY."""
    rng = np.random.default_rng(7)
    rows = []
    series = [
        ("CLUSTER_1", "GROCERY", 1000.0),
        ("CLUSTER_1", "DRUG GM", 600.0),
        ("CLUSTER_2", "GROCERY", 850.0),
        ("CLUSTER_2", "DRUG GM", 500.0),
    ]
    for w in range(1, 61):
        woy = ((w - 1) % 52) + 1
        seasonal = 1.0 + 0.15 * np.sin(2.0 * np.pi * woy / 52.0)
        for cluster, dept, base in series:
            display = float(rng.uniform(0.1, 0.5))
            mailer = float(rng.uniform(0.05, 0.3))
            sales = base * seasonal + 120.0 * display + 80.0 * mailer + float(rng.normal(0.0, 22.0))
            if cluster == "CLUSTER_1" and dept == "GROCERY" and w >= 57:
                sales *= 0.48  # abrupt 52% demand drop in final 4 test weeks
            rows.append(
                {
                    "week_no": w,
                    "week_of_year": woy,
                    "store_cluster": cluster,
                    "department": dept,
                    "sales_value": max(10.0, float(sales)),
                    "quantity": int(max(5, sales / 4.0)),
                    "active_households": int(max(10, sales / 25.0)),
                    "display_rate": display,
                    "mailer_rate": mailer,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_confounded_hh_panel() -> pd.DataFrame:
    """400-household panel with strong confounding and known heterogeneous CATE."""
    rng = np.random.default_rng(123)
    n = 400
    pre_monetary = rng.gamma(shape=3.0, scale=60.0, size=n)
    pre_frequency = np.maximum(1, np.round(pre_monetary / 25.0 + rng.normal(0, 1.5, n))).astype(int)
    pre_recency = rng.integers(1, 60, size=n)
    pre_avg_basket = pre_monetary / np.maximum(pre_frequency, 1)
    pre_coupons = rng.poisson(1.5, size=n)
    pre_prior_camps = rng.binomial(2, 0.35, size=n)
    pre_display = rng.uniform(0.05, 0.6, size=n)
    pre_mailer = rng.uniform(0.02, 0.4, size=n)

    # Strong confounding: high pre_monetary households much more likely to be treated
    z_score = (pre_monetary - pre_monetary.mean()) / pre_monetary.std()
    prop_true = 1.0 / (1.0 + np.exp(-(0.9 * z_score + 0.3 * pre_prior_camps - 0.1)))
    treated = rng.binomial(1, prop_true)

    # Heterogeneous true CATE: high recency => persuadable (+45), very low recency & high spend => sleeping dog (-18)
    true_cate = np.where(pre_recency >= 30, 45.0, np.where(pre_monetary > 220.0, -18.0, 5.0))
    baseline = 30.0 + 0.75 * pre_monetary + 1.5 * pre_frequency - 0.4 * pre_recency
    outcome_sales = np.maximum(0.0, baseline + treated * true_cate + rng.normal(0.0, 12.0, size=n))

    has_demo = np.arange(n) < int(n * 0.35)
    ages = np.where(has_demo, rng.choice(["25-34", "35-44", "45-54"], size=n), "Unknown")
    incomes = np.where(has_demo, rng.choice(["25-34K", "50-74K", "75-99K"], size=n), "Unknown")
    sizes = np.where(has_demo, rng.choice(["1", "2", "3", "4"], size=n), "Unknown")

    return pd.DataFrame(
        {
            "household_key": np.arange(1, n + 1),
            "treated": treated.astype(int),
            "outcome_sales": outcome_sales,
            "outcome_retained": (outcome_sales > 20.0).astype(int),
            "pre_recency_days": pre_recency.astype(float),
            "pre_frequency": pre_frequency.astype(float),
            "pre_monetary": pre_monetary.astype(float),
            "pre_avg_basket": pre_avg_basket.astype(float),
            "pre_coupon_redemptions": pre_coupons.astype(float),
            "pre_prior_campaigns": pre_prior_camps.astype(float),
            "pre_display_exposure": pre_display.astype(float),
            "pre_mailer_exposure": pre_mailer.astype(float),
            "primary_store_cluster": rng.choice(["CLUSTER_1", "CLUSTER_2"], size=n),
            "primary_department": rng.choice(["GROCERY", "DRUG GM"], size=n),
            "age_desc": ages,
            "income_desc": incomes,
            "household_size_desc": sizes,
            "has_demographics": has_demo,
        }
    )


@pytest.fixture
def mini_hillstrom_df() -> pd.DataFrame:
    """1,500-row RCT fixture matching Hillstrom MineThatData schema."""
    rng = np.random.default_rng(99)
    n = 1500
    recency = rng.integers(1, 13, size=n)
    history = rng.gamma(shape=2.5, scale=90.0, size=n)
    mens = rng.binomial(1, 0.5, size=n)
    womens = 1 - mens
    newbie = rng.binomial(1, 0.4, size=n)
    zip_code = rng.choice(["Urban", "Suburban", "Rural"], size=n)
    channel = rng.choice(["Phone", "Web", "Multichannel"], size=n)
    segment = rng.choice(["Mens E-Mail", "No E-Mail"], size=n, p=[0.5, 0.5])
    treated = (segment == "Mens E-Mail").astype(int)

    # Strong positive relationship between history and spend (so biased selection creates huge Naive bias),
    # plus genuine heterogeneous positive treatment lift on Mens E-Mail.
    true_cate = np.where(mens == 1, 14.0, 2.0) + np.where(recency >= 6, 8.0, 0.0)
    spend = np.maximum(0.0, 5.0 + 0.18 * history + treated * true_cate + rng.normal(0.0, 8.0, size=n))
    visit = (spend > 25.0).astype(int)
    conversion = (spend > 40.0).astype(int)

    return pd.DataFrame(
        {
            "recency": recency,
            "history_segment": pd.cut(history, bins=[0, 100, 350, 10000], labels=["1) $0 - $100", "2) $100 - $350", "3) $350+"]).astype(str),
            "history": np.round(history, 2),
            "mens": mens,
            "womens": womens,
            "zip_code": zip_code,
            "newbie": newbie,
            "channel": channel,
            "segment": segment,
            "visit": visit,
            "conversion": conversion,
            "spend": np.round(spend, 2),
        }
    )


@pytest.fixture
def mini_hillstrom_csv(mini_hillstrom_df: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "hillstrom.csv"
    mini_hillstrom_df.to_csv(path, index=False)
    return path


@pytest.fixture
def sample_hh_cate() -> pd.DataFrame:
    """120-household CATE table covering 4 uplift segments, missing demographics, and a sparse subgroup."""
    rng = np.random.default_rng(2026)
    n = 120
    # Deliberately make high pre_monetary be Sure Things (low CATE) and medium pre_monetary be Persuadables (high CATE)
    pre_monetary = np.concatenate([rng.uniform(300, 600, 30), rng.uniform(80, 180, 35), rng.uniform(20, 70, 40), rng.uniform(200, 350, 15)])
    cate = np.concatenate([rng.uniform(-2, 4, 30), rng.uniform(35, 70, 35), rng.uniform(0, 6, 40), rng.uniform(-25, -8, 15)])
    baseline_pred = pre_monetary * 0.8 + rng.normal(0, 10, n)
    segments = (["Sure Things"] * 30) + (["Persuadables"] * 35) + (["Lost Causes"] * 40) + (["Sleeping Dogs"] * 15)

    has_demo = np.arange(n) < 42  # 35% known, 65% missing
    age_choices = ["25-34"] * 18 + ["35-44"] * 15 + ["45-54"] * 7 + ["65+"] * 2  # "65+" is sparse (n=2 < 5)
    income_choices = ["25-34K"] * 14 + ["50-74K"] * 16 + ["75-99K"] * 10 + ["200K+"] * 2
    age_desc = np.array(age_choices + ["Unknown"] * (n - len(age_choices)))
    income_desc = np.array(income_choices + ["Unknown"] * (n - len(income_choices)))

    return pd.DataFrame(
        {
            "household_key": np.arange(1, n + 1),
            "cate": cate,
            "baseline_spend_pred": baseline_pred,
            "pre_monetary": pre_monetary,
            "primary_store_cluster": np.where(np.arange(n) % 2 == 0, "CLUSTER_1", "CLUSTER_2"),
            "primary_department": np.where(np.arange(n) % 3 == 0, "GROCERY", "DRUG GM"),
            "age_desc": age_desc,
            "income_desc": income_desc,
            "has_demographics": has_demo,
            "uplift_segment": segments,
        }
    )
