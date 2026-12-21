"""Layer 4B: Data Ethics & Fairness Audit (Disparate Impact Ratio on known-demographic panel)."""

from __future__ import annotations

from typing import Any
import pandas as pd


def run_fairness_audit(
    selected_df: pd.DataFrame,
    protected_cols: list[str] | None = None,
    min_group_size: int = 5,
    disparate_impact_threshold: float = 0.80,
) -> dict[str, Any]:
    """Audit Disparate Impact Ratio (>= 0.80 4/5ths rule) strictly on known-demographic rows.

    Explicitly discloses the exact missing-demographics percentage (~68% in Dunnhumby) and marks
    sparse subgroups (`n < min_group_size`) as `INSUFFICIENT_DATA` instead of dividing by zero.
    """
    if protected_cols is None:
        protected_cols = ["age_desc", "income_desc"]

    df = selected_df.copy()
    n_total = int(len(df))
    if "has_demographics" in df.columns:
        audited_df = df[df["has_demographics"].astype(bool)].copy()
    else:
        audited_df = df.copy()
    n_audited = int(len(audited_df))
    missing_pct = round(100.0 * (1.0 - n_audited / max(n_total, 1)), 2) if n_total > 0 else 0.0

    group_tables: dict[str, pd.DataFrame] = {}
    any_warn = False
    n_eligible_groups = 0

    for col in protected_cols:
        if col not in audited_df.columns:
            continue
        sub = audited_df[audited_df[col].astype(str) != "Unknown"].copy()
        if sub.empty:
            group_tables[col] = pd.DataFrame(
                columns=["group", "n_households", "n_selected", "selection_rate", "disparate_impact_ratio", "status"]
            )
            continue

        grouped = (
            sub.groupby(col, as_index=False)
            .agg(
                n_households=("selected", "size"),
                n_selected=("selected", "sum"),
            )
            .rename(columns={col: "group"})
        )
        grouped["n_households"] = grouped["n_households"].astype(int)
        grouped["n_selected"] = grouped["n_selected"].astype(int)
        grouped["selection_rate"] = grouped["n_selected"] / grouped["n_households"].clip(lower=1)

        eligible = grouped[grouped["n_households"] >= min_group_size]
        n_eligible_groups += int(len(eligible))
        max_rate = float(eligible["selection_rate"].max()) if not eligible.empty else 0.0

        ratios: list[float | None] = []
        statuses: list[str] = []
        for _, row in grouped.iterrows():
            if int(row["n_households"]) < min_group_size:
                ratios.append(None)
                statuses.append("INSUFFICIENT_DATA")
            elif max_rate <= 1e-12:
                ratios.append(1.0)
                statuses.append("PASS")
            else:
                di = float(row["selection_rate"] / max_rate)
                ratios.append(round(di, 4))
                if di >= disparate_impact_threshold:
                    statuses.append("PASS")
                else:
                    statuses.append("WARN")
                    any_warn = True

        grouped["selection_rate"] = grouped["selection_rate"].round(4)
        grouped["disparate_impact_ratio"] = ratios
        grouped["status"] = statuses
        group_tables[col] = grouped.sort_values("group").reset_index(drop=True)

    if n_eligible_groups == 0:
        overall_status = "INSUFFICIENT_DATA"
        overall_pass = False
    elif any_warn:
        overall_status = "WARN"
        overall_pass = False
    else:
        overall_status = "PASS"
        overall_pass = True

    return {
        "missing_demographics_pct": missing_pct,
        "n_audited": n_audited,
        "n_total": n_total,
        "n_eligible_groups": n_eligible_groups,
        "min_group_size": int(min_group_size),
        "disparate_impact_threshold": float(disparate_impact_threshold),
        "group_tables": group_tables,
        "overall_status": overall_status,
        "overall_pass": overall_pass,
    }
