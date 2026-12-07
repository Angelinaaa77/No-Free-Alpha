"""EDA summary tables for application_train (dev set only)."""

import numpy as np
import pandas as pd

from data import ID, TARGET

DAYS_EMPLOYED_PLACEHOLDER = 365243  # ~1,000 years: a code for "not employed", not a real duration


def categorical_columns(df):
    return df.select_dtypes(exclude="number").columns.tolist()


def variable_types(df):
    """Count columns by kind: categorical text, binary 0/1 flag, numeric."""
    cols = df.drop(columns=[ID, TARGET], errors="ignore")
    cat = categorical_columns(cols)
    num = cols.columns.difference(cat)
    binary = [c for c in num if set(cols[c].dropna().unique()) <= {0, 1}]
    return pd.Series(
        {"categorical": len(cat), "binary flag": len(binary), "numeric": len(num) - len(binary), "total": cols.shape[1]},
        name="columns",
    )


def missing_summary(df):
    """Per column: missing share, and default rate when missing vs present."""
    rows = []
    for col in df.columns.drop([ID, TARGET]):
        miss = df[col].isna()
        if not miss.any():
            continue
        rows.append({
            "column": col,
            "missing_pct": 100 * miss.mean(),
            "default_rate_missing": df.loc[miss, TARGET].mean(),
            "default_rate_present": df.loc[~miss, TARGET].mean(),
        })
    return pd.DataFrame(rows).sort_values("missing_pct", ascending=False).reset_index(drop=True)


def default_rate_by(df, col, bins=None, q=None):
    """Default rate and count per group. Use bins (fixed edges) or q (quantiles) for numeric columns."""
    key = df[col]
    if bins is not None:
        key = pd.cut(key, bins)
    elif q is not None:
        key = pd.qcut(key, q)
    return df.groupby(key, observed=True)[TARGET].agg(default_rate="mean", n="size")


def anomaly_table(df):
    """Suspicious values found during EDA. Fixes are applied in preprocessing, not here."""
    placeholder = df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER
    income_sorted = df["AMT_INCOME_TOTAL"].nlargest(2).tolist()
    rows = [
        ("DAYS_EMPLOYED = 365243", placeholder.sum(),
         f"placeholder for pensioners/unemployed; default rate {df.loc[placeholder, TARGET].mean():.1%} "
         f"vs {df.loc[~placeholder, TARGET].mean():.1%}"),
        ("ORGANIZATION_TYPE = 'XNA'", (df["ORGANIZATION_TYPE"] == "XNA").sum(),
         "same rows as the DAYS_EMPLOYED placeholder"),
        ("CODE_GENDER = 'XNA'", (df["CODE_GENDER"] == "XNA").sum(), "unknown gender; absent from test set"),
        ("AMT_INCOME_TOTAL max", 1,
         f"{income_sorted[0]:,.0f} vs next largest {income_sorted[1]:,.0f}"),
        ("OBS_30_CNT_SOCIAL_CIRCLE max", (df["OBS_30_CNT_SOCIAL_CIRCLE"] > 50).sum(),
         f"value {df['OBS_30_CNT_SOCIAL_CIRCLE'].max():.0f}; median is 0"),
    ]
    return pd.DataFrame(rows, columns=["issue", "rows", "note"])
