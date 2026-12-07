"""Feature engineering: ratios on the application row, plus one aggregate block per secondary table.
Each block is one row per applicant (SK_ID_CURR). No block uses the target, so blocks are built
once for all applicants (train + test) and cached."""

import re

import numpy as np
import pandas as pd

from data import ID, PROCESSED, load_table
from eda import DAYS_PLACEHOLDER


# ---------- helpers ----------

def _ratio(a, b):
    """a / b with division by zero -> NaN instead of inf."""
    return (a / b).replace([np.inf, -np.inf], np.nan)


def _agg(df, spec, prefix, by=ID):
    """Group by applicant and apply {column: [functions]}. Columns are named PREFIX_COLUMN_FUNC."""
    num = df[[by, *spec]].copy()
    num[list(spec)] = num[list(spec)].astype("float32")
    out = num.groupby(by).agg(spec)
    out.columns = [f"{prefix}_{col}_{fn}".upper() for col, fn in out.columns]
    return out


def _shares(df, cols, prefix, by=ID):
    """Share of each applicant's rows in each category (one-hot, then mean)."""
    dummies = pd.get_dummies(df[cols], dummy_na=False, dtype="float32")
    dummies[by] = df[by].to_numpy()
    out = dummies.groupby(by).mean()
    # LightGBM rejects JSON characters (, : [ ] ...) in feature names, so keep letters, digits, _
    out.columns = [re.sub(r"[^A-Z0-9_]+", "_", f"{prefix}_{c}_SHARE".upper()) for c in out.columns]
    return out


def _subset_agg(df, mask, spec, prefix):
    """Same aggregation on a subset of rows (e.g. active loans only)."""
    return _agg(df[mask], spec, prefix)


def _finish(blocks):
    out = pd.concat(blocks, axis=1)
    return out.replace([np.inf, -np.inf], np.nan).astype("float32")


# ---------- application ----------

def application_features(df):
    """Ratio and summary features from the application row. Returns a new frame, same rows."""
    df = df.copy()
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    new = {
        "CREDIT_INCOME": _ratio(df.AMT_CREDIT, df.AMT_INCOME_TOTAL),
        "ANNUITY_INCOME": _ratio(df.AMT_ANNUITY, df.AMT_INCOME_TOTAL),
        "CREDIT_TERM": _ratio(df.AMT_CREDIT, df.AMT_ANNUITY),          # months to repay, roughly
        "GOODS_CREDIT": _ratio(df.AMT_GOODS_PRICE, df.AMT_CREDIT),     # < 1: loan covers more than the goods
        "CREDIT_MINUS_GOODS": df.AMT_CREDIT - df.AMT_GOODS_PRICE,
        "INCOME_PER_PERSON": _ratio(df.AMT_INCOME_TOTAL, df.CNT_FAM_MEMBERS),
        "EMPLOYED_AGE": _ratio(df.DAYS_EMPLOYED, df.DAYS_BIRTH),       # share of life in current job
        "ID_PUBLISH_AGE": _ratio(df.DAYS_ID_PUBLISH, df.DAYS_BIRTH),
        "PHONE_CHANGE_AGE": _ratio(df.DAYS_LAST_PHONE_CHANGE, df.DAYS_BIRTH),
        "CAR_AGE_AGE": _ratio(df.OWN_CAR_AGE, -df.DAYS_BIRTH / 365),
        "EXT_MEAN": ext.mean(axis=1),
        "EXT_STD": ext.std(axis=1),
        "EXT_MIN": ext.min(axis=1),
        "EXT_MAX": ext.max(axis=1),
        "EXT_PROD": ext.prod(axis=1, min_count=3),
        "EXT_N_MISSING": ext.isna().sum(axis=1),
        "DOC_COUNT": df.filter(like="FLAG_DOCUMENT_").sum(axis=1),
    }
    return pd.concat([df, pd.DataFrame(new, index=df.index).astype("float32")], axis=1)


# ---------- bureau + bureau_balance ----------

def bureau_balance_per_loan(bb):
    """Monthly bureau status -> one row per bureau loan. STATUS 0-5 = months overdue bucket,
    C = closed, X = unknown."""
    dpd = pd.to_numeric(bb.STATUS, errors="coerce")  # C and X -> NaN
    per = pd.DataFrame({
        "SK_ID_BUREAU": bb.SK_ID_BUREAU,
        "MONTHS": bb.MONTHS_BALANCE,
        "DPD": dpd,
        "LATE": (dpd > 0).astype("float32"),
        "LATE_12M": ((dpd > 0) & (bb.MONTHS_BALANCE >= -12)).astype("float32"),
        "UNKNOWN": (bb.STATUS == "X").astype("float32"),
    })
    out = per.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS=("MONTHS", "size"), BB_DPD_MAX=("DPD", "max"), BB_LATE_SHARE=("LATE", "mean"),
        BB_LATE_12M=("LATE_12M", "sum"), BB_UNKNOWN_SHARE=("UNKNOWN", "mean"),
    )
    return out.astype("float32")


def bureau_features(bureau, bb):
    """Other lenders' loans (credit bureau), with the monthly history folded in first."""
    b = bureau.copy()
    b["DAYS_CREDIT_UPDATE"] = b.DAYS_CREDIT_UPDATE.clip(upper=0)  # 17 rows dated after the application
    b = b.join(bureau_balance_per_loan(bb), on="SK_ID_BUREAU")
    b["DEBT_CREDIT"] = _ratio(b.AMT_CREDIT_SUM_DEBT, b.AMT_CREDIT_SUM)
    b["OVERDUE_DEBT"] = _ratio(b.AMT_CREDIT_SUM_OVERDUE, b.AMT_CREDIT_SUM_DEBT)
    b["DURATION"] = b.DAYS_CREDIT_ENDDATE - b.DAYS_CREDIT
    b["ENDDATE_GAP"] = b.DAYS_CREDIT_ENDDATE - b.DAYS_ENDDATE_FACT  # > 0: closed early

    full = {
        "DAYS_CREDIT": ["min", "max", "mean"], "DAYS_CREDIT_ENDDATE": ["min", "max", "mean"],
        "DAYS_ENDDATE_FACT": ["min", "max"], "DAYS_CREDIT_UPDATE": ["mean", "max"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"], "AMT_CREDIT_MAX_OVERDUE": ["max", "mean"],
        "CNT_CREDIT_PROLONG": ["sum"], "AMT_CREDIT_SUM": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"], "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"],
        "AMT_CREDIT_SUM_OVERDUE": ["max", "sum"], "AMT_ANNUITY": ["max", "mean"],
        "DEBT_CREDIT": ["max", "mean"], "OVERDUE_DEBT": ["max", "mean"], "DURATION": ["mean"],
        "ENDDATE_GAP": ["mean"], "BB_MONTHS": ["mean", "sum"], "BB_DPD_MAX": ["max", "mean"],
        "BB_LATE_SHARE": ["max", "mean"], "BB_LATE_12M": ["sum"], "BB_UNKNOWN_SHARE": ["mean"],
        "SK_ID_BUREAU": ["count"],
    }
    by_status = {
        "DAYS_CREDIT": ["min", "max", "mean"], "DAYS_CREDIT_ENDDATE": ["max", "mean"],
        "AMT_CREDIT_SUM": ["sum", "mean"], "AMT_CREDIT_SUM_DEBT": ["sum", "max"],
        "AMT_CREDIT_SUM_OVERDUE": ["sum"], "DEBT_CREDIT": ["mean"], "BB_DPD_MAX": ["max"],
        "BB_LATE_SHARE": ["mean"], "SK_ID_BUREAU": ["count"],
    }
    return _finish([
        _agg(b, full, "BUR"),
        _subset_agg(b, b.CREDIT_ACTIVE == "Active", by_status, "BUR_ACTIVE"),
        _subset_agg(b, b.CREDIT_ACTIVE == "Closed", by_status, "BUR_CLOSED"),
        _shares(b, ["CREDIT_ACTIVE", "CREDIT_TYPE"], "BUR"),
    ])


# ---------- previous_application ----------

PREV_DATE_COLS = ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
                  "DAYS_LAST_DUE", "DAYS_TERMINATION"]
PREV_CAT_COLS = ["NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS", "NAME_PAYMENT_TYPE", "CODE_REJECT_REASON",
                 "NAME_CLIENT_TYPE", "NAME_PORTFOLIO", "NAME_PRODUCT_TYPE", "CHANNEL_TYPE",
                 "NAME_YIELD_GROUP", "PRODUCT_COMBINATION", "NAME_GOODS_CATEGORY", "NAME_CASH_LOAN_PURPOSE"]


def previous_features(prev):
    """Earlier Home Credit applications: approved and refused ones summarized separately."""
    p = prev.copy()
    for col in PREV_DATE_COLS:
        p[col] = p[col].where(p[col] != DAYS_PLACEHOLDER)  # placeholder -> NaN
    p["APP_CREDIT"] = _ratio(p.AMT_APPLICATION, p.AMT_CREDIT)        # > 1: got less than asked
    p["GOODS_CREDIT"] = _ratio(p.AMT_GOODS_PRICE, p.AMT_CREDIT)
    p["DOWN_PAYMENT_CREDIT"] = _ratio(p.AMT_DOWN_PAYMENT, p.AMT_CREDIT)
    p["TOTAL_PAID_CREDIT"] = _ratio(p.AMT_ANNUITY * p.CNT_PAYMENT, p.AMT_CREDIT)  # interest proxy
    p["DUE_SHIFT"] = p.DAYS_LAST_DUE - p.DAYS_LAST_DUE_1ST_VERSION  # schedule moved later

    full = {
        "AMT_ANNUITY": ["min", "max", "mean"], "AMT_APPLICATION": ["max", "mean"],
        "AMT_CREDIT": ["max", "mean", "sum"], "AMT_DOWN_PAYMENT": ["max", "mean"],
        "AMT_GOODS_PRICE": ["max", "mean"], "RATE_DOWN_PAYMENT": ["max", "mean"],
        "DAYS_DECISION": ["min", "max", "mean"], "CNT_PAYMENT": ["mean", "sum"],
        "APP_CREDIT": ["min", "max", "mean"], "GOODS_CREDIT": ["mean"], "DOWN_PAYMENT_CREDIT": ["mean"],
        "TOTAL_PAID_CREDIT": ["mean", "max"], "DAYS_FIRST_DUE": ["min", "max"],
        "DAYS_LAST_DUE": ["max", "mean"], "DAYS_TERMINATION": ["max", "mean"], "DUE_SHIFT": ["mean", "max"],
        "NFLAG_INSURED_ON_APPROVAL": ["mean"], "SK_ID_PREV": ["count"],
    }
    by_status = {
        "AMT_ANNUITY": ["max", "mean"], "AMT_CREDIT": ["max", "mean", "sum"], "APP_CREDIT": ["mean", "max"],
        "DAYS_DECISION": ["min", "max", "mean"], "CNT_PAYMENT": ["mean"], "TOTAL_PAID_CREDIT": ["mean"],
        "SK_ID_PREV": ["count"],
    }
    recent = {"DAYS_DECISION": ["count"], "APP_CREDIT": ["mean"], "AMT_CREDIT": ["sum"]}
    approved, refused = p.NAME_CONTRACT_STATUS == "Approved", p.NAME_CONTRACT_STATUS == "Refused"
    # Approved loans not yet terminated: still being repaid at application time
    running = approved & (p.DAYS_TERMINATION.isna() | p.DAYS_LAST_DUE.isna())
    return _finish([
        _agg(p, full, "PREV"),
        _subset_agg(p, approved, by_status, "PREV_APPROVED"),
        _subset_agg(p, refused, by_status, "PREV_REFUSED"),
        _subset_agg(p, p.DAYS_DECISION >= -365, recent, "PREV_LAST_YEAR"),
        _subset_agg(p, running, {"AMT_ANNUITY": ["sum"], "AMT_CREDIT": ["sum"], "SK_ID_PREV": ["count"]},
                    "PREV_RUNNING"),
        _shares(p, PREV_CAT_COLS, "PREV"),
    ])


# ---------- installments_payments ----------

def installments_features(ins):
    """Repayment behaviour on earlier Home Credit loans: lateness and underpayment."""
    i = pd.DataFrame({
        ID: ins[ID],
        "SK_ID_PREV": ins.SK_ID_PREV,
        "DPD": (ins.DAYS_ENTRY_PAYMENT - ins.DAYS_INSTALMENT).clip(lower=0),   # days late
        "DBD": (ins.DAYS_INSTALMENT - ins.DAYS_ENTRY_PAYMENT).clip(lower=0),   # days early
        "PAID_SHARE": _ratio(ins.AMT_PAYMENT, ins.AMT_INSTALMENT),
        "UNDERPAID": ins.AMT_INSTALMENT - ins.AMT_PAYMENT,
        "AMT_INSTALMENT": ins.AMT_INSTALMENT,
        "AMT_PAYMENT": ins.AMT_PAYMENT,
        "DAYS_INSTALMENT": ins.DAYS_INSTALMENT,
        "VERSION_CHANGE": (ins.NUM_INSTALMENT_VERSION > 1).astype("float32"),  # schedule was changed
    })
    i["LATE"] = (i.DPD > 0).astype("float32")
    i["LATE_30"] = (i.DPD > 30).astype("float32")
    i["SHORT"] = (i.UNDERPAID > 0).astype("float32")

    full = {
        "DPD": ["max", "mean", "sum"], "DBD": ["max", "mean"], "LATE": ["mean", "sum"], "LATE_30": ["sum"],
        "PAID_SHARE": ["min", "mean"], "UNDERPAID": ["max", "mean", "sum"], "SHORT": ["mean"],
        "AMT_INSTALMENT": ["max", "mean", "sum"], "AMT_PAYMENT": ["min", "mean", "sum"],
        "DAYS_INSTALMENT": ["min", "max"], "VERSION_CHANGE": ["mean"], "SK_ID_PREV": ["nunique", "count"],
    }
    recent = {"DPD": ["max", "mean"], "LATE": ["mean"], "PAID_SHARE": ["mean"], "UNDERPAID": ["sum"]}
    return _finish([
        _agg(i, full, "INS"),
        _subset_agg(i, i.DAYS_INSTALMENT >= -365, recent, "INS_LAST_YEAR"),
    ])


# ---------- POS_CASH_balance ----------

def pos_features(pos):
    """Monthly snapshots of earlier point-of-sale and cash loans."""
    p = pos.copy()
    p["LATE"] = (p.SK_DPD > 0).astype("float32")
    p["LEFT_SHARE"] = _ratio(p.CNT_INSTALMENT_FUTURE, p.CNT_INSTALMENT)
    spec = {
        "MONTHS_BALANCE": ["min", "max", "size"], "CNT_INSTALMENT": ["mean", "max"],
        "CNT_INSTALMENT_FUTURE": ["mean"], "LEFT_SHARE": ["mean"], "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max", "mean"], "LATE": ["mean", "sum"], "SK_ID_PREV": ["nunique"],
    }
    # Most recent month of each loan: how much of it was still left to pay
    last = p.sort_values("MONTHS_BALANCE").groupby("SK_ID_PREV").tail(1)
    return _finish([
        _agg(p, spec, "POS"),
        _agg(last, {"LEFT_SHARE": ["mean"], "CNT_INSTALMENT_FUTURE": ["sum"]}, "POS_LAST"),
        _subset_agg(p, p.MONTHS_BALANCE >= -12, {"SK_DPD": ["max"], "LATE": ["mean"]}, "POS_LAST_YEAR"),
        _shares(p, ["NAME_CONTRACT_STATUS"], "POS"),
    ])


# ---------- credit_card_balance ----------

def credit_card_features(cc):
    """Monthly snapshots of earlier Home Credit credit cards: utilisation, drawings, repayment."""
    c = cc.copy()
    c["UTILISATION"] = _ratio(c.AMT_BALANCE, c.AMT_CREDIT_LIMIT_ACTUAL)
    c["PAID_MIN"] = _ratio(c.AMT_PAYMENT_TOTAL_CURRENT, c.AMT_INST_MIN_REGULARITY)  # < 1: below minimum
    c["LATE"] = (c.SK_DPD > 0).astype("float32")
    spec = {
        "AMT_BALANCE": ["max", "mean"], "AMT_CREDIT_LIMIT_ACTUAL": ["max", "mean"],
        "UTILISATION": ["max", "mean"], "PAID_MIN": ["min", "mean"],
        "AMT_DRAWINGS_CURRENT": ["max", "mean", "sum"], "AMT_DRAWINGS_ATM_CURRENT": ["max", "mean"],
        "CNT_DRAWINGS_CURRENT": ["max", "mean"], "CNT_DRAWINGS_ATM_CURRENT": ["mean"],
        "AMT_PAYMENT_TOTAL_CURRENT": ["mean", "sum"], "AMT_INST_MIN_REGULARITY": ["mean"],
        "AMT_TOTAL_RECEIVABLE": ["max", "mean"], "CNT_INSTALMENT_MATURE_CUM": ["max"],
        "SK_DPD": ["max", "mean"], "SK_DPD_DEF": ["max"], "LATE": ["mean"],
        "MONTHS_BALANCE": ["min", "size"], "SK_ID_PREV": ["nunique"],
    }
    return _finish([
        _agg(c, spec, "CC"),
        _subset_agg(c, c.MONTHS_BALANCE >= -6, {"UTILISATION": ["mean"], "PAID_MIN": ["mean"],
                                                "AMT_DRAWINGS_CURRENT": ["mean"]}, "CC_LAST_6M"),
    ])


# ---------- build, cache, join ----------

TABLES = {
    "bureau": lambda: bureau_features(load_table("bureau"), load_table("bureau_balance")),
    "previous_application": lambda: previous_features(load_table("previous_application")),
    "installments_payments": lambda: installments_features(load_table("installments_payments")),
    "POS_CASH_balance": lambda: pos_features(load_table("POS_CASH_balance")),
    "credit_card_balance": lambda: credit_card_features(load_table("credit_card_balance")),
}


def table_features(name, rebuild=False):
    """Aggregate block for one secondary table, cached in data/processed/features_<name>.parquet."""
    path = PROCESSED / f"features_{name}.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    block = TABLES[name]()
    block.to_parquet(path)
    return block


def join_features(df, blocks):
    """Left-join aggregate blocks onto applicant rows. Same rows, same order; applicants with no
    history in a table get NaN, which tree models treat as its own case."""
    out = df.set_index(ID).join(list(blocks)).reset_index() if blocks else df.copy()
    out = out[[*df.columns, *out.columns.difference(df.columns, sort=False)]]
    assert len(out) == len(df) and out[ID].equals(df[ID]), "join changed the applicant rows"
    return out


# Bureau-enquiry counters whose meaning shifts between dev and test (Section 5.5); no CV value (7.3)
SHIFTED_COLUMNS = ["AMT_REQ_CREDIT_BUREAU_MON", "AMT_REQ_CREDIT_BUREAU_QRT"]


def build_matrix(app):
    """Final feature set for cleaned application rows (dev, holdout or test): ratios + every
    secondary-table block, minus the shifted columns. Same rows, same order."""
    blocks = [table_features(name) for name in TABLES]
    return join_features(application_features(app), blocks).drop(columns=SHIFTED_COLUMNS)
