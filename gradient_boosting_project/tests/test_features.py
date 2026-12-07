"""Feature tests on tiny hand-made tables: joins keep rows, aggregates mean what their names say."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eda import DAYS_PLACEHOLDER  # noqa: E402
from features import (  # noqa: E402
    _shares, application_features, bureau_balance_per_loan, installments_features, join_features,
    previous_features,
)


def test_join_keeps_rows_and_order():
    apps = pd.DataFrame({"SK_ID_CURR": [3, 1, 2, 1000], "X": [0, 1, 2, 3]})
    block = pd.DataFrame({"F": [10.0, 30.0]}, index=pd.Index([1, 3], name="SK_ID_CURR"))
    out = join_features(apps, [block])
    assert out.SK_ID_CURR.tolist() == [3, 1, 2, 1000]
    assert out.F.tolist()[:2] == [30.0, 10.0]
    assert out.F.isna().tolist() == [False, False, True, True]  # no history -> NaN, row kept


def test_application_ratios_have_no_inf():
    df = pd.DataFrame({
        "AMT_CREDIT": [100.0, 50.0], "AMT_INCOME_TOTAL": [50.0, 0.0], "AMT_ANNUITY": [10.0, 0.0],
        "AMT_GOODS_PRICE": [90.0, 50.0], "CNT_FAM_MEMBERS": [2.0, 1.0], "DAYS_EMPLOYED": [-100.0, np.nan],
        "DAYS_BIRTH": [-10000.0, -20000.0], "DAYS_ID_PUBLISH": [-1.0, -2.0], "DAYS_LAST_PHONE_CHANGE": [0.0, -5.0],
        "OWN_CAR_AGE": [np.nan, 3.0], "EXT_SOURCE_1": [0.5, np.nan], "EXT_SOURCE_2": [0.3, 0.2],
        "EXT_SOURCE_3": [0.1, 0.4], "FLAG_DOCUMENT_3": [1, 0],
    })
    out = application_features(df)
    assert len(out) == 2
    assert not np.isinf(out.select_dtypes("number").to_numpy(dtype=float)).any()
    assert out.CREDIT_INCOME.iloc[0] == 2.0 and np.isnan(out.CREDIT_INCOME.iloc[1])
    assert out.EXT_N_MISSING.tolist() == [0, 1]


def test_bureau_balance_statuses():
    bb = pd.DataFrame({"SK_ID_BUREAU": [7, 7, 7, 7], "MONTHS_BALANCE": [-30, -2, -1, 0],
                       "STATUS": ["2", "1", "C", "X"]})
    row = bureau_balance_per_loan(bb).loc[7]
    assert row.BB_MONTHS == 4 and row.BB_DPD_MAX == 2
    assert row.BB_LATE_SHARE == 0.5 and row.BB_LATE_12M == 1  # month -30 is not in the last year
    assert row.BB_UNKNOWN_SHARE == 0.25


def test_installments_late_and_underpaid():
    ins = pd.DataFrame({"SK_ID_CURR": [1, 1], "SK_ID_PREV": [9, 9], "NUM_INSTALMENT_VERSION": [1, 2],
                        "NUM_INSTALMENT_NUMBER": [1, 2], "DAYS_INSTALMENT": [-60, -30],
                        "DAYS_ENTRY_PAYMENT": [-65, -20], "AMT_INSTALMENT": [100.0, 100.0],
                        "AMT_PAYMENT": [100.0, 40.0]})
    row = installments_features(ins).loc[1]
    assert row.INS_DPD_MAX == 10 and row.INS_DBD_MAX == 5  # second paid 10 days late, first 5 early
    assert row.INS_LATE_MEAN == 0.5 and row.INS_UNDERPAID_SUM == 60
    assert row.INS_PAID_SHARE_MIN == np.float32(0.4)


def test_previous_placeholder_becomes_nan():
    prev = pd.DataFrame({
        "SK_ID_CURR": [1, 1], "SK_ID_PREV": [5, 6], "NAME_CONTRACT_STATUS": ["Approved", "Refused"],
        "AMT_ANNUITY": [10.0, np.nan], "AMT_APPLICATION": [100.0, 50.0], "AMT_CREDIT": [100.0, 0.0],
        "AMT_DOWN_PAYMENT": [np.nan, np.nan], "AMT_GOODS_PRICE": [100.0, 50.0], "RATE_DOWN_PAYMENT": [0.0, 0.0],
        "DAYS_DECISION": [-400, -10], "CNT_PAYMENT": [12.0, np.nan], "NFLAG_INSURED_ON_APPROVAL": [0.0, np.nan],
        "DAYS_FIRST_DRAWING": [DAYS_PLACEHOLDER, np.nan], "DAYS_FIRST_DUE": [-370, np.nan],
        "DAYS_LAST_DUE_1ST_VERSION": [-40, np.nan], "DAYS_LAST_DUE": [DAYS_PLACEHOLDER, np.nan],
        "DAYS_TERMINATION": [DAYS_PLACEHOLDER, np.nan],
    })
    for col in ["NAME_CONTRACT_TYPE", "NAME_PAYMENT_TYPE", "CODE_REJECT_REASON", "NAME_CLIENT_TYPE",
                "NAME_PORTFOLIO", "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "NAME_YIELD_GROUP",
                "PRODUCT_COMBINATION", "NAME_GOODS_CATEGORY", "NAME_CASH_LOAN_PURPOSE"]:
        prev[col] = "a"
    row = previous_features(prev).loc[1]
    assert np.isnan(row.PREV_DAYS_LAST_DUE_MAX)          # placeholder no longer counts as a date
    assert row.PREV_APPROVED_SK_ID_PREV_COUNT == 1 and row.PREV_REFUSED_SK_ID_PREV_COUNT == 1
    assert row.PREV_RUNNING_SK_ID_PREV_COUNT == 1        # approved and never terminated
    assert row.PREV_NAME_CONTRACT_STATUS_REFUSED_SHARE == 0.5


def test_share_names_are_lightgbm_safe():
    df = pd.DataFrame({"SK_ID_CURR": [1, 1], "T": ["Cash: x, [y]", "Car"]})
    assert all(c.replace("_", "").isalnum() for c in _shares(df, ["T"], "P").columns)
