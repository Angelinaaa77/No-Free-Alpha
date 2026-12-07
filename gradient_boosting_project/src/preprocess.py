"""Cleaning shared by all models, plus the extra steps logistic regression needs."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import ID, TARGET
from eda import DAYS_PLACEHOLDER


def clean_application(df):
    """Fix the EDA anomalies. Returns a new frame with the same rows."""
    df = df.copy()
    placeholder = df["DAYS_EMPLOYED"] == DAYS_PLACEHOLDER
    df["DAYS_EMPLOYED_ANOM"] = placeholder.astype("int8")  # keep the signal: these applicants default less
    df.loc[placeholder, "DAYS_EMPLOYED"] = np.nan
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)  # 2 rows; NaN instead of dropping keeps IDs intact
    return df


def feature_columns(df):
    """(numeric, categorical) model inputs, excluding ID and target."""
    cols = df.columns.drop([ID, TARGET], errors="ignore")
    cat = df[cols].select_dtypes(exclude="number").columns.tolist()
    return [c for c in cols if c not in cat], cat


def to_categorical(df, reference, cat_cols):
    """Convert text columns to pandas category using the reference (training) categories.
    Categories never seen in the reference become NaN, so train and test share one encoding."""
    df = df.copy()
    for col in cat_cols:
        cats = sorted(reference[col].dropna().unique())
        known = df[col].where(df[col].isin(cats))  # unseen -> NaN explicitly (pandas 4 will refuse it otherwise)
        df[col] = pd.Categorical(known, categories=cats)
    return df


def to_codes(df, cat_cols):
    """Random forest input: categories -> integer codes, missing stays NaN (sklearn trees accept NaN)."""
    df = df.copy()
    for col in cat_cols:
        df[col] = df[col].cat.codes.astype("float32").replace(-1, np.nan)
    return df


def to_strings(df, cat_cols):
    """CatBoost input: categories as plain strings, missing as its own 'missing' level."""
    df = df.copy()
    for col in cat_cols:
        df[col] = df[col].astype(object).fillna("missing").astype(str)
    return df


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip each column to its [lower, upper] quantiles, learned on the training fold only."""

    def __init__(self, lower=0.001, upper=0.999):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def make_linear_preprocessor(num_cols, cat_cols):
    """For logistic regression: impute + missing flags, clip outliers, scale; one-hot the categoricals.
    Lives inside the model pipeline, so every statistic is fit on the training fold only."""
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        QuantileClipper(),
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])
