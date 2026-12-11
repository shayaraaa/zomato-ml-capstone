"""Part A: cleaning, outlier flagging and imputation for orders.csv.

Every statistic used to flag or fill values is learned from the training split only.
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
NUMERIC_FILL_COLS = ["distance_km", "prep_time_min", "rider_load"]
DATE_MIN = pd.Timestamp("2026-01-01 00:00")
DATE_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw(path=RAW_PATH):
    # keep_default_na=False keeps the literal text "NA" in weather so we can count it as dirt.
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df):
    """Missing cells counted only over the four columns the brief names."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df):
    log.append({"step": step, "rows": len(df), "missing_cells": missing_cells(df)})


def _parse_value(v):
    if isinstance(v, str):
        v = v.replace("INR", "").replace(",", "").strip()
    return pd.to_numeric(v, errors="coerce")


def clean_orders(df, log=None):
    """Clean the raw orders table. Appends (step, rows, missing_cells) dicts to `log` if given."""
    if log is None:
        log = []
    df = df.copy()
    _log(log, "Raw file", df)

    # Step 1: exact duplicates
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "Step 1, duplicates", df)

    # Step 2: text clean-up
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    _log(log, "Step 2, text", df)

    # Step 3: types. Each date format is parsed on its own so day and month are never swapped.
    df["order_value_inr"] = df["order_value_inr"].map(_parse_value).astype(float)
    iso = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    dmy = pd.to_datetime(df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["order_ts"] = iso.fillna(dmy)
    _log(log, "Step 3, types", df)

    # Step 4: impossible values. Missing distances are kept (NaN < 0 is False).
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    _log(log, "Step 4, impossible values", df)
    return df


def check_clean(df):
    """Assert checks from Part A step 3."""
    assert not df.duplicated().any(), "duplicates remain"
    assert df["order_id"].is_unique, "order_id not unique"
    assert sorted(df["city"].unique()) == CITIES, f"cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1"
    d = df["distance_km"].dropna()
    assert (d > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed dates"
    assert df["order_ts"].between(DATE_MIN, DATE_MAX).all(), "date out of range"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order value not numeric"
    assert df["order_value_inr"].notna().all(), "order value has NaN"
    return True


def iqr_fences(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(train, test, col="order_value_inr"):
    """Add is_value_outlier using 1.5 x IQR fences learned on train. Rows are kept."""
    lo, hi = iqr_fences(train[col])
    train, test = train.copy(), test.copy()
    for df in (train, test):
        df["is_value_outlier"] = ((df[col] < lo) | (df[col] > hi)).astype(int)
    return train, test, (float(lo), float(hi))


def impute_train_test(train, test):
    """Fill numeric gaps with the training median and weather with the training mode."""
    train, test = train.copy(), test.copy()
    fills = {c: float(train[c].median()) for c in NUMERIC_FILL_COLS}
    fills["weather"] = train["weather"].mode().iloc[0]
    for df in (train, test):
        for c, v in fills.items():
            df[c] = df[c].fillna(v)
    assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0, "missing values remain"
    return train, test, fills
