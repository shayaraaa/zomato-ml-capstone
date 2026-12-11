"""Feature building shared by training (Part B) and serving (Part E).

build_features is the first step of every saved pipeline, so the API runs exactly the
same transformation as training.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RESTAURANTS_PATH = "data/restaurants.csv"
_RESTAURANTS = None

# Leakage-register decision (see reports/partB_eta_model.md):
#   prep_time_min  -> DROPPED: the actual kitchen time is only known once the food is ready,
#                     after the ETA has been promised. The restaurant's avg_prep_min is used instead.
#   rider_load     -> KEPT: the dispatch system knows how many orders the assigned rider holds
#                     at the moment the order is placed.
NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "rider_load", "promo_used",
    "hour", "is_peak", "hour_sin", "hour_cos", "day_of_week",
    "rating", "avg_prep_min", "price_tier", "rest_order_count",
    "distance_x_load", "distance_x_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_bin"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Raw request columns the pipeline needs (what the API must receive).
RAW_INPUT_COLUMNS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
    "rider_load", "weather", "payment_mode", "promo_used",
]
DISTANCE_BINS = [0, 2, 5, 10, np.inf]
DISTANCE_LABELS = ["0-2km", "2-5km", "5-10km", "10km+"]


def _restaurants():
    global _RESTAURANTS
    if _RESTAURANTS is None:
        _RESTAURANTS = pd.read_csv(RESTAURANTS_PATH)
    return _RESTAURANTS


def compute_freq_counts(train):
    """Orders per restaurant, counted once on the training split. Uses no target."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def build_features(df, freq_counts):
    """Return a DataFrame with exactly MODEL_FEATURES columns."""
    out = df.copy()
    out = out.merge(_restaurants(), on="restaurant_id", how="left")
    ts = pd.to_datetime(out["order_ts"], format="ISO8601")
    out["hour"] = ts.dt.hour
    out["day_of_week"] = ts.dt.dayofweek
    out["is_peak"] = out["hour"].between(19, 21).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["rest_order_count"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    rainy = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_load"] = out["distance_km"] * out["rider_load"]
    out["distance_x_rain"] = out["distance_km"] * rainy
    out["distance_bin"] = pd.cut(out["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS,
                                 right=False).astype(object)
    out["distance_bin"] = out["distance_bin"].where(out["distance_km"].notna(), np.nan)
    return out[MODEL_FEATURES]


def make_preprocessor(linear=True, numeric=None, categorical=None):
    """Impute, scale and one-hot encode. drop='first' for linear models; trees keep all categories."""
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def build_features_with_leaks(df, freq_counts):
    """Only for the Part B leakage demonstration: adds two columns not known at order time."""
    out = build_features(df, freq_counts)
    out["refund_issued"] = df["refund_issued"].to_numpy()
    out["delivery_time_min"] = df["delivery_time_min"].to_numpy()
    return out
