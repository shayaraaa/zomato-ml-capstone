"""Data drift: Kolmogorov-Smirnov test and PSI, train vs test and train vs a deliberately shifted test copy.

Run:  PYTHONPATH=. python mlops/drift.py

PSI = sum((actual - expected) * ln(actual / expected)) over 10 bins cut at training quantiles
(duplicate edges dropped, empty bins set to 1e-4). Below 0.1 no drift, 0.1-0.2 monitor, above 0.2 significant.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import MODEL_FEATURES

SEED = 42
MONITORED = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_LEVELS = ["clear", "rain", "heavy_rain", "missing"]
EMPTY = 1e-4
HEAVY_RAIN_SHARE = 0.25


def status(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant")


def quantile_edges(train_values, n_bins=10):
    """Inner cut points at training deciles, duplicates dropped; the outer bins are open-ended."""
    inner = np.unique(np.quantile(train_values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    inner = inner[inner < np.max(train_values)]   # a cut at the maximum would leave an always-empty top bin
    return np.concatenate([[-np.inf], inner, [np.inf]])


def shares(values, edges):
    inner = edges[1:-1]
    counts = np.bincount(np.searchsorted(inner, values, side="left"), minlength=len(inner) + 1)  # (a, b] bins
    s = counts / counts.sum()
    return np.where(s == 0, EMPTY, s)


def psi_from_shares(expected, actual):
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(train_col, other_col):
    a, b = train_col.dropna().to_numpy(), other_col.dropna().to_numpy()
    edges = quantile_edges(a)
    return psi_from_shares(shares(a, edges), shares(b, edges)), len(edges) - 1


def weather_shares(col):
    s = col.fillna("missing").value_counts(normalize=True).reindex(WEATHER_LEVELS, fill_value=0).to_numpy()
    return np.where(s == 0, EMPTY, s)


def compare(train, other):
    rows = []
    for col in MONITORED:
        a, b = train[col].dropna(), other[col].dropna()
        ks = ks_2samp(a, b)
        psi, bins = numeric_psi(train[col], other[col])
        rows.append({"feature": col, "model_feature": "yes" if col in MODEL_FEATURES else "not a model feature",
                     "ks_stat": ks.statistic, "ks_p": ks.pvalue, "psi": psi, "bins_used": bins,
                     "status": status(psi)})
    psi_w = psi_from_shares(weather_shares(train["weather"]), weather_shares(other["weather"]))
    rows.append({"feature": "weather", "model_feature": "yes", "ks_stat": np.nan, "ks_p": np.nan, "psi": psi_w,
                 "bins_used": len(WEATHER_LEVELS), "status": status(psi_w)})
    return pd.DataFrame(rows)


def make_shifted(test, seed=SEED):
    """Add 4 km to every distance and relabel random non-heavy-rain rows (missing weather included) as
    heavy_rain until heavy_rain is 25% of the rows."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target = int(round(HEAVY_RAIN_SHARE * len(shifted)))
    current = int((shifted["weather"] == "heavy_rain").sum())
    others = shifted.index[shifted["weather"] != "heavy_rain"]          # NaN != "heavy_rain" -> included
    rng = np.random.default_rng(seed)
    pick = rng.choice(others, size=target - current, replace=False)
    shifted.loc[pick, "weather"] = "heavy_rain"
    assert int((shifted["weather"] == "heavy_rain").sum()) == target
    return shifted, target, current


def main():
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    shifted, target, current = make_shifted(test)
    normal, drifted = compare(train, test), compare(train, shifted)
    print(f"heavy_rain in test: {current} -> {target} of {len(test)} after the shift")
    print("\nTrain vs test\n", normal.round(4).to_string(index=False))
    print("\nTrain vs shifted test\n", drifted.round(4).to_string(index=False))
    assert (normal.psi <= 0.2).all(), "normal comparison should show no significant drift"
    assert drifted.set_index("feature").loc["distance_km", "psi"] > 0.2, "shifted distance must exceed 0.2"
    print("\nChecks: no significant drift in the normal comparison; shifted distance PSI > 0.2")
    return normal, drifted, target, current


if __name__ == "__main__":
    main()
