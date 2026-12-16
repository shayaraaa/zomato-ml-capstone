"""Responsible AI: fairness by city, privacy classification of every data column, human-oversight risk bands,
and per-segment metrics for the model cards.

Run:  PYTHONPATH=. python scripts/partE_responsible_ai.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.reporting import rmse

OUT = "experiments/partE/responsible_ai.json"
CALL_COST_INR = 30         # assumption: cost of one support-agent call (about 5 minutes of agent time)
MESSAGE_COST_INR = 0       # an automated confirmation message costs almost nothing
HIGH_BAND = 0.30           # human call from this probability up (Stage 2 sweep: about 27 orders per 1,000)

# ---------------------------------------------------------------- privacy: every column / key of the 8 files
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
PRIVACY = {
    "orders.csv": {
        "order_id": (D, "a unique key that points to one customer's single order"),
        "customer_id": (D, "a unique key that points to one person"),
        "restaurant_id": (Q, "where someone ordered from; with time and city it narrows down a person"),
        "order_ts": (Q, "exact time of an order; combined with city and restaurant it can single someone out"),
        "city": (Q, "location; harmless alone, identifying in combination"),
        "items": (N, "basket size alone says nothing about who ordered"),
        "order_value_inr": (Q, "unusual amounts (e.g. 39,937) can point to one order"),
        "distance_km": (Q, "distance from a known restaurant hints at the home location"),
        "prep_time_min": (N, "kitchen time, about the restaurant not the person"),
        "rider_load": (N, "about the rider's queue, not the customer"),
        "weather": (N, "same for everyone in the city at that time"),
        "payment_mode": (Q, "habit that slightly narrows a group (e.g. COD users)"),
        "promo_used": (N, "very common yes/no flag"),
        "delivery_time_min": (N, "outcome of the delivery, not a personal trait"),
        "cancelled": (N, "outcome flag"),
        "refund_issued": (N, "outcome flag"),
    },
    "restaurants.csv": {
        "restaurant_id": (N, "identifies a business, not a person"),
        "cuisine": (N, "business attribute"),
        "rating": (N, "business attribute"),
        "avg_prep_min": (N, "business attribute"),
        "price_tier": (N, "business attribute"),
    },
    "customers.csv": {
        "customer_id": (D, "a unique key that points to one person"),
        "city": (Q, "location"),
        "monthly_orders": (Q, "behaviour profile; rare values stand out"),
        "avg_order_value_inr": (Q, "spending profile; rare values stand out"),
        "promo_share": (Q, "behaviour profile"),
        "late_night_share": (Q, "reveals daily routine"),
    },
    "interactions.csv": {
        "user_id": (D, "a unique key that points to one person"),
        "restaurant_id": (Q, "a set of rated restaurants is close to a fingerprint"),
        "rating": (Q, "personal opinions; together with restaurants they can re-identify someone"),
    },
    "tickets.csv": {
        "ticket_id": (D, "points to one customer's complaint"),
        "text": (D, "free text can contain names, phone numbers or addresses"),
        "category": (N, "one of six labels"),
    },
    "help_center.json": {
        "doc_id": (N, "public policy id"),
        "text": (N, "public policy text"),
    },
    "golden_set.json": {
        "question": (N, "written test questions, no real customer"),
        "expected_doc_id": (N, "policy id"),
    },
    "anomaly_truth.csv": {
        "order_id": (D, "a unique key that points to one customer's order"),
    },
}


def file_columns(name):
    path = os.path.join("data", name)
    if name.endswith(".json"):
        return list(json.load(open(path, encoding="utf-8"))[0].keys())
    return list(pd.read_csv(path, nrows=1).columns)


def privacy_table():
    rows = []
    for fname, cols in PRIVACY.items():
        assert list(cols) == file_columns(fname), f"privacy table must list every column of {fname}"
        rows += [{"file": fname, "column": c, "class": k, "reason": r} for c, (k, r) in cols.items()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- fairness
def fairness(test, proba, threshold):
    pred = (proba >= threshold).astype(int)
    rows = []
    for city, g in test.assign(pred=pred).groupby("city"):
        y, p = g["cancelled"], g["pred"]
        tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
        pos, neg = int((y == 1).sum()), int((y == 0).sum())
        rows.append({"city": city, "orders": len(g), "actual_cancellations": pos,
                     "selection_rate": p.mean(), "tpr": tp / pos if pos else np.nan,
                     "fpr": fp / neg if neg else np.nan, "precision": tp / (tp + fp) if tp + fp else np.nan})
    t = pd.DataFrame(rows)
    summary = {"demographic_parity_difference": float(t.selection_rate.max() - t.selection_rate.min()),
               "equal_opportunity_difference": float(t.tpr.max() - t.tpr.min()),
               "selection_ratio": float(t.selection_rate.min() / t.selection_rate.max())}
    summary["selection_ratio_below_0_80"] = summary["selection_ratio"] < 0.80
    return t, summary


def per_city_threshold_fix(train, train_proba, test, test_proba, target_tpr):
    """Proposed fix: one threshold per city, chosen on the TRAINING predictions as the highest threshold whose
    training TPR in that city still reaches the overall target; then applied unchanged to the test set."""
    grid = np.round(np.arange(0.05, 0.40, 0.01), 2)
    th = {}
    for city, g in train.assign(p=train_proba).groupby("city"):
        ok = [t for t in grid if ((g.p >= t) & (g.cancelled == 1)).sum() / g.cancelled.sum() >= target_tpr]
        th[city] = float(max(ok))
    pred = (test_proba >= test["city"].map(th).to_numpy()).astype(int)
    return pd.Series(th), pred


def cost_per_1000(y, pred):
    missed = int(((pred == 0) & (y == 1)).sum())
    false_alarm = int(((pred == 1) & (y == 0)).sum())
    return (120 * missed + 15 * false_alarm) / len(y) * 1000


# ---------------------------------------------------------------- human oversight
def risk_bands(test, proba, threshold):
    sweep = pd.read_csv("experiments/cancel_threshold_sweep.csv")
    share_at = lambda t: float(sweep.loc[np.isclose(sweep.threshold, t), "flagged_share"].iloc[0])
    oof = {"no action": 1 - share_at(threshold), "confirmation message": share_at(threshold) - share_at(HIGH_BAND),
           "human call": share_at(HIGH_BAND)}
    band = np.where(proba >= HIGH_BAND, "human call", np.where(proba >= threshold, "confirmation message",
                                                                 "no action"))
    rows = []
    for name, lo, hi in [("no action", 0, threshold), ("confirmation message", threshold, HIGH_BAND),
                         ("human call", HIGH_BAND, 1)]:
        m = band == name
        y = test["cancelled"].to_numpy()[m]
        unit = {"no action": 0, "confirmation message": MESSAGE_COST_INR, "human call": CALL_COST_INR}[name]
        rows.append({"band": name, "probability": f"[{lo:.2f}, {hi:.2f})" if hi < 1 else f">= {lo:.2f}",
                     "orders_per_1000_oof": oof[name] * 1000, "orders_per_1000_test": m.mean() * 1000,
                     "cancel_rate_in_band_test": y.mean() if len(y) else np.nan,
                     "action_cost_per_1000_inr": unit * oof[name] * 1000})  # expected volume from the OOF sweep
    t = pd.DataFrame(rows)
    hc = t.set_index("band").loc["human call"]
    # a call pays for itself if it saves at least CALL_COST / 120 cancellations per call
    t.attrs["break_even_save_rate"] = CALL_COST_INR / (120 * hc.cancel_rate_in_band_test)
    return t


# ---------------------------------------------------------------- per-segment metrics for model cards
def segment_metrics(test, eta_pred, proba):
    eta = []
    for col in ["city", "weather"]:
        for level, g in test.assign(e=eta_pred).groupby(test[col].fillna("missing")):
            eta.append({"segment": f"{col} = {level}", "orders": len(g), "rmse": rmse(g.delivery_time_min, g.e),
                        "mean_error": float((g.e - g.delivery_time_min).mean())})
    cancel = []
    for col in ["city", "payment_mode"]:
        for level, g in test.assign(p=proba).groupby(col):
            cancel.append({"segment": f"{col} = {level}", "orders": len(g), "cancellations": int(g.cancelled.sum()),
                           "pr_auc": average_precision_score(g.cancelled, g.p), "positive_rate": g.cancelled.mean()})
    return pd.DataFrame(eta), pd.DataFrame(cancel)


def main():
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    proba = cancel_pipe.predict_proba(test)[:, 1]
    train_proba = cancel_pipe.predict_proba(train)[:, 1]
    eta_pred = joblib.load("models/eta_pipeline.joblib").predict(test)

    fair, fair_sum = fairness(test, proba, threshold)
    overall_tpr = float(((proba >= threshold) & (test.cancelled == 1)).sum() / test.cancelled.sum())
    train_tpr = float(((train_proba >= threshold) & (train.cancelled == 1)).sum() / train.cancelled.sum())
    th, fix_pred = per_city_threshold_fix(train, train_proba, test, proba, train_tpr)
    fix_fair, fix_sum = fairness(test, fix_pred.astype(float), 0.5)
    base_cost = cost_per_1000(test.cancelled.to_numpy(), (proba >= threshold).astype(int))
    fix_cost = cost_per_1000(test.cancelled.to_numpy(), fix_pred)
    priv = privacy_table()
    bands = risk_bands(test, proba, threshold)
    eta_seg, cancel_seg = segment_metrics(test, eta_pred, proba)

    pd.set_option("display.width", 200)
    print(f"Threshold {threshold}; overall test TPR {overall_tpr:.4f}; training TPR target {train_tpr:.4f}")
    print(fair.round(4).to_string(index=False))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fair_sum.items()})
    print(f"Per-city thresholds {th.to_dict()} -> DPD {fix_sum['demographic_parity_difference']:.4f}, "
          f"EOD {fix_sum['equal_opportunity_difference']:.4f}; cost per 1,000 {base_cost:.1f} -> {fix_cost:.1f}")
    print(priv["class"].value_counts().to_string())
    print(bands.round(4).to_string(index=False))
    print(f"Break-even: a human call must prevent {bands.attrs['break_even_save_rate']:.1%} of the cancellations "
          f"in its band")
    print(eta_seg.round(4).to_string(index=False))
    print(cancel_seg.round(4).to_string(index=False))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "overall_tpr": overall_tpr, "train_tpr": train_tpr, "fairness": fair.to_dict("records"),
                   "fairness_summary": fair_sum, "fix_thresholds": th.to_dict(), "fix_fairness": fix_fair.to_dict(
                       "records"), "fix_summary": fix_sum, "cost_base": base_cost, "cost_fix": fix_cost,
                   "privacy": priv.to_dict("records"), "bands": bands.to_dict("records"),
                   "break_even_save_rate": bands.attrs["break_even_save_rate"], "call_cost": CALL_COST_INR,
                   "high_band": HIGH_BAND, "eta_segments": eta_seg.to_dict("records"),
                   "cancel_segments": cancel_seg.to_dict("records")}, f, indent=1, default=float)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
