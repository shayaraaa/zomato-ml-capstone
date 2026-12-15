"""Release gates: data, model and output checks before a model may be served.

Run:  PYTHONPATH=. python mlops/pipeline_gates.py                    (real models, should pass)
      PYTHONPATH=. python mlops/pipeline_gates.py --demo-failure     (deliberate failure, exits 1)
      PYTHONPATH=. python mlops/pipeline_gates.py --min-minority 0.02

Every gate prints PASS or FAIL with its reason; any FAIL makes the script exit with code 1.
The minority-class limit is a parameter because some targets (fraud, rare cancellations in a quiet city) are
naturally rarer than 5%, and blocking them forever would stop a useful model from ever shipping.
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score

from src.features import MODEL_FEATURES
from src.reporting import rmse

ETA_PATH, CANCEL_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib"
EXPECTED_FEATURES = 33           # linear design matrix after one-hot with drop="first" (Part B)
RMSE_CUT = 0.30                  # ETA must be at least 30% better than the mean baseline
PR_AUC_MULTIPLE = 2.0            # PR-AUC must be at least twice the positive rate


def run_gates(min_minority=0.05, demo_failure=False, verbose=True):
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    eta_pipe, cancel_pipe = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]

    def cancel_proba(df):
        return cancel_pipe.predict_proba(df)[:, 1]

    if demo_failure:
        # A broken release: the cancellation model is replaced by one that always predicts the base rate,
        # and one input column is frozen to a constant (a typical upstream bug).
        dummy = DummyClassifier(strategy="prior").fit(np.zeros((len(train), 1)), train["cancelled"])

        def cancel_proba(df):
            return dummy.predict_proba(np.zeros((len(df), 1)))[:, 1]

        train = train.copy()
        train["promo_used"] = 0

    results = []

    def gate(group, name, ok, reason):
        results.append({"group": group, "gate": name, "result": "PASS" if ok else "FAIL", "reason": reason})

    # ---------------------------------------------------------------- data gates
    Xt = cancel_pipe[:-1].transform(train)
    n_missing = int(np.isnan(Xt).sum())
    gate("data", "nothing missing after imputation", n_missing == 0, f"{n_missing} missing cells in the "
         f"transformed training matrix")
    gate("data", "exact feature count", Xt.shape[1] == EXPECTED_FEATURES and
         list(cancel_pipe[0].transform(train.head(2)).columns) == MODEL_FEATURES,
         f"{Xt.shape[1]} encoded columns (expected {EXPECTED_FEATURES}) from {len(MODEL_FEATURES)} features")
    values = sorted(train["cancelled"].unique().tolist())
    gate("data", "binary target", values == [0, 1], f"target values {values}")
    spread = Xt.max(axis=0) - Xt.min(axis=0)
    names = cancel_pipe[-2].get_feature_names_out() if hasattr(cancel_pipe[-2], "get_feature_names_out") else []
    const = [str(names[i]) if len(names) else str(i) for i in np.where(spread == 0)[0]]
    gate("data", "no constant feature", not const, f"constant columns: {const or 'none'}")
    minority = float(train["cancelled"].mean())
    gate("data", f"minority class >= {min_minority:.0%}", minority >= min_minority,
         f"minority share {minority:.4f}")

    # ---------------------------------------------------------------- model gates
    eta_pred = eta_pipe.predict(test)
    base = rmse(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))
    model_rmse = rmse(test["delivery_time_min"], eta_pred)
    cut = 1 - model_rmse / base
    gate("model", f"ETA RMSE >= {RMSE_CUT:.0%} below baseline", cut >= RMSE_CUT,
         f"RMSE {model_rmse:.4f} vs baseline {base:.4f} ({cut:.1%} lower)")
    proba = cancel_proba(test)
    pos_rate = float(test["cancelled"].mean())
    n_nan = int(np.isnan(proba).sum())
    pr_auc = average_precision_score(test["cancelled"], proba) if n_nan == 0 else float("nan")
    gate("model", f"cancel PR-AUC >= {PR_AUC_MULTIPLE:g} x positive rate", pr_auc >= PR_AUC_MULTIPLE * pos_rate,
         f"PR-AUC {pr_auc:.4f} vs required {PR_AUC_MULTIPLE * pos_rate:.4f} (positive rate {pos_rate:.4f})")
    gate("model", "no NaN probabilities", n_nan == 0, f"{n_nan} NaN probabilities")

    # ---------------------------------------------------------------- output gates
    labels = set((proba >= threshold).astype(int).tolist())
    gate("output", "cancel labels only 0 or 1", labels <= {0, 1}, f"labels seen {sorted(labels)}")
    gate("output", "all ETAs positive", bool((eta_pred > 0).all()), f"min ETA {eta_pred.min():.3f} min")

    table = pd.DataFrame(results)
    if verbose:
        for r in results:
            print(f"{r['result']}  [{r['group']}] {r['gate']}: {r['reason']}")
        n_fail = int((table.result == "FAIL").sum())
        print(f"\n{len(table) - n_fail} passed, {n_fail} failed -> {'RELEASE BLOCKED' if n_fail else 'RELEASE OK'}")
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-minority", type=float, default=0.05)
    ap.add_argument("--demo-failure", action="store_true")
    args = ap.parse_args()
    table = run_gates(args.min_minority, args.demo_failure)
    sys.exit(1 if (table.result == "FAIL").any() else 0)


if __name__ == "__main__":
    main()
