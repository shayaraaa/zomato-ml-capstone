"""Part B Stage 2: cancellation-risk model.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel_model.py
Writes models/cancel_pipeline.joblib, models/cancel_threshold.json and reports/partB_cancel_risk.md.
Thresholds and model choice use training data only (cross-validation / out-of-fold predictions).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (NUMERIC_FEATURES, build_features, build_features_with_leaks, compute_freq_counts,
                          make_preprocessor)
from src.reporting import file_mb, md_table, sha256_file, write_report

SEED = 42
TARGET = "cancelled"
COST_MISS, COST_FALSE_ALARM = 120, 15
os.makedirs("models", exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()
freq_counts = compute_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
neg, pos = int((y == 0).sum()), int((y == 1).sum())


def feat_step(fn=build_features):
    return ("features", FunctionTransformer(fn, kw_args={"freq_counts": freq_counts}))


def make_pipe(model, linear=True, smote=False):
    steps = [feat_step(), ("prep", make_preprocessor(linear=linear))]
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("model", model))
    return ImbPipeline(steps)


def cost_per_1000(y_true, pred):
    missed = int(((y_true == 1) & (pred == 0)).sum())
    false_alarms = int(((y_true == 0) & (pred == 1)).sum())
    return (COST_MISS * missed + COST_FALSE_ALARM * false_alarms) / len(y_true) * 1000


def cm_table(y_true, pred):
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return pd.DataFrame(cm, index=["actual 0 (kept)", "actual 1 (cancelled)"],
                        columns=["pred 0", "pred 1"]).rename_axis("").reset_index()


# ---------------------------------------------------------------- 9. imbalance
pos_rate_train, pos_rate_test = y.mean(), y_test.mean()
acc_always0 = 1 - pos_rate_test
print(f"Positive class = cancelled (1). Train: {neg} kept / {pos} cancelled; test: {(y_test == 0).sum()} kept / "
      f"{(y_test == 1).sum()} cancelled")
print(f"Always 'not cancelled' test accuracy = {acc_always0:.4f}; no-skill PR-AUC = {pos_rate_test:.4f}")

# ---------------------------------------------------------------- 10. leakage demo
leak_pipe = Pipeline([
    feat_step(build_features_with_leaks),
    ("prep", make_preprocessor(True, numeric=NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"])),
    ("model", LogisticRegression(max_iter=3000)),
]).fit(train, y)
leak_auc = roc_auc_score(y_test, leak_pipe.predict_proba(test)[:, 1])
print(f"Leaky logistic regression test ROC-AUC = {leak_auc:.4f}")

# ---------------------------------------------------------------- 11. logistic regression at 0.5
lr_rows, lr_cms = [], {}
for name, model in [("default", LogisticRegression(max_iter=3000)),
                    ("class_weight=balanced", LogisticRegression(max_iter=3000, class_weight="balanced"))]:
    p = make_pipe(model).fit(train, y)
    prob = p.predict_proba(test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    prec_h = tp / (tp + fp) if tp + fp else 0.0
    rec_h = tp / (tp + fn)
    f1_h = 2 * prec_h * rec_h / (prec_h + rec_h) if prec_h + rec_h else 0.0
    assert abs(prec_h - precision_score(y_test, pred, zero_division=0)) < 1e-12
    assert abs(rec_h - recall_score(y_test, pred)) < 1e-12
    assert abs(f1_h - f1_score(y_test, pred, zero_division=0)) < 1e-12
    lr_rows.append({"model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp, "precision": prec_h, "recall": rec_h,
                    "f1": f1_h})
    lr_cms[name] = (prob, pred)
    print(f"LR {name}: TN={tn} FP={fp} FN={fn} TP={tp} P={prec_h:.4f} R={rec_h:.4f} F1={f1_h:.4f} (hand = sklearn)")
lr_df = pd.DataFrame(lr_rows)
five = pd.DataFrame({"order_id": test.order_id.head(5), "actual": y_test[:5],
                     "p_default": lr_cms["default"][0][:5], "pred_default": lr_cms["default"][1][:5],
                     "p_weighted": lr_cms["class_weight=balanced"][0][:5],
                     "pred_weighted": lr_cms["class_weight=balanced"][1][:5]})
print(five.round(4).to_string(index=False))

# ---------------------------------------------------------------- 12. five approaches, same folds
approaches = {
    "(a) logistic default": make_pipe(LogisticRegression(max_iter=3000)),
    "(b) logistic class weights": make_pipe(LogisticRegression(max_iter=3000, class_weight="balanced")),
    "(c) logistic + SMOTE": make_pipe(LogisticRegression(max_iter=3000), smote=True),
    "(d) random forest class weights": make_pipe(RandomForestClassifier(
        n_estimators=300, min_samples_leaf=10, max_features=0.5, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1), linear=False),
    "(e) XGBoost scale_pos_weight": make_pipe(XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=neg / pos, eval_metric="logloss", random_state=SEED, n_jobs=-1), linear=False),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0), "recall": "recall",
           "f1": make_scorer(f1_score, zero_division=0), "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cmp_rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y, cv=skf, scoring=scoring, n_jobs=-1)
    cmp_rows.append({"approach": name, "precision": r["test_precision"].mean(), "recall": r["test_recall"].mean(),
                     "f1": r["test_f1"].mean(), "pr_auc": r["test_pr_auc"].mean(), "pr_auc_std": r["test_pr_auc"].std(),
                     "roc_auc": r["test_roc_auc"].mean()})
    print(f"{name:<34} PR-AUC={r['test_pr_auc'].mean():.4f}±{r['test_pr_auc'].std():.4f} "
          f"ROC-AUC={r['test_roc_auc'].mean():.4f} R={r['test_recall'].mean():.4f}")
cmp_df = pd.DataFrame(cmp_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = cmp_df.loc[0, "approach"]
gap = cmp_df.loc[0, "pr_auc"] - cmp_df.loc[1, "pr_auc"]
close_call = gap < cmp_df.loc[0, "pr_auc_std"]
print(f"Best by mean PR-AUC: {best_name}; gap to second = {gap:.4f} "
      f"({'less' if close_call else 'more'} than one std {cmp_df.loc[0, 'pr_auc_std']:.4f})")

# ---------------------------------------------------------------- 13. decision tree
tree_prep = Pipeline([feat_step(), ("prep", make_preprocessor(linear=False))]).fit(train)
Xtr_t, Xte_t = tree_prep.transform(train), tree_prep.transform(test)
tree_names = [n.split("__", 1)[1] for n in tree_prep.named_steps["prep"].get_feature_names_out()]
full_tree = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xtr_t, y)
prune_gs = GridSearchCV(DecisionTreeClassifier(criterion="gini", random_state=SEED),
                        {"max_depth": [2, 3, 4], "min_samples_leaf": [20, 50, 100, 200]},
                        cv=skf, scoring="average_precision").fit(Xtr_t, y)
pruned = prune_gs.best_estimator_
tree_rows = []
for name, t in [("unlimited", full_tree), (f"pruned {prune_gs.best_params_}", pruned)]:
    tree_rows.append({"tree": name, "depth": t.get_depth(), "leaves": t.get_n_leaves(),
                      "train_pr_auc": average_precision_score(y, t.predict_proba(Xtr_t)[:, 1]),
                      "test_pr_auc": average_precision_score(y_test, t.predict_proba(Xte_t)[:, 1])})
tree_df = pd.DataFrame(tree_rows)
tree_df["gap"] = tree_df.train_pr_auc - tree_df.test_pr_auc
root_gini_hand = 1 - (pos / len(y)) ** 2 - (neg / len(y)) ** 2
root_gini_tree = full_tree.tree_.impurity[0]
assert abs(root_gini_hand - root_gini_tree) < 1e-9
rules = export_text(pruned, feature_names=tree_names, max_depth=4, decimals=3)
print(tree_df.round(4).to_string(index=False))
print(f"Root Gini by hand = {root_gini_hand:.12f}, tree = {root_gini_tree:.12f}")
print(rules)

# ---------------------------------------------------------------- 14. threshold by cost (out-of-fold)
best_pipe = approaches[best_name]
oof = cross_val_predict(clone(best_pipe), train, y, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame({"threshold": thresholds,
                      "cost_per_1000": [cost_per_1000(y, (oof >= t).astype(int)) for t in thresholds],
                      "flagged_share": [(oof >= t).mean() for t in thresholds]})
best_t = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
print(f"Cheapest OOF threshold = {best_t:.2f} (cost {sweep.cost_per_1000.min():.2f} per 1,000); "
      f"OOF PR-AUC = {average_precision_score(y, oof):.4f}")

final = clone(best_pipe).fit(train, y)
p_test = final.predict_proba(test)[:, 1]
test_rows = []
for label, t in [(f"cost-optimal {best_t:.2f}", best_t), ("default 0.50", 0.5)]:
    pred = (p_test >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    test_rows.append({"threshold": label, "cost_per_1000": cost_per_1000(y_test, pred),
                      "recall": recall_score(y_test, pred), "precision": precision_score(y_test, pred, zero_division=0),
                      "TN": tn, "FP": fp, "FN": fn, "TP": tp})
test_thr = pd.DataFrame(test_rows)
test_pr_auc, test_roc = average_precision_score(y_test, p_test), roc_auc_score(y_test, p_test)
print(f"Final model test PR-AUC={test_pr_auc:.4f} ROC-AUC={test_roc:.4f}")
print(test_thr.round(4).to_string(index=False))
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": best_t, "model": best_name, "chosen_on": "out-of-fold training predictions",
               "cost_missed_inr": COST_MISS, "cost_false_alarm_inr": COST_FALSE_ALARM,
               "oof_cost_per_1000": float(sweep.cost_per_1000.min())}, f, indent=1)
sweep.to_csv("experiments/cancel_threshold_sweep.csv", index=False)

# ---------------------------------------------------------------- 15. SHAP
if "XGBoost" in best_name:
    shap_pipe, shap_note = final, "XGBoost is the best model, so the served model itself is explained."
else:
    shap_pipe = clone(approaches["(e) XGBoost scale_pos_weight"]).fit(train, y)
    shap_note = f"The best model is {best_name}; an XGBoost model was fitted on the same features for SHAP."
xgb = shap_pipe.named_steps["model"]
X_shap = shap_pipe[:-1].transform(test)
explainer = shap.TreeExplainer(xgb)
sv = explainer.shap_values(X_shap)
base = float(np.ravel(explainer.expected_value)[0])
margin = xgb.predict(X_shap, output_margin=True)
max_err = float(np.max(np.abs(base + sv.sum(axis=1) - margin)))
assert max_err < 1e-4
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=tree_names).sort_values(ascending=False)
print(f"SHAP base value (log-odds) = {base:.4f}; max |base+sum-margin| = {max_err:.2e}")
print("Top 5 mean |SHAP|:", mean_abs.head(5).round(4).to_dict())
probs_shap = 1 / (1 + np.exp(-margin))
order = np.argsort(probs_shap)
picks = {"highest risk": order[-1], "near median": order[len(order) // 2], "lowest risk": order[0]}
shap_cases = []
for label, i in picks.items():
    contrib = pd.Series(sv[i], index=tree_names)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(3)
    raw = test.iloc[i]
    shap_cases.append({"label": label, "order_id": int(raw.order_id), "prob": float(probs_shap[i]),
                       "margin": float(margin[i]), "top": top, "raw": raw})
    print(f"{label}: order {int(raw.order_id)} p={probs_shap[i]:.4f} top3={top.round(4).to_dict()}")


def plain_sentence(case):
    r = case["raw"]
    parts = []
    for f, v in case["top"].items():
        direction = "raises" if v > 0 else "lowers"
        parts.append(f"{f.replace('_', ' ')} {direction} it")
    return (f"Order {case['order_id']} ({r.city}, {r.distance_km} km, {r.payment_mode}, weather {r.weather}, "
            f"rider load {r.rider_load}) has a {case['prob']:.0%} cancellation risk: " + "; ".join(parts) + ".")


# ---------------------------------------------------------------- 16. save
path = "models/cancel_pipeline.joblib"
joblib.dump(final, path, compress=3)
size, digest = file_mb(path), sha256_file(path)
assert size < 25 and final.steps[0][0] == "features"
assert np.allclose(joblib.load(path).predict_proba(test.head(5))[:, 1], p_test[:5])
print(f"Saved {path}: {size:.3f} MB sha256={digest}")
with open("models/cancel_meta.json", "w") as f:
    json.dump({"model": best_name, "version": f"cancel-{digest[:8]}", "threshold": best_t,
               "test_pr_auc": test_pr_auc, "test_positive_rate": float(pos_rate_test)}, f, indent=1)

# ---------------------------------------------------------------- report
# ---------------------------------------------------------------- my interpretation (own words)
# Numbers quoted in these paragraphs are checked against the computed values below, so a re-run that
# changes a number fails loudly instead of leaving stale text.
OWN_WORDS = {
    'B7': (
        'Only about 6.5% of orders get cancelled. A model that simply says "not cancelled" for every order '
        'still scores 93.44% accuracy while catching zero cancellations. Accuracy mostly rewards being right '
        'on the large group of normal orders. ROC-AUC can also look better than it should, because its false- '
        'positive rate divides by that huge pool of non-cancelled orders, which makes a lot of false alarms '
        'look small. PR-AUC only looks at the rare cancellations: how many the model finds and how often its '
        "flags are correct. That's where the money is lost. A no-skill model scores just 0.0656 on PR-AUC, so "
        'it gives an honest baseline.'
    ),
    'B8': (
        "A score of 0.9978 means the model was almost never wrong, and that doesn't happen when predicting "
        'real human behaviour. The cause was two columns that only exist after the outcome. A refund is '
        'issued because an order was cancelled, so the refund column basically gives the answer away. '
        'Delivery time is only filled in once an order is delivered, which also hints at whether it was '
        'cancelled. Neither column is available at the moment we need to predict, when the order is placed. '
        'So both were removed.'
    ),
    'B9': (
        'Class weights tell the model that missing a cancellation costs more than raising a false alarm. '
        'During training, the model then pushes its predicted cancel probabilities higher. At the same 0.5 '
        'cutoff, it flags many more orders. It caught 114 cancellations (recall 0.73) instead of 13 (recall '
        '0.08). The cost is that most of its flags are now wrong: precision falls from 0.65 to 0.16. Which '
        'version is better depends on whether a missed cancellation or an unnecessary check costs the '
        'business more.'
    ),
    'B10': (
        'The best approach, the default logistic model, scored a PR-AUC of 0.2625 ± 0.033. Second place was '
        'only 0.0018 behind it. That gap is much smaller than the normal variation of 0.033 between cross- '
        'validation folds. A different random split could easily put the second model on top. So we treat the '
        "top two as a tie and don't call one clearly better. In that case, the simpler model is the sensible "
        'pick.'
    ),
    'B11': (
        "A tree with no depth limit keeps splitting until it fits every training row perfectly. That's why it "
        "scores 1.000 on training data. It's learning noise rather than real patterns, so on new data it "
        'falls to 0.098. Pruning limits how deep the tree can grow and how small its leaves can be. This '
        'makes it keep only the patterns that hold up in general. The gap between train and test shrinks from '
        '0.902 to 0.019, and the test score improves as well.'
    ),
}
assert round(pos_rate_test * 100, 1) == 6.6 and f'{acc_always0:.2%}' == '93.44%' and round(pos_rate_test, 4) == 0.0656
assert round(leak_auc, 4) == 0.9978
_lr = lr_df.set_index('model')
assert (int(_lr.loc['default', 'TP']), int(_lr.loc['class_weight=balanced', 'TP'])) == (13, 114)
assert [round(_lr.loc['class_weight=balanced', 'recall'], 2), round(_lr.loc['default', 'recall'], 2)] == [0.73, 0.08]
assert [round(_lr.loc['default', 'precision'], 2), round(_lr.loc['class_weight=balanced', 'precision'], 2)] == [0.65, 0.16]
assert round(cmp_df.loc[0, 'pr_auc'], 4) == 0.2625 and round(cmp_df.loc[0, 'pr_auc_std'], 3) == 0.033 and round(gap, 4) == 0.0018 and close_call
assert (round(tree_df.train_pr_auc[0], 3), round(tree_df.test_pr_auc[0], 3)) == (1.0, 0.098)
assert (round(tree_df.gap[0], 3), round(tree_df.gap[1], 3)) == (0.902, 0.019) and tree_df.test_pr_auc[1] > tree_df.test_pr_auc[0]

report = f"""# Part B Stage 2: Cancellation risk

All numbers are printed by `PYTHONPATH=. python scripts/partB_cancel_model.py`. Preprocessing reuses Stage 1:
`build_features` first, then the same impute / scale / one-hot `ColumnTransformer`.

## 9. Imbalance

Positive class: `cancelled = 1` (the order is cancelled).

| Set | Not cancelled (0) | Cancelled (1) | Positive rate |
|---|---|---|---|
| Train | {neg:,} | {pos:,} | {pos_rate_train:.4f} |
| Test | {(y_test == 0).sum():,} | {(y_test == 1).sum():,} | {pos_rate_test:.4f} |

Always predicting "not cancelled" scores **{acc_always0:.2%} accuracy** on test while catching no cancellations.
The no-skill PR-AUC equals the positive rate, **{pos_rate_test:.4f}**.

{OWN_WORDS["B7"]}

## 10. Leakage demonstration

A logistic regression given `refund_issued` and `delivery_time_min` reaches a test **ROC-AUC of {leak_auc:.4f}**.
{OWN_WORDS["B8"]}

Updated leakage register (Stage 1 register still applies):

| Column | Decision | Why |
|---|---|---|
| `refund_issued` | excluded | recorded after the cancellation; near-perfect proxy for the target |
| `delivery_time_min` | excluded | only known after delivery; it is Stage 1's target |
| `cancelled` | excluded | the target |
| `prep_time_min` | dropped | the actual kitchen time is not known at order time (same as Stage 1) |
| `rider_load` | kept | known to dispatch when the order is placed (same as Stage 1) |

## 11. Logistic regression at threshold 0.5 (test set)

{md_table(lr_df)}

Precision, recall and F1 were recomputed by hand from TP / FP / FN and asserted equal to scikit-learn.
Five test orders, probability beside the 0.5 decision:

{md_table(five)}

{OWN_WORDS["B9"]}

## 12. Five approaches (same stratified 5-fold split, shuffled, seed 42)

{md_table(cmp_df)}

Best by mean PR-AUC: **{best_name}**. {OWN_WORDS["B10"]}
SMOTE is inside an `imblearn` pipeline, so synthetic rows are created only from the training folds.

## 13. Decision tree

{md_table(tree_df)}

{OWN_WORDS["B11"]}

Root Gini by hand: 1 − ({pos}/{len(y)})² − ({neg}/{len(y)})² = **{root_gini_hand:.12f}**; tree root impurity
{root_gini_tree:.12f} (difference below 1e-9).

Pruned rules (depth ≤ 4). Numeric thresholds are in standardised units (z-scores) because the tree sees the
scaled matrix; one-hot columns split at 0.5 (absent / present). Many leaves predict class 0 on both sides
because cancellations are rare: the splits still separate higher- from lower-risk groups even when neither
side passes 50%.

```
{rules.strip()}
```

## 14. Threshold chosen by cost

Missing a cancellation costs INR {COST_MISS}; a false alarm costs INR {COST_FALSE_ALARM}. Cost per 1,000 orders =
(120 × missed + 15 × false alarms) ÷ orders × 1,000. Thresholds 0.05 to 0.95 (step 0.01) were scored on
**out-of-fold training predictions** of {best_name}; the cheapest is **{best_t:.2f}**
(OOF cost {sweep.cost_per_1000.min():.2f}), saved to `models/cancel_threshold.json`. The full sweep is in
`experiments/cancel_threshold_sweep.csv`.

Test set (final model refit on all training data; test PR-AUC {test_pr_auc:.4f}, ROC-AUC {test_roc:.4f}):

{md_table(test_thr, floatfmt="{:.4f}")}

## 15. SHAP explanation

{shap_note} SHAP values are in log-odds; base value **{base:.4f}**. Base + all SHAP values equals the XGBoost
margin for every test order (largest difference {max_err:.1e}, asserted below 1e-4).

Top five features by mean |SHAP|:

{md_table(mean_abs.head(5).rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"}))}

{chr(10).join(f"**{c['label']}** (order {c['order_id']}, probability {c['prob']:.4f}, margin {c['margin']:.4f}): base {base:.4f} + "
              + ", ".join(f"`{k}` {v:+.4f}" for k, v in c['top'].items()) + " (top three)." + chr(10) + chr(10)
              + "> " + plain_sentence(c) + chr(10) for c in shap_cases)}

## 16. Saved model

`models/cancel_pipeline.joblib` ({size:.3f} MB, SHA-256 `{digest}`) holds the whole pipeline with
`build_features` as its first step. Only load model files from a trusted source.
"""
write_report("reports/partB_cancel_risk.md", report)
