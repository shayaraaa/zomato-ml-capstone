"""Part B Stage 1: delivery-time (ETA) model.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta_model.py
Writes models/eta_pipeline.joblib, experiments/experiment_log.csv and reports/partB_eta_model.md.
The test set is used only at the end, for the FINAL row and the error study.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from src.features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features, compute_freq_counts,
                          make_preprocessor)
from src.reporting import file_mb, md_table, rmse, sha256_file, write_report

SEED = 42
TARGET = "delivery_time_min"
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
DATA_VERSION = sha256_file("data/train.csv")
y = train[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()
freq_counts = compute_freq_counts(train)
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

# One validation split, reused everywhere in this stage
tr_part, val_part = train_test_split(train, test_size=0.2, random_state=SEED)
y_tr, y_val = tr_part[TARGET].to_numpy(), val_part[TARGET].to_numpy()
fc_tr = compute_freq_counts(tr_part)  # counts for models fitted on the 80% part only


def make_pipe(model, linear=True, fc=None):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": fc if fc is not None else freq_counts})),
        ("prep", make_preprocessor(linear=linear)),
        ("model", model),
    ])


runs = []


def evaluate(run_id, name, model, linear, params, notes=""):
    """5-fold CV RMSE on all training data + validation RMSE (fit 80% part, score 20% part)."""
    pipe = make_pipe(clone(model), linear)
    scores = -cross_val_score(pipe, train, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    vpipe = make_pipe(clone(model), linear, fc_tr).fit(tr_part, y_tr)
    val = rmse(y_val, vpipe.predict(val_part))
    runs.append({"run_id": run_id, "model": name, "data_version": DATA_VERSION, "params_json": json.dumps(params),
                 "cv_rmse_mean": scores.mean(), "cv_rmse_std": scores.std(), "val_rmse": val,
                 "test_rmse": np.nan, "test_mae": np.nan, "test_r2": np.nan, "notes": notes,
                 "_model": model, "_linear": linear})
    print(f"{run_id:<4} {name:<28} cv={scores.mean():.4f}±{scores.std():.4f} val={val:.4f}")
    return scores.mean()


# ---------------------------------------------------------------- 1. baseline
baseline_test_rmse = rmse(y_test, np.full_like(y_test, y.mean()))
print(f"Baseline (training mean {y.mean():.3f}) test RMSE = {baseline_test_rmse:.4f}; "
      f"target <= {0.7 * baseline_test_rmse:.4f}")
evaluate("R01", "baseline_mean", DummyRegressor(strategy="mean"), True, {"strategy": "mean"},
         "predicts the training average")

# ---------------------------------------------------------------- 2. design-matrix rank
lin_prep = make_pipe(LinearRegression(), True)[:-1].fit(train)
X_lin = lin_prep.transform(train)
feat_names_lin = list(lin_prep.named_steps["prep"].get_feature_names_out())
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin]))
assert rank == X_lin.shape[1] + 1
print(f"Linear design matrix: {X_lin.shape[1]} columns, rank with intercept = {rank}")

# ---------------------------------------------------------------- 3. linear regression + KNN
evaluate("R02", "linear_regression", LinearRegression(), True, {}, "OLS, drop='first' dummies")
lin_full = make_pipe(LinearRegression(), True).fit(train, y)
coefs = pd.Series(lin_full.named_steps["model"].coef_, index=feat_names_lin)
scales = pd.Series(lin_full.named_steps["prep"].named_transformers_["num"].named_steps["scale"].scale_,
                   index=[f"num__{c}" for c in NUMERIC_FEATURES])
coef_df = pd.DataFrame({"feature": coefs.index, "coef_min": coefs.values})
coef_df["per_unit_min"] = [c / scales[f] if f in scales.index else c for f, c in zip(coef_df.feature, coef_df.coef_min)]
coef_df = coef_df.reindex(coef_df.coef_min.abs().sort_values(ascending=False).index).reset_index(drop=True)
cat_enc = lin_full.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
baselines = {c: cats[0] for c, cats in zip(CATEGORICAL_FEATURES, cat_enc.categories_)}
print("Top linear coefficients:\n", coef_df.head(5).round(4).to_string(index=False))
print("Dummy baseline categories:", baselines)

knn_grid = GridSearchCV(make_pipe(KNeighborsRegressor(), True), {"model__n_neighbors": list(range(3, 32, 2))},
                        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y)
knn_table = pd.DataFrame({"k": knn_grid.cv_results_["param_model__n_neighbors"].astype(int),
                          "cv_rmse": -knn_grid.cv_results_["mean_test_score"],
                          "cv_rmse_std": knn_grid.cv_results_["std_test_score"]})
best_k = int(knn_grid.best_params_["model__n_neighbors"])
print("KNN RMSE per k:\n", knn_table.round(4).to_string(index=False), "\nbest k =", best_k)
evaluate("R03", "knn", KNeighborsRegressor(n_neighbors=best_k), True, {"n_neighbors": best_k},
         "grid search over odd k 3..31")
evaluate("R04", "knn", KNeighborsRegressor(n_neighbors=3), True, {"n_neighbors": 3}, "smallest k, for contrast")

# ---------------------------------------------------------------- 4. Ridge, Lasso, ElasticNet
alphas = np.logspace(-3, 2, 10)
penalised = {}
for name, est, grid in [
    ("ridge", Ridge(), {"model__alpha": alphas}),
    ("lasso", Lasso(max_iter=20000), {"model__alpha": alphas}),
    ("elasticnet", ElasticNet(max_iter=20000), {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]}),
]:
    gs = GridSearchCV(make_pipe(est, True), grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y)
    best = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}
    penalised[name] = (gs, best)
    print(f"{name}: best {best} cv={-gs.best_score_:.4f}")
evaluate("R05", "ridge", Ridge(**penalised["ridge"][1]), True, penalised["ridge"][1],
         f"alpha from {len(alphas)} log-spaced values")
evaluate("R06", "lasso", Lasso(max_iter=20000, **penalised["lasso"][1]), True, penalised["lasso"][1],
         f"alpha from {len(alphas)} log-spaced values")
evaluate("R07", "elasticnet", ElasticNet(max_iter=20000, **penalised["elasticnet"][1]), True,
         penalised["elasticnet"][1], "alpha x l1_ratio grid")
lasso_coef = pd.Series(penalised["lasso"][0].best_estimator_.named_steps["model"].coef_, index=feat_names_lin)
lasso_zero = list(lasso_coef[lasso_coef == 0].index)
print(f"Lasso zeroed {len(lasso_zero)} features: {lasso_zero}")

# ---------------------------------------------------------------- 5. random forest + XGBoost
rf_params = {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5, "random_state": SEED, "n_jobs": -1}
rf_v = make_pipe(RandomForestRegressor(oob_score=True, **rf_params), False, fc_tr).fit(tr_part, y_tr)
rf_oob = rf_v.named_steps["model"].oob_score_
rf_val_r2 = r2_score(y_val, rf_v.predict(val_part))
print(f"Random forest: OOB R2={rf_oob:.4f} validation R2={rf_val_r2:.4f}")
evaluate("R08", "random_forest", RandomForestRegressor(**rf_params), False, rf_params, "OOB vs validation R2 compared")

tree_names = list(rf_v.named_steps["prep"].get_feature_names_out())
imp_impurity = pd.Series(rf_v.named_steps["model"].feature_importances_, index=tree_names).sort_values(ascending=False)
X_val_tree = rf_v[:-1].transform(val_part)
perm = permutation_importance(rf_v.named_steps["model"], X_val_tree, y_val, n_repeats=5, random_state=SEED, n_jobs=-1)
imp_perm = pd.Series(perm.importances_mean, index=tree_names).sort_values(ascending=False)
print("RF impurity top5:", imp_impurity.head(5).round(4).to_dict())
print("RF permutation top5:", imp_perm.head(5).round(4).to_dict())

# XGBoost with early stopping on the single validation split
xgb_base = {"learning_rate": 0.05, "max_depth": 4, "subsample": 0.9, "colsample_bytree": 0.9, "random_state": SEED,
            "n_jobs": -1}
prep_v = make_pipe(None, False, fc_tr)[:-1].fit(tr_part)
xgb_es = XGBRegressor(n_estimators=3000, early_stopping_rounds=50, eval_metric="rmse", **xgb_base)
xgb_es.fit(prep_v.transform(tr_part), y_tr, eval_set=[(prep_v.transform(val_part), y_val)], verbose=False)
best_iter = int(xgb_es.best_iteration)
print(f"XGBoost early stopping: best iteration = {best_iter}, val RMSE = {xgb_es.best_score:.4f}")
xgb_fixed = {**xgb_base, "n_estimators": best_iter + 1}
evaluate("R09", "xgboost_default", XGBRegressor(random_state=SEED, n_jobs=-1), False, {"defaults": True},
         "library defaults")
evaluate("R10", "xgboost_early_stopped", XGBRegressor(**xgb_fixed), False, xgb_fixed,
         f"n_estimators fixed at best_iteration+1={best_iter + 1}; no early stopping inside CV")

# ---------------------------------------------------------------- 6. random search (XGBoost)
dist = {"model__n_estimators": randint(150, 900), "model__max_depth": randint(2, 7),
        "model__learning_rate": loguniform(0.01, 0.2), "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 11),
        "model__reg_lambda": loguniform(0.1, 10)}
rs = RandomizedSearchCV(make_pipe(XGBRegressor(random_state=SEED, n_jobs=1), False), dist, n_iter=20, cv=cv,
                        scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(train, y)
rs_best = {k.replace("model__", ""): (round(float(v), 6) if isinstance(v, float) else int(v))
           for k, v in rs.best_params_.items()}
print(f"Random search (20 configs): best cv={-rs.best_score_:.4f} params={rs_best}")
evaluate("R11", "xgboost_random_search", XGBRegressor(random_state=SEED, n_jobs=-1, **rs_best), False, rs_best,
         "best of 20 random configurations")
evaluate("R12", "random_forest_deep", RandomForestRegressor(n_estimators=200, min_samples_leaf=1, max_features=0.5,
                                                            random_state=SEED, n_jobs=-1), False,
         {"n_estimators": 200, "min_samples_leaf": 1, "max_features": 0.5}, "fully grown trees, for contrast")

# ---------------------------------------------------------------- choose by CV, refit, test once
cands = [r for r in runs if r["model"] != "baseline_mean"]
best_run = min(cands, key=lambda r: r["cv_rmse_mean"])
print(f"Chosen by lowest CV RMSE: {best_run['run_id']} {best_run['model']}")
final = make_pipe(clone(best_run["_model"]), best_run["_linear"]).fit(train, y)
pred = final.predict(test)
t_rmse, t_mae, t_r2 = rmse(y_test, pred), mean_absolute_error(y_test, pred), r2_score(y_test, pred)
cut = 1 - t_rmse / baseline_test_rmse
assert cut >= 0.30, f"only {cut:.1%} below baseline"
runs.append({**{k: v for k, v in best_run.items()}, "run_id": "FINAL", "test_rmse": t_rmse, "test_mae": t_mae,
             "test_r2": t_r2, "notes": f"{best_run['run_id']} refit on all training data; test used once"})
print(f"FINAL test RMSE={t_rmse:.4f} MAE={t_mae:.4f} R2={t_r2:.4f} | {cut:.1%} below baseline")

log = pd.DataFrame(runs).drop(columns=["_model", "_linear"])
log.to_csv("experiments/experiment_log.csv", index=False)
assert log.data_version.nunique() == 1 and log.test_rmse.notna().sum() == 1
print(f"Logged {len(log)} runs to experiments/experiment_log.csv")

# ---------------------------------------------------------------- 7. error study on test
res = y_test - pred
print(f"Residuals: mean={res.mean():.4f} sd={res.std(ddof=1):.4f}")
err = pd.DataFrame({"city": test["city"], "distance_km": test["distance_km"], "res": res})


def seg_stats(g):
    return pd.Series({"orders": len(g), "rmse": float(np.sqrt((g.res ** 2).mean())), "residual_sd": g.res.std(ddof=1)})


by_city = err.groupby("city").apply(seg_stats, include_groups=False).reset_index()
by_city["orders"] = by_city["orders"].astype(int)
err["distance_band"] = pd.cut(err.distance_km, [0, 3, 7, np.inf], right=False,
                              labels=["short (<3 km)", "medium (3-7 km)", "long (>=7 km)"]).astype(object)
err["distance_band"] = err["distance_band"].fillna("missing distance")
by_dist = err.groupby("distance_band").apply(seg_stats, include_groups=False).reindex(
    ["short (<3 km)", "medium (3-7 km)", "long (>=7 km)", "missing distance"]).reset_index()
by_dist["orders"] = by_dist["orders"].astype(int)
print("RMSE by city:\n", by_city.round(4).to_string(index=False))
print("RMSE by distance:\n", by_dist.round(4).to_string(index=False))
worst = by_dist.loc[by_dist.rmse.idxmax()]

# ---------------------------------------------------------------- 8. save
path = "models/eta_pipeline.joblib"
joblib.dump(final, path, compress=3)
size, digest = file_mb(path), sha256_file(path)
assert size < 25
reloaded = joblib.load(path)
five = reloaded.predict(test.head(5))
assert np.allclose(five, pred[:5])
print(f"Saved {path}: {size:.3f} MB sha256={digest}")
print("Reloaded predictions for 5 test rows:", np.round(five, 3).tolist())
with open("models/eta_meta.json", "w") as f:
    json.dump({"model": best_run["model"], "version": f"eta-{digest[:8]}", "params": json.loads(best_run["params_json"]),
               "test_rmse": t_rmse, "baseline_test_rmse": baseline_test_rmse, "data_version": DATA_VERSION}, f, indent=1)

# ---------------------------------------------------------------- report
log_show = log.copy()
log_show["data_version"] = log_show["data_version"].str[:12] + "..."
top_coef = coef_df.head(3)


def explain_coef(row):
    f = row.feature
    if f.startswith("cat__"):
        col, level = None, None
        for c in CATEGORICAL_FEATURES:
            if f.startswith(f"cat__{c}_"):
                col, level = c, f[len(f"cat__{c}_"):]
        return (f"`{f}`: {row.coef_min:+.2f} min for `{col}` = {level} compared with the baseline category "
                f"`{baselines[col]}`, holding the rest fixed.")
    col = f.replace("num__", "")
    return (f"`{f}`: {row.coef_min:+.2f} min per one standard deviation of `{col}` "
            f"({row.per_unit_min:+.3f} min per unit), holding the rest fixed.")


# ---------------------------------------------------------------- my interpretation (own words)
# Numbers quoted in these paragraphs are checked against the computed values below, so a re-run that
# changes a number fails loudly instead of leaving stale text.
OWN_WORDS = {
    'B1': (
        'The `freq_counts` feature just records how many orders each restaurant got in the training data, '
        'across 240 restaurants. It never uses how long those orders took or whether they were cancelled. So '
        "nothing about the answer the model is trying to predict gets into this feature. It's also something "
        "we already know when a new order comes in, because a restaurant's past order volume is known "
        "beforehand. The counts come from the training set only. A restaurant that didn't appear in training "
        'gets a value of 0, so the test data never shapes the feature.'
    ),
    'B2_prep': (
        'We only know how long the kitchen actually took once the food is ready. By then, the customer has '
        'already been shown an ETA. Using this column would mean feeding the model information from the '
        "future. So we dropped it and kept the restaurant's `avg_prep_min`, its usual preparation time, which "
        'is known in advance.'
    ),
    'B2_rider': (
        'When an order is placed, the dispatch system already knows how many orders the assigned rider is '
        "carrying. Since this is available at prediction time, it's a fair feature to use."
    ),
    'B3_heavy': (
        'When everything else stays the same, an order in heavy rain takes about 14 minutes longer than one '
        'in clear weather. This is the biggest single effect in the model. Heavy-rain days need noticeably '
        'padded ETAs and extra riders on shift.'
    ),
    'B3_distance': (
        'Each extra kilometre adds about 4 minutes to delivery. A 5 km order therefore takes around 21 '
        'minutes longer than a very short one. This is useful for setting delivery radius limits and for '
        'pricing longer trips.'
    ),
    'B3_rain': (
        "Normal rain adds about 6 minutes compared with clear weather. That's less than half the heavy-rain "
        'effect, but still enough that rainy-day ETAs should get a small buffer.'
    ),
    'B4': (
        'Both methods add a penalty that pulls coefficients toward zero, but the pull works differently. '
        'Ridge squares each coefficient (L2), so its pull gets weaker as a coefficient gets closer to zero. '
        'The coefficient keeps getting smaller but practically never reaches exactly zero. Lasso uses the '
        'absolute value (L1), so its pull stays the same strength all the way down. When a feature adds less '
        "to the fit than that steady pull, Lasso sets its coefficient exactly to zero. That's how Lasso "
        'dropped 12 features here, including items, hour, rating and the cities. In effect, it also does '
        'feature selection.'
    ),
    'B5a': (
        'The out-of-bag R² is 0.8408 and the validation R² is 0.8394, which are nearly identical. OOB is '
        "calculated on rows each tree didn't see during training. Since it matches the real held-out score, "
        'we can trust OOB as an estimate of how the forest performs on new data. The match also shows the '
        "forest isn't overfitting much."
    ),
    'B5b': (
        'Impurity importance is calculated from the splits made on the training data. It tends to favour '
        'continuous features, because they offer many possible split points and so get used more often. '
        'Permutation importance works differently: it shuffles one feature in the validation data and '
        'measures how much worse the predictions get. This shows how much the model really relies on that '
        'feature for unseen orders, so the two rankings can disagree.'
    ),
    'B6': (
        'The errors get bigger as distance grows. RMSE is 4.35 min for short trips and 6.30 min for long '
        'ones. The worst case is the 91 orders with no distance recorded, where RMSE jumps to 14.18 min. '
        'Overall, the average miss (MAE) is 4.1 min, and most orders arrive within about 6 minutes of the '
        "estimate. So the app shouldn't promise one exact minute. It should show a time window that gets "
        "wider for longer trips, and widest when the distance is missing. The model also can't know about "
        'kitchen delays or traffic that come up after the order is placed. On unusual days, actual delivery '
        'times will drift further from the estimate.'
    ),
}
_c = coef_df.set_index('feature')
assert len(freq_counts) == 240 and round(_c.loc['cat__weather_heavy_rain', 'coef_min'], 2) == 14.03
assert round(_c.loc['num__distance_km', 'per_unit_min'], 2) == 4.25 and round(_c.loc['cat__weather_rain', 'coef_min'], 2) == 5.96
assert list(top_coef.feature) == ['cat__weather_heavy_rain', 'num__distance_km', 'cat__weather_rain']
assert len(lasso_zero) == 12 and (round(rf_oob, 4), round(rf_val_r2, 4)) == (0.8408, 0.8394)
assert [round(x, 2) for x in by_dist.rmse] == [4.35, 4.95, 6.30, 14.18] and int(by_dist.orders.iloc[3]) == 91
assert round(t_mae, 1) == 4.1 and round(t_rmse) == 6

report = f"""# Part B Stage 1: Delivery-time model

All numbers are printed by `PYTHONPATH=. python scripts/partB_eta_model.py`.

## 1. Problem and baseline

Predict `delivery_time_min` for an order at the moment it is placed. Error is measured with RMSE in minutes.
The baseline predicts the training average ({y.mean():.3f} min) for every order: **test RMSE {baseline_test_rmse:.4f}**.
The final model must reach {0.7 * baseline_test_rmse:.4f} or lower (a 30% cut).

## 2. Features without leaks

`build_features(df, freq_counts)` in `src/features.py` is the first pipeline step
(`FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`). It joins `restaurants.csv`
(cuisine, rating, average prep time, price tier) and adds: hour, day of week, `is_peak` (19 to 21 inclusive),
`hour_sin` / `hour_cos`, `rest_order_count`, two interactions (`distance_x_load`, `distance_x_rain`) and a binned
`distance_bin` (0-2, 2-5, 5-10, 10+ km).

`freq_counts` is counted once on the training split ({len(freq_counts)} restaurants). A restaurant not seen in
training gets 0.

{OWN_WORDS["B1"]}

A `ColumnTransformer` then imputes (median / most frequent), scales numbers and one-hot encodes categories with
`handle_unknown="ignore"`, fitted on training data only. Linear models use `drop="first"`; trees keep every category.

Linear design matrix: **{X_lin.shape[1]} columns, rank with intercept {rank}** (= columns + 1, so no dummy trap).

### Leakage register

| Column | Decision | Why |
|---|---|---|
| `order_id` | excluded | an identifier, carries no causal information |
| `customer_id` | excluded | an identifier; would let the model memorise customers |
| `restaurant_id` | excluded as raw input | used only to join restaurant attributes and frequency counts |
| `order_ts` | excluded as raw text | replaced by hour, peak flag, sine/cosine and day of week |
| `delivery_time_min` | excluded | the target |
| `cancelled` | excluded | an outcome recorded after the order |
| `refund_issued` | excluded | recorded after the outcome, so it leaks the answer |
| `is_value_outlier` | excluded | a data-quality flag, not something the app receives at order time |
| `prep_time_min` | **dropped** | known only after cooking (see below) |
| `rider_load` | **kept** | known when the order is placed (see below) |

* `prep_time_min` (removed): {OWN_WORDS["B2_prep"]}
* `rider_load` (kept): {OWN_WORDS["B2_rider"]}

Part E serves exactly these features.

## 3. Linear regression and KNN

KNN, shuffled 5-fold CV (seed 42), RMSE per k:

{md_table(knn_table)}

Best k = **{best_k}**.

Three largest linear-regression coefficients (numbers are scaled, so the coefficient is minutes per standard
deviation):

{md_table(top_coef)}

{chr(10).join("* " + explain_coef(r) for r in top_coef.itertuples())}

What these mean:

* heavy_rain, +14.03 min: {OWN_WORDS["B3_heavy"]}
* distance, +4.25 min per km: {OWN_WORDS["B3_distance"]}
* rain, +5.96 min: {OWN_WORDS["B3_rain"]}

Baseline categories for the dummies: {", ".join(f"`{k}` = {v}" for k, v in baselines.items())}.

## 4. Ridge, Lasso and ElasticNet

Penalty chosen by 5-fold CV over {len(alphas)} log-spaced alphas from {alphas[0]:g} to {alphas[-1]:g}
(ElasticNet also tries l1_ratio 0.2 / 0.5 / 0.8).

| Model | Best parameters | CV RMSE |
|---|---|---|
{chr(10).join(f"| {n} | {b} | {-g.best_score_:.4f} |" for n, (g, b) in penalised.items())}

Lasso set **{len(lasso_zero)}** coefficients to exactly zero: {", ".join(f"`{z}`" for z in lasso_zero) or "none"}.
{OWN_WORDS["B4"]}

## 5. Random forest and XGBoost

Validation split: `train_test_split(train, test_size=0.2, random_state=42)`, reused for every validation number.

* Random forest ({rf_params["n_estimators"]} trees, min_samples_leaf {rf_params["min_samples_leaf"]}): OOB R² =
  **{rf_oob:.4f}**, validation R² = **{rf_val_r2:.4f}**. {OWN_WORDS["B5a"]}
* XGBoost with early stopping (patience 50) on the validation split: **best iteration {best_iter}**. Cross-validation
  and the random search use a fixed number of trees, never early stopping.

| Rank | Impurity importance | Value | Permutation importance (validation) | Value |
|---|---|---|---|---|
{chr(10).join(f"| {i + 1} | `{a}` | {va:.4f} | `{b}` | {vb:.4f} |" for i, (a, va, b, vb) in enumerate(zip(imp_impurity.head(5).index, imp_impurity.head(5).values, imp_perm.head(5).index, imp_perm.head(5).values)))}

{OWN_WORDS["B5b"]}

## 6. Tuning and experiment log

Grid search: KNN (`n_neighbors`) and the Ridge / Lasso / ElasticNet penalties. Random search: XGBoost, 20
configurations (best CV RMSE {-rs.best_score_:.4f}). `data_version` is the SHA-256 of `data/train.csv`
(`{DATA_VERSION}`), identical in every row. `val_rmse` comes from fitting on the 80% part and scoring the 20%
part; for FINAL it was taken before refitting on all training data. Only the FINAL row has test numbers.

{md_table(log_show)}

**Chosen model: {best_run["model"]}** ({best_run["run_id"]}), the lowest mean CV RMSE. Test RMSE **{t_rmse:.4f}**,
MAE {t_mae:.4f}, R² {t_r2:.4f}: **{cut:.1%} below the baseline** (target ≥ 30%).

## 7. Errors on the test set

Residuals (actual − predicted): mean **{res.mean():.4f}** min, standard deviation **{res.std(ddof=1):.4f}** min.

By city:

{md_table(by_city)}

By distance (cut points 3 km and 7 km; missing distances kept separate):

{md_table(by_dist)}

{OWN_WORDS["B6"]}

## 8. Saved model

`models/eta_pipeline.joblib`: **{size:.3f} MB**, SHA-256 `{digest}`. It reloads and predicts five test rows
identically to the in-memory model: {", ".join(f"{v:.2f}" for v in five)} min.
Model files are pickles and can run code when loaded: a model file from an untrusted source must never be loaded.
"""
write_report("reports/partB_eta_model.md", report)
