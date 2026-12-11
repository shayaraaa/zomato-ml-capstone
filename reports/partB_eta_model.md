# Part B Stage 1: Delivery-time model

All numbers are printed by `PYTHONPATH=. python scripts/partB_eta_model.py`.

## 1. Problem and baseline

Predict `delivery_time_min` for an order at the moment it is placed. Error is measured with RMSE in minutes.
The baseline predicts the training average (53.917 min) for every order: **test RMSE 14.7496**.
The final model must reach 10.3247 or lower (a 30% cut).

## 2. Features without leaks

`build_features(df, freq_counts)` in `src/features.py` is the first pipeline step
(`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`). It joins `restaurants.csv`
(cuisine, rating, average prep time, price tier) and adds: hour, day of week, `is_peak` (19 to 21 inclusive),
`hour_sin` / `hour_cos`, `rest_order_count`, two interactions (`distance_x_load`, `distance_x_rain`) and a binned
`distance_bin` (0-2, 2-5, 5-10, 10+ km).

`freq_counts` is counted once on the training split (240 restaurants). A restaurant not seen in
training gets 0. This is acceptable because it only counts orders; it never looks at delivery time or
cancellation, so no target information leaks in.

A `ColumnTransformer` then imputes (median / most frequent), scales numbers and one-hot encodes categories with
`handle_unknown="ignore"`, fitted on training data only. Linear models use `drop="first"`; trees keep every category.

Linear design matrix: **33 columns, rank with intercept 34** (= columns + 1, so no dummy trap).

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
| `prep_time_min` | **dropped** | the actual kitchen time is known only when the food is ready, after the ETA is promised; the restaurant's `avg_prep_min` stands in for it |
| `rider_load` | **kept** | the dispatch system knows how many orders the rider holds when the order is placed |

Part E serves exactly these features.

## 3. Linear regression and KNN

KNN, shuffled 5-fold CV (seed 42), RMSE per k:

| k | cv_rmse | cv_rmse_std |
|---|---|---|
| 3.0000 | 8.1719 | 0.2022 |
| 5.0000 | 7.7254 | 0.2312 |
| 7.0000 | 7.5617 | 0.2339 |
| 9.0000 | 7.4773 | 0.2551 |
| 11.0000 | 7.4648 | 0.2586 |
| 13.0000 | 7.4545 | 0.2498 |
| 15.0000 | 7.4555 | 0.2446 |
| 17.0000 | 7.4628 | 0.2343 |
| 19.0000 | 7.4704 | 0.2331 |
| 21.0000 | 7.4867 | 0.2393 |
| 23.0000 | 7.5118 | 0.2433 |
| 25.0000 | 7.5295 | 0.2558 |
| 27.0000 | 7.5476 | 0.2450 |
| 29.0000 | 7.5682 | 0.2428 |
| 31.0000 | 7.5887 | 0.2488 |

Best k = **13**.

Three largest linear-regression coefficients (numbers are scaled, so the coefficient is minutes per standard
deviation):

| feature | coef_min | per_unit_min |
|---|---|---|
| cat__weather_heavy_rain | 14.0265 | 14.0265 |
| num__distance_km | 11.5267 | 4.2512 |
| cat__weather_rain | 5.9577 | 5.9577 |

* `cat__weather_heavy_rain`: +14.03 min for `weather` = heavy_rain compared with the baseline category `clear`, holding the rest fixed.
* `num__distance_km`: +11.53 min per one standard deviation of `distance_km` (+4.251 min per unit), holding the rest fixed.
* `cat__weather_rain`: +5.96 min for `weather` = rain compared with the baseline category `clear`, holding the rest fixed.

Baseline categories for the dummies: `city` = Bengaluru, `weather` = clear, `payment_mode` = card, `cuisine` = Biryani, `distance_bin` = 0-2km.

## 4. Ridge, Lasso and ElasticNet

Penalty chosen by 5-fold CV over 10 log-spaced alphas from 0.001 to 100
(ElasticNet also tries l1_ratio 0.2 / 0.5 / 0.8).

| Model | Best parameters | CV RMSE |
|---|---|---|
| ridge | {'alpha': 0.5994842503189409} | 5.4169 |
| lasso | {'alpha': 0.01291549665014884} | 5.4136 |
| elasticnet | {'alpha': 0.003593813663804626, 'l1_ratio': 0.8} | 5.4155 |

Lasso set **12** coefficients to exactly zero: `num__items`, `num__hour`, `num__hour_sin`, `num__rating`, `num__rest_order_count`, `cat__city_Delhi`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_North Indian`, `cat__cuisine_Pizza`.
Ridge cannot do this: its squared (L2) penalty shrinks every coefficient smoothly towards zero but its gradient
vanishes at zero, so a coefficient never lands exactly on it. Lasso's absolute-value (L1) penalty has a corner at
zero, so small coefficients are pushed all the way there.

## 5. Random forest and XGBoost

Validation split: `train_test_split(train, test_size=0.2, random_state=42)`, reused for every validation number.

* Random forest (200 trees, min_samples_leaf 5): OOB R² =
  **0.8408**, validation R² = **0.8394**. They agree closely, so OOB is a fair stand-in for a
  held-out score.
* XGBoost with early stopping (patience 50) on the validation split: **best iteration 177**. Cross-validation
  and the random search use a fixed number of trees, never early stopping.

| Rank | Impurity importance | Value | Permutation importance (validation) | Value |
|---|---|---|---|---|
| 1 | `num__distance_km` | 0.4142 | `num__distance_km` | 0.5204 |
| 2 | `num__avg_prep_min` | 0.1215 | `num__avg_prep_min` | 0.1916 |
| 3 | `num__distance_x_load` | 0.1191 | `num__distance_x_load` | 0.0651 |
| 4 | `cat__distance_bin_5-10km` | 0.0564 | `num__distance_x_rain` | 0.0460 |
| 5 | `num__distance_x_rain` | 0.0553 | `cat__weather_clear` | 0.0277 |

They can differ because impurity importance is measured on training data and favours continuous features with
many split points, while permutation importance measures how much validation error actually rises when a feature
is shuffled.

## 6. Tuning and experiment log

Grid search: KNN (`n_neighbors`) and the Ridge / Lasso / ElasticNet penalties. Random search: XGBoost, 20
configurations (best CV RMSE 5.5371). `data_version` is the SHA-256 of `data/train.csv`
(`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`), identical in every row. `val_rmse` comes from fitting on the 80% part and scoring the 20%
part; for FINAL it was taken before refitting on all training data. Only the FINAL row has test numbers.

| run_id | model | data_version | params_json | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| R01 | baseline_mean | 6562cc15e32b... | {"strategy": "mean"} | 14.5551 | 0.2913 | 14.3093 |  |  |  | predicts the training average |
| R02 | linear_regression | 6562cc15e32b... | {} | 5.4169 | 0.1689 | 5.4127 |  |  |  | OLS, drop='first' dummies |
| R03 | knn | 6562cc15e32b... | {"n_neighbors": 13} | 7.4545 | 0.2498 | 7.3617 |  |  |  | grid search over odd k 3..31 |
| R04 | knn | 6562cc15e32b... | {"n_neighbors": 3} | 8.1719 | 0.2022 | 8.0620 |  |  |  | smallest k, for contrast |
| R05 | ridge | 6562cc15e32b... | {"alpha": 0.5994842503189409} | 5.4169 | 0.1689 | 5.4123 |  |  |  | alpha from 10 log-spaced values |
| R06 | lasso | 6562cc15e32b... | {"alpha": 0.01291549665014884} | 5.4136 | 0.1688 | 5.4061 |  |  |  | alpha from 10 log-spaced values |
| R07 | elasticnet | 6562cc15e32b... | {"alpha": 0.003593813663804626, "l1_ratio": 0.8} | 5.4155 | 0.1687 | 5.4076 |  |  |  | alpha x l1_ratio grid |
| R08 | random_forest | 6562cc15e32b... | {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5, "random_state": 42, "n_jobs": -1} | 5.7860 | 0.1603 | 5.7335 |  |  |  | OOB vs validation R2 compared |
| R09 | xgboost_default | 6562cc15e32b... | {"defaults": true} | 6.0180 | 0.1185 | 6.0475 |  |  |  | library defaults |
| R10 | xgboost_early_stopped | 6562cc15e32b... | {"learning_rate": 0.05, "max_depth": 4, "subsample": 0.9, "colsample_bytree": 0.9, "random_state": 42, "n_jobs": -1, "n_estimators": 178} | 5.5600 | 0.1599 | 5.5227 |  |  |  | n_estimators fixed at best_iteration+1=178; no early stopping inside CV |
| R11 | xgboost_random_search | 6562cc15e32b... | {"colsample_bytree": 0.843018, "learning_rate": 0.016667, "max_depth": 3, "min_child_weight": 4, "n_estimators": 750, "reg_lambda": 8.53619, "subsample": 0.923359} | 5.5371 | 0.1707 | 5.5140 |  |  |  | best of 20 random configurations |
| R12 | random_forest_deep | 6562cc15e32b... | {"n_estimators": 200, "min_samples_leaf": 1, "max_features": 0.5} | 5.8088 | 0.1610 | 5.7240 |  |  |  | fully grown trees, for contrast |
| FINAL | lasso | 6562cc15e32b... | {"alpha": 0.01291549665014884} | 5.4136 | 0.1688 | 5.4061 | 5.5792 | 4.1476 | 0.8569 | R06 refit on all training data; test used once |

**Chosen model: lasso** (R06), the lowest mean CV RMSE. Test RMSE **5.5792**,
MAE 4.1476, R² 0.8569: **62.2% below the baseline** (target ≥ 30%).

## 7. Errors on the test set

Residuals (actual − predicted): mean **0.0066** min, standard deviation **5.5804** min.

By city:

| city | orders | rmse | residual_sd |
|---|---|---|---|
| Bengaluru | 518 | 5.2797 | 5.2848 |
| Delhi | 450 | 5.4759 | 5.4797 |
| Hyderabad | 426 | 5.4319 | 5.4381 |
| Mumbai | 525 | 5.4222 | 5.4242 |
| Pune | 473 | 6.2572 | 6.2571 |

By distance (cut points 3 km and 7 km; missing distances kept separate):

| distance_band | orders | rmse | residual_sd |
|---|---|---|---|
| short (<3 km) | 943 | 4.3474 | 4.3495 |
| medium (3-7 km) | 1,027 | 4.9533 | 4.9495 |
| long (>=7 km) | 331 | 6.3028 | 6.3073 |
| missing distance | 91 | 14.1758 | 14.1703 |

Errors grow with distance: RMSE goes from
4.35 min for short trips to 6.30 min for long ones. The estimate should
therefore be shown as a range whose width grows with distance (for example ± one RMSE of that distance band) rather
than a single minute.

In plain terms: a typical prediction is off by about 4.1 minutes, and most orders land within about
6 minutes of the estimate. The model cannot see kitchen delays or traffic that happen after the order
is placed, so unusual days will be worse. The least reliable segment is **missing distance**
(RMSE 14.18 min, 91 orders).

## 8. Saved model

`models/eta_pipeline.joblib`: **0.003 MB**, SHA-256 `c1a03bc68a756a291b6262d12a0750834797ad904910f8fd274e54b2c2f1408d`. It reloads and predicts five test rows
identically to the in-memory model: 50.04, 58.80, 57.55, 37.43, 58.18 min.
Model files are pickles and can run code when loaded: a model file from an untrusted source must never be loaded.
