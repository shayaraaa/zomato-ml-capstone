# Part B Stage 2: Cancellation risk

All numbers are printed by `PYTHONPATH=. python scripts/partB_cancel_model.py`. Preprocessing reuses Stage 1:
`build_features` first, then the same impute / scale / one-hot `ColumnTransformer`.

## 9. Imbalance

Positive class: `cancelled = 1` (the order is cancelled).

| Set | Not cancelled (0) | Cancelled (1) | Positive rate |
|---|---|---|---|
| Train | 8,942 | 626 | 0.0654 |
| Test | 2,235 | 157 | 0.0656 |

Always predicting "not cancelled" scores **93.44% accuracy** on test while catching no cancellations.
The no-skill PR-AUC equals the positive rate, **0.0656**.

Only about 6.5% of orders get cancelled. A model that simply says "not cancelled" for every order still scores 93.44% accuracy while catching zero cancellations. Accuracy mostly rewards being right on the large group of normal orders. ROC-AUC can also look better than it should, because its false- positive rate divides by that huge pool of non-cancelled orders, which makes a lot of false alarms look small. PR-AUC only looks at the rare cancellations: how many the model finds and how often its flags are correct. That's where the money is lost. A no-skill model scores just 0.0656 on PR-AUC, so it gives an honest baseline.

## 10. Leakage demonstration

A logistic regression given `refund_issued` and `delivery_time_min` reaches a test **ROC-AUC of 0.9978**.
A score of 0.9978 means the model was almost never wrong, and that doesn't happen when predicting real human behaviour. The cause was two columns that only exist after the outcome. A refund is issued because an order was cancelled, so the refund column basically gives the answer away. Delivery time is only filled in once an order is delivered, which also hints at whether it was cancelled. Neither column is available at the moment we need to predict, when the order is placed. So both were removed.

Updated leakage register (Stage 1 register still applies):

| Column | Decision | Why |
|---|---|---|
| `refund_issued` | excluded | recorded after the cancellation; near-perfect proxy for the target |
| `delivery_time_min` | excluded | only known after delivery; it is Stage 1's target |
| `cancelled` | excluded | the target |
| `prep_time_min` | dropped | the actual kitchen time is not known at order time (same as Stage 1) |
| `rider_load` | kept | known to dispatch when the order is placed (same as Stage 1) |

## 11. Logistic regression at threshold 0.5 (test set)

| model | TN | FP | FN | TP | precision | recall | f1 |
|---|---|---|---|---|---|---|---|
| default | 2,228 | 7 | 144 | 13 | 0.6500 | 0.0828 | 0.1469 |
| class_weight=balanced | 1,651 | 584 | 43 | 114 | 0.1633 | 0.7261 | 0.2667 |

Precision, recall and F1 were recomputed by hand from TP / FP / FN and asserted equal to scikit-learn.
Five test orders, probability beside the 0.5 decision:

| order_id | actual | p_default | pred_default | p_weighted | pred_weighted |
|---|---|---|---|---|---|
| 100376.0000 | 0.0000 | 0.0189 | 0.0000 | 0.1912 | 0.0000 |
| 105045.0000 | 0.0000 | 0.2160 | 0.0000 | 0.7618 | 1.0000 |
| 105272.0000 | 0.0000 | 0.0118 | 0.0000 | 0.1383 | 0.0000 |
| 104708.0000 | 0.0000 | 0.0074 | 0.0000 | 0.1032 | 0.0000 |
| 101619.0000 | 1.0000 | 0.5574 | 1.0000 | 0.9456 | 1.0000 |

Class weights tell the model that missing a cancellation costs more than raising a false alarm. During training, the model then pushes its predicted cancel probabilities higher. At the same 0.5 cutoff, it flags many more orders. It caught 114 cancellations (recall 0.73) instead of 13 (recall 0.08). The cost is that most of its flags are now wrong: precision falls from 0.65 to 0.16. Which version is better depends on whether a missed cancellation or an unnecessary check costs the business more.

## 12. Five approaches (same stratified 5-fold split, shuffled, seed 42)

| approach | precision | recall | f1 | pr_auc | pr_auc_std | roc_auc |
|---|---|---|---|---|---|---|
| (a) logistic default | 0.5067 | 0.0511 | 0.0924 | 0.2625 | 0.0331 | 0.7793 |
| (e) XGBoost scale_pos_weight | 0.1711 | 0.5975 | 0.2659 | 0.2607 | 0.0308 | 0.7709 |
| (b) logistic class weights | 0.1541 | 0.6838 | 0.2515 | 0.2518 | 0.0291 | 0.7769 |
| (c) logistic + SMOTE | 0.1525 | 0.6854 | 0.2495 | 0.2497 | 0.0268 | 0.7739 |
| (d) random forest class weights | 0.2920 | 0.3372 | 0.3121 | 0.2421 | 0.0294 | 0.7667 |

Best by mean PR-AUC: **(a) logistic default**. The best approach, the default logistic model, scored a PR-AUC of 0.2625 ± 0.033. Second place was only 0.0018 behind it. That gap is much smaller than the normal variation of 0.033 between cross- validation folds. A different random split could easily put the second model on top. So we treat the top two as a tie and don't call one clearly better. In that case, the simpler model is the sensible pick.
SMOTE is inside an `imblearn` pipeline, so synthetic rows are created only from the training folds.

## 13. Decision tree

| tree | depth | leaves | train_pr_auc | test_pr_auc | gap |
|---|---|---|---|---|---|
| unlimited | 26 | 763 | 1.0000 | 0.0984 | 0.9016 |
| pruned {'max_depth': 4, 'min_samples_leaf': 20} | 4 | 16 | 0.2448 | 0.2261 | 0.0186 |

A tree with no depth limit keeps splitting until it fits every training row perfectly. That's why it scores 1.000 on training data. It's learning noise rather than real patterns, so on new data it falls to 0.098. Pruning limits how deep the tree can grow and how small its leaves can be. This makes it keep only the patterns that hold up in general. The gap between train and test shrinks from 0.902 to 0.019, and the test score improves as well.

Root Gini by hand: 1 − (626/9568)² − (8942/9568)² = **0.122291609574**; tree root impurity
0.122291609574 (difference below 1e-9).

Pruned rules (depth ≤ 4). Numeric thresholds are in standardised units (z-scores) because the tree sees the
scaled matrix; one-hot columns split at 0.5 (absent / present). Many leaves predict class 0 on both sides
because cancellations are rare: the splits still separate higher- from lower-risk groups even when neither
side passes 50%.

```
|--- distance_x_load <= 1.072
|   |--- payment_mode_cod <= 0.500
|   |   |--- order_value_inr <= 0.029
|   |   |   |--- weather_heavy_rain <= 0.500
|   |   |   |   |--- class: 0
|   |   |   |--- weather_heavy_rain >  0.500
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.029
|   |   |   |--- weather_heavy_rain <= 0.500
|   |   |   |   |--- class: 0
|   |   |   |--- weather_heavy_rain >  0.500
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.500
|   |   |--- order_value_inr <= -0.064
|   |   |   |--- rider_load <= 1.784
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.784
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.064
|   |   |   |--- rider_load <= 1.073
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.073
|   |   |   |   |--- class: 0
|--- distance_x_load >  1.072
|   |--- payment_mode_cod <= 0.500
|   |   |--- distance_x_load <= 2.120
|   |   |   |--- order_value_inr <= 0.130
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.130
|   |   |   |   |--- class: 0
|   |   |--- distance_x_load >  2.120
|   |   |   |--- order_value_inr <= -0.053
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.053
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.500
|   |   |--- city_Mumbai <= 0.500
|   |   |   |--- cuisine_North Indian <= 0.500
|   |   |   |   |--- class: 0
|   |   |   |--- cuisine_North Indian >  0.500
|   |   |   |   |--- class: 1
|   |   |--- city_Mumbai >  0.500
|   |   |   |--- order_value_inr <= -0.083
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.083
|   |   |   |   |--- class: 1
```

## 14. Threshold chosen by cost

Missing a cancellation costs INR 120; a false alarm costs INR 15. Cost per 1,000 orders =
(120 × missed + 15 × false alarms) ÷ orders × 1,000. Thresholds 0.05 to 0.95 (step 0.01) were scored on
**out-of-fold training predictions** of (a) logistic default; the cheapest is **0.11**
(OOF cost 5668.90), saved to `models/cancel_threshold.json`. The full sweep is in
`experiments/cancel_threshold_sweep.csv`.

Test set (final model refit on all training data; test PR-AUC 0.3306, ROC-AUC 0.8045):

| threshold | cost_per_1000 | recall | precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| cost-optimal 0.11 | 5443.1438 | 0.5478 | 0.2228 | 1,935 | 300 | 71 | 86 |
| default 0.50 | 7267.9766 | 0.0828 | 0.6500 | 2,228 | 7 | 144 | 13 |

## 15. SHAP explanation

The best model is (a) logistic default; an XGBoost model was fitted on the same features for SHAP. SHAP values are in log-odds; base value **0.0629**. Base + all SHAP values equals the XGBoost
margin for every test order (largest difference 3.1e-06, asserted below 1e-4).

Top five features by mean |SHAP|:

| feature | mean_abs_shap |
|---|---|
| order_value_inr | 0.4551 |
| distance_x_load | 0.4512 |
| payment_mode_cod | 0.4173 |
| promo_used | 0.2492 |
| distance_km | 0.2349 |

**highest risk** (order 106784, probability 0.9551, margin 3.0572): base 0.0629 + `distance_x_load` +0.8717, `payment_mode_cod` +0.6182, `distance_km` +0.5546 (top three).

> Order 106784 (Mumbai, 10.77 km, cod, weather nan, rider load 4.0) has a 96% cancellation risk: distance x load raises it; payment mode cod raises it; distance km raises it.

**near median** (order 103568, probability 0.2563, margin -1.0653): base 0.0629 + `payment_mode_cod` -0.3864, `distance_x_load` -0.3105, `distance_km` -0.1656 (top three).

> Order 103568 (Delhi, 3.3 km, card, weather clear, rider load 2.0) has a 26% cancellation risk: payment mode cod lowers it; distance x load lowers it; distance km lowers it.

**lowest risk** (order 100533, probability 0.0135, margin -4.2882): base 0.0629 + `order_value_inr` -1.6910, `distance_x_load` -0.8139, `rating` -0.7521 (top three).

> Order 100533 (Bengaluru, 1.93 km, card, weather clear, rider load 0.0) has a 1% cancellation risk: order value inr lowers it; distance x load lowers it; rating lowers it.


## 16. Saved model

`models/cancel_pipeline.joblib` (0.003 MB, SHA-256 `6f6a2fb3bd7d10f915240029775025340765e185ba2a74fc6077eb0a7a40ef85`) holds the whole pipeline with
`build_features` as its first step. Only load model files from a trusted source.
