# Model card: cancellation risk

* **Model:** logistic regression after `build_features`, imputation, scaling and one-hot encoding; flag when the
  probability is at least 0.11 (chosen on out-of-fold training costs: missed cancellation INR 120,
  false alarm INR 15). Version `cancel-6f6a2fb3`, file `models/cancel_pipeline.joblib`
  (0.003 MB). Served at `POST /predict/cancel-risk`.
* **Intended use:** decide which orders get a confirmation message or a call from support before the order is
  dispatched. Not for refusing service, blocking payment methods or rating customers.
* **Inputs:** the same request fields as the ETA model.

## Training data

`data/train.csv`: 9,568 orders, 626 cancelled (6.54%).

## Metrics (test set, 2,392 orders, 157 cancellations)

| metric | value |
|---|---|
| PR-AUC | 0.3306 (no-skill 0.0656) |
| ROC-AUC | 0.8045 |
| Precision at 0.11 | 0.2228 |
| Recall at 0.11 | 0.5478 |
| Share flagged | 0.1614 |

By segment:

| segment | orders | cancellations | pr_auc | positive_rate |
|---|---|---|---|---|
| city = Bengaluru | 518 | 33 | 0.2177 | 0.0637 |
| city = Delhi | 450 | 25 | 0.3452 | 0.0556 |
| city = Hyderabad | 426 | 29 | 0.4599 | 0.0681 |
| city = Mumbai | 525 | 29 | 0.2963 | 0.0552 |
| city = Pune | 473 | 41 | 0.4330 | 0.0867 |
| payment_mode = card | 466 | 23 | 0.1944 | 0.0494 |
| payment_mode = cod | 482 | 63 | 0.4849 | 0.1307 |
| payment_mode = upi | 1,227 | 62 | 0.2662 | 0.0505 |
| payment_mode = wallet | 217 | 9 | 0.1566 | 0.0415 |

Fairness by city at the threshold (more in the Part E report):

| city | orders | actual_cancellations | selection_rate | tpr | fpr | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1622 | 0.4848 | 0.1402 | 0.1905 |
| Delhi | 450 | 25 | 0.1356 | 0.4800 | 0.1153 | 0.1967 |
| Hyderabad | 426 | 29 | 0.1526 | 0.6552 | 0.1159 | 0.2923 |
| Mumbai | 525 | 29 | 0.2019 | 0.6207 | 0.1774 | 0.1698 |
| Pune | 473 | 41 | 0.1480 | 0.5122 | 0.1134 | 0.3000 |

## Limitations

* Weak signal: most flagged orders are not cancelled (precision 0.22).
* Each city has only 25-41 test cancellations, so per-city numbers move a lot with a few orders.
* Payment mode is a strong input; COD customers are flagged more often.

## Ethics

A flag must only lead to a helpful action (a message or a call), never to a penalty, because the model is wrong
more often than right on flagged orders and the flags fall unevenly across cities (selection ratio
0.67).
