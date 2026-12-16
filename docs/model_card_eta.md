# Model card: delivery-time estimate (ETA)

* **Model:** Lasso regression (alpha 0.01292) after `build_features`, median imputation,
  scaling and one-hot encoding. Version `eta-c1a03bc6`, file `models/eta_pipeline.joblib`
  (0.003 MB). Served at `POST /predict/eta`.
* **Intended use:** the minutes shown to a customer when they place an order, and planning rider capacity.
  Not for judging riders or restaurants, and not for orders outside the five cities.
* **Inputs:** restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used. `prep_time_min` is deliberately excluded (known only after cooking).

## Training data

`data/train.csv`: 9,568 cleaned orders from Jan-Apr 2026 in five cities (synthetic, generator seed 2026),
80/20 stratified split with seed 42. Data version (SHA-256 of train.csv) `6562cc15e32b27fb...`.
Features: 16 numeric and 5 categorical.

## Metrics (test set, 2,392 orders, used once)

| metric | value |
|---|---|
| RMSE (min) | 5.5792 |
| MAE (min) | 4.1476 |
| R2 | 0.8569 |
| Baseline RMSE (always the training mean) | 14.7496 |

By segment (mean error = predicted minus actual; negative means the ETA was too short):

| segment | orders | rmse | mean_error |
|---|---|---|---|
| city = Bengaluru | 518 | 5.2797 | -0.0112 |
| city = Delhi | 450 | 5.4759 | -0.1583 |
| city = Hyderabad | 426 | 5.4319 | 0.0508 |
| city = Mumbai | 525 | 5.4222 | -0.1864 |
| city = Pune | 473 | 6.2572 | 0.2908 |
| weather = clear | 1,670 | 5.6230 | 0.0009 |
| weather = heavy_rain | 184 | 5.0675 | 0.3833 |
| weather = missing | 46 | 6.4506 | -2.4652 |
| weather = rain | 492 | 5.5244 | 0.0520 |

## Limitations

* Pune has the highest error (RMSE 6.26). Orders with
  missing weather are under-estimated by 2.5
  min on average, but there are only 46 of them.
* A missing distance is filled with the training median, so those ETAs are much less accurate (Part B).
* Linear model: it cannot learn interactions we did not build by hand.
* Synthetic data; real traffic, festivals and new cities are not represented.

## Ethics

An ETA that is regularly too short in one area makes those customers wait longer than promised. Errors by city
are reviewed with each retrain. The model never sees customer identity.
