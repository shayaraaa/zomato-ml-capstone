# Part A: Data audit

All numbers below are printed by `PYTHONPATH=. python scripts/partA_data_audit.py`.

## 1. Cleaning log

Missing cells count only `distance_km`, `prep_time_min`, `rider_load` and `weather`. Rows for steps 5 to 7 are
train + test together.

| After | Rows | Missing cells |
|---|---|---|
| Raw file | 12,400 | 1,245 |
| Step 1, duplicates | 12,000 | 1,200 |
| Step 2, text | 12,000 | 1,440 |
| Step 3, types | 12,000 | 1,440 |
| Step 4, impossible values | 11,960 | 1,437 |
| Step 5, split 80/20 (train + test) | 11,960 | 1,437 |
| Step 6, outlier flag (train 124, test 30 flagged, kept) | 11,960 | 1,437 |
| Step 7, imputation (train median / mode) | 11,960 | 0 |

Cleaned row count: **11,960**. All assert checks in `check_clean` pass: no duplicates, exactly five cities,
items at least 1, distance positive where present, every date parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59,
order value numeric.

## 2. Split, outlier flag and imputation

* Split 80/20, stratified on `cancelled`, seed 42: **9,568** train and **2,392** test rows.
  Cancellation rate is 0.0654 in train and 0.0656 in test.
* The split happened **before** any statistic was calculated. The IQR fences, medians and the weather mode were
  learned from the training set only, then applied unchanged to the test set. The test set was never used to learn
  a statistic.
* `is_value_outlier` uses training fences [-589.00, 2059.00] INR on `order_value_inr`. Flagged rows:
  **124** in train and **30** in test. They are kept, not removed.
* Fill values learned on train: `distance_km` = 3.56, `prep_time_min` = 18.20, `rider_load` = 2.00, `weather` = clear.
* `train.csv` / `test.csv` keep missing values; `train_imputed.csv` / `test_imputed.csv` have none (asserted).

## 3. Merge and summary tables (imputed training set)

Left joins to `restaurants.csv` and `customers.csv` with indicators `_merge_restaurant` and `_merge_customer`;
every one of the 9,568 rows matched both. The customer `city` column was dropped before the join so
there is a single `city` column.

### Delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1,372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Share of orders over 60 minutes, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

NumPy recomputation with `np.unique` + `np.bincount` (no row loops) matches pandas: largest difference
1.066e-13 for the 5 x 3 means and 0.000e+00 for the over-60 percentages (both below 1e-6).

## 4. Exploration

### Skewness before and after log1p

| column | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

### Three features most correlated with delivery time (Pearson)

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

### Data quality

| dimension | defect | rows_affected | fixed_by |
|---|---|---|---|
| Accuracy | Order value stored as text such as 'INR 1,240' | 1,200 | Step 3 (strip 'INR' and commas, convert to number) |
| Accuracy | Impossible values: 0 items or distance -1 km | 40 | Step 4 (rows removed) |
| Completeness | Missing distance / prep time / rider load | 1,165 | Step 7 (training median, after the split) |
| Completeness | Missing weather written as the text 'NA' | 240 | Step 2 (made a real NaN), Step 7 (training mode) |
| Consistency | City case, stray spaces and 'Bangalore' | 1,438 | Step 2 (trim, title case, Bangalore -> Bengaluru) |
| Consistency | Dates in dd/mm/YYYY HH:MM next to YYYY-mm-dd HH:MM | 2,400 | Step 3 (each format parsed with its own pattern) |
| Consistency | Exact duplicate rows | 400 | Step 1 (keep first) |
| Timeliness | Dates outside 2026-01-01 to 2026-04-30 | 0 | None found, 0 rows (assert check) |

## 5. Statistical tests (imputed training set, alpha = 0.05)

### 5.1 Clear vs rain delivery time

* H0: delivery time has the same distribution in clear and rain. H1: the distributions differ.
* Shapiro-Wilk on 500 random rows each: clear W = 0.9658, p = 2.175e-09;
  rain W = 0.9823, p = 9.232e-06.
  At least one sample is not normal (p < 0.05), so the non-parametric Mann-Whitney U test is used; it compares ranks and does not need normality.
* Mann-Whitney U: statistic = 8659702.00, p = 3.270e-65 → reject H0 at 0.05.
  Median clear = 49.70 min, rain = 55.50 min.
* Business decision: Rain orders are slower, so the app should add a rain buffer to promised times.
* Type I error here: concluding rain slows deliveries when it does not, so customers get needlessly padded ETAs.
  Type II error: missing a real rain slowdown, so rainy-day ETAs are too optimistic and customers are let down.

### 5.2 Five cities

* H0: delivery time has the same distribution in all five cities. H1: at least one city differs.
* Shapiro-Wilk p-values per city: Bengaluru 4.114e-09, Delhi 4.151e-08, Hyderabad 1.174e-05, Mumbai 2.112e-07, Pune 2.122e-10.
  Not all are normal, so Kruskal-Wallis is used instead of ANOVA.
* Kruskal-Wallis H: statistic = 2.994, p = 0.5589 → fail to reject H0.
  City medians (min): Bengaluru 52.40, Delhi 52.00, Hyderabad 51.50, Mumbai 51.90, Pune 52.50.
* Business decision: Cities do not differ significantly, so one company-wide ETA target and rider staffing rule is fine; city should not be expected to carry much signal on its own.

### 5.3 Payment mode vs cancellation

* H0: payment mode and cancellation are independent. H1: they are associated.
* Chi-square = 182.225, dof = 3, p = 2.917e-39 → reject H0.

Observed:

| payment_mode | not_cancelled | cancelled |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected under independence:

| payment_mode | not_cancelled | cancelled |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

Cancellation rate by payment mode: card 0.0496, cod 0.1356, upi 0.0500, wallet 0.0417.

* Business decision: Payment mode is associated with cancellation, so the cancellation model should use it and COD orders deserve closer watching.
* Association is not cause: COD customers may differ in other ways (order size, distance, time of day), so the
  link could come from those factors. Only a controlled experiment could show that payment mode itself causes
  cancellations.

### 5.4 Average delivery time

* Mean = 53.917 min, s = 14.557, n = 9,568. 95% CI = mean ± 1.96 × s / √n = **[53.625, 54.208]** min.
* Meaning: if we repeated this sampling many times, about 95% of intervals built this way would contain the true
  average delivery time. It is a range for the average, not a range for individual orders.
