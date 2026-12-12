# Part C: Customer intelligence

All numbers are printed by `PYTHONPATH=. python scripts/partC_customer_intelligence.py`.

## 1. Customer segments

Standardised features: `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (1,800 customers).
K-Means for K = 2 to 7, 10 initialisations, seed 42. The Dunn index is computed from its definition on all
pairwise Euclidean distances: smallest distance between two points in different clusters ÷ largest distance
between two points in the same cluster (higher is better).

| K | wcss | dunn_index | min_between | max_within | wcss_drop_pct |
|---|---|---|---|---|---|
| 2.0000 | 3587.0425 | 0.1740 | 1.0276 | 5.9042 |  |
| 3.0000 | 900.6426 | 0.3342 | 1.0276 | 3.0750 | 74.8918 |
| 4.0000 | 811.7905 | 0.0108 | 0.0333 | 3.0750 | 9.8654 |
| 5.0000 | 741.7513 | 0.0138 | 0.0333 | 2.4213 | 8.6277 |
| 6.0000 | 702.1487 | 0.0282 | 0.0682 | 2.4213 | 5.3391 |
| 7.0000 | 667.2131 | 0.0282 | 0.0682 | 2.4213 | 4.9755 |

**K = 3.** WCSS falls by 74.9% going from 2 to 3 clusters but only
9.9% from 3 to 4, a clear elbow. K = 3 also has the highest Dunn index
(0.3342); from K = 4 the Dunn index collapses because a natural group is split and two
clusters end up touching.

## 2. Segment profiles

Unscaled averages per segment:

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | name | action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Late-night premium spenders | Extend late-night restaurant coverage and promote premium dishes after 10 pm instead of discounts. |
| 1 | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Occasional budget users | Win-back push with a low-cost combo and free delivery on the second order of the month. |
| 2 | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Frequent deal-seekers | Move them from one-off promo codes to a Gold subscription so loyalty no longer depends on discounts. |

### PCA on the four standardised features

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1.000000. **3 components** keep at least 95% of the variance.

Cluster centres in the first two components:

| segment | name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night premium spenders | 1.4340 | 2.2305 |
| 1 | Occasional budget users | -1.5106 | 0.0398 |
| 2 | Frequent deal-seekers | 1.2697 | -1.2700 |

Limitation: PCA only finds straight-line (linear) combinations and ranks them by variance, so a direction that
separates segments but has little variance can be pushed into a later component. With only four features, the
2-D picture also throws away 6.1% of the variance, so distances in it can mislead.

## 3. Anomaly detection

All 11,960 cleaned orders (train + test), missing numbers filled with the median.
120 of the 120 planted anomalies are present after cleaning.
`anomaly_truth.csv` was used only for scoring.

* z-score: |z| > 3 on order value (mean 1019.23, sd 2721.37).
* IQR rule: order value outside [-583.50, 2052.50].
* Isolation forest: contamination 0.01, seed 42, on items, order value, distance, prep time and rider load.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score > 3 (order value) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (order value) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest c=0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity of the isolation forest

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| Isolation forest c=0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation forest c=0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| Isolation forest c=0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Deploy the **isolation forest at contamination 0.01** (F1 0.975), with the z-score as a quick order-value check. Z-scores fail under strong skew, or when extreme values inflate the mean and spread. Both conditions exist here: order value has skewness 10.46 (Part A: 10.58 on train), and the planted baskets stretch the standard deviation to 2721, pushing the cut-off to INR 9,183. The z-score still scores F1 1.000 only because every planted basket is at least INR 14,000; a milder INR 5,000 fraud would slip through. The forest also uses items, distance, prep time and rider load, but its contamination must be tuned: 0.005 catches half, while 0.02 halves precision to 0.500.

## 5. Restaurant recommendations

`interactions.csv`: 19,694 ratings from 2,996 users on 80 restaurants, **sparsity
0.9178** (only 8.2% of user-restaurant pairs are rated).

Method (`src/recommender.py`): 20% of ratings held out at random (seed 42). From the rest, the user-restaurant
matrix is built and each user's average is subtracted. Restaurant-to-restaurant cosine similarity treats unrated
entries as 0. A prediction takes up to 10 of the user's rated restaurants with the highest positive similarity
(ties to the smaller ID): prediction = user average + Σ(similarity × centred rating) ÷ Σ|similarity|. With no such
neighbour it falls back to the user's average; with no training ratings, to the global average.

| Method | Test RMSE (3,939 held-out ratings) |
|---|---|
| Always the global average (2.9384) | 1.1751 |
| Item-based collaborative filtering | **1.0055** |

The item-based model is better. Why it works despite the sparsity: each user has only about
5.3 training ratings, far too few to learn a user's taste from scratch, but every restaurant
is rated by hundreds of users, so restaurant-to-restaurant similarities are estimated reliably and let a handful
of ratings say a lot. Fallbacks used: 10 held-out ratings came from users with no training ratings and
573 had no positively similar neighbour.

Top 5 unrated restaurants after refitting on all ratings (sorted by prediction rounded to 6 decimals, then ID):

| User | Restaurants (predicted rating) |
|---|---|
| 1 | 71 (2.4691), 58 (2.3439), 56 (2.2886), 46 (2.2824), 6 (2.2787) |
| 2 | 42 (4.7815), 68 (4.7236), 10 (4.6988), 8 (4.6801), 59 (4.6446) |
| 3 | 1 (4.0000), 11 (4.0000), 12 (4.0000), 13 (4.0000), 14 (4.0000) |

Why user 3 gets five predictions of exactly 4.0: they rated restaurant 2 as 2, restaurant 28 as 4, restaurant 39 as 2
(average 2.6667). For each of these five restaurants the only positively similar restaurant
the user rated is restaurant 28, so the prediction is 2.6667 +
(4 − 2.6667) = 4.0 exactly. Many restaurants tie at 4.0, and the rule
"then smaller ID" picks 1, 11, 12, 13, 14.
