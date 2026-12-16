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

**K = 3.** Two checks both point to three groups. The first is WCSS, the total distance of points from their cluster centre. It drops by 74.9% when we go from 2 clusters to 3, but by only 9.9% when we go from 3 to 4. So the third cluster captures real structure, while a fourth adds very little. This bend is the "elbow". The second check is the Dunn index, which rewards clusters that are tight inside and far apart from each other. It is highest at K = 3, at 0.3342. From K = 4 onward it falls, because the algorithm starts splitting a genuine group in two, and those two halves sit right next to each other.

## 2. Segment profiles

Unscaled averages per segment:

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | name | action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Late-night big spenders | More late-night restaurants and premium dishes after 10 pm; choice, not discounts. |
| 1 | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Occasional budget users | Win-back offer with an affordable combo, plus free delivery on the second order of the month. |
| 2 | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Frequent deal-seekers | Move them from one-time promo codes to a Gold subscription. |

* Segment 0, "Late-night big spenders" (338 users): These users order about 5.08 times a month, spend the most per order (₹647), and place 40% of their orders late at night. They barely use promos (0.15). Action: Add more restaurants that stay open late, and after 10 pm feature premium dishes. They respond to choice, not discounts.
* Segment 1, "Occasional budget users" (842 users): This is the largest group. They order only about 3.06 times a month, with the smallest baskets (₹281), and rarely use promos or order late. Action: Send a win-back offer with an affordable combo, plus free delivery on their second order of the month to build a habit.
* Segment 2, "Frequent deal-seekers" (620 users): These are the most active users at 9.01 orders a month, with mid-sized baskets (₹421). Nearly half their orders (0.45) use a promo. Action: Move them from one-time promo codes to a Gold subscription. They stay loyal through the membership, and the company doesn't have to keep paying for discounts.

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
| 0 | Late-night big spenders | 1.4340 | 2.2305 |
| 1 | Occasional budget users | -1.5106 | 0.0398 |
| 2 | Frequent deal-seekers | 1.2697 | -1.2700 |

Limitation: PCA can only build straight-line mixes of the original features and keeps the ones with the most spread, so a direction that actually separates the segments but has little spread may end up in a later component that the plot never shows. Here PC1 and PC2 together hold 93.9% of the variance, which means the 2-D picture leaves out 6.1% (three components are needed to reach 95%), so gaps and overlaps between points in the plot should not be read too literally.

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

Deploy the isolation forest at contamination 0.01 (F1 0.975), and keep the z-score as a quick order- value check. A z-score breaks down when data is heavily skewed, or when extreme values drag the mean and standard deviation upward. Both happen here: order value has skewness 10.46 (Part A train: 10.58), and the planted baskets push the SD to 2721, raising the cut-off to INR 9,183. Its perfect F1 of 1.000 holds only because every planted basket is INR 14,000 or more; a smaller INR 5,000 fraud would go unnoticed. The forest also checks items, distance, prep time and rider load, but contamination needs tuning: 0.005 catches only half, and 0.02 drops precision to 0.500.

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

The item-based model is better. The rating matrix is very sparse. Its sparsity is 0.9178, which means only 8.2% of user-restaurant pairs have a rating. A typical user has only about 5.3 ratings in the training data, which is not enough to learn their taste directly. Restaurants are different: each one has been rated by hundreds of users. So the model can measure reliably which restaurants get rated in similar ways. It then uses those strong restaurant-to-restaurant links to stretch a user's few ratings much further. Because of this, it predicts better than simply giving every user the overall average: its RMSE is 1.0055, against 1.1751 for the global average.

Fallbacks used: 10 held-out ratings came from users with no training ratings and
573 had no positively similar neighbour.

Top 5 unrated restaurants after refitting on all ratings (sorted by prediction rounded to 6 decimals, then ID):

| User | Restaurants (predicted rating) |
|---|---|
| 1 | 71 (2.4691), 58 (2.3439), 56 (2.2886), 46 (2.2824), 6 (2.2787) |
| 2 | 42 (4.7815), 68 (4.7236), 10 (4.6988), 8 (4.6801), 59 (4.6446) |
| 3 | 1 (4.0000), 11 (4.0000), 12 (4.0000), 13 (4.0000), 14 (4.0000) |

Why user 3 gets five predictions of exactly 4.0: User 3 has rated only three restaurants: restaurant 2 got a 2, restaurant 28 got a 4, and restaurant 39 got a 2. That makes their average rating 2.6667. The model starts from this average and adjusts it using restaurants the user has already rated that are similar to the one being predicted. For all five recommended restaurants, the only rated restaurant with a positive similarity was number 28. So each prediction takes the user's average and adds the amount by which they liked restaurant 28 more than usual: 2.6667 + (4 − 2.6667) = 4.0. That's why all five come out at exactly 4.0. Many restaurants tied at 4.0, so the rule of picking the smaller ID first selected restaurants 1, 11, 12, 13 and 14.
