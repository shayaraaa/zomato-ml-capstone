"""Part C: customer segments, anomaly detection and restaurant recommendations.

Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
Writes reports/partC_customer_intelligence.md and prints every number it quotes.
anomaly_truth.csv is used only to score the anomaly methods, never to fit them.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.cleaning import iqr_fences
from src.recommender import ItemBasedCF
from src.reporting import md_table, rmse, write_report
from src.segments import dunn_index, score_flags

SEED = 42
SEG_FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

# ================================================================ 1. segments
customers = pd.read_csv("data/customers.csv")
scaler = StandardScaler().fit(customers[SEG_FEATURES])
X = scaler.transform(customers[SEG_FEATURES])
k_rows, fits = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    dunn, dmin, dmax = dunn_index(X, km.labels_)
    fits[k] = km
    k_rows.append({"K": k, "wcss": km.inertia_, "dunn_index": dunn, "min_between": dmin, "max_within": dmax})
    print(f"K={k} WCSS={km.inertia_:.2f} Dunn={dunn:.4f} (min between {dmin:.4f} / max within {dmax:.4f})")
k_df = pd.DataFrame(k_rows)
k_df["wcss_drop_pct"] = (-k_df.wcss.pct_change() * 100)
best_k = int(k_df.loc[k_df.dunn_index.idxmax(), "K"])
km = fits[best_k]
customers["segment"] = km.labels_
print(f"Chosen K = {best_k}")

# ================================================================ 2. describe segments + PCA
profile = customers.groupby("segment").agg(size=("customer_id", "size"),
                                           **{f: (f, "mean") for f in SEG_FEATURES}).reset_index()
centres_z = pd.DataFrame(km.cluster_centers_, columns=SEG_FEATURES)


def name_and_action(z):
    """Name a segment from its standardised centre (which feature sits furthest above average)."""
    if (z <= 0).all() or z.max() < 0.3:
        return ("Occasional budget users",
                "Win-back offer with an affordable combo, plus free delivery on the second order of the month.")
    top = z.idxmax()
    if top in ("late_night_share", "avg_order_value_inr"):
        return ("Late-night big spenders",
                "More late-night restaurants and premium dishes after 10 pm; choice, not discounts.")
    return ("Frequent deal-seekers",
            "Move them from one-time promo codes to a Gold subscription.")


names = [name_and_action(centres_z.loc[s]) for s in profile.segment]
profile["name"] = [n for n, _ in names]
profile["action"] = [a for _, a in names]
print(profile.round(3).to_string(index=False))

pca = PCA(random_state=SEED).fit(X)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-9
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
centres_2d = pca.transform(km.cluster_centers_)[:, :2]
pca_df = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained_variance_ratio": evr,
                       "cumulative": np.cumsum(evr)})
centre_df = pd.DataFrame({"segment": range(best_k), "name": profile["name"], "PC1": centres_2d[:, 0],
                          "PC2": centres_2d[:, 1]})
print("PCA explained variance:", np.round(evr, 4).tolist(), "sum =", round(float(evr.sum()), 6),
      f"| components for 95% = {n95}")
print(centre_df.round(4).to_string(index=False))

# ================================================================ 3. anomalies on all cleaned orders
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth = orders["order_id"].isin(truth_ids).to_numpy()
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
filled = orders[num_cols].fillna(orders[num_cols].median())
print(f"Orders scored: {len(orders):,}; planted anomalies still present after cleaning: {truth.sum()} of {len(truth_ids)}")

value = filled["order_value_inr"]
z = (value - value.mean()) / value.std(ddof=0)
lo, hi = iqr_fences(value)
methods = {
    "z-score > 3 (order value)": (z.abs() > 3).to_numpy(),
    "IQR rule (order value)": ((value < lo) | (value > hi)).to_numpy(),
}
for c in [0.005, 0.01, 0.02]:
    iso = IsolationForest(contamination=c, random_state=SEED).fit(filled)
    methods[f"Isolation forest c={c}"] = iso.predict(filled) == -1
anom_rows = [{"method": m, **score_flags(f, truth)} for m, f in methods.items()]
anom_df = pd.DataFrame(anom_rows)
main_df = anom_df[~anom_df.method.str.contains("c=0.005|c=0.02")].reset_index(drop=True)
sens_df = anom_df[anom_df.method.str.startswith("Isolation")].reset_index(drop=True)
value_skew = float(stats.skew(value))
print(f"z-score: mean {value.mean():.2f}, sd {value.std(ddof=0):.2f}, cut-off value {value.mean() + 3 * value.std(ddof=0):.2f}"
      f" | IQR fences [{lo:.2f}, {hi:.2f}] | order-value skew {value_skew:.4f}")
print(anom_df.round(4).to_string(index=False))

# ================================================================ 5. recommender
ratings = pd.read_csv("data/interactions.csv")
n_users, n_items = ratings.user_id.nunique(), ratings.restaurant_id.nunique()
sparsity = 1 - len(ratings) / (n_users * n_items)
print(f"Interactions: {len(ratings):,} ratings, {n_users:,} users x {n_items} restaurants, sparsity {sparsity:.4f}")
r_train, r_test = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = ItemBasedCF(n_neighbours=10).fit(r_train)
pred = cf.predict(r_test)
global_mean = float(r_train.rating.mean())
rmse_global, rmse_cf = rmse(r_test.rating, np.full(len(r_test), global_mean)), rmse(r_test.rating, pred)
assert rmse_cf < rmse_global
cold_users = int((~r_test.user_id.isin(r_train.user_id)).sum())
user_avg_only = int(sum(1 for u, i in zip(r_test.user_id, r_test.restaurant_id)
                        if u in cf.user_ratings and not any(cf.sim[cf.item_pos[i], cf.item_pos[j]] > 0
                                                            for j in cf.user_ratings[u] if j != i)))
avg_train_ratings = r_train.groupby("user_id").size().mean()
print(f"Held-out {len(r_test):,} ratings: item-based RMSE {rmse_cf:.4f} vs global-average RMSE {rmse_global:.4f}")
print(f"Fallbacks: {cold_users} test ratings from users with no training ratings (global mean), "
      f"{user_avg_only} with no positive neighbour (user mean); mean training ratings per user {avg_train_ratings:.2f}")
cf_all = ItemBasedCF(n_neighbours=10).fit(ratings)
recs = {u: cf_all.recommend(u, 5) for u in [1, 2, 3]}
for u, df in recs.items():
    print(f"User {u}: " + ", ".join(f"{int(r)} ({p:.4f})" for r, p in df.itertuples(index=False)))
u3_rated = cf_all.user_ratings[3]
u3_top = max(u3_rated, key=u3_rated.get)
for i in recs[3].restaurant_id:
    pos_nb = [j for j in u3_rated if cf_all.sim[cf_all.item_pos[int(i)], cf_all.item_pos[j]] > 0]
    assert pos_nb == [u3_top], (i, pos_nb)
print(f"User 3 ratings {u3_rated}, average {cf_all.user_mean[3]:.4f}; only positive neighbour of the top 5 = {u3_top}")

# ================================================================ report
iso01 = main_df[main_df.method.str.contains("Isolation")].iloc[0]
zrow, iqrrow = main_df.iloc[0], main_df.iloc[1]
best_f1 = anom_df.loc[anom_df.f1.idxmax()]

z_cut = value.mean() + 3 * value.std(ddof=0)

# ---------------------------------------------------------------- my interpretation (own words)
# Numbers quoted in these paragraphs are checked against the computed values below, so a re-run that
# changes a number fails loudly instead of leaving stale text.
OWN_WORDS = {
    'C1': (
        'Two checks both point to three groups. The first is WCSS, the total distance of points from their '
        'cluster centre. It drops by 74.9% when we go from 2 clusters to 3, but by only 9.9% when we go from '
        '3 to 4. So the third cluster captures real structure, while a fourth adds very little. This bend is '
        'the "elbow". The second check is the Dunn index, which rewards clusters that are tight inside and '
        'far apart from each other. It is highest at K = 3, at 0.3342. From K = 4 onward it falls, because '
        'the algorithm starts splitting a genuine group in two, and those two halves sit right next to each '
        'other.'
    ),
    'C2_0': (
        'These users order about 5.08 times a month, spend the most per order (₹647), and place 40% of their '
        'orders late at night. They barely use promos (0.15). Action: Add more restaurants that stay open '
        'late, and after 10 pm feature premium dishes. They respond to choice, not discounts.'
    ),
    'C2_1': (
        'This is the largest group. They order only about 3.06 times a month, with the smallest baskets '
        '(₹281), and rarely use promos or order late. Action: Send a win-back offer with an affordable combo, '
        'plus free delivery on their second order of the month to build a habit.'
    ),
    'C2_2': (
        'These are the most active users at 9.01 orders a month, with mid-sized baskets (₹421). Nearly half '
        'their orders (0.45) use a promo. Action: Move them from one-time promo codes to a Gold subscription. '
        "They stay loyal through the membership, and the company doesn't have to keep paying for discounts."
    ),
    'C3': (
        'PCA can only build straight-line mixes of the original features and keeps the ones with the most '
        'spread, so a direction that actually separates the segments but has little spread may end up in a '
        'later component that the plot never shows. Here PC1 and PC2 together hold 93.9% of the variance, '
        'which means the 2-D picture leaves out 6.1% (three components are needed to reach 95%), so gaps and '
        'overlaps between points in the plot should not be read too literally.'
    ),
    'C4': (
        'Deploy the isolation forest at contamination 0.01 (F1 0.975), and keep the z-score as a quick order- '
        'value check. A z-score breaks down when data is heavily skewed, or when extreme values drag the mean '
        'and standard deviation upward. Both happen here: order value has skewness 10.46 (Part A train: '
        '10.58), and the planted baskets push the SD to 2721, raising the cut-off to INR 9,183. Its perfect '
        'F1 of 1.000 holds only because every planted basket is INR 14,000 or more; a smaller INR 5,000 fraud '
        'would go unnoticed. The forest also checks items, distance, prep time and rider load, but '
        'contamination needs tuning: 0.005 catches only half, and 0.02 drops precision to 0.500.'
    ),
    'C5': (
        'The rating matrix is very sparse. Its sparsity is 0.9178, which means only 8.2% of user-restaurant '
        'pairs have a rating. A typical user has only about 5.3 ratings in the training data, which is not '
        'enough to learn their taste directly. Restaurants are different: each one has been rated by hundreds '
        'of users. So the model can measure reliably which restaurants get rated in similar ways. It then '
        "uses those strong restaurant-to-restaurant links to stretch a user's few ratings much further. "
        'Because of this, it predicts better than simply giving every user the overall average: its RMSE is '
        '1.0055, against 1.1751 for the global average.'
    ),
    'C6': (
        'User 3 has rated only three restaurants: restaurant 2 got a 2, restaurant 28 got a 4, and restaurant '
        '39 got a 2. That makes their average rating 2.6667. The model starts from this average and adjusts '
        'it using restaurants the user has already rated that are similar to the one being predicted. For all '
        'five recommended restaurants, the only rated restaurant with a positive similarity was number 28. So '
        "each prediction takes the user's average and adds the amount by which they liked restaurant 28 more "
        "than usual: 2.6667 + (4 − 2.6667) = 4.0. That's why all five come out at exactly 4.0. Many "
        'restaurants tied at 4.0, so the rule of picking the smaller ID first selected restaurants 1, 11, 12, '
        '13 and 14.'
    ),
}
assert best_k == 3 and (round(k_df.wcss_drop_pct[1], 1), round(k_df.wcss_drop_pct[2], 1)) == (74.9, 9.9)
assert round(k_df.dunn_index.max(), 4) == 0.3342
_p = profile.set_index('segment')
assert list(_p['size']) == [338, 842, 620] and list(_p['name']) == ['Late-night big spenders', 'Occasional budget users', 'Frequent deal-seekers']
assert [round(x, 2) for x in _p.monthly_orders] == [5.08, 3.06, 9.01] and [round(x) for x in _p.avg_order_value_inr] == [647, 281, 421]
assert (round(_p.late_night_share[0], 2), round(_p.promo_share[0], 2), round(_p.promo_share[2], 2)) == (0.40, 0.15, 0.45)
assert round(evr[:2].sum() * 100, 1) == 93.9 and n95 == 3
assert len([s for s in OWN_WORDS['C3'].split('. ') if s]) == 2, 'the brief asks for two sentences'
assert len(OWN_WORDS['C4'].split()) <= 120, 'the brief allows at most 120 words'
assert round(iso01.f1, 3) == 0.975 and round(value_skew, 2) == 10.46 and round(value.std(ddof=0)) == 2721
assert value[truth].min() >= 14000
assert f'{z_cut:,.0f}' == '9,183' and zrow.f1 == 1.0 and sens_df.iloc[2].precision == 0.5 and sens_df.iloc[0].recall == 0.5
assert round(sparsity, 4) == 0.9178 and round(avg_train_ratings, 1) == 5.3
assert (round(rmse_cf, 4), round(rmse_global, 4)) == (1.0055, 1.1751)
assert dict(u3_rated) == {2: 2, 28: 4, 39: 2} and u3_top == 28 and round(cf_all.user_mean[3], 4) == 2.6667
assert [int(r) for r in recs[3].restaurant_id] == [1, 11, 12, 13, 14]
recommend_text = OWN_WORDS['C4']
print(f"Recommendation in my words: {len(recommend_text.split())} words")

report = f"""# Part C: Customer intelligence

All numbers are printed by `PYTHONPATH=. python scripts/partC_customer_intelligence.py`.

## 1. Customer segments

Standardised features: {", ".join(f"`{f}`" for f in SEG_FEATURES)} ({len(customers):,} customers).
K-Means for K = 2 to 7, 10 initialisations, seed 42. The Dunn index is computed from its definition on all
pairwise Euclidean distances: smallest distance between two points in different clusters ÷ largest distance
between two points in the same cluster (higher is better).

{md_table(k_df)}

**K = {best_k}.** {OWN_WORDS["C1"]}

## 2. Segment profiles

Unscaled averages per segment:

{md_table(profile, floatfmt="{:.2f}")}

* Segment 0, "Late-night big spenders" (338 users): {OWN_WORDS["C2_0"]}
* Segment 1, "Occasional budget users" (842 users): {OWN_WORDS["C2_1"]}
* Segment 2, "Frequent deal-seekers" (620 users): {OWN_WORDS["C2_2"]}

### PCA on the four standardised features

{md_table(pca_df)}

The ratios sum to {evr.sum():.6f}. **{n95} components** keep at least 95% of the variance.

Cluster centres in the first two components:

{md_table(centre_df)}

Limitation: {OWN_WORDS["C3"]}

## 3. Anomaly detection

All {len(orders):,} cleaned orders (train + test), missing numbers filled with the median.
{int(truth.sum())} of the {len(truth_ids)} planted anomalies are present after cleaning.
`anomaly_truth.csv` was used only for scoring.

* z-score: |z| > 3 on order value (mean {value.mean():.2f}, sd {value.std(ddof=0):.2f}).
* IQR rule: order value outside [{lo:.2f}, {hi:.2f}].
* Isolation forest: contamination 0.01, seed 42, on items, order value, distance, prep time and rider load.

{md_table(main_df)}

## 4. Sensitivity of the isolation forest

{md_table(sens_df)}

{recommend_text}

## 5. Restaurant recommendations

`interactions.csv`: {len(ratings):,} ratings from {n_users:,} users on {n_items} restaurants, **sparsity
{sparsity:.4f}** (only {1 - sparsity:.1%} of user-restaurant pairs are rated).

Method (`src/recommender.py`): 20% of ratings held out at random (seed 42). From the rest, the user-restaurant
matrix is built and each user's average is subtracted. Restaurant-to-restaurant cosine similarity treats unrated
entries as 0. A prediction takes up to 10 of the user's rated restaurants with the highest positive similarity
(ties to the smaller ID): prediction = user average + Σ(similarity × centred rating) ÷ Σ|similarity|. With no such
neighbour it falls back to the user's average; with no training ratings, to the global average.

| Method | Test RMSE ({len(r_test):,} held-out ratings) |
|---|---|
| Always the global average ({global_mean:.4f}) | {rmse_global:.4f} |
| Item-based collaborative filtering | **{rmse_cf:.4f}** |

The item-based model is better. {OWN_WORDS["C5"]}

Fallbacks used: {cold_users} held-out ratings came from users with no training ratings and
{user_avg_only} had no positively similar neighbour.

Top 5 unrated restaurants after refitting on all ratings (sorted by prediction rounded to 6 decimals, then ID):

| User | Restaurants (predicted rating) |
|---|---|
{chr(10).join(f"| {u} | " + ", ".join(f"{int(r)} ({p:.4f})" for r, p in df.itertuples(index=False)) + " |" for u, df in recs.items())}

Why user 3 gets five predictions of exactly 4.0: {OWN_WORDS["C6"]}
"""
write_report("reports/partC_customer_intelligence.md", report)
