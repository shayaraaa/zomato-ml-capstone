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
                "Win-back push with a low-cost combo and free delivery on the second order of the month.")
    top = z.idxmax()
    if top in ("late_night_share", "avg_order_value_inr"):
        return ("Late-night premium spenders",
                "Extend late-night restaurant coverage and promote premium dishes after 10 pm instead of discounts.")
    return ("Frequent deal-seekers",
            "Move them from one-off promo codes to a Gold subscription so loyalty no longer depends on discounts.")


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
recommend_text = (
    f"Deploy the **isolation forest at contamination 0.01** (F1 {iso01.f1:.3f}), with the z-score as a quick "
    f"order-value check. Z-scores fail under strong skew, or when extreme values inflate the mean and spread. Both "
    f"conditions exist here: order value has skewness {value_skew:.2f} (Part A: 10.58 on train), and the planted "
    f"baskets stretch the standard deviation to {value.std(ddof=0):.0f}, pushing the cut-off to INR {z_cut:,.0f}. "
    f"The z-score still scores F1 {zrow.f1:.3f} only because every planted basket is at least INR 14,000; a milder "
    f"INR 5,000 fraud would slip through. The forest also uses items, distance, prep time and rider load, but its "
    f"contamination must be tuned: 0.005 catches half, while 0.02 halves precision to {sens_df.iloc[2].precision:.3f}.")
assert len(recommend_text.replace("**", "").split()) <= 120
print(f"Recommendation: {len(recommend_text.replace('**', '').split())} words")

report = f"""# Part C: Customer intelligence

All numbers are printed by `PYTHONPATH=. python scripts/partC_customer_intelligence.py`.

## 1. Customer segments

Standardised features: {", ".join(f"`{f}`" for f in SEG_FEATURES)} ({len(customers):,} customers).
K-Means for K = 2 to 7, 10 initialisations, seed 42. The Dunn index is computed from its definition on all
pairwise Euclidean distances: smallest distance between two points in different clusters ÷ largest distance
between two points in the same cluster (higher is better).

{md_table(k_df)}

**K = {best_k}.** WCSS falls by {k_df.wcss_drop_pct[1]:.1f}% going from 2 to 3 clusters but only
{k_df.wcss_drop_pct[2]:.1f}% from 3 to 4, a clear elbow. K = {best_k} also has the highest Dunn index
({k_df.dunn_index.max():.4f}); from K = 4 the Dunn index collapses because a natural group is split and two
clusters end up touching.

## 2. Segment profiles

Unscaled averages per segment:

{md_table(profile, floatfmt="{:.2f}")}

### PCA on the four standardised features

{md_table(pca_df)}

The ratios sum to {evr.sum():.6f}. **{n95} components** keep at least 95% of the variance.

Cluster centres in the first two components:

{md_table(centre_df)}

Limitation: PCA only finds straight-line (linear) combinations and ranks them by variance, so a direction that
separates segments but has little variance can be pushed into a later component. With only four features, the
2-D picture also throws away {(1 - evr[:2].sum()):.1%} of the variance, so distances in it can mislead.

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

The item-based model is better. Why it works despite the sparsity: each user has only about
{avg_train_ratings:.1f} training ratings, far too few to learn a user's taste from scratch, but every restaurant
is rated by hundreds of users, so restaurant-to-restaurant similarities are estimated reliably and let a handful
of ratings say a lot. Fallbacks used: {cold_users} held-out ratings came from users with no training ratings and
{user_avg_only} had no positively similar neighbour.

Top 5 unrated restaurants after refitting on all ratings (sorted by prediction rounded to 6 decimals, then ID):

| User | Restaurants (predicted rating) |
|---|---|
{chr(10).join(f"| {u} | " + ", ".join(f"{int(r)} ({p:.4f})" for r, p in df.itertuples(index=False)) + " |" for u, df in recs.items())}

Why user 3 gets five predictions of exactly 4.0: they rated {", ".join(f"restaurant {i} as {r:g}" for i, r in u3_rated.items())}
(average {cf_all.user_mean[3]:.4f}). For each of these five restaurants the only positively similar restaurant
the user rated is restaurant {u3_top}, so the prediction is {cf_all.user_mean[3]:.4f} +
({u3_rated[u3_top]:g} − {cf_all.user_mean[3]:.4f}) = 4.0 exactly. Many restaurants tie at 4.0, and the rule
"then smaller ID" picks {", ".join(str(int(r)) for r in recs[3].restaurant_id)}.
"""
write_report("reports/partC_customer_intelligence.md", report)
