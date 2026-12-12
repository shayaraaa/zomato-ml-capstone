"""Part C: item-based collaborative filtering on interactions.csv.

Users' ratings are centred on their own average; restaurants are compared with cosine similarity
(unrated entries count as 0). A prediction uses up to 10 of the user's rated restaurants with the
highest positive similarity to the target (ties go to the smaller restaurant ID).
"""
import numpy as np
import pandas as pd


class ItemBasedCF:
    def __init__(self, n_neighbours=10):
        self.k = n_neighbours

    def fit(self, ratings):
        self.items = np.sort(ratings["restaurant_id"].unique())
        self.item_pos = {int(r): i for i, r in enumerate(self.items)}
        self.global_mean = float(ratings["rating"].mean())
        self.user_mean = ratings.groupby("user_id")["rating"].mean().to_dict()
        self.user_ratings = {}
        for u, g in ratings.groupby("user_id"):
            self.user_ratings[int(u)] = dict(zip(g["restaurant_id"].astype(int), g["rating"].astype(float)))
        users = np.sort(ratings["user_id"].unique())
        upos = {int(u): i for i, u in enumerate(users)}
        M = np.zeros((len(users), len(self.items)))  # centred ratings, unrated = 0
        centred = ratings["rating"].to_numpy() - ratings["user_id"].map(self.user_mean).to_numpy()
        M[ratings["user_id"].map(upos).to_numpy(), ratings["restaurant_id"].map(self.item_pos).to_numpy()] = centred
        norms = np.linalg.norm(M, axis=0)
        norms[norms == 0] = 1.0
        self.sim = (M.T @ M) / np.outer(norms, norms)
        return self

    def predict_one(self, user, item):
        user, item = int(user), int(item)
        if user not in self.user_ratings:
            return self.global_mean
        mu = self.user_mean[user]
        if item not in self.item_pos:
            return mu
        ti = self.item_pos[item]
        cands = [(self.sim[ti, self.item_pos[j]], j, r) for j, r in self.user_ratings[user].items()
                 if j in self.item_pos and j != item]
        cands = [c for c in cands if c[0] > 0]
        if not cands:
            return mu
        cands.sort(key=lambda c: (-c[0], c[1]))  # highest similarity first, ties -> smaller ID
        top = cands[: self.k]
        num = sum(s * (r - mu) for s, _, r in top)
        den = sum(abs(s) for s, _, _ in top)
        return mu + num / den

    def predict(self, df):
        return np.array([self.predict_one(u, i) for u, i in zip(df["user_id"], df["restaurant_id"])])

    def recommend(self, user, n=5):
        rated = self.user_ratings.get(int(user), {})
        rows = [(int(i), self.predict_one(user, i)) for i in self.items if int(i) not in rated]
        rows.sort(key=lambda t: (-round(t[1], 6), t[0]))
        return pd.DataFrame(rows[:n], columns=["restaurant_id", "predicted_rating"])
