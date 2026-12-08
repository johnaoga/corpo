"""Constrained slates for your own data with the Python API (about 30 s, no download).

Input: examples/data/synthetic/ratings.csv (user, item, rating, timestamp; an empty rating = an item the user
consumed without rating it) and items.csv (item, genres "a|b", provider). Replace them with your own files.

    python examples/02_your_data.py
"""
import os
import time

import pandas as pd

from op_rec_cp import Recommender

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "synthetic")
ratings = pd.read_csv(os.path.join(D, "ratings.csv"))
items = pd.read_csv(os.path.join(D, "items.csv"))
users = sorted(ratings.user.unique())[:50]
print(f"{ratings.user.nunique()} users, {ratings.item.nunique()} items, {len(ratings)} interactions, "
      f"{ratings.rating.isna().sum()} consumed but not rated\n")

# Slate rules of the paper (Section 8.2): N = 10 of M = 50 candidates, at most ceil(0.5 N) = 5 items per genre,
# no two items whose operator embeddings have cosine > 0.8, every pick explained by a consumed item (W~ >= 0.3).
rows = []
for operator in ["cf", "mf", "ease"]:
    for semantics, kw in [("reference", {}), ("point", {}), ("robust", {"delta": 1.0}), ("possible", {}),
                          ("plausible", {"plaus_lambda": 1.0}), ("topn", {})]:
        t0 = time.time()
        rec = Recommender(operator, semantics, N=10, M=50, time_limit_s=10, **kw).fit(ratings, items)
        slates = rec.recommend(users)
        st = rec.info.status
        rows.append(dict(operator=operator, semantics=semantics + (f" delta={kw['delta']:g}" if "delta" in kw else ""),
                         served=f"{st.isin(['OPTIMAL', 'FEASIBLE']).mean():.0%}",
                         infeasible=f"{(st == 'INFEASIBLE').mean():.0%}",
                         mean_score=round(slates.score.mean(), 3), seconds=round(time.time() - t0, 1)))
print(pd.DataFrame(rows).to_string(index=False))

# One user in detail: the slate, what explains each pick, and why a user is infeasible
rec = Recommender("cf", "possible", N=10, M=50).fit(ratings, items)
out = rec.recommend(users)
u = rec.info[rec.info.status.isin(["OPTIMAL", "FEASIBLE"])].user.iloc[0]
print(f"\nUser {u} under 'possible' (cf); the score is the zero-filled score R_fix:")
print(out[out.user == u].to_string(index=False))
bad = rec.info[rec.info.status == "INFEASIBLE"].head(3)
if len(bad):
    print("\nInfeasible users and their minimal repairs (constraint families whose removal restores a slate):")
    print(bad[["user", "status", "repairs"]].to_string(index=False))
