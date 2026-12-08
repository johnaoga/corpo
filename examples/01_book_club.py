"""The running example of the paper (Sections 2.7, 4 and 6; Table 2, Table 3, Figure 6), end to end.

Chloe has read Dune without rating it, rated Gone Girl 4 and Maus 5. The club's item-kNN operator (cosine, knn = 2,
column-normalised) scores her four unread books; the slate holds N = 2 books, at most one per genre, and every pick
must be explained by a book she read (eta = 0.3), an unrated one only if she liked it (rating >= 4: eta_rate = 4).
Her true rating of Dune is 5; the anchor (an estimate of it) is 4.

    python examples/01_book_club.py            # < 5 s, no download

Expected output (Figure 6; the oracle is worth 4.72 with exact weights, 4.75 in the paper with two-decimal
weights): point -> {Foundation, Persepolis}, regret 0; possible, robust, reference ->
{The Silent Patient, Persepolis}, regret 15%; necessary -> no slate; plausible flips at lambda = 1.84.
"""
import os

import pandas as pd

from op_rec_cp import Recommender

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "book_club")
ratings = pd.read_csv(os.path.join(HERE, "ratings.csv"))
items = pd.read_csv(os.path.join(HERE, "items.csv"))
anchors = pd.read_csv(os.path.join(HERE, "anchors.csv"))          # Chloe, Dune, 4
TRUE_R = 5                                                        # her true rating of Dune

# the club's rules (Section 4.5)
RULES = dict(N=2, M=4, k_nn=2, cat_upper_frac=0.5, diversity=False, eta=0.3, eta_rate=4.0)

# 1. the operator (Section 4.1, Figure 2)
rec = Recommender("cf", "reference", **RULES).fit(ratings, items, anchors=anchors)
W, ids = rec.operator.W.toarray(), list(rec.ds.item_ids)
k = ids.index
print("Operator weights W[j, i] used by Chloe's scores (paper: 0.51, 0.50, 0.46, 0.44):")
for j, i in [("Dune", "Foundation"), ("Dune", "Hyperion"), ("Gone Girl", "The Silent Patient"),
             ("Maus", "Persepolis")]:
    print(f"  W[{j:>9s}, {i:<18s}] = {W[k(j), k(i)]:.2f}")


# 2. value of a slate under her true rating (Equation (4) needs scores under tau*)
def value(slate, r):
    row = {"Gone Girl": 4, "Maus": 5, "Dune": r}
    return sum(sum(v * W[k(j), k(i)] for j, v in row.items()) for i in slate)


oracle = {"Foundation", "Persepolis"}                    # best admissible slate at r = 5 (Table 3)
v_star = value(oracle, TRUE_R)

# 3. the five semantics (Definition 6.1) and the zero-filled reference
runs = [("reference (zero-filled)", dict(semantics="reference")),
        ("point, anchor 4", dict(semantics="point")),
        ("possible", dict(semantics="possible")),
        ("necessary", dict(semantics="necessary")),
        ("robust", dict(semantics="robust")),
        ("plausible, lambda = 1", dict(semantics="plausible", plaus_lambda=1.0)),
        ("plausible, lambda = 3", dict(semantics="plausible", plaus_lambda=3.0))]
print(f"\nSlates for Chloe (true rating of Dune = {TRUE_R}; oracle {sorted(oracle)} worth {v_star:.2f}):")
print(f"  {'semantics':<24s} {'status':<11s} {'slate':<36s} {'regret':>7s}  completion")
for label, kw in runs:
    r = Recommender("cf", kw.pop("semantics"), **kw, **RULES).fit(ratings, items, anchors=anchors)
    out = r.recommend(users=["Chloe"])
    info = r.info.iloc[0]
    slate = set(out.item)
    reg = f"{(v_star - value(slate, TRUE_R)) / v_star:.0%}" if slate else "-"
    print(f"  {label:<24s} {info.status:<11s} {str(sorted(slate)) if slate else 'none':<36s} {reg:>7s}  "
          f"{info.completion or ''}")
