"""Your own data: the CSV loader (`csv:<path>` datasets) and the API on a synthetic matrix."""
import numpy as np
import pandas as pd
import pytest

from op_rec_cp import Recommender
from op_rec_cp.data import build_dataset, safe_name
from op_rec_cp.datasets import frames_to_raw


def synthetic(n_users=40, n_items=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        for i in rng.choice(n_items, size=18, replace=False):
            r = int(np.clip(round(3 + (i % 5 - 2) * 0.8 + rng.normal(0, 1)), 1, 5))
            rows.append((f"u{u}", int(i), r if rng.random() > 0.15 else None))
    ratings = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])
    items = pd.DataFrame({"item": range(n_items), "genres": [f"g{i % 4}|g{(i + 1) % 4}" for i in range(n_items)],
                          "provider": [f"p{i % 7}" for i in range(n_items)]})
    return ratings, items


def test_frames_to_raw():
    ratings, items = synthetic()
    raw = frames_to_raw(ratings, items)
    assert raw.K == 5
    assert (raw.ratings.r == 0).sum() == ratings.rating.isna().sum()     # unrated rows kept as consumed
    assert raw.items.loc[3, "genres"] == ["g3", "g0"]


def test_csv_dataset_split(tmp_path):
    ratings, items = synthetic()
    d = tmp_path / "shop"
    d.mkdir()
    ratings.to_csv(d / "ratings.csv", index=False)
    items.to_csv(d / "items.csv", index=False)
    name = f"csv:{d}"
    ds = build_dataset(name, str(tmp_path / "data"))
    assert ds.n_users == 40 and ds.test.nnz > 0
    assert (ds.hidden.data < 0).sum() == ratings.rating.isna().sum()     # natural unrated: truth unknown (-1)
    assert (tmp_path / "data" / "processed" / f"{safe_name(name)}_s42_t0.2_h0.2_K5.pkl").exists()


@pytest.mark.parametrize("operator", ["cf", "mf", "ease"])
@pytest.mark.parametrize("semantics", ["reference", "point", "possible", "robust", "plausible", "topn"])
def test_api_all_operators(operator, semantics):
    ratings, items = synthetic()
    rec = Recommender(operator, semantics, N=5, M=15, time_limit_s=5, k_latent=10).fit(ratings, items)
    out = rec.recommend(users=["u0", "u1", "u2"])
    assert set(rec.info.status) <= {"OPTIMAL", "FEASIBLE", "INFEASIBLE", "TIMEOUT"}
    served = rec.info[rec.info.status.isin(["OPTIMAL", "FEASIBLE"])]
    assert len(out) == 5 * len(served)
    if semantics != "topn":                          # B1 ignores the caps
        assert out.groupby("user").item.nunique().eq(5).all()
