import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from op_rec_cp.data import Dataset, ItemMeta  # noqa: E402

# Section 4 running example
R_TOY = np.array([[5, 4, 0, 1], [4, 5, 0, 1], [1, 1, 0, 5]], dtype=float)
W_CF_TOY = np.array([[1, 0, 0.45, 0], [0, 1, 0.45, 0], [0, 0, 0, 0], [0, 0, 0.10, 1]])
P_TOY = np.array([[2.0, 0.2], [2.0, 0.2], [0.4, 1.8]])
Q_TOY = np.array([[2.2, 0.1], [2.1, 0.1], [2.0, 0.2], [0.2, 2.2]])


def toy_dataset(R=R_TOY, hidden=None, genres=None):
    m, n = R.shape
    genres = genres or [["A"], ["B"], ["A"], ["B"]][:n] + [["C"]] * max(0, n - 4)
    meta = [ItemMeta(i, g, g[0]) for i, g in enumerate(genres)]
    gn = sorted({g for gs in genres for g in gs})
    gi = {g: k for k, g in enumerate(gn)}
    rows = [i for i, gs in enumerate(genres) for _ in gs]
    cols = [gi[g] for gs in genres for g in gs]
    pn = sorted({gs[0] for gs in genres})
    H = sp.csr_matrix((m, n)) if hidden is None else sp.csr_matrix(hidden)
    return Dataset(name="toy", n_users=m, n_items=n, K=5, R_obs=sp.csr_matrix(R), hidden=H,
                   test=sp.csr_matrix((m, n)), item_meta=meta, user_ids=np.arange(m),
                   genre_names=gn, item_genres=sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, len(gn))),
                   provider_of=np.array([pn.index(gs[0]) for gs in genres]), provider_names=pn)


@pytest.fixture
def toy():
    return toy_dataset()
