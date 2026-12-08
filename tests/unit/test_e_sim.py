import numpy as np

from op_rec_cp.diversity import conflict_pairs
from op_rec_cp.operators import MFOperator
from tests.conftest import toy_dataset


def _op():
    V = np.array([[1, 0], [1, 0.05], [0, 1], [0.7, 0.7]], float)
    V, _ = np.linalg.qr(V)    # keep span; cosines computed on Q = V sqrt(s)
    return MFOperator(V, np.array([1.0, 1.0]), 5)


def test_modes_and_union():
    ds = toy_dataset(genres=[["A"], ["B"], ["A", "C"], ["C"]])
    op = _op()
    items = np.arange(4)
    emb = set(conflict_pairs(items, "embedding", op, ds.item_genres, 0.8))
    gen = set(conflict_pairs(items, "genre", op, ds.item_genres, 0.8))
    both = set(conflict_pairs(items, "both", op, ds.item_genres, 0.8))
    assert gen == {(0, 2), (2, 3)}
    S = op.embedding_cosine(items)
    assert emb == {(a, b) for a in range(4) for b in range(a + 1, 4) if S[a, b] > 0.8}
    assert both == emb | gen
    assert all(a < b for a, b in both)


def test_positions_are_relative_to_items():
    ds = toy_dataset(genres=[["A"], ["B"], ["A"], ["B"]])
    pairs = conflict_pairs(np.array([3, 1]), "genre", _op(), ds.item_genres, 0.99)
    assert pairs == [(0, 1)]
