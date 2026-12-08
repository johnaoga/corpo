import math

import numpy as np

from op_rec_cp.metrics import intra_list_diversity, precision_recall_ndcg


def test_prec_recall_ndcg():
    p, r, n = precision_recall_ndcg([1, 2, 3, 4], {2, 4, 9}, 4)
    assert p == 0.5 and abs(r - 2 / 3) < 1e-12
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert abs(n - dcg / idcg) < 1e-12


def test_perfect_and_empty():
    assert precision_recall_ndcg([1, 2], {1, 2}, 2) == (1.0, 1.0, 1.0)
    assert precision_recall_ndcg([1, 2], set(), 2) == (0.0, 0.0, 0.0)


def test_ild():
    E = np.eye(3)
    assert intra_list_diversity([0, 1, 2], E) == 1.0
    E2 = np.array([[1, 0], [1, 0]], float)
    assert intra_list_diversity([0, 1], E2) == 0.0
    assert np.isnan(intra_list_diversity([0], E))
