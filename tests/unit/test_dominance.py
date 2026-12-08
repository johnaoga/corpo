import itertools
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from op_rec_cp.operators import CFOperator
from op_rec_cp.scoring import score_user
from tests.conftest import toy_dataset


def _cfg(**kw):
    d = dict(M=2, N=1, K=5, SCALE=1000, ub_candidate_set=True, mf_link_scale=1000)
    d.update(kw)
    return SimpleNamespace(**d)


def _true_topn_contained(W, R, u, cand, N, K):
    obs = np.flatnonzero(R[u])
    unobs = np.setdiff1d(np.arange(R.shape[1]), obs)
    elig = unobs
    for tau in itertools.product(range(1, K + 1), repeat=len(unobs)):
        r = R[u].copy()
        r[unobs] = tau
        s = r @ W
        top = elig[np.argsort(-s[elig], kind="stable")][:N]
        if not set(top) <= set(cand.tolist()):
            # ties: accept if the N-th score is reachable within cand
            if s[top[-1]] > max(s[c] for c in cand):
                return False
    return True


def test_dominance_holds_when_gap_large():
    # items 0..4, user rated items 0 and 1; tiny weights from the unobserved items
    W = np.zeros((5, 5))
    W[0, 2], W[1, 2] = 1.0, 0.0
    W[0, 3] = 0.1
    W[1, 4] = 0.05
    W[3, 2] = 0.01
    W[4, 3] = 0.01
    R = np.array([[5, 1, 0, 0, 0]], float)
    ds = toy_dataset(R, genres=[["A"]] * 5)
    op = CFOperator(sp.csr_matrix(W), 5)
    su = score_user(op, ds, 0, _cfg(M=1, N=1), build_int=False)
    assert su.dominance_satisfied
    assert su.delta > 2 * su.gamma
    assert _true_topn_contained(W, R, 0, su.candidates, 1, 5)


def test_dominance_fails_when_gap_small_and_ub_used():
    W = np.array([[0, 0, .5, .5], [0, 0, .5, .5], [0, 0, 0, 0], [0, .9, 0, 0]], float)
    R = np.array([[5, 0, 0, 0]], float)
    ds = toy_dataset(R, genres=[["A"]] * 4)
    op = CFOperator(sp.csr_matrix(W), 5)
    su = score_user(op, ds, 0, _cfg(M=1, N=1), build_int=False)
    assert not su.dominance_satisfied
    assert su.used_ub_candidates
    su2 = score_user(op, ds, 0, _cfg(M=1, N=1, ub_candidate_set=False), build_int=False)
    assert not su2.used_ub_candidates


def test_certificate_is_sound():
    rng = np.random.default_rng(3)
    for trial in range(30):
        n = 6
        W = np.abs(rng.normal(size=(n, n))) * (rng.random((n, n)) < 0.4)
        np.fill_diagonal(W, 0)
        R = np.zeros((1, n))
        R[0, :2] = rng.integers(1, 6, 2)
        ds = toy_dataset(R, genres=[["A"]] * n)
        op = CFOperator(sp.csr_matrix(W), 3)
        su = score_user(op, ds, 0, _cfg(M=2, N=1, K=3), build_int=False)
        if su.cand_certified:
            assert _true_topn_contained(W, R, 0, su.candidates, 1, 3)
