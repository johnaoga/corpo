import itertools

import numpy as np
import scipy.sparse as sp

from op_rec_cp.operators import CFOperator, MFOperator
from tests.conftest import R_TOY, W_CF_TOY


def _check_decomposition(op, W, R_obs, K, rng, trials=20):
    m, n = R_obs.shape
    for u in range(m):
        obs = np.flatnonzero(R_obs[u])
        unobs = np.setdiff1d(np.arange(n), obs)
        fixed = op.fixed_scores_user(obs, R_obs[u, obs])
        lb, ub = op.var_bounds_user(obs)
        for _ in range(trials):
            tau = rng.integers(1, K + 1, len(unobs))
            Rt = R_obs[u].copy()
            Rt[unobs] = tau
            full = Rt @ W
            var = tau @ W[unobs]
            np.testing.assert_allclose(full, fixed + var, atol=1e-9)            # (D)
            assert np.all(var <= ub + 1e-9) and np.all(var >= lb - 1e-9)       # Prop 6.1(v)
        # bounds are attained by the extreme completions
        W_un = W[unobs]
        np.testing.assert_allclose(ub, (np.where(W_un > 0, K, 1) * W_un).sum(0), atol=1e-9)
        np.testing.assert_allclose(lb, (np.where(W_un > 0, 1, K) * W_un).sum(0), atol=1e-9)


def test_decomposition_cf_random():
    rng = np.random.default_rng(0)
    W = np.abs(rng.normal(size=(6, 6))) * (rng.random((6, 6)) < 0.5)
    R = (rng.random((5, 6)) < 0.5) * rng.integers(1, 6, (5, 6)).astype(float)
    _check_decomposition(CFOperator(sp.csr_matrix(W), 5), W, R, 5, rng)


def test_decomposition_mf_random():
    rng = np.random.default_rng(1)
    V, _ = np.linalg.qr(rng.normal(size=(7, 3)))
    op = MFOperator(V, np.ones(3), 5)
    R = (rng.random((5, 7)) < 0.5) * rng.integers(1, 6, (5, 7)).astype(float)
    _check_decomposition(op, V @ V.T, R, 5, rng)


def test_section4_u3_interval():
    """Omega_u3 = {i2, i4}: Score[u3, i3] = 0.95 + 0.45 Rate[u3, i1] in [1.40, 3.20]."""
    R = R_TOY.copy()
    R[2, 0] = 0
    op = CFOperator(sp.csr_matrix(W_CF_TOY), 5)
    obs = np.flatnonzero(R[2])
    fixed = op.fixed_scores_user(obs, R[2, obs])
    lb, ub = op.var_bounds_user(obs)
    assert abs(fixed[2] - 0.95) < 1e-12
    assert abs(fixed[2] + lb[2] - 1.40) < 1e-12
    assert abs(fixed[2] + ub[2] - 3.20) < 1e-12


def test_recovery_full_observation():
    """Remark 6.2: with all ratings observed R_var == 0."""
    rng = np.random.default_rng(2)
    W = np.abs(rng.normal(size=(4, 4)))
    op = CFOperator(sp.csr_matrix(W), 5)
    lb, ub = op.var_bounds_user(np.arange(4))
    assert np.allclose(lb, 0) and np.allclose(ub, 0)


def test_brute_force_small_completion_space():
    W = np.array([[0, .5, .2], [.3, 0, .8], [.7, .5, 0]])
    op = CFOperator(sp.csr_matrix(W), 3)
    R = np.array([[2, 0, 0]], float)
    lb, ub = op.var_bounds_user(np.array([0]))
    vals = [np.array([0, a, b]) @ W for a, b in itertools.product(range(1, 4), repeat=2)]
    np.testing.assert_allclose(np.min(vals, 0), lb)
    np.testing.assert_allclose(np.max(vals, 0), ub)
    assert R.shape == (1, 3)
