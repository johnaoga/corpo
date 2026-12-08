import numpy as np
import scipy.sparse as sp

from op_rec_cp.operators import CFOperator, MFOperator
from tests.conftest import P_TOY, Q_TOY, R_TOY, W_CF_TOY


def test_cf_fixed_scores_toy():
    op = CFOperator(sp.csr_matrix(W_CF_TOY), K=5)
    expected = np.array([[5, 4, 4.15, 1], [4, 5, 4.15, 1], [1, 1, 1.40, 5]])
    for u in range(3):
        idx = np.flatnonzero(R_TOY[u])
        np.testing.assert_allclose(op.fixed_scores_user(idx, R_TOY[u, idx]), expected[u])


def test_mf_projection_prop_5_2():
    Q = Q_TOY
    W = Q @ np.linalg.inv(Q.T @ Q) @ Q.T
    P = R_TOY @ Q @ np.linalg.inv(Q.T @ Q)          # least-squares projection of R onto span(Q)
    np.testing.assert_allclose(P @ Q.T, R_TOY @ W, atol=1e-10)
    # MFOperator in orthonormal basis gives the same operator and lat coefficients
    V, _ = np.linalg.qr(Q)
    s = np.linalg.svd(Q, compute_uv=False) ** 2
    op = MFOperator(V, s, K=5)
    np.testing.assert_allclose(op.block(np.arange(4), np.arange(4)), W, atol=1e-10)
    np.testing.assert_allclose(op.Q @ op.lat_coeffs, W, atol=1e-10)        # Q (Q^TQ)^-1 Q^T
    # W^MF is an orthogonal projection (Remark 5.3)
    np.testing.assert_allclose(W @ W, W, atol=1e-10)
    np.testing.assert_allclose(W, W.T, atol=1e-10)


def test_mf_reconstruction_rmf_eq_pqt():
    """R^MF = P Q^T with P = R Q (Q^T Q)^{-1}: holds for the toy P only approximately,
    but exactly for the projected P."""
    Q = Q_TOY
    P_ls = R_TOY @ Q @ np.linalg.inv(Q.T @ Q)
    assert np.abs(P_ls @ Q.T - P_TOY @ Q.T).max() < 2.0     # toy P is an illustrative fit
    np.testing.assert_allclose(P_ls @ Q.T, R_TOY @ (Q @ np.linalg.inv(Q.T @ Q) @ Q.T), atol=1e-10)


def test_cf_fit_column_normalised():
    rng = np.random.default_rng(0)
    R = (rng.random((40, 15)) < 0.4) * rng.integers(1, 6, (40, 15))
    op = CFOperator.fit(sp.csr_matrix(R.astype(float)), k_nn=4, K=5)
    W = op.W.toarray()
    assert np.all(np.diag(W) == 0)
    assert np.all((W > 0).sum(axis=0) <= 4)
    cs = W.sum(axis=0)
    np.testing.assert_allclose(cs[cs > 0], 1.0)


def test_mf_fit_lat_coeffs_regularised():
    rng = np.random.default_rng(1)
    R = (rng.random((30, 12)) < 0.5) * rng.integers(1, 6, (30, 12))
    op = MFOperator.fit(sp.csr_matrix(R.astype(float)), k_latent=4, K=5)
    W = op.block(np.arange(12), np.arange(12))
    np.testing.assert_allclose(op.Q @ op.lat_coeffs, W, atol=1e-8)
