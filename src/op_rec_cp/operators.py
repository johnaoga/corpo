"""F2 -- operator fitting: W^CF (sparse kNN cosine) and W^MF = Q (Q^T Q)^{-1} Q^T.

Convention (paper Sec. 5): R_hat = R W, i.e. score[u, i] = sum_j R[u, j] * W[j, i].
Column i of W holds the weights of the items j that contribute to item i.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

log = logging.getLogger(__name__)

EPS_REG = 1e-8


class Operator:
    kind: str = "abstract"
    n_items: int
    K: int

    # --- scores -------------------------------------------------------------
    def fixed_scores_user(self, row_idx: np.ndarray, row_val: np.ndarray) -> np.ndarray:
        """R_obs[u] @ W for a user given its observed (indices, ratings)."""
        raise NotImplementedError

    def var_bounds_user(self, obs_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(LB^var[u, :], UB^var[u, :]) -- Proposition 6.1(v)."""
        raise NotImplementedError

    def block(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Dense W[rows][:, cols]."""
        raise NotImplementedError

    def wtilde_block(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Column-max-normalised weights W~[j,i] = W[j,i] / max_{j' != i} W[j',i] (>=0 part)."""
        B = np.maximum(self.block(rows, cols), 0.0)
        cm = self.colmax[cols]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(cm[None, :] > 0, B / cm[None, :], 0.0)
        # the diagonal never explains an item
        out[rows[:, None] == cols[None, :]] = 0.0
        return out

    def embedding_cosine(self, items: np.ndarray) -> np.ndarray:
        """Pairwise cosine similarity of operator embeddings (F5 mode A)."""
        raise NotImplementedError


class CFOperator(Operator):
    """Item-item cosine similarity, k_nn neighbours per item, column-normalised."""
    kind = "cf"

    def __init__(self, W: sp.csr_matrix, K: int):
        self.W = W.tocsr()                       # W[j, i]
        self.Wt = self.W.T.tocsr()               # Wt[i, j] = W[j, i]  (row i = neighbourhood of i)
        self.n_items = W.shape[0]
        self.K = K
        self.colsum = np.asarray(self.W.sum(axis=0)).ravel()
        self.colmax = np.asarray(self.W.max(axis=0).todense()).ravel()
        norms = np.sqrt(np.asarray(self.Wt.multiply(self.Wt).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        self.Wt_unit = sp.diags(1.0 / norms) @ self.Wt
        self.Wt_unit = self.Wt_unit.tocsr()

    @classmethod
    def fit(cls, R_obs: sp.csr_matrix, k_nn: int, K: int, norm: str = "column",
            block: int = 2048) -> "CFOperator":
        X = R_obs.tocsc().astype(np.float64)
        n = X.shape[1]
        nrm = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
        nrm[nrm == 0] = 1.0
        Xn = (X @ sp.diags(1.0 / nrm)).tocsc()
        XnT = Xn.T.tocsr()
        rows, cols, vals = [], [], []
        for a in range(0, n, block):
            b = min(n, a + block)
            S = (XnT @ Xn[:, a:b]).toarray()      # n x (b-a): S[j, i] = cos(j, i)
            for c in range(b - a):
                S[a + c, c] = 0.0                  # no self-similarity
            S[S < 0] = 0.0
            k = min(k_nn, n - 1)
            top = np.argpartition(-S, k - 1, axis=0)[:k]          # k x (b-a)
            topv = np.take_along_axis(S, top, axis=0)
            for c in range(b - a):
                v = topv[:, c]
                keep = v > 0
                if not keep.any():
                    continue
                v = v[keep]
                rows.append(top[keep, c])
                cols.append(np.full(keep.sum(), a + c))
                vals.append(v / v.sum() if norm == "column" else v)
        W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n))
        if norm == "global":
            # one global constant: keeps the raw-cosine item-kNN ranking, sum_j W_ji <= 1
            W = W / np.asarray(W.sum(axis=0)).max()
        elif norm != "column":
            raise ValueError(f"unknown cf_norm {norm}")
        return cls(sp.csr_matrix(W), K)

    def fixed_scores_user(self, row_idx, row_val):
        r = sp.csr_matrix((row_val, (np.zeros(len(row_idx), int), row_idx)), shape=(1, self.n_items))
        return np.asarray((r @ self.W).todense()).ravel()

    def var_bounds_user(self, obs_idx):
        obs_sum = np.asarray(self.W[obs_idx].sum(axis=0)).ravel() if len(obs_idx) else 0.0
        unobs = np.maximum(self.colsum - obs_sum, 0.0)          # sum_{j not in Omega_u} W_ji (W >= 0)
        return unobs.copy(), self.K * unobs

    def block(self, rows, cols):
        return self.W[rows][:, cols].toarray()

    def rows_dense(self, rows):
        return self.W[rows].toarray()

    def neighbourhood(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.Wt.indptr[i], self.Wt.indptr[i + 1]
        return self.Wt.indices[a:b], self.Wt.data[a:b]

    def embedding_cosine(self, items):
        E = self.Wt_unit[items]
        return (E @ E.T).toarray()

    def save(self, path):
        sp.save_npz(path, self.W)

    @classmethod
    def load(cls, path, K):
        return cls(sp.load_npz(path), K)


class MFOperator(Operator):
    """SVD of R_obs: Q = V sqrt(S); W^MF = Q (Q^T Q)^{-1} Q^T = V V^T (Prop. 5.2)."""
    kind = "mf"

    def __init__(self, V: np.ndarray, s: np.ndarray, K: int):
        self.V = np.ascontiguousarray(V, dtype=np.float64)        # n x k, orthonormal columns
        self.s = s
        self.Q = self.V * np.sqrt(s)[None, :]                     # item factors (paper's Q)
        self.n_items, self.k = self.V.shape
        self.K = K
        self.lat_coeffs = self._lat_coeffs(self.Q)                # (Q^T Q)^{-1} Q^T, k x n
        self._column_stats()
        qn = np.linalg.norm(self.Q, axis=1)
        qn[qn == 0] = 1.0
        self.Q_unit = self.Q / qn[:, None]

    @staticmethod
    def _lat_coeffs(Q):
        G = Q.T @ Q
        try:
            Ginv = np.linalg.inv(G + EPS_REG * np.eye(G.shape[0]))
            if not np.all(np.isfinite(Ginv)) or np.linalg.cond(G + EPS_REG * np.eye(G.shape[0])) > 1e14:
                raise np.linalg.LinAlgError("ill-conditioned")
        except np.linalg.LinAlgError:
            log.warning("Q^T Q singular even with eps regularisation -> pinv fallback")
            Ginv = np.linalg.pinv(G)
        return Ginv @ Q.T

    def _column_stats(self, block: int = 1024):
        n = self.n_items
        self.colpos = np.zeros(n)
        self.colneg = np.zeros(n)
        self.colmax = np.zeros(n)
        for a in range(0, n, block):
            b = min(n, a + block)
            B = self.V @ self.V[a:b].T            # n x (b-a): W[:, a:b]
            self.colpos[a:b] = np.maximum(B, 0).sum(axis=0)
            self.colneg[a:b] = np.minimum(B, 0).sum(axis=0)
            B[np.arange(a, b), np.arange(b - a)] = -np.inf
            self.colmax[a:b] = np.maximum(B.max(axis=0), 0.0)

    @classmethod
    def fit(cls, R_obs: sp.csr_matrix, k_latent: int, K: int, seed: int = 0) -> "MFOperator":
        k = min(k_latent, min(R_obs.shape) - 1)
        rng = np.random.default_rng(seed)
        v0 = rng.standard_normal(min(R_obs.shape))
        U, s, Vt = svds(R_obs.astype(np.float64), k=k, v0=v0)
        order = np.argsort(-s)
        return cls(Vt[order].T, s[order], K)

    def fixed_scores_user(self, row_idx, row_val):
        p = row_val @ self.V[row_idx]             # (r_u V)
        return self.V @ p

    def var_bounds_user(self, obs_idx, block: int = 512):
        pos_obs = np.zeros(self.n_items)
        neg_obs = np.zeros(self.n_items)
        for a in range(0, len(obs_idx), block):
            B = self.V[obs_idx[a:a + block]] @ self.V.T
            pos_obs += np.maximum(B, 0).sum(axis=0)
            neg_obs += np.minimum(B, 0).sum(axis=0)
        pos = self.colpos - pos_obs
        neg = self.colneg - neg_obs
        return pos + self.K * neg, self.K * pos + neg

    def block(self, rows, cols):
        return self.V[rows] @ self.V[cols].T

    def rows_dense(self, rows):
        return self.V[rows] @ self.V.T

    def embedding_cosine(self, items):
        E = self.Q_unit[items]
        return E @ E.T

    def save(self, path):
        np.savez(path, V=self.V, s=self.s)

    @classmethod
    def load(cls, path, K):
        z = np.load(path)
        return cls(z["V"], z["s"], K)


class EASEOperator(Operator):
    """EASE (Steck, WWW 2019, arXiv 1905.03375): min ||X - XB||^2 + lam ||B||^2 s.t. diag(B) = 0,
    closed form B = I - P diagMat(1 / diag P) with P = (X^T X + lam I)^{-1}.  W = B is dense, asymmetric
    and has negative entries.  X is the binary consumption matrix of R_obs (Steck) or R_obs itself.
    Only fixed-score conditions use it (no rate-variable linking)."""
    kind = "ease"

    def __init__(self, B: np.ndarray, K: int):
        self.W = np.ascontiguousarray(B, dtype=np.float64)        # W[j, i]
        self.n_items = self.W.shape[0]
        self.K = K
        self.colpos = np.maximum(self.W, 0).sum(axis=0)
        self.colneg = np.minimum(self.W, 0).sum(axis=0)
        self.colsum = self.W.sum(axis=0)
        self.colmax = np.maximum(self.W.max(axis=0), 0.0)         # diag(B) = 0, so max over j != i
        cn = np.linalg.norm(self.W, axis=0)
        cn[cn == 0] = 1.0
        self.col_unit = (self.W / cn[None, :]).T.copy()           # row i = unit column i of B

    @classmethod
    def fit(cls, R_obs: sp.csr_matrix, lam: float, K: int, binary: bool = True) -> "EASEOperator":
        X = R_obs.tocsr().astype(np.float64)
        if binary:
            X.data[:] = 1.0
        G = (X.T @ X).toarray()
        G[np.diag_indices_from(G)] += lam
        P = np.linalg.inv(G)
        B = -P / np.diag(P)[None, :]
        np.fill_diagonal(B, 0.0)
        return cls(B, K)

    def fixed_scores_user(self, row_idx, row_val):
        return row_val @ self.W[row_idx]

    def var_bounds_user(self, obs_idx):
        Wo = self.W[obs_idx]
        pos = self.colpos - np.maximum(Wo, 0).sum(axis=0)
        neg = self.colneg - np.minimum(Wo, 0).sum(axis=0)
        return pos + self.K * neg, self.K * pos + neg

    def block(self, rows, cols):
        return self.W[np.ix_(rows, cols)]

    def rows_dense(self, rows):
        return self.W[rows]

    def embedding_cosine(self, items):
        E = self.col_unit[items]
        return E @ E.T

    def save(self, path):
        np.save(path, self.W.astype(np.float32))

    @classmethod
    def load(cls, path, K):
        return cls(np.load(path).astype(np.float64), K)


class Imputer:
    """MF rating imputation for the two-stage pipeline (B5):
    tau_hat[u, j] = clip(round(mu_u + (c_u V_c V_c^T)_j), 1, K), from an SVD of the
    user-mean-centred observed matrix."""

    def __init__(self, V: np.ndarray, mu: np.ndarray, K: int):
        self.V, self.mu, self.K = V, mu, K

    @classmethod
    def fit(cls, R_obs: sp.csr_matrix, k_latent: int, K: int, seed: int = 0) -> "Imputer":
        R = R_obs.tocsr().astype(np.float64)
        cnt = np.diff(R.indptr)
        mu = np.asarray(R.sum(axis=1)).ravel() / np.maximum(cnt, 1)
        C = R.copy()
        C.data = C.data - np.repeat(mu, cnt)
        k = min(k_latent, min(R.shape) - 1)
        v0 = np.random.default_rng(seed).standard_normal(min(R.shape))
        _, s, Vt = svds(C, k=k, v0=v0)
        return cls(Vt.T.copy(), mu, K)

    def impute_user(self, u: int, row_idx: np.ndarray, row_val: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(self.impute_user_raw(u, row_idx, row_val)), 1, self.K)

    def impute_user_raw(self, u: int, row_idx: np.ndarray, row_val: np.ndarray) -> np.ndarray:
        """Real-valued prediction (v3 anchors r~), clipped to [1, K]."""
        c = row_val - self.mu[u]
        pred = self.mu[u] + self.V @ (c @ self.V[row_idx])
        return np.clip(pred, 1, self.K)


def get_operator(kind: str, R_obs: sp.csr_matrix, cfg, cache_dir: str, tag: str) -> Operator:
    os.makedirs(cache_dir, exist_ok=True)
    if kind == "cf":
        path = os.path.join(cache_dir, f"{tag}_cf_knn{cfg.k_nn}_{cfg.cf_norm}.npz")
        if os.path.exists(path):
            return CFOperator.load(path, cfg.K)
        op = CFOperator.fit(R_obs, cfg.k_nn, cfg.K, cfg.cf_norm)
        op.save(path)
        return op
    if kind == "mf":
        path = os.path.join(cache_dir, f"{tag}_mf_k{cfg.k_latent}.npz")
        if os.path.exists(path):
            return MFOperator.load(path, cfg.K)
        op = MFOperator.fit(R_obs, cfg.k_latent, cfg.K, seed=cfg.seed)
        op.save(path)
        return op
    if kind == "ease":
        path = os.path.join(cache_dir, f"{tag}_ease_l{cfg.ease_lambda:g}_{cfg.ease_input}.npy")
        if os.path.exists(path):
            return EASEOperator.load(path, cfg.K)
        op = EASEOperator.fit(R_obs, cfg.ease_lambda, cfg.K, binary=cfg.ease_input == "binary")
        op.save(path)
        return op
    raise ValueError(kind)


def get_imputer(R_obs, cfg, cache_dir: str, tag: str) -> Imputer:
    path = os.path.join(cache_dir, f"{tag}_imputer_k{cfg.k_latent}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return Imputer(z["V"], z["mu"], cfg.K)
    imp = Imputer.fit(R_obs, cfg.k_latent, cfg.K, seed=cfg.seed)
    np.savez(path, V=imp.V, mu=imp.mu)
    return imp
