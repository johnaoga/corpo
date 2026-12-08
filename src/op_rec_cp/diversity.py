"""F5 -- conflict pair set E_sim for the (Div) constraint."""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def conflict_pairs(items: np.ndarray, mode: str, op, item_genres, eta_sim: float) -> list[tuple[int, int]]:
    """Return E_sim restricted to `items` as pairs of *positions* (a < b) in `items`.

    mode "embedding": cosine of operator embeddings (MF: rows of Q; CF: columns of W^CF) > eta_sim
    mode "genre":     items share at least one genre tag
    mode "both":      union of the two
    """
    m = len(items)
    conflict = np.zeros((m, m), dtype=bool)
    if mode in ("embedding", "both"):
        conflict |= op.embedding_cosine(items) > eta_sim
    if mode in ("genre", "both"):
        G = item_genres[items]
        conflict |= (G @ G.T).toarray() > 0
    if mode not in ("embedding", "genre", "both"):
        raise ValueError(f"unknown diversity_mode {mode}")
    a, b = np.nonzero(np.triu(conflict, k=1))
    if m > 1 and len(a) > 0.1 * m * m:
        log.debug("|E_sim| = %d > 10%% of |C|^2 = %d (large conflict set slows CP)", len(a), m * m)
    return list(zip(a.tolist(), b.tolist()))


def global_conflict_density(op, item_genres, mode: str, eta_sim: float, items: np.ndarray) -> float:
    """Fraction of conflicting pairs among `items` (items appearing in at least one C_u)."""
    if len(items) < 2:
        return 0.0
    tot, conf = 0, 0
    for a in range(0, len(items), 1024):
        blk = items[a:a + 1024]
        if mode in ("embedding", "both"):
            S = _cos_block(op, blk, items) > eta_sim
        else:
            S = np.zeros((len(blk), len(items)), bool)
        if mode in ("genre", "both"):
            S |= (item_genres[blk] @ item_genres[items].T).toarray() > 0
        S[np.arange(len(blk)), a + np.arange(len(blk))] = False
        conf += int(S.sum())
        tot += len(blk) * (len(items) - 1)
    frac = conf / tot
    if frac > 0.10:
        log.warning("E_sim density %.1f%% > 10%% of item pairs (mode=%s, eta_sim=%.2f)",
                    100 * frac, mode, eta_sim)
    return frac


def _cos_block(op, rows, cols):
    if hasattr(op, "Q_unit"):
        return op.Q_unit[rows] @ op.Q_unit[cols].T
    if hasattr(op, "col_unit"):
        return op.col_unit[rows] @ op.col_unit[cols].T
    return (op.Wt_unit[rows] @ op.Wt_unit[cols].T).toarray()
