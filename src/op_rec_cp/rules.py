"""v3 propagation rules for (Opt), FA*IR tables, and helpers shared by the CP model and the scripts.

Pairwise margins (review, Sec. 1). With box domains D_k = [lo_k, hi_k] and Score_p = c_p + sum_k A_pk Rate_k,
    gmin[p, q] = min_{tau in D} (Score_p - Score_q) = (c_p - c_q) + sum_k min((A_pk - A_qk) lo_k, (A_pk - A_qk) hi_k)
is exact and separable; shared ratings cancel inside (A_pk - A_qk). gmax[p, q] = -gmin[q, p].

Sort bounds-consistency counting rules (Mehlhorn & Thiel), on the independent score intervals [LB_p, UB_p]:
    theta in [ (N+1)-th largest LB , N-th largest UB ];  UB_p < lb(theta) => x_p = 0;  LB_p > ub(theta) => x_p = 1.
Pairwise counting rules (strict dominance, valid with ties broken freely):
    #{q : gmin[q, p] > 0} >= N        => x_p = 0
    #{q : gmin[p, q] > 0} >= |C| - N  => x_p = 1
    gmin[q, p] > 0                    => (x_p => x_q)
"""
from __future__ import annotations

import math

import numpy as np


def score_matrix(su) -> np.ndarray:
    """Integer coefficients comp[p, q] of Score_p over the active Rate positions q."""
    S = len(su.active_rate)
    if su.cf_terms is not None:
        comp = np.zeros((len(su.candidates), S), np.int64)
        for p, (pos, coef) in enumerate(su.cf_terms):
            comp[p, pos] = coef
        return comp
    if su.lat_A is not None:
        return su.lat_C @ su.lat_A
    return np.zeros((len(su.candidates), 0), np.int64)


def rate_bounds(su, K: int) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([su.rate_dom(int(j), K)[0] for j in su.active_rate], np.int64)
    hi = np.array([su.rate_dom(int(j), K)[1] for j in su.active_rate], np.int64)
    return lo, hi


def pair_gaps(su, K: int, comp: np.ndarray | None = None) -> np.ndarray:
    """gmin[p, q] = min over the Rate box of Score_p - Score_q (exact, integer score units)."""
    if comp is None:
        comp = score_matrix(su)
    lo, hi = rate_bounds(su, K)
    c = su.score_const.astype(np.int64)
    C = len(c)
    g = np.zeros((C, C), np.int64)
    for p in range(C):
        D = comp[p][None, :] - comp                                   # C x S  (row q: A_p - A_q)
        g[p] = c[p] - c + D.clip(min=0) @ lo + D.clip(max=0) @ hi
    np.fill_diagonal(g, 0)
    return g


def interval_bounds(su, use_rates: bool) -> tuple[np.ndarray, np.ndarray]:
    if use_rates and su.score_lo is not None:
        return su.score_lo.astype(np.int64), su.score_hi.astype(np.int64)
    s = su.score_const.astype(np.int64)
    return s, s


def sort_rules(lb: np.ndarray, ub: np.ndarray, N: int):
    """Returns (theta_lo, theta_hi, fix0, fix1) from the Sort bounds-consistency counting rules."""
    C = len(lb)
    lbs = np.sort(lb)[::-1]
    ubs = np.sort(ub)[::-1]
    t_lo = int(lbs[N]) if C > N else int(lbs[-1])
    t_hi = int(ubs[N - 1])
    fix0 = np.flatnonzero(ub < t_lo)
    fix1 = np.flatnonzero(lb > t_hi)
    return t_lo, t_hi, fix0, fix1


def pair_rules(g: np.ndarray, N: int):
    """Returns (fix0, fix1, implications) from strict necessary dominance."""
    C = g.shape[0]
    beats = g > 0                                                     # beats[p, q]: p > q in every completion
    np.fill_diagonal(beats, False)
    nb = beats.sum(axis=0)                                            # how many items necessarily beat p
    fix0 = np.flatnonzero(nb >= N)
    fix1 = np.flatnonzero(beats.sum(axis=1) >= C - N)
    q_idx, p_idx = np.nonzero(beats)                                  # q beats p => x_p -> x_q
    return fix0, fix1, list(zip(p_idx.tolist(), q_idx.tolist()))


# ----------------------------------------------------------------------------- FA*IR (Zehlike et al. 2017)
def fair_mtable(k: int, p: float, alpha: float) -> np.ndarray:
    """m(i) = minimum number of protected items in the top-i, i = 1..k: binomial inverse cdf at alpha."""
    from scipy.stats import binom
    return np.maximum(np.array([int(binom.ppf(alpha, i, p)) for i in range(1, k + 1)], np.int64), 0)


def _fail_prob(m: np.ndarray, p: float) -> float:
    """P(a ranking with i.i.d. Bernoulli(p) protected items violates m(i) at some prefix)."""
    k = len(m)
    dist = np.zeros(k + 1)
    dist[0] = 1.0
    ok_mass = 1.0
    for i in range(1, k + 1):
        nxt = np.zeros(k + 1)
        nxt[1:] += dist[:-1] * p
        nxt += dist * (1 - p)
        nxt[:m[i - 1]] = 0.0                                          # paths that fail at prefix i are removed
        dist = nxt
        ok_mass = dist.sum()
    return 1.0 - ok_mass


def fair_adjusted_alpha(k: int, p: float, alpha: float, iters: int = 40) -> float:
    """Zehlike et al.'s multiple-testing correction: alpha_c such that the overall failure probability of a
    fair ranking over the k prefix tests equals alpha (bisection)."""
    lo, hi = 0.0, alpha
    for _ in range(iters):
        mid = (lo + hi) / 2
        if _fail_prob(fair_mtable(k, p, mid), p) > alpha:
            hi = mid
        else:
            lo = mid
    return lo


_MT_CACHE: dict = {}


def fair_min(k: int, p: float, alpha: float) -> np.ndarray:
    key = (k, round(p, 6), alpha)
    if key not in _MT_CACHE:
        _MT_CACHE[key] = fair_mtable(k, p, fair_adjusted_alpha(k, p, alpha)) if p > 0 else np.zeros(k, np.int64)
    return _MT_CACHE[key]


def fair_genre_lower(shares: dict, N: int, alpha: float) -> dict:
    """cat_rule="fair": L_c = FA*IR minimum for a slate of N with target proportion p_c (u's genre share),
    Bonferroni over the genres tested."""
    d = max(1, sum(1 for v in shares.values() if v > 0))
    return {c: int(fair_min(N, v, alpha / d)[-1]) for c, v in shares.items() if v > 0}


def wrate_t(cfg, wt: float) -> int:
    return math.ceil(cfg.eta_rate / wt - 1e-9)
