"""Warm start (solution hint) for the combined model.

The CP model is unchanged; we only give CP-SAT a hint. Without it, single-worker CP-SAT
thrashes on MF instances (thousands of Rate variables tied by exact large-coefficient
equalities) and often finds no first solution within the time limit.

1. x*  = optimal slate of the cheap fixed-score selection model (same constraints, no Opt), restricted
         to explanation supports that W-Rate leaves usable and to slates closed under score dominance.
2. tau = LP witness (HiGHS): completion in [lb_j, ub_j] (Rate domain) that makes x* a top-N set with maximum
         margin  (Score_i - theta >= delta for i in x*,  theta - Score_i >= delta otherwise);
         W-Rate lower bounds of the chosen explanation supports are respected.
3. tau is rounded; Lat / Score / theta / y hints are derived from it.
4. If tau does not make x* top-N, x* is excluded and steps 1-3 repeat (at most MAX_HINT_ROUNDS).
The hint may still be infeasible; CP-SAT then simply repairs/searches.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog


MAX_HINT_ROUNDS = 8


def wrate_threshold(cfg, wt: float, j_hidden: bool) -> int:
    return math.ceil(cfg.eta_rate / wt - 1e-9) if (cfg.expl_rating_coupling and j_hidden) else 1


def usable_supports(su, ex, cfg) -> list:
    """Explanation supports whose W-Rate threshold fits the Rate domain of the supporting item."""
    return [[(j, wt, h) for j, wt, h in sup if wrate_threshold(cfg, wt, h) <= su.rate_dom(j, cfg.K)[1]]
            for sup in ex.supports]


def dominance_implications(su, cfg) -> list[tuple[int, int]]:
    """(a, b) such that Score_b > Score_a for every completion in the Rate domains: under (Opt-X), selecting
    a forces selecting b."""
    comp = score_matrix(su)
    lo = np.array([su.rate_dom(j, cfg.K)[0] for j in su.active_rate.tolist()], np.int64)
    hi = np.array([su.rate_dom(j, cfg.K)[1] for j in su.active_rate.tolist()], np.int64)
    out = []
    for a in range(len(su.candidates)):
        d = comp - comp[a]
        gap = su.score_const - su.score_const[a] + d.clip(min=0) @ lo + d.clip(max=0) @ hi
        out.extend((a, int(b)) for b in np.flatnonzero(gap > 0) if b != a)
    return out


def score_matrix(su) -> np.ndarray:
    """Integer score coefficients comp[p, q] (candidate p, active rate position q)."""
    S = len(su.active_rate)
    if su.cf_terms is not None:
        comp = np.zeros((len(su.candidates), S), np.int64)
        for p, (pos, coef) in enumerate(su.cf_terms):
            comp[p, pos] = coef
        return comp
    return su.lat_C @ su.lat_A


def compute_hint(su, ex, cfg, flags, x_star: list[int], use_rates: bool) -> dict:
    """x_star: positions (in su.candidates) of the fixed-score optimal slate."""
    K = cfg.K
    hint = {"x": set(x_star), "rate": {}, "y": set(), "witness": True, "margin": 0.0}
    if not use_rates:
        return hint
    S = len(su.active_rate)
    pos_of = {int(j): q for q, j in enumerate(su.active_rate.tolist())}
    lb = np.array([su.rate_dom(j, K)[0] for j in su.active_rate.tolist()], np.float64)
    ub = np.array([su.rate_dom(j, K)[1] for j in su.active_rate.tolist()], np.float64)
    extra_rate = {}
    coupling = cfg.expl_rating_coupling
    # explanation supports for the hinted slate (prefer observed / cheapest supports)
    if flags.expl:
        for p in x_star:
            usable = []
            for j, wt, j_hidden in ex.supports[p]:
                t = wrate_threshold(cfg, wt, j_hidden)
                if j_hidden:
                    t = max(t, su.rate_dom(j, K)[0]) if coupling else t
                if t <= su.rate_dom(j, K)[1]:
                    usable.append((t, j))
            usable.sort(key=lambda c: c[0])
            for t, j in usable[:cfg.kappa]:                # (Expl) needs kappa supports
                hint["y"].add((p, j))
                if t > 1:
                    if j in pos_of:
                        lb[pos_of[j]] = max(lb[pos_of[j]], t)
                    else:
                        extra_rate[j] = max(extra_rate.get(j, 1), t)
    tau = lb.copy()
    if flags.opt and S > 0 and len(x_star) < len(su.candidates):
        comp = score_matrix(su).astype(np.float64) / su.score_scale
        const = su.score_const.astype(np.float64) / su.score_scale
        sel = np.zeros(len(su.candidates), bool)
        sel[x_star] = True
        # variables [tau (S), theta, delta]; minimise -delta
        A = np.zeros((len(sel), S + 2))
        b = np.zeros(len(sel))
        A[sel, :S] = -comp[sel]
        A[sel, S] = 1.0
        A[sel, S + 1] = 1.0
        b[sel] = const[sel]
        A[~sel, :S] = comp[~sel]
        A[~sel, S] = -1.0
        A[~sel, S + 1] = 1.0
        b[~sel] = -const[~sel]
        c = np.zeros(S + 2)
        c[S + 1] = -1.0
        bounds = [(lb[q], ub[q]) for q in range(S)] + [(None, None), (None, float(K))]
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if res.status == 0:
            tau = np.clip(np.rint(res.x[:S]), lb, ub)
    if flags.opt and len(x_star) < len(su.candidates):
        sc = su.score_const + (score_matrix(su) @ tau.astype(np.int64) if S > 0 else 0)
        rest = np.delete(sc, x_star)
        hint["margin"] = float(sc[x_star].min() - rest.max()) if len(x_star) else -np.inf
        hint["witness"] = hint["margin"] >= 0
    hint["rate"] = {int(j): int(v) for j, v in zip(su.active_rate.tolist(), tau.tolist())}
    hint["rate"].update(extra_rate)
    return hint
