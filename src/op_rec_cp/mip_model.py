"""Run C -- MIP baseline: the same per-user model as cp_model.add_user, solved by a MIP solver
(pywraplp: SCIP or HiGHS) instead of CP-SAT.

Same data, variables and constraints; only the encoding of the logical parts differs:
  * Rate[u,j]       integer in its (possibly anchored) domain; Lat / Score continuous (they are fixed by
                    equalities with integer coefficients, so integrality is implied).
  * Opt-S/Opt-X     big-M indicators with M taken from the Score domains (Prop. 6.1(v)):
                      Score_p >= theta - (hi_theta - lo_p)(1 - x_p)
                      Score_p <= theta + (hi_p - lo_theta) x_p
  * W-Rate          y => Rate >= t   becomes   Rate >= lo + (t - lo) y   (exact, no big-M needed)
  * Div             x_a + x_b <= 1
Scores are in the same integer units as the CP model (Lambda for CF, 10^6 for MF).
"""
from __future__ import annotations

import math
import time

import numpy as np
from ortools.linear_solver import pywraplp

from .cp_model import Flags, SolveOutcome, UserExtras
from .scoring import ScoredUser

_STATUS = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "MODEL_INVALID",
    pywraplp.Solver.ABNORMAL: "ERROR",
    pywraplp.Solver.MODEL_INVALID: "MODEL_INVALID",
    pywraplp.Solver.NOT_SOLVED: "TIMEOUT",
}


def build_and_solve_mip(su: ScoredUser, ex: UserExtras, cfg, flags: Flags, use_rates: bool,
                        time_limit: float, hint: dict | None = None) -> SolveOutcome:
    t0 = time.perf_counter()
    solver = pywraplp.Solver.CreateSolver(cfg.mip_solver)
    if solver is None:
        raise RuntimeError(f"MIP solver {cfg.mip_solver} not available")
    inf = solver.infinity()
    K = cfg.K
    C = len(su.candidates)
    Neff = min(cfg.N, C)
    rate_by_item: dict[int, object] = {}

    # ---- Rate / Lat / Score --------------------------------------------------
    if use_rates:
        rate = [solver.IntVar(*su.rate_dom(j, K), f"rate_{j}") for j in su.active_rate.tolist()]
        rate_by_item = dict(zip(su.active_rate.tolist(), rate))
        score = []
        if su.cf_terms is not None:                                          # (L-CF)
            for p in range(C):
                pos, coef = su.cf_terms[p]
                if len(pos) == 0:
                    score.append(float(su.score_const[p]))
                    continue
                s = solver.NumVar(float(su.score_lo[p]), float(su.score_hi[p]), f"score_{p}")
                solver.Add(s == float(su.score_const[p]) +
                           solver.Sum([int(c) * rate[q] for q, c in zip(pos.tolist(), coef.tolist())]))
                score.append(s)
        else:                                                                # (L-Lat) + (L-MF)
            lat = []
            for d in range(su.lat_A.shape[0]):
                nz = np.flatnonzero(su.lat_A[d])
                lv = solver.NumVar(float(su.lat_lo[d]), float(su.lat_hi[d]), f"lat_{d}")
                solver.Add(lv == solver.Sum([int(su.lat_A[d, q]) * rate[q] for q in nz.tolist()]))
                lat.append(lv)
            for p in range(C):
                s = solver.NumVar(float(su.score_lo[p]), float(su.score_hi[p]), f"score_{p}")
                nz = np.flatnonzero(su.lat_C[p])
                solver.Add(s == float(su.score_const[p]) +
                           solver.Sum([int(su.lat_C[p, d]) * lat[d] for d in nz.tolist()]))
                score.append(s)
        s_lo = [float(v) for v in su.score_lo]
        s_hi = [float(v) for v in su.score_hi]
    else:
        base = su.score_const if su.score_const is not None else su.obj_coef
        score = [float(v) for v in base]
        s_lo = s_hi = score

    x = [solver.BoolVar(f"x_{p}") for p in range(C)]
    solver.Add(solver.Sum(x) == Neff)                                        # (Card)

    if flags.opt and Neff < C:                                               # (Opt-S) + (Opt-X)
        lo_t, hi_t = min(s_lo), max(s_hi)
        theta = solver.NumVar(lo_t, hi_t, "theta")
        for p in range(C):
            solver.Add(score[p] >= theta - (hi_t - s_lo[p]) * (1 - x[p]))
            solver.Add(score[p] <= theta + (s_hi[p] - lo_t) * x[p])

    if flags.cat:                                                            # (Cat)
        for _, pos in ex.cat_members.items():
            expr = solver.Sum([x[p] for p in pos.tolist()])
            if cfg.cat_lower > 0:
                solver.Add(expr >= cfg.cat_lower)
            if cfg.cat_upper < len(pos):
                solver.Add(expr <= cfg.cat_upper)

    if flags.div:                                                            # (Div)
        for a, b in ex.conflicts:
            solver.Add(x[a] + x[b] <= 1)

    n_y = 0
    ys_by_key = {}
    if flags.expl:                                                           # (Expl) + (W-link) + (W-Rate)
        coupling = use_rates and cfg.expl_rating_coupling
        for p in range(C):
            ys = []
            for j, wt, j_hidden in ex.supports[p]:
                t = 1
                if coupling and j_hidden:
                    t = math.ceil(cfg.eta_rate / wt - 1e-9)
                    if t > su.rate_dom(j, K)[1]:
                        continue
                y = solver.BoolVar(f"y_{p}_{j}")
                lo_j = su.rate_dom(j, K)[0]
                if t > 1 and t > lo_j:
                    r = rate_by_item.get(j)
                    if r is None:
                        r = solver.IntVar(lo_j, su.rate_dom(j, K)[1], f"rate_{j}")
                        rate_by_item[j] = r
                    solver.Add(r >= lo_j + (t - lo_j) * y)
                ys.append(y)
                ys_by_key[(p, j)] = y
            if ys:
                solver.Add(solver.Sum(ys) >= cfg.kappa * x[p])
            else:
                solver.Add(x[p] == 0)
            n_y += len(ys)

    solver.Maximize(solver.Sum([int(c) * xv for c, xv in zip(su.obj_coef.tolist(), x)]))
    if hint is not None:
        vs, vals = [], []
        for p, xv in enumerate(x):
            vs.append(xv)
            vals.append(1.0 if p in hint["x"] else 0.0)
        for j, r in rate_by_item.items():
            vs.append(r)
            vals.append(float(hint.get("rate", {}).get(j, su.rate_dom(j, K)[0])))
        for key, yv in ys_by_key.items():
            vs.append(yv)
            vals.append(1.0 if key in hint.get("y", ()) else 0.0)
        solver.SetHint(vs, vals)
    solver.SetTimeLimit(int(1000 * time_limit))
    solver.SetNumThreads(cfg.cp_workers)
    if cfg.mip_solver == "SCIP":
        solver.SetSolverSpecificParametersAsString(f"randomization/randomseedshift = {cfg.seed}\n")
    build_ms = 1000 * (time.perf_counter() - t0)

    st = solver.Solve()
    status = _STATUS.get(st, "UNKNOWN")
    wall = solver.wall_time()
    slate = []
    obj = bound = float("nan")
    if status in ("OPTIMAL", "FEASIBLE"):
        slate = [int(i) for p, i in enumerate(su.candidates.tolist()) if x[p].solution_value() > 0.5]
        obj = solver.Objective().Value()
        bound = solver.Objective().BestBound()
        if len(slate) != Neff:                       # numerical failure of the MIP solution
            status = "ERROR"
    out = SolveOutcome(status, [slate], float(wall), build_ms, solver.NumVariables(),
                       solver.NumConstraints(), [None])
    out.objective, out.best_bound, out.n_y = obj, bound, n_y
    return out
