"""F4/F9 -- OR-Tools CP-SAT model (Section 7.3) and infeasibility diagnosis.

Variable families: Rate[u,j] (ActiveRate_u), Lat[u,l] (MF), Score[u,i], x[u,i], y[u,i,j].
Constraints: L-CF | L-Lat+L-MF, Opt-S/Opt-X, Card, Cat, Div, Exp, Expl, W-link, W-Rate.

Opt-S/Opt-X encoding (CP-SAT has no Sort global constraint): an integer threshold theta_u with
    x_ui = 1  =>  Score[u,i] >= theta_u        x_ui = 0  =>  Score[u,i] <= theta_u
together with (Card) sum_i x_ui = N. Any solution selects N items whose scores are all >= every
non-selected score, i.e. {i : x_ui = 1} is a top-N set of Score[u, C_u] (ties broken freely), and
theta_u lies between the N-th and (N+1)-th sorted score -- exactly the semantics of
Sort(Score, SortedScore), theta_u = SortedScore[|C_u|-N+1] with x_ui = 1 <=> Score >= theta_u.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from ortools.sat.python import cp_model

from .diversity import conflict_pairs
from .scoring import ScoredUser

STATUS = {
    cp_model.OPTIMAL: "OPTIMAL",
    cp_model.FEASIBLE: "FEASIBLE",
    cp_model.INFEASIBLE: "INFEASIBLE",
    cp_model.MODEL_INVALID: "MODEL_INVALID",
    cp_model.UNKNOWN: "TIMEOUT",
}
SOLVED = ("OPTIMAL", "FEASIBLE")


@dataclass
class Flags:
    """Which constraint families are posted (toggled during infeasibility diagnosis)."""
    cat: bool
    div: bool
    exp: bool
    expl: bool
    opt: bool
    prot: bool = False                  # v3: FA*IR protected-group minimum

    @classmethod
    def from_cfg(cls, cfg):
        return cls(cfg.category, cfg.diversity, cfg.provider_exposure, cfg.explanation, cfg.optimality,
                   getattr(cfg, "protected", "none") != "none")

    def without(self, name):
        d = dict(self.__dict__)
        d[name] = False
        return Flags(**d)


@dataclass
class UserVars:
    su: ScoredUser
    x: list
    score: list
    rate: list = field(default_factory=list)
    rate_by_item: dict = field(default_factory=dict)
    lat: list = field(default_factory=list)
    theta: object = None
    y: dict = field(default_factory=dict)
    n_y: int = 0
    n_conflicts: int = 0
    n_explainable: int = 0
    stats: dict = field(default_factory=dict)      # v3: root fixings / posted rule counts
    plaus: list = field(default_factory=list)      # v3: deviation variables (tenths of a rating)
    robust_terms: list = field(default_factory=list)  # v3: z_k of the max-min objective


@dataclass
class UserExtras:
    """Per-user data that does not depend on the CP flags (computed once)."""
    conflicts: list
    cat_members: dict
    supports: list = field(default_factory=list)   # per candidate: list of (item j, wtilde, j_hidden)
    # used only by the warm-start selection model (never by the model being evaluated):
    implies: list = field(default_factory=list)    # (a, b): x[a] => x[b]
    nogoods: list = field(default_factory=list)    # slates (candidate positions) already refuted
    # redundant (Opt) cuts of the evaluated model (cfg.opt_dominance_cuts), posted only while Opt is on:
    opt_implies: list = field(default_factory=list)  # (a, b): Score_b > Score_a for every completion
    # v3
    cat_lower: dict = field(default_factory=dict)  # genre -> FA*IR lower bound (cat_rule="fair")
    protected_pos: list = field(default_factory=list)
    prot_min: int = 0
    quotas: list = field(default_factory=list)       # (positions, lower|None, upper|None): sequential (Exp)


def user_extras(su: ScoredUser, cfg, op, ds, protected=None) -> UserExtras:
    conflicts = (conflict_pairs(su.candidates, cfg.diversity_mode, op, ds.item_genres, cfg.eta_sim)
                 if cfg.diversity else [])
    cat_members = {}
    if cfg.category:
        G = ds.item_genres[su.candidates].tocsc()
        for c in range(G.shape[1]):
            pos = G.indices[G.indptr[c]:G.indptr[c + 1]]
            if len(pos):
                cat_members[c] = pos
    supports = []
    if cfg.explanation:
        H = su.history
        Wt = op.wtilde_block(H, su.candidates) if len(H) else np.zeros((0, len(su.candidates)))
        hidden = set(su.hidden.tolist())
        for p in range(len(su.candidates)):
            js = np.flatnonzero(Wt[:, p] >= cfg.eta)
            supports.append([(int(H[j]), float(Wt[j, p]), int(H[j]) in hidden) for j in js])
    ex = UserExtras(conflicts, cat_members, supports)
    if cfg.category and getattr(cfg, "cat_rule", "fixed") == "fair":
        # FA*IR-derived lower bounds: target proportion p_c = share of genre c in u's consumption history
        from .rules import fair_genre_lower
        Gh = np.asarray(ds.item_genres[su.history].sum(axis=0)).ravel() if len(su.history) else None
        if Gh is not None and Gh.sum() > 0:
            shares = {c: float(Gh[c] / len(su.history)) for c in cat_members}
            ex.cat_lower = fair_genre_lower(shares, min(cfg.N, len(su.candidates)), cfg.fair_alpha)
    if getattr(cfg, "protected", "none") != "none" and protected is not None:
        from .rules import fair_min
        ex.protected_pos = np.flatnonzero(protected[su.candidates]).tolist()
        ex.prot_min = int(fair_min(min(cfg.N, len(su.candidates)), cfg.fair_p, cfg.fair_alpha)[-1])
    return ex


def add_user(model: cp_model.CpModel, su: ScoredUser, ex: UserExtras, cfg, flags: Flags,
             tag: str, use_rates: bool) -> UserVars:
    from . import rules
    K = cfg.K
    C = len(su.candidates)
    Neff = min(cfg.N, C)
    sem = getattr(cfg, "semantics", "possible")

    # ---- Rate / Lat / Score --------------------------------------------------
    rate_by_item: dict[int, cp_model.IntVar] = {}
    lat = []
    rate = []
    if use_rates:
        rate = [model.NewIntVar(*su.rate_dom(j, K), f"rate_{tag}_{j}") for j in su.active_rate.tolist()]
        rate_by_item = dict(zip(su.active_rate.tolist(), rate))
        score = []
        if su.cf_terms is not None:                                          # (L-CF) / v3 hidden scope
            for p in range(C):
                pos, coef = su.cf_terms[p]
                if len(pos) == 0:
                    score.append(int(su.score_const[p]))
                    continue
                s = model.NewIntVar(int(su.score_lo[p]), int(su.score_hi[p]), f"score_{tag}_{p}")
                model.Add(s == int(su.score_const[p]) +
                          cp_model.LinearExpr.WeightedSum([rate[q] for q in pos.tolist()], coef.tolist()))
                score.append(s)
        else:                                                                # (L-Lat) + (L-MF)
            k = su.lat_A.shape[0]
            for d in range(k):
                nz = np.flatnonzero(su.lat_A[d])
                lv = model.NewIntVar(int(su.lat_lo[d]), int(su.lat_hi[d]), f"lat_{tag}_{d}")
                model.Add(lv == cp_model.LinearExpr.WeightedSum([rate[q] for q in nz.tolist()],
                                                                su.lat_A[d, nz].tolist()))
                lat.append(lv)
            for p in range(C):
                s = model.NewIntVar(int(su.score_lo[p]), int(su.score_hi[p]), f"score_{tag}_{p}")
                model.Add(s == int(su.score_const[p]) +
                          cp_model.LinearExpr.WeightedSum(lat, su.lat_C[p].tolist()))
                score.append(s)
    else:
        score = [int(v) for v in su.score_const] if su.score_const is not None else \
                [int(v) for v in su.obj_coef]

    x = [model.NewBoolVar(f"x_{tag}_{p}") for p in range(C)]
    uv = UserVars(su=su, x=x, score=score, lat=lat)

    # ---- v3: uncertainty budget (Bertsimas-Sim) and plausibility deviations ----------------
    if use_rates and rate and su.anchor is not None:
        anc = np.clip(su.anchor[su.active_rate], 1, K)
        if getattr(cfg, "rate_budget", -1) >= 0:
            bs = []
            for q, j in enumerate(su.active_rate.tolist()):
                lo_j, hi_j = su.rate_dom(j, K)
                a = int(min(max(round(anc[q]), lo_j), hi_j))
                b = model.NewBoolVar(f"dev_{tag}_{j}")
                model.Add(rate[q] == a).OnlyEnforceIf(b.Not())
                bs.append(b)
            model.Add(sum(bs) <= int(cfg.rate_budget))
            uv.stats["n_budget_vars"] = len(bs)
        if getattr(cfg, "plaus_lambda", 0.0) > 0:
            for q in range(len(rate)):
                a10 = int(round(10 * anc[q]))
                d = model.NewIntVar(0, 10 * K, f"pl_{tag}_{q}")
                model.Add(d >= 10 * rate[q] - a10)
                model.Add(d >= a10 - 10 * rate[q])
                uv.plaus.append(d)

    # ---- (Card) ------------------------------------------------------------------
    model.Add(sum(x) == Neff)

    # ---- (Opt-S) + (Opt-X) ---------------------------------------------------------
    if flags.opt and Neff < C:
        lb, ub = rules.interval_bounds(su, use_rates)
        floor = getattr(cfg, "opt_floor", 1.0)
        if floor < 1.0:
            # v3 quality floor (Biega et al.): some completion gives sum_S Score >= floor * (sum of N largest)
            # sum of N largest = min_{t, s>=0, s_p >= Score_p - t} N t + sum s  (LP duality; t integer suffices)
            lo_all, hi_all = int(lb.min()), int(ub.max())
            span = hi_all - lo_all
            t = model.NewIntVar(lo_all, hi_all, f"t_{tag}")
            vs, ss = [], []
            for p in range(C):
                v = model.NewIntVar(min(0, int(lb[p])), max(0, int(ub[p])), f"v_{tag}_{p}")
                model.Add(v == score[p]).OnlyEnforceIf(x[p])
                model.Add(v == 0).OnlyEnforceIf(x[p].Not())
                s_ = model.NewIntVar(0, max(0, span), f"s_{tag}_{p}")
                model.Add(s_ >= score[p] - t)
                vs.append(v)
                ss.append(s_)
            f100 = int(round(100 * floor))
            model.Add(100 * sum(vs) >= f100 * (Neff * t + sum(ss)))
            uv.stats["floor"] = floor
        else:
            if use_rates:
                lo, hi = int(su.score_lo.min()), int(su.score_hi.max())
            else:
                lo, hi = min(score), max(score)
            if use_rates and getattr(cfg, "opt_sort_rules", False):
                t_lo, t_hi, f0, f1 = rules.sort_rules(lb, ub, Neff)
                lo, hi = max(lo, t_lo), min(hi, t_hi)
                for p in f0.tolist():
                    model.Add(x[p] == 0)
                for p in f1.tolist():
                    model.Add(x[p] == 1)
                uv.stats.update(sort_fix0=len(f0), sort_fix1=len(f1), sort_theta_width=hi - lo)
            theta = model.NewIntVar(lo, max(lo, hi), f"theta_{tag}")
            uv.theta = theta
            for p in range(C):
                model.Add(score[p] >= theta).OnlyEnforceIf(x[p])
                model.Add(score[p] <= theta).OnlyEnforceIf(x[p].Not())
            if use_rates and getattr(cfg, "opt_pairwise", False):
                _pairwise(model, uv, su, cfg, rate, lat, Neff)

    # ---- v3: necessary top-N / robust ------------------------------------------------
    if sem == "necessary" and Neff < C:
        g = rules.pair_gaps(su, K)
        n_cl = 0
        for p in range(C):
            for q in range(C):
                if p != q and g[p, q] < 0:                  # p is not >= q in every completion
                    model.AddBoolOr([x[p].Not(), x[q]])
                    n_cl += 1
        uv.stats["n_necessary_clauses"] = n_cl
    if sem == "robust":
        comp = rules.score_matrix(su)
        lo_r, hi_r = rules.rate_bounds(su, K)
        for k_ in np.flatnonzero(np.any(comp != 0, axis=0)).tolist():
            col = comp[:, k_]
            nz = np.flatnonzero(col)
            bound = int(np.abs(col).sum()) * int(max(abs(lo_r[k_]), abs(hi_r[k_])))
            cexpr = cp_model.LinearExpr.WeightedSum([x[p] for p in nz.tolist()], col[nz].tolist())
            z = model.NewIntVar(-bound, bound, f"z_{tag}_{k_}")
            model.Add(z <= cexpr * int(lo_r[k_]))
            model.Add(z <= cexpr * int(hi_r[k_]))
            uv.robust_terms.append(z)

    # ---- (Cat) --------------------------------------------------------------------
    if flags.cat:
        for c, pos in ex.cat_members.items():
            expr = sum(x[p] for p in pos.tolist())
            low = max(cfg.cat_lower, ex.cat_lower.get(c, 0))
            if low > 0:
                model.Add(expr >= min(low, len(pos)) if getattr(cfg, "cat_rule", "fixed") == "fair" else expr >= low)
            if cfg.cat_upper < len(pos):
                model.Add(expr <= cfg.cat_upper)

    # ---- v3 (Prot): FA*IR minimum of protected items ------------------------------------
    if flags.prot and ex.prot_min > 0:
        model.Add(sum(x[p] for p in ex.protected_pos) >= ex.prot_min)

    # ---- (Div) ---------------------------------------------------------------------
    if flags.div:
        for a, b in ex.conflicts:
            model.AddBoolOr([x[a].Not(), x[b].Not()])
        uv.n_conflicts = len(ex.conflicts)

    for a, b in ex.implies:
        model.AddImplication(x[a], x[b])
    if flags.opt and Neff < C:
        for a, b in ex.opt_implies:
            model.AddImplication(x[a], x[b])
    for slate in ex.nogoods:
        model.Add(sum(x[p] for p in slate) <= len(slate) - 1)

    # ---- sequential (Exp): this user's share of the cumulative provider quotas (run._cp_sequential) ------------
    for pos, lo, hi in ex.quotas:
        expr = sum(x[p] for p in pos)
        if lo is not None and lo > 0:
            model.Add(expr >= int(lo))
        if hi is not None:
            model.Add(expr <= int(hi))
    uv.stats["n_exp_quotas"] = len(ex.quotas)

    # ---- (Expl) + (W-link) + (W-Rate) --------------------------------------------
    if flags.expl:
        coupling = use_rates and cfg.expl_rating_coupling
        certain = sem != "possible" and cfg.expl_rating_coupling and cfg.rate_vars
        for p in range(C):
            ys = []
            for j, wt, j_hidden in ex.supports[p]:          # W-link: only j with W~_ji >= eta
                t = 1
                if certain and j_hidden:
                    # necessary / robust: a hidden support counts only if W-Rate holds in every completion
                    if rules.wrate_t(cfg, wt) > su.rate_dom(j, K)[0]:
                        continue
                if coupling and j_hidden:                     # W-Rate: y => W~_ji Rate[u,j] >= eta_rate
                    t = math.ceil(cfg.eta_rate / wt - 1e-9)
                    if t > su.rate_dom(j, K)[1]:
                        continue                              # support impossible under coupling
                y = model.NewBoolVar(f"y_{tag}_{p}_{j}")
                if t > 1 and t > su.rate_dom(j, K)[0]:
                    r = rate_by_item.get(j)
                    if r is None:
                        r = model.NewIntVar(*su.rate_dom(j, K), f"rate_{tag}_{j}")
                        rate_by_item[j] = r
                    model.Add(r >= t).OnlyEnforceIf(y)
                ys.append(y)
                uv.y[(p, j)] = y
            if ys:
                model.Add(sum(ys) >= cfg.kappa * x[p])
                uv.n_explainable += 1
            else:
                model.Add(x[p] == 0)
            uv.n_y += len(ys)
    uv.rate = list(rate_by_item.values())
    uv.rate_by_item = rate_by_item
    return uv


def _pairwise(model, uv: UserVars, su: ScoredUser, cfg, rate: list, lat: list, Neff: int) -> None:
    """v3 pairwise-margin rule (review Sec. 1): counting rules from strict necessary dominance, the implied
    x_p => x_q, and for every undecided ordered pair the reified margin
        x_p & ~x_q  =>  sum_k (A_pk - A_qk) Rate_k >= c_q - c_p
    written over the Rate variables, so ratings shared by p and q cancel. For the v2 MF linking (rate_scope=all,
    ~3.5k Rate vars) the margin is written over the k latent variables instead (same constraint, Lat-space)."""
    from . import rules
    x = uv.x
    C = len(x)
    comp = rules.score_matrix(su)
    g = rules.pair_gaps(su, cfg.K, comp)
    f0, f1, imp = rules.pair_rules(g, Neff)
    for p in f0.tolist():
        model.Add(x[p] == 0)
    for p in f1.tolist():
        model.Add(x[p] == 1)
    for a, b in imp:
        model.AddImplication(x[a], x[b])
    c = su.score_const.astype(np.int64)
    n_reif = 0
    use_lat = su.cf_terms is None and su.lat_C is not None
    for p in range(C):
        for q in range(C):
            if p == q or g[p, q] >= 0 or -g[q, p] < 0:          # always true, or impossible (covered by imp)
                continue
            if use_lat:
                d = (su.lat_C[p] - su.lat_C[q]).astype(np.int64)
                nz = np.flatnonzero(d)
                expr = cp_model.LinearExpr.WeightedSum([lat[k] for k in nz.tolist()], d[nz].tolist())
            else:
                d = comp[p] - comp[q]
                nz = np.flatnonzero(d)
                expr = cp_model.LinearExpr.WeightedSum([rate[k] for k in nz.tolist()], d[nz].tolist())
            model.Add(expr >= int(c[q] - c[p])).OnlyEnforceIf([x[p], x[q].Not()])
            n_reif += 1
    uv.stats.update(pair_fix0=len(f0), pair_fix1=len(f1), pair_impl=len(imp), pair_reified=n_reif)


def apply_hint(model, uv: UserVars, hint: dict, cfg) -> None:
    """Add a complete, internally consistent hint (x, Rate, Lat, Score, theta, y)."""
    su = uv.su
    xs = hint["x"]
    for p, xv in enumerate(uv.x):
        model.AddHint(xv, 1 if p in xs else 0)
    rate = hint.get("rate", {})
    if uv.rate_by_item:
        K = cfg.K
        tau = np.array([rate.get(j, su.rate_dom(j, K)[0]) for j in su.active_rate.tolist()], np.int64)
        for j, var in uv.rate_by_item.items():
            model.AddHint(var, int(rate.get(j, su.rate_dom(j, K)[0])))
        if su.cf_terms is not None:
            sc = su.score_const.copy()
            for p, (pos, coef) in enumerate(su.cf_terms):
                sc[p] += int(coef @ tau[pos]) if len(pos) else 0
        else:
            latv = su.lat_A @ tau
            for var, v in zip(uv.lat, latv.tolist()):
                model.AddHint(var, int(v))
            sc = su.score_const + su.lat_C @ latv
        for var, v in zip(uv.score, sc.tolist()):
            if not isinstance(var, int):
                model.AddHint(var, int(v))
    else:
        sc = np.array([int(v) for v in uv.score])
    if uv.theta is not None and xs:
        model.AddHint(uv.theta, int(min(sc[p] for p in xs)))
    for key, yv in uv.y.items():
        model.AddHint(yv, 1 if key in hint.get("y", ()) else 0)


def exposure_bounds(shares: np.ndarray, slots: int, cfg) -> tuple[np.ndarray, np.ndarray]:
    L = np.floor(cfg.exp_low * shares * slots).astype(int)
    U = np.ceil(cfg.exp_high * shares * slots).astype(int)
    return L, U


def add_exposure(model, uvs: list[UserVars], provider_of: np.ndarray, shares: np.ndarray, cfg):
    """(Exp) over the users of the model (global quotas scaled to the batch)."""
    slots = sum(min(cfg.N, len(uv.su.candidates)) for uv in uvs)
    L, U = exposure_bounds(shares, slots, cfg)
    terms: dict[int, list] = {}
    for uv in uvs:
        for p, i in enumerate(uv.su.candidates.tolist()):
            terms.setdefault(int(provider_of[i]), []).append(uv.x[p])
    for prov in range(len(shares)):
        t = terms.get(prov, [])
        cap = len(t)
        lo = min(int(L[prov]), cap)         # a lower bound above what candidates offer is clipped
        if lo > 0:
            model.Add(sum(t) >= lo)
        if t and U[prov] < cap:
            model.Add(sum(t) <= int(U[prov]))


@dataclass
class SolveOutcome:
    status: str
    slates: list            # per user: list of item ids (empty if not solved)
    solve_time_ms: float
    build_time_ms: float
    n_vars: int
    n_constraints: int
    uvs: list
    warm_start_ms: float = 0.0
    objective: float = float("nan")
    best_bound: float = float("nan")
    rates: list = field(default_factory=list)   # v3: per user {item: Rate value} of the solution


def warm_start_hints(sus, exs, cfg, flags: Flags, use_rates: bool) -> list[dict | None]:
    """Selection model -> LP witness, repeated while the slate cannot be completed into a top-N set.
    The selection model knows which supports survive W-Rate and which candidates dominate others, so
    its slate is consistent with the combined model. Keeps the best hint found."""
    from .warm_start import MAX_HINT_ROUNDS, compute_hint, dominance_implications, usable_supports
    hints = []
    for su, ex in zip(sus, exs):
        sel = UserExtras(ex.conflicts, ex.cat_members, usable_supports(su, ex, cfg) if use_rates else ex.supports)
        if use_rates and flags.opt:
            sel.implies = dominance_implications(su, cfg)
        best = None
        for _ in range(MAX_HINT_ROUNDS if use_rates and flags.opt else 1):
            base = build_and_solve([su], [sel], cfg, flags.without("opt").without("exp"), False,
                                   min(5.0, cfg.time_limit_s), warm=False)
            if base.status not in SOLVED:
                break
            xs = set(base.slates[0])
            pos = [p for p, i in enumerate(su.candidates.tolist()) if i in xs]
            h = compute_hint(su, ex, cfg, flags, pos, use_rates)
            if best is None or h["margin"] > best["margin"]:
                best = h
            if h["witness"]:
                break
            sel.nogoods.append(pos)
        hints.append(best)
    return hints


def build_and_solve(sus: list[ScoredUser], exs: list[UserExtras], cfg, flags: Flags,
                    use_rates: bool, time_limit: float, provider_of=None, shares=None,
                    warm: bool | None = None, hints: list | None = None) -> SolveOutcome:
    t_ws = time.perf_counter()
    if warm is None:
        warm = getattr(cfg, "warm_start", False) and use_rates
    if hints is None and warm:
        hints = warm_start_hints(sus, exs, cfg, flags, use_rates)
    warm_ms = 1000 * (time.perf_counter() - t_ws)
    t0 = time.perf_counter()
    model = cp_model.CpModel()
    uvs = [add_user(model, su, ex, cfg, flags, f"u{su.user_id}", use_rates) for su, ex in zip(sus, exs)]
    if flags.exp and provider_of is not None:
        add_exposure(model, uvs, provider_of, shares, cfg)
    obj = []
    for uv in uvs:
        if uv.robust_terms:
            # v3 robust: max-min relevance = sum_p c_p x_p + sum_k z_k (score units)
            obj.extend(zip(uv.x, uv.su.score_const.tolist()))
            obj.extend((z, 1) for z in uv.robust_terms)
        elif uv.plaus:
            # v3 plausibility: 100 * (sum fixed x - lambda * sum |Rate - r~|), deviations in tenths
            pen = int(round(10 * cfg.SCALE * cfg.plaus_lambda))
            obj.extend(zip(uv.x, (100 * uv.su.obj_coef).tolist()))
            obj.extend((d, -pen) for d in uv.plaus)
        else:
            obj.extend(zip(uv.x, uv.su.obj_coef.tolist()))
    model.Maximize(cp_model.LinearExpr.WeightedSum([a for a, _ in obj], [int(b) for _, b in obj]))
    if getattr(cfg, "search_strategy", True):
        # branch on selections (best fixed score first), then on Rate; Lat/Score follow by propagation.
        xs = sorted(((c, xv) for uv in uvs for xv, c in zip(uv.x, uv.su.obj_coef.tolist())),
                    key=lambda t: -t[0])
        model.AddDecisionStrategy([xv for _, xv in xs], cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)
        rates = [r for uv in uvs for r in uv.rate]
        if rates:
            model.AddDecisionStrategy(rates, cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE)
    if hints is not None:
        for uv, h in zip(uvs, hints):
            if h is not None:
                apply_hint(model, uv, h, cfg)
    build_ms = 1000 * (time.perf_counter() - t0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = cfg.cp_workers
    solver.parameters.random_seed = cfg.seed
    for k, v in (getattr(cfg, "sat_params", None) or {}).items():
        setattr(solver.parameters, k, v)
    st = solver.Solve(model)
    status = STATUS.get(st, "UNKNOWN")
    slates, rates = [], []
    for uv in uvs:
        if status in SOLVED:
            slates.append([int(i) for p, i in enumerate(uv.su.candidates.tolist())
                           if solver.BooleanValue(uv.x[p])])
            rates.append({int(j): int(solver.Value(v)) for j, v in uv.rate_by_item.items()})
        else:
            slates.append([])
            rates.append({})
    proto = model.Proto()
    out = SolveOutcome(status, slates, 1000 * solver.WallTime(), build_ms,
                       len(proto.variables), len(proto.constraints), uvs, warm_ms)
    out.rates = rates
    if status in SOLVED:
        out.objective, out.best_bound = solver.ObjectiveValue(), solver.BestObjectiveBound()
    return out


DIAG_ORDER = [("cat", "Cat"), ("div", "Div"), ("exp", "Exp"), ("expl", "Expl")]


def diagnose(sus, exs, cfg, flags: Flags, use_rates: bool, provider_of=None, shares=None) -> str:
    """F9: re-solve with constraint families disabled one at a time (Cat -> Div -> Exp -> Expl);
    the first family whose removal restores feasibility is reported as the culprit."""
    if any(len(su.candidates) < cfg.N for su in sus):
        return "Card(|C_u|<N)"
    enabled = [(a, n) for a, n in DIAG_ORDER if getattr(flags, a)]
    undetermined = False
    for attr, name in enabled:
        out = build_and_solve(sus, exs, cfg, flags.without(attr), use_rates,
                              cfg.diag_time_limit_s, provider_of, shares)
        if out.status in SOLVED:
            return name + ("+Opt" if flags.opt else "")
        undetermined |= out.status == "TIMEOUT"
    f = flags
    for attr, _ in enabled:
        f = f.without(attr)
    if len(enabled) > 1:
        out = build_and_solve(sus, exs, cfg, f, use_rates, cfg.diag_time_limit_s, provider_of, shares)
        if out.status in SOLVED:
            return "+".join(n for _, n in enabled) + ("+Opt" if flags.opt else "")
        undetermined |= out.status == "TIMEOUT"
    if flags.opt:
        out = build_and_solve(sus, exs, cfg, f.without("opt"), use_rates, cfg.diag_time_limit_s,
                              provider_of, shares)
        if out.status in SOLVED:
            return "Opt"
    return "undetermined" if undetermined else "unknown"


FAMILIES = [("cat", "Cat"), ("div", "Div"), ("exp", "Exp"), ("expl", "Expl"), ("prot", "Prot"), ("opt", "Opt")]


def repairs(sus, exs, cfg, flags: Flags, use_rates: bool, provider_of=None, shares=None,
            max_size: int = 3) -> str:
    """v3 (Felfernig & Burke): every minimal set of constraint families whose relaxation restores feasibility,
    by increasing size (subset-minimal; supersets of a found repair are skipped). Returned as
    'Cat|Div+Expl' (alternatives separated by '|'); 'none' if no set up to max_size works, '?' parts are
    undetermined (time limit)."""
    import itertools
    enabled = [(a, n) for a, n in FAMILIES if getattr(flags, a)]
    found: list[frozenset] = []
    undetermined = False
    for size in range(1, min(max_size, len(enabled)) + 1):
        for combo in itertools.combinations(enabled, size):
            names = frozenset(n for _, n in combo)
            if any(f <= names for f in found):
                continue
            f = flags
            for a, _ in combo:
                f = f.without(a)
            out = build_and_solve(sus, exs, cfg, f, use_rates, cfg.diag_time_limit_s, provider_of, shares)
            if out.status in SOLVED:
                found.append(names)
            undetermined |= out.status == "TIMEOUT"
    if not found:
        return "undetermined" if undetermined else "none"
    order = {n: k for k, (_, n) in enumerate(FAMILIES)}
    return "|".join("+".join(sorted(s, key=order.get)) for s in sorted(found, key=lambda s: (len(s), sorted(s))))
