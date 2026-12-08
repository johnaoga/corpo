"""F3 -- score precomputation, dominance check (Cor. 6.6), candidate sets (Prop. 6.5),
ActiveRate_u and the integer (Lambda-scaled) linking data used by the CP model."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .operators import CFOperator, MFOperator, Operator


@dataclass
class ScoredUser:
    user_id: int
    candidates: np.ndarray                 # C_u (item indices), size <= M
    fixed: np.ndarray                      # R_fixed[u, C_u] (rating units, float)
    lb_var: np.ndarray                     # LB^var[u, C_u]
    ub_var: np.ndarray                     # UB^var[u, C_u]
    dominance_satisfied: bool
    delta: float                           # Delta_u(M)
    gamma: float                           # Gamma_u
    cand_certified: bool                   # C_u provably contains the top-N for every completion
    used_ub_candidates: bool
    obs_idx: np.ndarray                    # Omega_u
    obs_val: np.ndarray
    history: np.ndarray                    # H_u
    hidden: np.ndarray                     # H_u \ Omega_u (consumed, rating unknown)
    active_rate: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    rate_lo: np.ndarray | None = None      # per-item Rate domain (all items); None = [1, K]
    rate_hi: np.ndarray | None = None
    # ---- integer model data ------------------------------------------------
    score_scale: int = 1
    obj_coef: np.ndarray | None = None     # round(SCALE * R_fixed) -- objective
    score_const: np.ndarray | None = None  # fixed part of Score in score units
    score_lo: np.ndarray | None = None     # integer Score domain (Prop. 6.1(v))
    score_hi: np.ndarray | None = None
    cf_terms: list | None = None           # CF: per candidate (positions in active_rate, int coefs)
    lat_A: np.ndarray | None = None        # MF: k x |active_rate| int  (L-Lat)
    lat_C: np.ndarray | None = None        # MF: |C_u| x k int          (L-MF)
    lat_lo: np.ndarray | None = None
    lat_hi: np.ndarray | None = None
    anchor: np.ndarray | None = None       # v3: real-valued anchor r~ per item (all items), for D / budget
    scope: str = "all"                     # v3: "hidden" | "all" (which unobserved items carry Rate variables)

    @property
    def n_active_rate(self) -> int:
        return int(len(self.active_rate))

    def rate_dom(self, j: int, K: int) -> tuple[int, int]:
        if self.rate_lo is None:
            return 1, K
        return int(self.rate_lo[j]), int(self.rate_hi[j])


def rate_domains(cfg, n_items: int, obs_val: np.ndarray, imputed: np.ndarray | None):
    """Rate[u,j] domains anchored to evidence (cfg.rate_domain):
    user_range  -> [min, max] of u's observed ratings;  imputer_pm1 -> [tau_hat-1, tau_hat+1] cap [1,K].
    Returns (lo, hi) over all items, or (None, None) for the full domain [1, K]."""
    K = cfg.K
    if cfg.rate_domain == "full":
        return None, None
    if cfg.rate_domain == "user_range":
        if len(obs_val) == 0:
            return None, None
        lo = np.full(n_items, int(np.min(obs_val)), np.int64)
        hi = np.full(n_items, int(np.max(obs_val)), np.int64)
        return lo, hi
    if cfg.rate_domain == "imputer_pm1":
        t = np.rint(imputed).astype(np.int64)
        return np.clip(t - 1, 1, K), np.clip(t + 1, 1, K)
    if cfg.rate_domain == "anchor":
        # v3 Run B: [r~ - delta, r~ + delta] cap [1, K] around a real-valued anchor r~ (imputer or user mean);
        # if no integer lies in the interval (delta < 0.5), the domain is the rounded anchor.
        if cfg.rate_delta < 0:
            return None, None
        a = np.clip(np.asarray(imputed, np.float64), 1, K)
        lo = np.clip(np.ceil(a - cfg.rate_delta - 1e-9), 1, K).astype(np.int64)
        hi = np.clip(np.floor(a + cfg.rate_delta + 1e-9), 1, K).astype(np.int64)
        r = np.clip(np.rint(a), 1, K).astype(np.int64)
        empty = lo > hi
        lo[empty], hi[empty] = r[empty], r[empty]
        return lo, hi
    raise ValueError(f"unknown rate_domain {cfg.rate_domain}")


def var_bounds_items(op: Operator, J: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """(LB, UB) of sum_{j in J} W_ji Rate_j over all items i, Rate_j in [lo_j, hi_j] (v3 hidden scope)."""
    if len(J) == 0:
        z = np.zeros(op.n_items)
        return z, z.copy()
    B = op.rows_dense(J)                                       # |J| x n
    P, Nn = np.maximum(B, 0.0), np.minimum(B, 0.0)
    lo = lo.astype(np.float64)
    hi = hi.astype(np.float64)
    return lo @ P + hi @ Nn, hi @ P + lo @ Nn


def _topk(values: np.ndarray, pool: np.ndarray, k: int) -> np.ndarray:
    """Indices (from pool) of the k largest values[pool], sorted desc, deterministic ties."""
    v = values[pool]
    order = np.lexsort((pool, -v))
    return pool[order[:k]]


def unconsumed_sample(ds, u: int, cfg) -> np.ndarray:
    """R2: k never-consumed items of u with a known true rating (not in H_u, not test items), seeded by (seed, u).
    They get Rate variables like the hidden items and are removed from the candidate pool."""
    k = int(getattr(cfg, "rate_unconsumed_k", 0))
    if ds.truth is None or k <= 0:
        return np.empty(0, np.int64)
    cons = np.union1d(ds.history(u), ds.test_items(u))
    pool = np.setdiff1d(np.flatnonzero(ds.truth[u] > 0), cons)
    if not len(pool):
        return np.empty(0, np.int64)
    rng = np.random.default_rng([int(cfg.seed), int(u), 2])
    return np.sort(rng.choice(pool, size=min(k, len(pool)), replace=False)).astype(np.int64)


def score_user(op: Operator, ds, u: int, cfg, *, build_int: bool = True,
               fixed_override: np.ndarray | None = None, rate_lo: np.ndarray | None = None,
               rate_hi: np.ndarray | None = None) -> ScoredUser:
    obs_idx = ds.omega(u)
    obs_val = ds.omega_ratings(u)
    hidden = ds.hidden_items(u)
    history = np.union1d(obs_idx, hidden)
    n = op.n_items
    scope = getattr(cfg, "rate_scope", "all")

    if fixed_override is None:
        fixed_all = op.fixed_scores_user(obs_idx, obs_val)
    else:
        fixed_all = fixed_override
    extra = unconsumed_sample(ds, u, cfg) if scope == "hidden+unconsumed" else np.empty(0, np.int64)
    hid_only = np.union1d(np.setdiff1d(hidden, obs_idx), extra)
    if scope in ("hidden", "hidden+unconsumed"):
        # v3: only consumed-but-unrated items carry Rate variables; never-consumed items stay at 0
        lo = rate_lo[hid_only] if rate_lo is not None else np.ones(len(hid_only), np.int64)
        hi = rate_hi[hid_only] if rate_hi is not None else np.full(len(hid_only), cfg.K, np.int64)
        lb_all, ub_all = var_bounds_items(op, hid_only, lo, hi)
    else:
        lb_all, ub_all = op.var_bounds_user(obs_idx)

    eligible = np.setdiff1d(np.arange(n), np.union1d(history, extra), assume_unique=True)
    M = min(cfg.M, len(eligible))

    # ---- dominance condition (Cor. 6.6) -------------------------------------
    # Gamma_u bounds |R_var| for every item: max(UB, -LB). For CF (W >= 0) LB >= 0 and this is
    # exactly the paper's Gamma_u = max_i UB^var[u, i].
    gamma = float(max(ub_all.max(initial=0.0), (-lb_all).max(initial=0.0)))
    srt = np.sort(fixed_all[eligible])[::-1]
    delta = float(srt[M - 1] - srt[M]) if len(srt) > M else float("inf")
    dominance = delta > 2.0 * gamma

    use_ub = bool(cfg.ub_candidate_set and not dominance and fixed_override is None)
    rank_key = fixed_all + ub_all if use_ub else fixed_all
    mix = getattr(cfg, "cand_mix", 0.0)
    if use_ub and mix > 0:
        # v3: mixed candidate rule -- round(mix*M) best fixed scores, the rest by optimistic score
        k1 = int(round(mix * M))
        first = _topk(fixed_all, eligible, k1)
        rest = _topk(rank_key, np.setdiff1d(eligible, first, assume_unique=True), M - k1)
        cand = np.concatenate([first, rest])
    else:
        cand = _topk(rank_key, eligible, M)

    # ---- certificate: top-N under any completion lies in C_u ----------------
    outside = np.setdiff1d(eligible, cand, assume_unique=True)
    lo_c = np.sort(fixed_all[cand] + lb_all[cand])[::-1]
    nth_lo = lo_c[min(cfg.N, len(lo_c)) - 1] if len(lo_c) else -np.inf
    max_out = (fixed_all[outside] + ub_all[outside]).max(initial=-np.inf)
    certified = bool(nth_lo > max_out) if fixed_override is None else True

    su = ScoredUser(user_id=u, candidates=cand, fixed=fixed_all[cand], lb_var=lb_all[cand],
                    ub_var=ub_all[cand], dominance_satisfied=bool(dominance), delta=delta,
                    gamma=gamma, cand_certified=certified, used_ub_candidates=use_ub,
                    obs_idx=obs_idx, obs_val=obs_val, history=history,
                    hidden=hid_only, rate_lo=rate_lo, rate_hi=rate_hi, scope=scope)
    su.obj_coef = np.rint(cfg.SCALE * su.fixed).astype(np.int64)
    if build_int:
        if scope in ("hidden", "hidden+unconsumed"):
            _hidden_link(op, su, cfg)
        elif isinstance(op, CFOperator):
            _cf_link(op, su, cfg)
        elif isinstance(op, MFOperator):
            _mf_link(op, su, cfg)
    return su


def _hidden_link(op: Operator, su: ScoredUser, cfg) -> None:
    """v3 linking for any operator when only hidden items carry Rate variables:
    Score[u,i] = R_fixed[u,i] + sum_{j in H_u minus Omega_u} W_ji Rate[u,j]  (never-consumed j contribute 0).
    Stored in the sparse per-candidate form (cf_terms) used for CF, so the CP model, the warm start, the
    pairwise rule and the evaluation scripts share one code path. Scale: SCALE (CF, as in v2) or
    mf_link_scale^2 (MF / EASE: small dense weights)."""
    K = cfg.K
    s = cfg.SCALE if isinstance(op, CFOperator) else cfg.mf_link_scale ** 2
    J = su.hidden
    if len(J):
        Wc = np.rint(s * op.block(J, su.candidates)).astype(np.int64)   # |J| x C
    else:
        Wc = np.zeros((0, len(su.candidates)), np.int64)
    keep = np.flatnonzero(np.any(Wc != 0, axis=1))
    su.active_rate = J[keep].astype(np.int64)
    comp = Wc[keep].T                                                   # C x S
    su.cf_terms = [(np.flatnonzero(comp[p]), comp[p, np.flatnonzero(comp[p])]) for p in range(len(su.candidates))]
    su.score_scale = s
    su.score_const = np.rint(s * su.fixed).astype(np.int64)
    if isinstance(op, CFOperator):
        su.obj_coef = su.score_const.copy()
    lo = np.array([su.rate_dom(int(j), K)[0] for j in su.active_rate], np.int64)
    hi = np.array([su.rate_dom(int(j), K)[1] for j in su.active_rate], np.int64)
    P, Nn = comp.clip(min=0), comp.clip(max=0)
    su.score_lo = su.score_const + P @ lo + Nn @ hi
    su.score_hi = su.score_const + P @ hi + Nn @ lo


def _cf_link(op: CFOperator, su: ScoredUser, cfg) -> None:
    """(L-CF): Score[u,i] = sum_{j in Omega_u} w_ji r_uj + sum_{j notin Omega_u} w_ji Rate[u,j]."""
    K = cfg.K
    obs_r = dict(zip(su.obs_idx.tolist(), su.obs_val.tolist()))
    const = np.zeros(len(su.candidates), np.int64)
    per_cand = []
    active: dict[int, int] = {}
    for p, i in enumerate(su.candidates):
        js, ws = op.neighbourhood(int(i))
        wi = np.rint(cfg.SCALE * ws).astype(np.int64)
        c = 0
        pos, coef = [], []
        for j, w in zip(js.tolist(), wi.tolist()):
            if w == 0:
                continue
            r = obs_r.get(j)
            if r is not None:
                c += w * int(r)
            else:
                pos.append(active.setdefault(j, len(active)))
                coef.append(w)
        const[p] = c
        per_cand.append((np.array(pos, np.int64), np.array(coef, np.int64)))
    su.active_rate = np.array(sorted(active, key=active.get), np.int64)
    su.cf_terms = per_cand
    su.score_scale = cfg.SCALE
    su.score_const = const
    su.obj_coef = const.copy()                      # consistent integer fixed score
    lo = const.copy()
    hi = const.copy()
    for p, (_, coef) in enumerate(per_cand):
        lo[p] += coef.clip(min=0).sum() + K * coef.clip(max=0).sum()
        hi[p] += K * coef.clip(min=0).sum() + coef.clip(max=0).sum()
    su.score_lo, su.score_hi = lo, hi


def _mf_link(op: MFOperator, su: ScoredUser, cfg) -> None:
    """(L-Lat)+(L-MF) in the orthonormal basis V (W^MF = V V^T = Q (Q^TQ)^{-1} Q^T):
    Lat[l] = sum_{j notin Omega_u} round(s V_jl) Rate[u,j];
    Score[i] = round(s^2 R_fixed[i]) + sum_l round(s V_il) Lat[l].
    Using V instead of Q = V sqrt(S) only rescales each latent coordinate by sqrt(s_l)
    (Lat_V = sqrt(S) Lat_Q); it keeps all integer coefficients on a common scale."""
    K = cfg.K
    s = cfg.mf_link_scale
    unobs = np.setdiff1d(np.arange(op.n_items), su.obs_idx, assume_unique=True)
    A = np.rint(s * op.V[unobs].T).astype(np.int64)          # k x S
    keep = np.any(A != 0, axis=0)
    unobs, A = unobs[keep], A[:, keep]
    C = np.rint(s * op.V[su.candidates]).astype(np.int64)    # M x k
    su.active_rate = unobs
    su.lat_A, su.lat_C = A, C
    su.lat_lo = A.clip(min=0).sum(1) + K * A.clip(max=0).sum(1)
    su.lat_hi = K * A.clip(min=0).sum(1) + A.clip(max=0).sum(1)
    su.score_scale = s * s
    su.score_const = np.rint(s * s * su.fixed).astype(np.int64)
    comp = C @ A                                             # exact integer composite W
    su.score_lo = su.score_const + comp.clip(min=0).sum(1) + K * comp.clip(max=0).sum(1)
    su.score_hi = su.score_const + K * comp.clip(min=0).sum(1) + comp.clip(max=0).sum(1)
