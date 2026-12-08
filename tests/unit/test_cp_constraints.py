from types import SimpleNamespace

import numpy as np

from op_rec_cp.cp_model import Flags, UserExtras, build_and_solve, diagnose
from op_rec_cp.scoring import ScoredUser


def cfg(**kw):
    d = dict(K=5, N=2, cat_lower=0, cat_upper=1, kappa=1, eta_rate=1.2, expl_rating_coupling=True,
             cp_workers=1, seed=0, diag_time_limit_s=5, exp_low=0.5, exp_high=2.0, time_limit_s=10)
    d.update(kw)
    return SimpleNamespace(**d)


def su_const(fixed, uid=0, items=None, hidden=()):
    fixed = np.asarray(fixed, float)
    items = np.arange(len(fixed)) if items is None else np.asarray(items)
    su = ScoredUser(user_id=uid, candidates=items, fixed=fixed, lb_var=0 * fixed, ub_var=0 * fixed,
                    dominance_satisfied=True, delta=1, gamma=0, cand_certified=True,
                    used_ub_candidates=False, obs_idx=np.array([100]), obs_val=np.array([5.0]),
                    history=np.array(sorted({100, *hidden})), hidden=np.array(sorted(hidden), int))
    su.obj_coef = np.rint(1000 * fixed).astype(np.int64)
    su.score_const = su.obj_coef.copy()
    return su


def with_cf_rates(su, terms, active):
    """terms: per candidate list of (active position, int coef)."""
    su.active_rate = np.array(active)
    su.cf_terms = [(np.array([p for p, _ in t], np.int64), np.array([c for _, c in t], np.int64)) for t in terms]
    lo, hi = su.score_const.copy(), su.score_const.copy()
    for k, (_, c) in enumerate(su.cf_terms):
        lo[k] += c.clip(min=0).sum() + 5 * c.clip(max=0).sum()
        hi[k] += 5 * c.clip(min=0).sum() + c.clip(max=0).sum()
    su.score_lo, su.score_hi = lo, hi
    return su


def ex(n, conflicts=(), cats=None, supports=None):
    return UserExtras(list(conflicts), cats or {}, supports or [[(100, 1.0, False)] for _ in range(n)])


F0 = Flags(cat=False, div=False, exp=False, expl=False, opt=False)


def solve(su, e, c, flags, rates=False):
    return build_and_solve([su], [e], c, flags, rates, c.time_limit_s)


def test_card_selects_topn():
    out = solve(su_const([3, 2, 1]), ex(3), cfg(), F0)
    assert out.status == "OPTIMAL" and sorted(out.slates[0]) == [0, 1]


def test_cat_feasible_and_infeasible():
    f = Flags(cat=True, div=False, exp=False, expl=False, opt=False)
    out = solve(su_const([3, 2, 1]), ex(3, cats={0: np.array([0, 1]), 1: np.array([2])}), cfg(), f)
    assert out.status == "OPTIMAL" and sorted(out.slates[0]) == [0, 2]
    out = solve(su_const([3, 2, 1]), ex(3, cats={0: np.array([0, 1, 2])}), cfg(), f)
    assert out.status == "INFEASIBLE"


def test_div_feasible_and_infeasible():
    f = Flags(cat=False, div=True, exp=False, expl=False, opt=False)
    out = solve(su_const([3, 2, 1]), ex(3, conflicts=[(0, 1)]), cfg(), f)
    assert sorted(out.slates[0]) == [0, 2]
    out = solve(su_const([3, 2, 1]), ex(3, conflicts=[(0, 1), (0, 2), (1, 2)]), cfg(), f)
    assert out.status == "INFEASIBLE"


def test_expl_wlink():
    f = Flags(cat=False, div=False, exp=False, expl=True, opt=False)
    e = ex(3, supports=[[(100, 0.9, False)], [], []])
    assert solve(su_const([1, 2, 3]), e, cfg(N=1), f).slates[0] == [0]
    assert solve(su_const([1, 2, 3]), e, cfg(N=2), f).status == "INFEASIBLE"


def test_optimality_pipeline_infeasible_combined_feasible():
    """Fixed scores: top-2 = {0,1} conflicts -> Opt+Div infeasible. With a Rate variable lowering
    item 1 the combined model finds the slate {0,2} that is top-2 under some completion."""
    f = Flags(cat=False, div=True, exp=False, expl=False, opt=True)
    su = su_const([3, 2.5, 2])
    e = ex(3, conflicts=[(0, 1)])
    assert solve(su, e, cfg(), f).status == "INFEASIBLE"
    assert diagnose([su], [e], cfg(), f, False) == "Div+Opt"
    su = su_const([3, 2.5, 2])
    su.score_const = np.array([3000, 0, 2000])
    with_cf_rates(su, [[], [(0, 1000)], []], [50])          # Score1 = 1000 * Rate in [1000, 5000]
    out = solve(su, e, cfg(), f, rates=True)
    assert out.status == "OPTIMAL" and sorted(out.slates[0]) == [0, 2]
    # without Opt the plain selection is feasible too
    assert solve(su_const([3, 2.5, 2]), e, cfg(), Flags(False, True, False, False, False)).status == "OPTIMAL"


def test_wrate_coupling_backward_propagation():
    """Item 0 is only explainable through hidden item 7 with W~ = 0.3: coupling forces
    Rate[7] >= ceil(1.2/0.3) = 4, but Opt needs Score0 = 6000 - 1000 Rate[7] >= 2500 (Rate <= 3)."""
    f = Flags(cat=False, div=False, exp=False, expl=True, opt=True)

    def build():
        su = su_const([3, 2.5], hidden=(7,))
        su.score_const = np.array([6000, 2500])
        return with_cf_rates(su, [[(0, -1000)], []], [7])

    e = ex(2, supports=[[(7, 0.3, True)], []])
    assert solve(build(), e, cfg(N=1), f, rates=True).status == "INFEASIBLE"
    assert solve(build(), e, cfg(N=1, expl_rating_coupling=False), f, rates=True).status == "OPTIMAL"
    # higher weight -> threshold ceil(1.2/0.6) = 2 <= 3 -> feasible with coupling
    e2 = ex(2, supports=[[(7, 0.6, True)], []])
    assert solve(build(), e2, cfg(N=1), f, rates=True).status == "OPTIMAL"


def test_rate_domain_anchoring():
    """Anchored Rate domains: W-Rate drops a hidden support whose threshold exceeds the upper bound,
    and a raised lower bound propagates into Score (Opt then excludes the item)."""
    from op_rec_cp.scoring import rate_domains
    lo, hi = rate_domains(SimpleNamespace(K=5, rate_domain="user_range"), 10, np.array([2.0, 3.0]), None)
    assert lo[0] == 2 and hi[0] == 3
    lo, hi = rate_domains(SimpleNamespace(K=5, rate_domain="imputer_pm1"), 3, None, np.array([1.0, 3.0, 5.0]))
    assert lo.tolist() == [1, 2, 4] and hi.tolist() == [2, 4, 5]
    f = Flags(cat=False, div=False, exp=False, expl=True, opt=False)

    def build(lo7, hi7):
        su = su_const([3, 2.5], hidden=(7,))
        su.rate_lo, su.rate_hi = np.full(10, lo7), np.full(10, hi7)
        return with_cf_rates(su, [[(0, 1000)], []], [7])

    e = ex(2, supports=[[(7, 0.3, True)], [(100, 1.0, False)]])   # item 0 needs Rate[7] >= 4
    out = solve(build(1, 5), e, cfg(N=1), f, rates=True)
    assert out.status == "OPTIMAL" and out.slates[0] == [0]
    out = solve(build(1, 3), e, cfg(N=1), f, rates=True)           # support cut: t = 4 > hi = 3
    assert out.status == "OPTIMAL" and out.slates[0] == [1]
    assert solve(build(1, 3), e, cfg(N=1, expl_rating_coupling=False), f, rates=True).slates[0] == [0]
    # Opt: Score0 = 6000 - 1000 Rate[7] must reach Score1 = 2500 -> needs Rate[7] <= 3; lo = 4 forbids it
    fo = Flags(cat=False, div=False, exp=False, expl=False, opt=True)

    def build2(lo7, hi7):
        su = su_const([3, 2.5], hidden=(7,))
        su.score_const = np.array([6000, 2500])
        su.rate_lo, su.rate_hi = np.full(10, lo7), np.full(10, hi7)
        return with_cf_rates(su, [[(0, -1000)], []], [7])

    assert solve(build2(1, 5), ex(2), cfg(N=1, time_limit_s=5), fo, rates=True).status == "OPTIMAL"
    out = solve(build2(4, 5), ex(2), cfg(N=1), fo, rates=True)
    assert out.status == "OPTIMAL" and out.slates[0] == [1]


def test_exposure_global_quota():
    f = Flags(cat=False, div=False, exp=True, expl=False, opt=False)
    sus = [su_const([3, 1], uid=0, items=[0, 1]), su_const([3, 1], uid=1, items=[0, 1])]
    exs = [ex(2), ex(2)]
    prov = np.array([0, 1])
    shares = np.array([0.5, 0.5])
    out = build_and_solve(sus, exs, cfg(N=1, exp_low=1.0), f, False, 10, prov, shares)
    assert out.status == "OPTIMAL"
    assert sorted(s[0] for s in out.slates) == [0, 1]                # one slot per provider
    out = build_and_solve(sus, exs, cfg(N=1, exp_low=2.0), f, False, 10, prov, shares)
    assert out.status == "INFEASIBLE"                                 # L_p = 2 each but only 2 slots in total
    out = build_and_solve(sus, exs, cfg(N=1, exp_low=0.0, exp_high=1.0), f, False, 10, prov, shares)
    assert out.status == "OPTIMAL"


def test_mip_matches_cp_on_toy_instances():
    """Run C: the MIP encoding (big-M Opt-X, linearised W-Rate) gives the same status/slate as CP-SAT."""
    from op_rec_cp.mip_model import build_and_solve_mip
    fo = Flags(cat=False, div=False, exp=False, expl=True, opt=True)

    def build(w=0.3):
        su = su_const([3, 2.5], hidden=(7,))
        su.score_const = np.array([6000, 2500])
        return with_cf_rates(su, [[(0, -1000)], []], [7]), ex(2, supports=[[(7, w, True)], []])

    for solver in ("SCIP", "HIGHS"):
        for w, coupling in ((0.3, True), (0.3, False), (0.6, True)):
            c = cfg(N=1, expl_rating_coupling=coupling, mip_solver=solver)
            su, e = build(w)
            ref = solve(su, e, c, fo, rates=True)
            su, e = build(w)
            out = build_and_solve_mip(su, e, c, fo, True, 10)
            assert out.status == ref.status and out.slates == ref.slates, (solver, w, coupling)
        # fixed scores + Div + Card
        f = Flags(cat=False, div=True, exp=False, expl=False, opt=False)
        c = cfg(mip_solver=solver)
        e = ex(3, conflicts=[(0, 1)])
        out = build_and_solve_mip(su_const([3, 2, 1]), e, c, f, False, 10)
        assert out.status == "OPTIMAL" and sorted(out.slates[0]) == [0, 2]


def test_warm_start_respects_wrate_kappa_and_dominance():
    """The hint selection drops supports W-Rate cuts, hints kappa supports, and never picks a dominated item."""
    from op_rec_cp.warm_start import compute_hint, dominance_implications, usable_supports
    c = cfg(N=1, eta_rate=3.0)
    su = with_cf_rates(su_const([3, 2.5], hidden=(7,)), [[(0, 1000)], []], [7])
    e = ex(2, supports=[[(7, 0.3, True), (100, 1.0, False)], [(100, 1.0, False)]])
    assert usable_supports(su, e, c)[0] == [(100, 1.0, False)]           # t = 10 > K
    c2 = cfg(N=1, eta_rate=1.2, kappa=2)
    e2 = ex(2, supports=[[(7, 0.6, True), (100, 1.0, False)], [(100, 1.0, False)]])
    h = compute_hint(su, e2, c2, Flags(False, False, False, True, False), [0], True)
    assert h["y"] == {(0, 7), (0, 100)} and h["rate"][7] >= 2
    dom = with_cf_rates(su_const([3, 2.5], hidden=(7,)), [[(0, 100)], [(0, 100)]], [7])
    dom.score_const = np.array([5000, 1000])
    assert dominance_implications(dom, cfg()) == [(1, 0)]


def test_ease_closed_form_stationarity():
    """B = I - P diagMat(1/diag P) solves min ||X - XB||^2 + lam ||B||^2 s.t. diag(B) = 0:
    diag(B) = 0 and the off-diagonal gradient (G + lam I) B - G vanishes."""
    import numpy as np
    import scipy.sparse as sp
    from op_rec_cp.operators import EASEOperator
    rng = np.random.default_rng(0)
    R = sp.csr_matrix(rng.integers(0, 6, size=(40, 12)) * (rng.random((40, 12)) < 0.4))
    for binary in (True, False):
        op = EASEOperator.fit(R, 3.0, 5, binary=binary)
        X = R.toarray().astype(float)
        if binary:
            X = (X > 0).astype(float)
        G = X.T @ X
        B = op.W
        assert np.allclose(np.diag(B), 0)
        grad = (G + 3.0 * np.eye(12)) @ B - G
        off = grad - np.diag(np.diag(grad))
        assert np.abs(off).max() < 1e-8
        # fixed scores follow the R W convention; variable bounds bracket every completion
        obs = np.array([0, 3, 5])
        s = op.fixed_scores_user(obs, np.array([5.0, 1.0, 3.0]))
        assert np.allclose(s, np.array([5.0, 1.0, 3.0]) @ B[obs])
        lb, ub = op.var_bounds_user(obs)
        unobs = np.setdiff1d(np.arange(12), obs)
        for _ in range(50):
            tau = rng.integers(1, 6, size=len(unobs))
            v = tau @ B[unobs]
            assert np.all(v >= lb - 1e-9) and np.all(v <= ub + 1e-9)


def test_ease_rejects_rate_vars():
    import pytest
    from op_rec_cp.config import make_config
    with pytest.raises(ValueError):
        make_config({"operator": "ease", "rate_vars": True, "rate_scope": "all"})
    assert make_config({"operator": "ease", "rate_vars": True}).condition_id().startswith("cp_ease_rv1")
    c = make_config({"operator": "ease", "rate_vars": False})
    assert c.condition_id().startswith("cp_ease_rv0")


def test_pairwise_margin_is_exact_and_beats_interval():
    """min over the box of s_j - s_i equals midpoint gap minus the h-weighted L1 distance, is attained at a
    vertex, and is never below LB_j - UB_i."""
    from itertools import product
    rng = np.random.default_rng(1)
    for _ in range(30):
        S = 4
        A = rng.normal(size=(2, S))
        f = rng.normal(size=2)
        lo = rng.integers(1, 3, size=S).astype(float)
        hi = lo + rng.integers(0, 3, size=S)
        mid, h = (lo + hi) / 2, (hi - lo) / 2
        smid = f + A @ mid
        pw = smid[0] - smid[1] - np.sum(h * np.abs(A[0] - A[1]))
        brute = min(f[0] - f[1] + (A[0] - A[1]) @ np.array(v) for v in product(*zip(lo, hi)))
        r = np.abs(A) @ h
        assert abs(pw - brute) < 1e-9
        assert pw >= (smid[0] - r[0]) - (smid[1] + r[1]) - 1e-12


def test_opt_dominance_cuts_keep_the_optimum():
    """x_a => x_b cuts from the pairwise test never change status or objective of the (Opt) model."""
    from op_rec_cp.warm_start import dominance_implications
    fo = Flags(cat=False, div=True, exp=False, expl=False, opt=True)
    rng = np.random.default_rng(3)
    for trial in range(20):
        C = 5
        su = su_const(list(rng.uniform(1, 3, size=C)))
        su.score_const = rng.integers(0, 4000, size=C).astype(np.int64)
        terms = [[(q, int(rng.integers(0, 800))) for q in range(3)] for _ in range(C)]
        su = with_cf_rates(su, terms, [11, 12, 13])
        c = cfg(N=2)
        conf = [(0, 1)] if trial % 2 else []
        ref = solve(su, ex(C, conflicts=conf), c, fo, rates=True)
        e = ex(C, conflicts=conf)
        e.opt_implies = dominance_implications(su, c)
        out = solve(su, e, c, fo, rates=True)
        assert out.status == ref.status
        if ref.status == "OPTIMAL":
            assert abs(out.objective - ref.objective) < 1e-6
