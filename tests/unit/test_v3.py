"""v3 additions: pairwise margins, Sort / pairwise counting rules, FA*IR tables, necessary / robust semantics,
quality floor, budget, hidden-scope linking."""
import itertools

import numpy as np

from op_rec_cp.cp_model import Flags, build_and_solve
from op_rec_cp import rules
from .test_cp_constraints import cfg, ex, su_const, with_cf_rates

FO = Flags(cat=False, div=False, exp=False, expl=False, opt=True)


def random_instance(rng, C=6, S=3, K=3):
    fixed = rng.integers(0, 4, C).astype(float)
    su = su_const(fixed)
    terms = []
    for p in range(C):
        ks = rng.choice(S, size=rng.integers(0, S + 1), replace=False)
        terms.append([(int(k), int(rng.integers(-400, 600))) for k in ks])
    su = with_cf_rates(su, terms, list(range(1000, 1000 + S)))
    # domains [1, K] -> recompute score bounds for K
    lo, hi = su.score_const.copy(), su.score_const.copy()
    for k, (_, c) in enumerate(su.cf_terms):
        lo[k] += c.clip(min=0).sum() + K * c.clip(max=0).sum()
        hi[k] += K * c.clip(min=0).sum() + c.clip(max=0).sum()
    su.score_lo, su.score_hi = lo, hi
    return su


def brute(su, N, K):
    """Best objective over (slate, completion) with the slate a top-N set (ties free); None if infeasible."""
    comp = rules.score_matrix(su)
    S = comp.shape[1]
    best = None
    for tau in itertools.product(range(1, K + 1), repeat=S):
        sc = su.score_const + comp @ np.array(tau, np.int64)
        for sl in itertools.combinations(range(len(sc)), N):
            rest = [q for q in range(len(sc)) if q not in sl]
            if min(sc[list(sl)]) >= max(sc[rest]):
                v = int(su.obj_coef[list(sl)].sum())
                best = v if best is None else max(best, v)
    return best


def test_pair_gaps_exact():
    rng = np.random.default_rng(1)
    K = 3
    for _ in range(20):
        su = random_instance(rng, K=K)
        g = rules.pair_gaps(su, K)
        comp = rules.score_matrix(su)
        allsc = [su.score_const + comp @ np.array(t) for t in itertools.product(range(1, K + 1), repeat=comp.shape[1])]
        A = np.array(allsc)
        for p in range(len(su.candidates)):
            for q in range(len(su.candidates)):
                if p != q:
                    assert g[p, q] == (A[:, p] - A[:, q]).min()


def test_rules_preserve_optimum():
    rng = np.random.default_rng(7)
    K, N = 3, 2
    for trial in range(25):
        su = random_instance(rng, K=K)
        ref = brute(su, N, K)
        for sr, pw in ((False, False), (True, False), (False, True), (True, True)):
            c = cfg(K=K, N=N, opt_sort_rules=sr, opt_pairwise=pw)
            out = build_and_solve([su], [ex(len(su.candidates))], c, FO, True, 10)
            if ref is None:
                assert out.status == "INFEASIBLE", (trial, sr, pw)
            else:
                assert out.status == "OPTIMAL" and round(out.objective) == ref, (trial, sr, pw, out.status)


def test_sort_rules_on_fixed_scores():
    lb = np.array([10, 9, 8, 3, 2])
    t_lo, t_hi, f0, f1 = rules.sort_rules(lb, lb, 2)
    assert (t_lo, t_hi) == (8, 9) and list(f0) == [3, 4] and list(f1) == [0]   # items 1, 2 need counting, not bounds


def test_fair_tables():
    m = rules.fair_min(10, 0.5, 0.1)
    assert m[-1] >= 2 and (np.diff(m) >= 0).all()
    a = rules.fair_adjusted_alpha(10, 0.5, 0.1)
    assert a <= 0.1 and abs(rules._fail_prob(rules.fair_mtable(10, 0.5, a), 0.5) - 0.1) < 0.05


def test_necessary_and_robust():
    rng = np.random.default_rng(3)
    K, N = 3, 2
    for _ in range(10):
        su = random_instance(rng, K=K)
        comp = rules.score_matrix(su)
        g = rules.pair_gaps(su, K)
        c = cfg(K=K, N=N, semantics="necessary", rate_vars=True)
        out = build_and_solve([su], [ex(len(su.candidates))], c, Flags(False, False, False, False, False), False, 10)
        if out.status == "OPTIMAL":
            sl = out.slates[0]
            rest = [q for q in range(len(su.candidates)) if q not in sl]
            assert all(g[p, q] >= 0 for p in sl for q in rest)
        c = cfg(K=K, N=N, semantics="robust", rate_vars=True)
        out = build_and_solve([su], [ex(len(su.candidates))], c, Flags(False, False, False, False, False), False, 10)
        taus = [np.array(t) for t in itertools.product(range(1, K + 1), repeat=comp.shape[1])]
        best = max(min(int((su.score_const + comp @ t)[list(sl)].sum()) for t in taus)
                   for sl in itertools.combinations(range(len(su.candidates)), N))
        assert out.status == "OPTIMAL" and round(out.objective) == best


def test_floor_one_equals_opt():
    rng = np.random.default_rng(11)
    K, N = 3, 2
    for _ in range(10):
        su = random_instance(rng, K=K)
        su.score_const += 10000          # positive scores: the floor is a relaxation of (Opt)
        su.score_lo += 10000
        su.score_hi += 10000
        a = build_and_solve([su], [ex(len(su.candidates))], cfg(K=K, N=N), FO, True, 10)
        b = build_and_solve([su], [ex(len(su.candidates))], cfg(K=K, N=N, opt_floor=0.999), FO, True, 10)
        if a.status == "OPTIMAL":
            assert b.status == "OPTIMAL" and b.objective >= a.objective


def test_anchor_shift_noise():
    """R1: shift/noise move the anchor (clipped to [1, K]), leave default ids unchanged, and are dropped when
    the anchor is not used."""
    from types import SimpleNamespace
    from op_rec_cp.config import make_config
    from op_rec_cp.run import anchor_values
    base = dict(dataset="ml-1m", rate_domain="anchor", rate_delta=1.0, rate_anchor="user_mean", name="t")
    c0 = make_config(base)
    assert make_config({**base, "rate_anchor_shift": 0.0}).condition_id() == c0.condition_id()
    c1 = make_config({**base, "rate_anchor_shift": 1.0})
    assert "_sh+1_" in c1.condition_id() and c1.condition_id() != c0.condition_id()
    assert make_config({**base, "rate_delta": -1.0, "rate_anchor_shift": 1.0}).rate_anchor_shift == 0.0
    assert make_config({**base, "rate_vars": False, "rate_anchor_shift": 1.0}).rate_anchor_shift == 0.0
    assert make_config({"dataset": "ml-1m", "plaus_lambda": 0.1, "rate_anchor_shift": -1.0}).rate_anchor_shift == -1.0
    ds = SimpleNamespace(n_items=4, omega=lambda u: np.array([0, 1]), omega_ratings=lambda u: np.array([4.0, 5.0]))
    assert np.allclose(anchor_values(c0, ds, None, 0), 4.5)
    assert np.allclose(anchor_values(c1, ds, None, 0), 5.0)                     # 5.5 clipped to K = 5
    cm = make_config({**base, "rate_anchor_shift": -1.0})
    assert np.allclose(anchor_values(cm, ds, None, 0), 3.5)
    cn = make_config({**base, "rate_anchor_noise": 1.0})
    a, b = anchor_values(cn, ds, None, 3), anchor_values(cn, ds, None, 3)
    assert np.array_equal(a, b) and not np.allclose(a, 4.5) and a.min() >= 1 and a.max() <= 5
    assert not np.array_equal(a, anchor_values(cn, ds, None, 4))


def test_unconsumed_sample():
    """R2: k never-consumed items with a known truth, outside history and test items, seeded by (seed, u)."""
    from types import SimpleNamespace
    from op_rec_cp.config import make_config
    from op_rec_cp.scoring import unconsumed_sample
    truth = np.zeros((2, 40), np.int64)
    truth[0, ::2] = 3                                       # even items have a known truth
    ds = SimpleNamespace(truth=truth, history=lambda u: np.array([0, 2, 4]), test_items=lambda u: np.array([6, 7]))
    c = make_config({"dataset": "kuairec", "rate_scope": "hidden+unconsumed", "rate_unconsumed_k": 5})
    s = unconsumed_sample(ds, 0, c)
    assert len(s) == 5 and np.all(s % 2 == 0) and not set(s.tolist()) & {0, 2, 4, 6}
    assert np.array_equal(s, unconsumed_sample(ds, 0, c))
    assert len(unconsumed_sample(ds, 1, c)) == 0            # no known truth for user 1
    h = make_config({"dataset": "kuairec", "rate_unconsumed_k": 5})
    assert h.rate_unconsumed_k == 20 and h.condition_id() == make_config({"dataset": "kuairec"}).condition_id()
    assert "_rshidden+unconsumed" in c.condition_id()
