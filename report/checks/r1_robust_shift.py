"""Paired check: robust max-min with box delta vs point imputation (delta 0.5), per anchor shift.
Hypothesis: with monotone scores, rob(delta) at shift s ~= point imputation at shift s - delta."""
import glob
import os
import re
import sys
import numpy as np
import pandas as pd
R = sys.argv[1]
rng = np.random.default_rng(0)
DS = {"kuairec": ("E_semantics_kuairec", "R1_bias_kuairec"), "ml-1m": ("E_semantics_ml1m", "R1_bias_ml1m")}

def find(study, op, d, tag):
    pat = f"{R}/{study}/*cp_{op}_rv1_opt0_wr1_ub1_rdanchor_Ai{d}_{tag}rob_N10_M50_*"
    hits = [h for h in glob.glob(pat) if os.path.isdir(h)]
    assert len(hits) == 1, (pat, hits)
    return hits[0]

def load(path):
    t = pd.read_csv(f"{path}/truth_per_user.csv", usecols=["user_id", "v_slate", "v_star"]).set_index("user_id")
    p = pd.read_csv(f"{path}/per_user.csv", usecols=["user_id", "slate"]).set_index("user_id")
    return t.join(p)

def ratio_diff(a, b, B=2000):
    # normalised regret difference sum(reg_a)/sum(v*) - sum(reg_b)/sum(v*) on common users, bootstrap CI
    ra = (a.v_star - a.v_slate).to_numpy(); rb = (b.v_star - b.v_slate).to_numpy(); vs = a.v_star.to_numpy()
    d = (ra.sum() - rb.sum()) / vs.sum()
    n = len(ra); idx = rng.integers(0, n, (B, n))
    bs = (ra[idx].sum(1) - rb[idx].sum(1)) / vs[idx].sum(1)
    return d, np.quantile(bs, .025), np.quantile(bs, .975), ra.sum() / vs.sum(), rb.sum() / vs.sum()

rows = []
for ds, (e, r1) in DS.items():
    for op in ["cf", "mf", "ease"]:
        get = {}
        for d in ["0.5", "1", "2"]:
            get[(d, "0")] = load(find(e, op, d, ""))
            for s in ["sh+1", "sh-1", "nz1"]:
                get[(d, s)] = load(find(r1, op, d, s + "_"))
        # 1. robust delta vs point imputation at the same shift
        for s in ["sh-1", "0", "sh+1", "nz1"]:
            for d in ["1", "2"]:
                a, b = get[(d, s)], get[("0.5", s)]
                com = a.index.intersection(b.index)
                a2, b2 = a.loc[com], b.loc[com]
                m = (a2.v_slate.notna() & b2.v_slate.notna() & a2.v_star.notna() & b2.v_star.notna()).to_numpy()
                a2, b2 = a2[m], b2[m]
                dd, lo, hi, ra, rb = ratio_diff(a2, b2)
                rows.append(dict(kind="rob_vs_point_same_shift", dataset=ds, op=op, shift=s, delta=d, n=len(a2),
                                 regret_rob=ra, regret_point=rb, diff=dd, lo=lo, hi=hi))
        # 2. identity: rob(delta) at shift s vs point at shift s - delta
        for (d, s, s2) in [("1", "sh+1", "0"), ("1", "0", "sh-1"), ("2", "sh+1", "sh-1")]:
            a, b = get[(d, s)], get[("0.5", s2)]
            com = a.index.intersection(b.index)
            S = lambda x: frozenset(re.findall(r"\d+", str(x)))
            sa, sb = a.loc[com, "slate"].map(S), b.loc[com, "slate"].map(S)
            same = (sa == sb).mean(); ov = np.mean([len(x & y) / max(len(x), 1) for x, y in zip(sa, sb)])
            rows.append(dict(kind="identity", dataset=ds, op=op, shift=f"rob{d}@{s} vs point@{s2}", delta=d,
                             n=len(com), same_slate=same, overlap=ov))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(out[out.kind == "rob_vs_point_same_shift"].drop(columns=["kind", "same_slate", "overlap"], errors="ignore").round(4).to_string(index=False))
print(out[out.kind == "identity"][["dataset", "op", "shift", "n", "same_slate", "overlap"]].round(3).to_string(index=False))
out.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r1_robust_shift.csv"), index=False)
