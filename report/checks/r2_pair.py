"""Section 9.3, natural bias (R2): robust / plausible vs point imputation on KuaiRec with never-consumed items in
scope, paired on users, 95% bootstrap CI.   python report/checks/r2_pair.py <results root>/R2_unconsumed_kuairec"""
import glob
import sys
import numpy as np
import pandas as pd
rng = np.random.default_rng(0); R = sys.argv[1] if len(sys.argv) > 1 else "results/R2_unconsumed_kuairec"
def ld(op, tag):
    h = [p for p in glob.glob(f"{R}/*cp_{op}_rv1_*{tag}_N10_M50_*") ]; assert len(h) == 1, (op, tag, h)
    return pd.read_csv(h[0] + "/truth_per_user.csv", usecols=["user_id", "v_slate", "v_star"]).set_index("user_id")
for op in ["cf", "mf", "ease"]:
    b = ld(op, "opt0_wr1_ub1_rdanchor_rshidden+unconsumed_Ai0.5_rob")
    for nm, tag in [("rob1", "opt0_wr1_ub1_rdanchor_rshidden+unconsumed_Ai1_rob"), ("rob2", "opt0_wr1_ub1_rdanchor_rshidden+unconsumed_Ai2_rob"), ("pl1", "opt1_wr1_ub1_rshidden+unconsumed_pl1"), ("pl0.1", "opt1_wr1_ub1_rshidden+unconsumed_pl0.1")]:
        a = ld(op, tag); c = a.index.intersection(b.index); a2, b2 = a.loc[c], b.loc[c]
        m = (a2.v_slate.notna() & b2.v_slate.notna()).to_numpy(); a2, b2 = a2[m], b2[m]
        ra = (a2.v_star - a2.v_slate).to_numpy(); rb = (b2.v_star - b2.v_slate).to_numpy(); vs = b2.v_star.to_numpy()
        idx = rng.integers(0, len(ra), (2000, len(ra))); bs = (ra[idx].sum(1) - rb[idx].sum(1)) / vs[idx].sum(1)
        print(op, nm, "vs point", len(ra), f"{ra.sum()/vs.sum():.4f} vs {rb.sum()/vs.sum():.4f}  diff {(ra.sum()-rb.sum())/vs.sum():+.4f} [{np.quantile(bs,.025):+.4f}, {np.quantile(bs,.975):+.4f}]")
