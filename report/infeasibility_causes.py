"""Table 11: causes of infeasibility under (Opt) on MovieLens-1M, from the minimal repairs that `oprec run` records
for every infeasible user (per_user.csv, column `repairs`: minimal sets of constraint families whose removal restores
feasibility, searched up to size three, e.g. "Cat|Opt" = dropping Cat alone or Opt alone works).

  python report/infeasibility_causes.py --results <results root>/A_ablation_ml1m --out report/data/solving
"""
import argparse
import glob
import os

import pandas as pd

CLASSES = ["Opt x Cat: dropping the genre caps alone fixes it", "Opt x Div: dropping diversity alone fixes it",
           "either Cat or Div alone fixes it", "needs two families relaxed (Cat+Div, Cat+Expl, Div+Expl)",
           "Expl alone fixes it (possibly also Cat/Div)", "infeasible even without (Opt)"]


def classify(repairs: str) -> str:
    sets = [frozenset(s.split("+")) for s in str(repairs).split("|")]
    single = {next(iter(s)) for s in sets if len(s) == 1}
    if "Opt" not in single:
        return CLASSES[5]
    if "Expl" in single:
        return CLASSES[4]
    if {"Cat", "Div"} <= single:
        return CLASSES[2]
    if "Cat" in single:
        return CLASSES[0]
    if "Div" in single:
        return CLASSES[1]
    return CLASSES[3]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="the A_ablation_ml1m study folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows, summary = [], []
    for op in ["cf", "mf", "ease"]:
        p = glob.glob(os.path.join(a.results, f"cp_{op}_rv1_opt1_wr1_ub1_N10_M50_*", "per_user.csv"))[0]
        d = pd.read_csv(p, usecols=["status", "repairs"])
        inf = d[d.status == "INFEASIBLE"]
        cls = inf.repairs.map(classify)
        has_cat = inf.repairs.map(lambda s: any("Cat" in x.split("+") for x in str(s).split("|")))
        summary.append(dict(dataset="ml-1m", operator=op, n_users=len(d), n_infeasible=len(inf),
                            pct_infeasible=round(100 * len(inf) / len(d), 1),
                            pct_cat_in_a_minimal_repair=round(100 * has_cat.mean(), 1),
                            pct_opt_alone_restores=round(100 * (cls != CLASSES[5]).mean(), 1)))
        for c in CLASSES:
            n = int((cls == c).sum())
            if n:
                rows.append(dict(dataset="ml-1m", operator=op, **{"class": c}, n_users=n,
                                 pct_of_infeasible=round(100 * n / len(inf), 1), pct_of_users=round(100 * n / len(d), 2)))
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "infeasibility_causes_ml1m.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "infeasibility_summary_ml1m.csv"), index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
