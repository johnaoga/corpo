import glob, os, sys, json
import pandas as pd
R = sys.argv[1]
for study in ["P_pairwise_ml1m", "P_pairwise_goodreads"]:
    rows = []
    for d in glob.glob(os.path.join(R, study, "*", "config.yaml")):
        import yaml
        c = yaml.safe_load(open(d)); rows.append((os.path.dirname(d), c))
    def key(c): return (c.get("operator"), c.get("rate_scope"), c.get("warm_start"), c.get("opt_sort_rules"))
    by = {}
    for p, c in rows: by.setdefault(key(c), {})[bool(c.get("opt_pairwise"))] = p
    for k, v in sorted(by.items(), key=str):
        if True not in v or False not in v: continue
        a = pd.read_csv(os.path.join(v[False], "per_user.csv")); b = pd.read_csv(os.path.join(v[True], "per_user.csv"))
        uid = "user_id" if "user_id" in a else a.columns[0]
        m = a[[uid, "status"]].merge(b[[uid, "status"]], on=uid, suffixes=("_off", "_on"))
        ct = pd.crosstab(m.status_off, m.status_on)
        bad = int(((m.status_off.isin(["OPTIMAL", "FEASIBLE"])) & (m.status_on == "INFEASIBLE")).sum()
                  + ((m.status_off == "INFEASIBLE") & (m.status_on.isin(["OPTIMAL", "FEASIBLE"]))).sum())
        print(study, k, "contradictions:", bad); print(ct.to_string()); print()
