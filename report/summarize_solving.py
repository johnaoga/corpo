"""Summary CSVs for the four reviewer questions (model size, pairwise rule, robust encoding, Sort / MiniZinc).
Reads only saved results (no solving); stdlib + PyYAML.

  python scripts/summarize_q1_q4.py --v3 results_for_reviewers/v3_results \
         --sizes results_for_reviewers/analysis/checks/model_size_ml1m.csv --out answers_q1_q4/data
"""

import argparse
import collections
import csv
import glob
import os

import yaml


def quantile(v, q):
    v = sorted(v)
    if not v:
        return ""
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(path, len(rows))


def conds(study):
    for d in sorted(glob.glob(os.path.join(study, "*"))):
        if os.path.exists(os.path.join(d, "config.yaml")) and os.path.exists(os.path.join(d, "per_user.csv")):
            yield d, yaml.safe_load(open(os.path.join(d, "config.yaml")))


def q1(sizes, out):
    rows = list(csv.DictReader(open(sizes)))
    cols = ["n_hidden", "n_active", "n_vary", "link_nnz", "max_support", "n_candidates"]
    res = []
    for op in ("cf", "mf", "ease"):
        r = [x for x in rows if x["operator"] == op]
        row = {"dataset": "ml-1m", "operator": op, "n_users": len(r)}
        for c in cols:
            v = [float(x[c]) for x in r]
            row[f"{c}_mean"] = round(sum(v) / len(v), 2)
            row[f"{c}_median"] = quantile(v, 0.5)
            row[f"{c}_p90"] = quantile(v, 0.9)
            row[f"{c}_max"] = max(v)
        res.append(row)
    write(os.path.join(out, "q1_model_size_ml1m.csv"), res)


def q2(v3, out):
    st, stats = {}, []
    for d, c in conds(os.path.join(v3, "P_pairwise_ml1m")):
        if c.get("rate_scope", "hidden") != "hidden" or c.get("opt_dominance_cuts"):
            continue
        key = (c["operator"], bool(c["warm_start"]), bool(c["opt_sort_rules"]), bool(c["opt_pairwise"]))
        R = list(csv.DictReader(open(os.path.join(d, "per_user.csv"))))
        st[key] = {r["user_id"]: r["status"] for r in R}
        if key[3] and not key[2] and not key[1]:
            row = {"dataset": "ml-1m", "operator": c["operator"], "n_users": len(R)}
            for k in ("st_pair_fix0", "st_pair_fix1", "st_pair_impl", "st_pair_reified"):
                v = [float(r[k]) for r in R if r.get(k) not in ("", None)]
                row[f"{k[8:]}_median"] = quantile(v, 0.5)
                row[f"{k[8:]}_p90"] = quantile(v, 0.9)
            stats.append(row)
    write(os.path.join(out, "q2_pairwise_rule_counts_ml1m.csv"), sorted(stats, key=lambda r: r["operator"]))
    tr = []
    for (op, ws, sr, pw), s in sorted(st.items()):
        if pw:
            continue
        t = st[(op, ws, sr, True)]
        cnt = collections.Counter((s[u], t[u]) for u in s)
        for (a, b), n in sorted(cnt.items()):
            tr.append({"operator": op, "warm_start": ws, "sort_rules": sr, "status_pairwise_off": a,
                       "status_pairwise_on": b, "n_users": n,
                       "contradiction": {a, b} == {"INFEASIBLE", "OPTIMAL"} or {a, b} == {"INFEASIBLE", "FEASIBLE"}})
    write(os.path.join(out, "q2_pairwise_status_transitions_ml1m.csv"), tr)


def q4(v3, out):
    keep = ["cfg_dataset", "cfg_operator", "cfg_rate_scope", "cfg_warm_start", "cfg_opt_sort_rules",
            "cfg_opt_pairwise", "cfg_opt_dominance_cuts", "n_users", "pct_infeasible", "pct_timeout",
            "pct_feasible_not_proven_optimal", "ndcg_at_n", "solve_time_ms_median", "solve_time_ms_p95",
            "n_active_rate_mean", "n_cp_vars_mean", "n_cp_constraints_mean"]
    rows = []
    for study in ("P_pairwise_ml1m", "P_pairwise_goodreads"):
        for r in csv.DictReader(open(os.path.join(v3, study, "summary.csv"))):
            rows.append({k.replace("cfg_", ""): r.get(k, "") for k in keep})
    rows.sort(key=lambda r: (r["dataset"], r["operator"], r["rate_scope"], r["warm_start"],
                             r["opt_sort_rules"], r["opt_pairwise"], r["opt_dominance_cuts"]))
    write(os.path.join(out, "q4_cpsat_sort_pairwise_summary.csv"), rows)

    mz, agree = [], []
    for f in sorted(glob.glob(os.path.join(v3, "P_pairwise_ml1m", "*", "mzn_per_user.csv"))):
        cid = os.path.basename(os.path.dirname(f))
        op = cid.split("_")[1]
        scope = "all" if "_rsall_" in cid else "hidden"
        R = list(csv.DictReader(open(f)))
        row = {"dataset": "ml-1m", "operator": op, "rate_scope": scope, "n_users": len(R)}
        for v in ("dec", "sort"):
            s = [r[f"{v}_status"] for r in R]
            n = len(s)
            row[f"{v}_pct_optimal"] = round(100 * s.count("OPTIMAL") / n, 2)
            row[f"{v}_pct_feasible_not_optimal"] = round(100 * s.count("FEASIBLE") / n, 2)
            row[f"{v}_pct_infeasible"] = round(100 * s.count("INFEASIBLE") / n, 2)
            row[f"{v}_pct_unknown"] = round(100 * sum(x not in ("OPTIMAL", "FEASIBLE", "INFEASIBLE") for x in s) / n, 2)
            for k in ("solveTime", "nodes", "failures", "propagators", "variables"):
                vals = [float(r[f"{v}_{k}"]) for r in R if r.get(f"{v}_{k}") not in ("", None)]
                row[f"{v}_{k}_median"] = quantile(vals, 0.5)
        mz.append(row)
        cnt = collections.Counter((r["dec_status"], r["sort_status"]) for r in R)
        both_opt = [r for r in R if r["dec_status"] == r["sort_status"] == "OPTIMAL"]
        obj_diff = sum(r["dec_obj"] != r["sort_obj"] for r in both_opt)
        for (a, b), n in sorted(cnt.items()):
            agree.append({"operator": op, "rate_scope": scope, "dec_status": a, "sort_status": b, "n_users": n,
                          "contradiction": {a, b} in ({"INFEASIBLE", "OPTIMAL"}, {"INFEASIBLE", "FEASIBLE"}),
                          "both_optimal_objective_differs": obj_diff if a == b == "OPTIMAL" else ""})
    write(os.path.join(out, "q4_minizinc_gecode_sort_vs_decomposition.csv"), mz)
    write(os.path.join(out, "q4_minizinc_status_agreement.csv"), agree)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    q1(a.sizes, a.out)
    q2(a.v3, a.out)
    q4(a.v3, a.out)


if __name__ == "__main__":
    main()
