"""Two summary tables from saved results (no solving; stdlib only).

1. exposure_table.csv: provider exposure (Exp), joint batch vs sequential, with and without (Opt), ML-1M and
   Goodreads (studies X4_exposure_<ds> with (Opt) and R5_exposure_noopt_<ds> without). Exposure deviation is the
   share of recommended slots outside the provider bounds [floor(0.5 s_p T), ceil(2 s_p T)] (metrics.py); NDCG is
   taken from the matched analysis (fallback population: users the reference serves; reference = rating
   variables, no (Opt), free domain, no (Exp)).
   Sequential rows come from the 3 December 2026 rerun (code slurm/frozen/mb4), where cp_model posts the per-user
   quotas that run._cp_sequential builds (the earlier v3 runs never posted them; those outputs are kept on
   manneback in oprec-v3/results_backup_seq_noquota). pct_seq_relaxed_lower / _upper: share of users served only
   after dropping the lower bounds (relax 1) or also the upper bounds (relax 2), from per_user.csv exp_relaxed (served users only).
2. notruth_ndcg_summary.csv: NDCG on the four datasets without true ratings (ML-10M, Goodreads comics,
   Book-Crossing, Amazon VG): own / zero-filled / matched fallback / fallback with B1 for every user.

  python scripts/summarize_exposure_notruth.py --v3 results_for_reviewers/v3_results \
         --matched results_for_reviewers/analysis/matched_v3_fb4/ndcg_matched.csv --out <dir>
"""

import argparse
import csv
import os
import re

N_PROVIDERS = {"ml-1m": 18, "goodreads-comics": 1594}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def rnd(x, d=4):
    v = fnum(x)
    return "" if v is None or v != v else round(v, d)


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(path, len(rows))


def exp_caused(causes):
    n = 0
    for part in (causes or "").split(";"):
        if ":" in part:
            k, v = part.rsplit(":", 1)
            if "Exp" in k.split("+"):
                n += int(v)
    return n


def relaxed(d):
    """Counts of per_user.csv exp_relaxed values 1 and 2 (sequential mode)."""
    c = {1: 0, 2: 0}
    p = os.path.join(d, "per_user.csv")
    if os.path.exists(p):
        for u in csv.DictReader(open(p)):
            v = fnum(u.get("exp_relaxed"))
            if v in (1, 2) and u.get("status") in ("OPTIMAL", "FEASIBLE"):
                c[int(v)] += 1
    return c


def matched_index(path):
    return {(r["study"], r["condition_id"]): r for r in csv.DictReader(open(path))}


def exposure(v3, M, out):
    rows = []
    for ds, tag in (("ml-1m", "ml1m"), ("goodreads-comics", "goodreads")):
        for study in (f"X4_exposure_{tag}", f"R5_exposure_noopt_{tag}"):
            for r in csv.DictReader(open(os.path.join(v3, study, "summary.csv"))):
                if r["cfg_method"] != "cp":
                    continue
                m = M.get((study, r["condition_id"]), {})
                n = int(r["n_users"])
                seq = r["cfg_exp_mode"] == "sequential"
                rx = relaxed(os.path.join(v3, study, r["condition_id"])) if seq else {1: "", 2: ""}
                rows.append({
                    "dataset": ds, "study": study, "operator": r["cfg_operator"],
                    "opt": r["cfg_optimality"] == "True", "rating_vars": r["cfg_rate_vars"] == "True",
                    "mode": r["cfg_exp_mode"],
                    "n_users": n,
                    "pct_infeasible": rnd(r["pct_infeasible"], 2),
                    "pct_infeasible_due_to_exp": "" if seq else round(100 * exp_caused(r["infeasible_causes"]) / n, 2),
                    "pct_seq_relaxed_lower": round(100 * rx[1] / n, 2) if seq else "",
                    "pct_seq_relaxed_upper": round(100 * rx[2] / n, 2) if seq else "",
                    "pct_timeout": rnd(r["pct_timeout"], 2),
                    "exposure_dev_share_slots": rnd(r["provider_exposure_dev"]),
                    "providers_out_of_bounds": r["n_providers_out_of_bounds"],
                    "n_providers": N_PROVIDERS[ds],
                    "ndcg_own": rnd(r["ndcg_at_n"]), "ndcg_all_zero": rnd(r["ndcg_at_n_all"]),
                    "n_reference_users": m.get("n_universe", ""), "coverage_of_reference_users": rnd(m.get("coverage")),
                    "ndcg_fallback": rnd(m.get("ndcg_fallback")), "ndcg_reference": rnd(m.get("ndcg_ref")),
                    "d_fallback": rnd(m.get("d_fallback")), "d_fallback_lo": rnd(m.get("d_fallback_lo")),
                    "d_fallback_hi": rnd(m.get("d_fallback_hi")),
                    "condition_id": r["condition_id"]})
    rows.sort(key=lambda x: (x["dataset"], x["operator"], not x["opt"], x["rating_vars"], x["mode"]))
    write(os.path.join(out, "exposure_table.csv"), rows)


def kind(cid):
    if "b1_topn" in cid:
        return "B1 top-N (unconstrained)"
    if "b3_mmr" in cid:
        return "B3 MMR"
    if "b4_fair" in cid:
        return "B4 fair greedy"
    m = re.search(r"b5_pipeline_\w+?_opt(\d)", cid)
    if m:
        return f"B5 pipeline{' + (Opt)' if m.group(1) == '1' else ''}"
    m = re.search(r"cp_\w+?_rv(\d)_opt(\d)_wr1_ub1_N", cid)
    if m:
        return f"CP {'rating vars' if m.group(1) == '1' else 'imputed'}{' + (Opt)' if m.group(2) == '1' else ''}"
    return None


ORDER = ["CP rating vars", "CP imputed", "CP rating vars + (Opt)", "CP imputed + (Opt)", "B1 top-N (unconstrained)",
         "B3 MMR", "B4 fair greedy", "B5 pipeline", "B5 pipeline + (Opt)"]


def notruth(M, out):
    rows = []
    for (study, cid), r in M.items():
        ds = r["dataset"]
        if (ds, study) not in {("ml-10m", "A_ablation_ml10m"), ("goodreads-comics", "A_newdata"),
                               ("bookcrossing", "A_newdata"), ("amazon-vg", "A_newdata")}:
            continue
        k = kind(cid)
        if k is None:
            continue
        n_all = fnum(r["n_all"]) or 0
        rows.append({
            "dataset": ds, "operator": r["operator"], "condition": k, "is_reference": r["is_reference"],
            "pct_infeasible": rnd(r["rep_pct_infeasible"], 2), "pct_timeout": rnd(r["rep_pct_timeout"], 2),
            "ndcg_own": rnd(r["ndcg_own"]), "ndcg_all_zero": rnd(r["ndcg_zero"]),
            "n_reference_users": int(float(r["n_universe"])), "coverage_of_reference_users": rnd(r["coverage"]),
            "ndcg_fallback": rnd(r["ndcg_fallback"]), "ndcg_reference": rnd(r["ndcg_ref"]),
            "d_fallback": rnd(r["d_fallback"]), "d_fallback_lo": rnd(r["d_fallback_lo"]),
            "d_fallback_hi": rnd(r["d_fallback_hi"]),
            "n_all_users": int(n_all), "n_b1_leg": rnd(r["n_b1_leg"], 0),
            "pct_b1_leg": rnd(100 * fnum(r["n_b1_leg"]) / n_all, 1) if n_all and fnum(r["n_b1_leg"]) is not None else "",
            "ndcg_fallback_all": rnd(r["ndcg_fallback_all"]), "ndcg_reference_all": rnd(r["ndcg_ref_all"]),
            "d_fallback_all": rnd(r["d_fallback_all"]), "d_fallback_all_lo": rnd(r["d_fallback_all_lo"]),
            "d_fallback_all_hi": rnd(r["d_fallback_all_hi"]),
            "study": study, "condition_id": cid})
    dso = ["ml-10m", "goodreads-comics", "bookcrossing", "amazon-vg"]
    rows.sort(key=lambda x: (dso.index(x["dataset"]), x["operator"], ORDER.index(x["condition"])))
    write(os.path.join(out, "notruth_ndcg_summary.csv"), rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--matched", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = matched_index(a.matched)
    exposure(a.v3, M, a.out)
    notruth(M, a.out)


if __name__ == "__main__":
    main()
