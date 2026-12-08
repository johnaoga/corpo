"""Compare the numbers printed in the paper (draft of 4 December 2026) with the values regenerated from report/data.
Each check allows half a unit of the last printed digit (plus 1e-9). Prints one line per failed check and a summary;
exit code 1 if any check fails.

  python report/check_paper_numbers.py [--data report/data] [--verbose]
"""
import argparse
import math
import sys

import pandas as pd

import paper

OPS = paper.OPS
RESULTS: list[tuple] = []

# Differences between the draft and the data that come from the draft (rounding / a definition applied unevenly),
# not from the code or the results. Reported separately; they do not fail the check.
KNOWN = {
    "T9 B1 (top-N) cat cf": "77.5497 rounds to 77.5; the draft prints 77.6",
    "T16 ('goodreads-comics', 'PureSVD') possible coverage": "draft = 100 - infeasible (1.8); timeouts not "
    "subtracted as in the other rows (1.7)",
    "T16 ('goodreads-comics', 'EASE') possible coverage": "draft = 100 - infeasible (23.0); timeouts not "
    "subtracted as in the other rows (22.7)",
    "T14 kuairec never consumed cov d=1": "0.4448: the draft rounded a 3-decimal copy (0.445) up to 0.45; 0.44",
    "T14 amazon-vg hidden MAE": "0.6746: the draft rounded a 3-decimal copy (0.675) up to 0.68; 0.67",
}


def chk(name, got, expected, digits):
    """expected printed with `digits` decimals -> tolerance 0.5 * 10^-digits."""
    tol = 0.5 * 10 ** (-digits) + 1e-9
    ok = (got is not None and not (isinstance(got, float) and math.isnan(got)) and abs(got - expected) <= tol)
    RESULTS.append((name, got, expected, ok))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=paper.DATA)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    d = paper.Data(a.data)

    # ---- Table 4 ----------------------------------------------------------------------------------------
    t = paper.table04_model_size(d).set_index("operator")
    exp4 = {"item-kNN": [15, 64, 11, 34, 45, 50, 84, 155, 4, 6], "PureSVD": [15, 64, 15, 64, 50, 50, 750, 3200, 15, 64],
            "EASE": [15, 64, 15, 64, 50, 50, 750, 3200, 15, 64]}
    cols = [f"{n} {q}" for n in ["|M_u|", "|A_u|", "variable candidates", "linking size", "largest support"]
            for q in ["median", "p90"]]
    for op, vals in exp4.items():
        for c, v in zip(cols, vals):
            chk(f"T4 {op} {c}", float(t.loc[op, c]), v, 0)
    chk("T4 / 5.5 mean |M_u|", float(t.loc["item-kNN", "|M_u| mean"]), 26.5, 1)
    chk("T4 / 5.5 max |M_u|", float(t.loc["item-kNN", "|M_u| max"]), 370, 0)

    # ---- Table 6 ----------------------------------------------------------------------------------------
    t = paper.table06_datasets(d).set_index("dataset")
    exp6 = {"ml-1m": (6040, 3706, 1000209, 0, 4.47), "kuairec": (1411, 3327, 198378, 0, 4.23),
            "yahoo-r3": (5400, 1000, 129179, 0, 2.39), "coat": (290, 300, 6960, 0, 8.00),
            "ml-10m": (69878, 10677, 10000054, 0, 1.34), "goodreads-comics": (44956, 10000, 2834778, 92184, 0.65),
            "bookcrossing": (2462, 9487, 82246, 160469, 1.04), "amazon-vg": (3052, 2626, 75637, 0, 0.94)}
    for ds, (u, i, r, un, dens) in exp6.items():
        for c, v, dg in [("users", u, 0), ("items", i, 0), ("ratings", r, 0), ("unrated", un, 0), ("density_pct", dens, 2)]:
            chk(f"T6 {ds} {c}", float(t.loc[ds, c]), v, dg)

    # ---- Figure 9 and Section 9.1 -------------------------------------------------------------------------
    f = paper.figure09_data(d).set_index(["operator", "method"])
    exp9 = {"cf": [-22, -36, -55, -83, -86], "mf": [-16, -49, -57, -90, -92], "ease": [-12, -42, -56, -87, -89]}
    for op, vals in exp9.items():
        for m, v in zip(["possible", "robust", "plausible", "robust delta=1", "point"], vals):
            chk(f"F9 {op} {m} change %", 100 * f.loc[(op, m), "change"], v, 0)
    for op, ref, pt, b5 in [("cf", 3.8, 0.53, 5.6), ("mf", 3.6, 0.28, 22), ("ease", 1.9, 0.21, 38)]:
        chk(f"9.1 {op} reference regret %", 100 * f.loc[(op, "reference"), "regret"], ref, 1)
        chk(f"9.1 {op} point regret %", 100 * f.loc[(op, "point"), "regret"], pt, 2)
        chk(f"9.1 {op} B5 / reference", f.loc[(op, "B5"), "regret"] / f.loc[(op, "reference"), "regret"], b5,
            1 if b5 < 10 else 0)
    for op, cov in [("cf", 56), ("mf", 62), ("ease", 66)]:
        chk(f"9.2 {op} possible coverage %", 100 * f.loc[(op, "possible"), "coverage"], cov, 0)

    # ---- Table 8 ----------------------------------------------------------------------------------------
    t = paper.table08_ndcg(d).set_index("method")
    exp8 = {"reference": [.2718, None, .3286, None, .3995, None], "possible": [.2752, .0034, .3305, .0019, .4006, .0011],
            "robust": [.2783, .0065, .3326, .0039, .4036, .0041], "plausible": [.2796, .0079, .3353, .0067, .4040, .0045],
            "robust delta=1": [.2842, .0124, .3404, .0117, .4069, .0075], "point": [.2846, .0128, .3403, .0117, .4069, .0075],
            "B1 (no constraints)": [.2787, .0069, .3381, .0095, .4101, .0106], "MMR": [.2578, -.0139, .3122, -.0164, .4076, .0082],
            "B5": [.1915, -.0803, .0613, -.2673, .0593, -.3402]}
    for m, vals in exp8.items():
        for k, op in enumerate(OPS):
            chk(f"T8 {m} {op} NDCG", t.loc[m, f"{op} NDCG"], vals[2 * k], 4)
            if vals[2 * k + 1] is not None:
                chk(f"T8 {m} {op} delta", t.loc[m, f"{op} delta"], vals[2 * k + 1], 4)

    # ---- Table 9 ----------------------------------------------------------------------------------------
    t = paper.table09_violations(d).set_index("method")
    exp9t = {"B1 (top-N)": [77.6, 63.6, 69.5, 10.8, 30.8, 0.0, 0.3, 3.3, 2.8],
             "MMR": [70.3, 46.8, 68.3, 1.8, 3.7, 0.0, 0.8, 9.3, 3.4],
             "CPFair (greedy)": [75.7, 62.7, 69.2, 10.6, 30.1, 0.0, 0.5, 2.9, 2.5]}
    for m, vals in exp9t.items():
        for k, (fam, op) in enumerate([(f, o) for f in ["cat", "div", "expl"] for o in OPS]):
            chk(f"T9 {m} {fam} {op}", t.loc[m, f"{fam} {op}"], vals[k], 1)
    for fam in ["cat", "div", "expl"]:
        for op in OPS:
            chk(f"T9 constraint model {fam} {op}", float(t.loc["constraint model (max over CP conditions)", f"{fam} {op}"] or 0), 0, 1)

    # ---- Table 10 -------------------------------------------------------------------------------------------
    top, bot = paper.table10_solving(d)
    top = top.set_index("operator")
    for op, inf_d, inf_s, un_d, un_s, nd_d, nd_s in [("item-kNN", 49, 49, 2, 2, 295, 246),
                                                     ("PureSVD", 37, 37, 14.5, 15, 2115, 2316),
                                                     ("EASE", 34, 35.5, 17, 16, 4301, 3236)]:
        chk(f"T10 {op} Gecode infeasible dec", top.loc[op, "infeasible dec"], inf_d, 1 if inf_d % 1 else 0)
        chk(f"T10 {op} Gecode infeasible Sort", top.loc[op, "infeasible Sort"], inf_s, 1 if inf_s % 1 else 0)
        chk(f"T10 {op} unfinished dec", top.loc[op, "unfinished dec"], un_d, 1 if un_d % 1 else 0)
        chk(f"T10 {op} unfinished Sort", top.loc[op, "unfinished Sort"], un_s, 1 if un_s % 1 else 0)
        chk(f"T10 {op} median nodes dec", top.loc[op, "median nodes dec"], nd_d, 0)
        chk(f"T10 {op} median nodes Sort", top.loc[op, "median nodes Sort"], nd_s, 0)
    b = bot.set_index(["warm_start", "operator"])
    for ws, vals, dg in [(False, [5.1, 5.3, 4.8, 4.9, 3.4, 3.3], 1), (True, [1.4, 1.6, 1.5, 1.5, 0.40, 0.35], None)]:
        for k, rule in enumerate(["no rule", "Sort counting rules", "pairwise rule"]):
            for j, op in enumerate(["mf", "ease"]):
                v = vals[2 * k + j]
                chk(f"T10 timeouts ws={ws} {rule} {op}", b.loc[(ws, op), f"timeouts {rule}"], v,
                    dg if dg is not None else (2 if rule == "pairwise rule" else 1))
    for rule, v in [("no rule", 5.2), ("Sort counting rules", 5.1), ("pairwise rule", 1.5)]:
        chk(f"T10 p95 s PureSVD warm {rule}", b.loc[(True, "mf"), f"p95 ms {rule}"] / 1000, v, 1)

    # ---- Section 9.5 MIP -------------------------------------------------------------------------------------
    m = paper.text_mip(d).set_index(["solver", "operator"])
    chk("9.5 CP-SAT median ms PureSVD", m.loc[("CP-SAT", "mf"), "median_ms"], 20, 0)
    chk("9.5 CP-SAT median ms EASE", m.loc[("CP-SAT", "ease"), "median_ms"], 31, 0)
    chk("9.5 SCIP median ms PureSVD", m.loc[("SCIP", "mf"), "median_ms"], 122, 0)
    chk("9.5 SCIP median ms EASE", m.loc[("SCIP", "ease"), "median_ms"], 127, 0)
    chk("9.5 SCIP timeouts PureSVD", m.loc[("SCIP", "mf"), "timeouts"], 0.02, 2)
    chk("9.5 SCIP timeouts EASE", m.loc[("SCIP", "ease"), "timeouts"], 0.05, 2)
    chk("9.5 CP-SAT timeouts PureSVD", m.loc[("CP-SAT", "mf"), "timeouts"], 1.3, 1)
    chk("9.5 CP-SAT timeouts EASE", m.loc[("CP-SAT", "ease"), "timeouts"], 1.6, 1)
    chk("9.5 SCIP p95 s PureSVD", m.loc[("SCIP", "mf"), "p95_ms"] / 1000, 2.4, 1)
    chk("9.5 CP-SAT p95 s PureSVD", m.loc[("CP-SAT", "mf"), "p95_ms"] / 1000, 4.5, 1)
    chk("9.5 CP-SAT p95 s EASE", m.loc[("CP-SAT", "ease"), "p95_ms"] / 1000, 1.9, 1)
    chk("9.5 item-kNN infeasible, fixed-score candidates", m.loc[("CP-SAT", "cf"), "infeasible"], 49.7, 1)

    # ---- Table 11 ------------------------------------------------------------------------------------------
    t = paper.table11_infeasibility(d)
    names = {"Opt x Cat: dropping the genre caps alone fixes it": [75.7, 50.7, 85.7],
             "Opt x Div: dropping diversity alone fixes it": [3.4, 16.9, 0], "either Cat or Div alone fixes it": [1.7, 2.7, 0],
             "needs two families relaxed (Cat+Div, Cat+Expl, Div+Expl)": [7.9, 20.5, 1.1],
             "Expl alone fixes it (possibly also Cat/Div)": [0.2, 2.7, 2.2], "infeasible even without (Opt)": [11.1, 6.5, 10.9]}
    for c, vals in names.items():
        for op, v in zip(OPS, vals):
            x = t[(t.operator == op) & (t["class"] == c)]
            chk(f"T11 {op} {c[:40]}", float(x.pct_of_infeasible.iloc[0]) if len(x) else 0.0, v, 1)

    # ---- Table 12 ------------------------------------------------------------------------------------------
    t = paper.table12_other_datasets(d).set_index(["dataset", "operator"])
    exp12 = {("kuairec", "item-kNN"): [6.91, 1.11, 1.09, 5.07, 5.11, 25.5], ("kuairec", "PureSVD"): [3.31, .16, .23, 1.53, 3.04, 67.8],
             ("kuairec", "EASE"): [4.18, .21, .26, 2.44, 3.92, 22.9], ("coat", "item-kNN"): [5.16, None, None, None, 2.99, 31.9],
             ("coat", "PureSVD"): [8.45, None, None, None, 5.23, 79.3], ("coat", "EASE"): [.85, None, None, None, .83, 23.4],
             ("yahoo-r3", "item-kNN"): [3.53, None, None, None, 2.06, 25.3],
             ("yahoo-r3", "PureSVD"): [5.32, None, None, None, 3.97, 69.4], ("yahoo-r3", "EASE"): [1.36, None, None, None, .82, 18.5]}
    for key, vals in exp12.items():
        for c, v in zip(["reference", "point", "plausible", "robust", "possible", "B5"], vals):
            if v is not None:
                chk(f"T12 {key[0]} {key[1]} {c}", t.loc[key, c], v, 1 if c == "B5" else 2)

    # ---- Table 14 ------------------------------------------------------------------------------------------
    t = paper.table14_calibration(d)
    exp14 = [("ml-1m", "hidden", 160027, .03, .78, .39, .70, .88, .96), ("kuairec", "hidden", 31755, .01, .81, .33, .71, .90, .95),
             ("kuairec", "never consumed", 282200, 1.08, 1.43, .22, .45, .59, .69),
             ("yahoo-r3", "hidden", 25754, .01, .97, .33, .60, .78, .89), ("yahoo-r3", "random", 54000, 1.10, 1.34, .20, .42, .61, .77),
             ("coat", "hidden", 1450, -.04, .97, .29, .57, .79, .91), ("coat", "random", 4640, .37, .95, .28, .57, .81, .93),
             ("amazon-vg", "hidden", 12150, .02, .68, .52, .77, .88, .94)]
    for ds, pool, *vals in exp14:
        r = t[(t.dataset == ds) & (t.pool == pool)].iloc[0]
        for c, v in zip(["n", "bias", "MAE", "cov d=0.5", "cov d=1", "cov d=1.5", "cov d=2"], vals):
            chk(f"T14 {ds} {pool} {c}", float(r[c]), v, 0 if c == "n" else 2)

    # ---- Table 15 ------------------------------------------------------------------------------------------
    t = paper.table15_exposure(d)
    exp15 = [("ml-1m", "cf", "no (Exp)", 5.1, None, 3.4, 7, None), ("ml-1m", "cf", "batch", 5.1, 0, 0.3, 3, -.0002),
             ("ml-1m", "cf", "sequential", 5.1, None, 0.0, 1, -.0015), ("ml-1m", "mf", "no (Exp)", 2.5, None, 7.6, 9, None),
             ("ml-1m", "mf", "batch", 2.5, 0, 1.6, 6, -.0013), ("ml-1m", "mf", "sequential", 2.5, None, 1.4, 5, -.0037),
             ("ml-1m", "ease", "no (Exp)", 3.8, None, 10.7, 8, None), ("ml-1m", "ease", "batch", 4.6, 0.8, 1.7, 7, -.0017),
             ("ml-1m", "ease", "sequential", 3.8, None, 1.6, 4, -.0095),
             ("goodreads-comics", "cf", "no (Exp)", 14.5, None, 43.5, 1120, None),
             ("goodreads-comics", "cf", "batch", 82.1, 67.6, 19.2, 507, -.0060),
             ("goodreads-comics", "cf", "sequential", 14.5, None, 22.4, 713, -.0250),
             ("goodreads-comics", "mf", "no (Exp)", 33.2, None, 83.3, 1551, None),
             ("goodreads-comics", "mf", "batch", 100.0, 66.8, None, None, None),
             ("goodreads-comics", "mf", "sequential", 33.2, None, 76.6, 1537, -.0123),
             ("goodreads-comics", "ease", "no (Exp)", 23.1, None, 63.9, 1464, None),
             ("goodreads-comics", "ease", "batch", 95.8, 72.7, 15.6, 272, -.0032),
             ("goodreads-comics", "ease", "sequential", 23.1, None, 41.3, 1325, -.0306)]
    for ds, op, mode, inf, alone, out, prov, dnd in exp15:
        r = t[(t.dataset == ds) & (t.operator == op) & (t["mode"] == mode)].iloc[0]
        chk(f"T15 {ds} {op} {mode} infeasible", r.infeasible, inf, 1)
        if alone is not None:
            chk(f"T15 {ds} {op} {mode} feasible alone, not in batch", r.feasible_alone_not_in_batch, alone, 1)
        if out is not None:
            chk(f"T15 {ds} {op} {mode} out %", r.out_slots_pct, out, 1)
            chk(f"T15 {ds} {op} {mode} providers out", float(r.providers_out), prov, 0)
        if dnd is not None:
            chk(f"T15 {ds} {op} {mode} dNDCG", r.d_ndcg, dnd, 4)
    for ds, op, lo, up in [("ml-1m", "cf", .1, .1), ("ml-1m", "mf", .3, .1), ("ml-1m", "ease", .1, 1.1),
                           ("goodreads-comics", "cf", 19.5, 40.8), ("goodreads-comics", "mf", 8.1, 57.8),
                           ("goodreads-comics", "ease", 14.1, 46.5)]:
        r = t[(t.dataset == ds) & (t.operator == op) & (t["mode"] == "sequential")].iloc[0]
        chk(f"T15 {ds} {op} relaxed lower", r.relaxed_lower, lo, 1)
        chk(f"T15 {ds} {op} relaxed upper", r.relaxed_upper, up, 1)

    # ---- Table 16 ------------------------------------------------------------------------------------------
    t = paper.table16_ndcg_notruth(d).set_index(["dataset", "operator"])
    exp16 = {("ml-10m", "item-kNN"): (0.5, .2705, 51.9, .0043, .0025, -.103), ("ml-10m", "PureSVD"): (0.5, .3453, 31.4, .0008, .0130, -.265),
             ("ml-10m", "EASE"): (0.4, .4448, 72.6, .0018, .0033, -.231),
             ("goodreads-comics", "item-kNN"): (14.5, .3537, 22.4, .0015, .0809, -.083),
             ("goodreads-comics", "PureSVD"): (33.2, .2738, 1.8, .0001, .0630, -.172),
             ("goodreads-comics", "EASE"): (23.1, .4950, 23.0, .0006, .0032, -.053),
             ("bookcrossing", "item-kNN"): (0, .0487, 83.1, .0009, -.0036, -.004), ("bookcrossing", "PureSVD"): (0.4, .0513, 63.1, .0012, -.0016, -.033),
             ("bookcrossing", "EASE"): (0, .0663, 80.3, .0009, .0025, -.039), ("amazon-vg", "item-kNN"): (5.7, .0736, 48.2, .0018, .0015, -.011),
             ("amazon-vg", "PureSVD"): (8.7, .0637, 35.3, .0002, .0005, -.038), ("amazon-vg", "EASE"): (6.9, .0800, 55.2, .0001, .0005, -.033)}
    for key, (inf, ndr, cov, dp, db1, db5) in exp16.items():
        r = t.loc[key]
        chk(f"T16 {key} ref infeasible", r["ref infeasible"], inf, 1)
        chk(f"T16 {key} NDCG ref", r["NDCG ref"], ndr, 4)
        chk(f"T16 {key} possible coverage", r["possible coverage"], cov, 1)
        chk(f"T16 {key} delta possible", r["delta possible"], dp, 4)
        chk(f"T16 {key} delta B1", r["delta B1"], db1, 4)
        chk(f"T16 {key} delta B5", r["delta B5"], db5, 3)
    for op, v in [("item-kNN", .388), ("PureSVD", .316), ("EASE", .523)]:
        chk(f"A.4 Goodreads {op} NDCG all users with B1", t.loc[("goodreads-comics", op), "NDCG ref all users (B1 leg)"], v, 3)

    # ---- Section 9.3 ---------------------------------------------------------------------------------------
    f = paper.figure11_data(d).set_index(["operator", "method", "shift"])
    for sh, v in [(0, .53), (+1, .61), (-1, .92)]:
        chk(f"9.3 point cf shift {sh}", 100 * f.loc[("cf", "point", sh), "regret"], v, 2)
    chk("9.3 robust d=1 cf +1, reference users", 100 * f.loc[("cf", "robust delta=1", 1), "regret_reference_users"], .29, 2)
    chk("9.3 point cf 0, reference users", 100 * f.loc[("cf", "point", 0), "regret_reference_users"], .29, 2)
    for op, rob, pt in [("mf", .26, .24), ("ease", .18, .14)]:
        chk(f"9.3 robust d=1 {op} +1, reference users", 100 * f.loc[(op, "robust delta=1", 1), "regret_reference_users"], rob, 2)
        chk(f"9.3 point {op} 0, reference users", 100 * f.loc[(op, "point", 0), "regret_reference_users"], pt, 2)
    for m, v in [("point", .77), ("robust delta=1", .84), ("plausible lambda=1", 1.81)]:
        chk(f"9.3 noise cf {m}", 100 * f.loc[("cf", m, "noise"), "regret"], v, 2)
    r2 = paper.text_r2_natural_bias(d).set_index(["operator", "method"])
    for op, vals in [("cf", [8.1, 3.8, 3.2, 3.2]), ("mf", [4.9, .39, .48, .71]), ("ease", [5.1, .54, .59, .74])]:
        for m, v in zip(["reference", "point", "robust delta=1", "plausible lambda=0.1"], vals):
            chk(f"9.3 R2 {op} {m}", 100 * r2.loc[(op, m), "regret"], v, 1 if v >= 1 else 2)

    # ---- Section 9.6 seeds ---------------------------------------------------------------------------------
    s = paper.text_seeds(d)
    s = s[(s.dataset == "ml-1m") & (s.condition == "cp rv1 rob imd1")].set_index("operator")
    for op, mu, sd, dg in [("cf", .40, .004, 3), ("mf", .33, .01, 2), ("ease", .19, .003, 3)]:
        chk(f"9.6 seeds {op} robust d=1 mean", 100 * s.loc[op, "regret_fallback_mean"], mu, 2)
        chk(f"9.6 seeds {op} robust d=1 sd", 100 * s.loc[op, "regret_fallback_sd"], sd, dg)

    # ---- report ------------------------------------------------------------------------------------------
    bad = [r for r in RESULTS if not r[3] and r[0] not in KNOWN]
    for name, got, exp, ok in RESULTS:
        if a.verbose or not ok:
            tag = "ok  " if ok else ("KNOWN" if name in KNOWN else "DIFF")
            print(f"{tag} {name:70s} paper {exp!s:>10s}  data {got if got is None else round(got, 6)!s:>12s}")
    for name, why in KNOWN.items():
        print(f"  known draft issue: {name}: {why}")
    n_ok = sum(r[3] for r in RESULTS)
    print(f"\n{n_ok} / {len(RESULTS)} numbers of the paper reproduced exactly from {a.data}; "
          f"{len(RESULTS) - n_ok - len(bad)} known draft issues; {len(bad)} unexplained differences")
    out = paper.os.path.join(paper.HERE, "out")
    paper.os.makedirs(out, exist_ok=True)
    pd.DataFrame(RESULTS, columns=["check", "regenerated", "paper", "ok"]).to_csv(
        paper.os.path.join(out, "paper_number_check.csv"), index=False)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
