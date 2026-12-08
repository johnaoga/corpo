"""Builders for every table and figure of the paper, from the analysis tables in report/data/ (or a directory with the
same layout rebuilt by report/rebuild_data.sh from the full results).

Each builder names its source rows explicitly: (study folder, condition label of the matched analysis). The matched
analysis (report/matched_analysis.py) labels a condition as e.g. "cp rv1 rob imd0.5" = CP model, rating variables,
robust semantics, anchored domain delta = 0.5 (= point imputation); "cp rv1 opt1" = (Opt) with free domains
(= possible); "cp rv1 opt1 pl1" = plausible, lambda = 1; "cp rv1 opt0" = the zero-filled reference.
Headline population: "fallback_all" (every user; Section 8.5).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OPS = ["cf", "mf", "ease"]
OP_NAME = {"cf": "item-kNN", "mf": "PureSVD", "ease": "EASE"}

# the methods of Figure 9 / Table 8 on MovieLens-1M: (name, study, matched-analysis label)
ML1M = [("reference", "B_domain_ml1m", "cp rv1 opt0"),
        ("possible", "B_domain_ml1m", "cp rv1 opt1"),
        ("robust", "E_semantics_ml1m", "cp rv1 rob"),
        ("plausible", "D_plaus_ml1m", "cp rv1 opt1 pl1"),
        ("robust delta=1", "E_semantics_ml1m", "cp rv1 rob imd1"),
        ("point", "E_semantics_ml1m", "cp rv1 rob imd0.5"),
        ("B1 (no constraints)", "C_baselines", "b1_topn"),
        ("MMR", "A_ablation_ml1m", "b3_mmr"),
        ("B5", "C_baselines", "b5_pipeline")]


class Data:
    def __init__(self, root: str = DATA):
        self.root = root
        self._c: dict = {}

    def csv(self, rel: str) -> pd.DataFrame:
        if rel not in self._c:
            self._c[rel] = pd.read_csv(os.path.join(self.root, rel))
        return self._c[rel]

    def summary(self, study: str, kind: str = "summary") -> pd.DataFrame:
        return self.csv(f"summaries/{study}/{kind}.csv")

    @staticmethod
    def one(df: pd.DataFrame, **eq) -> pd.Series:
        m = np.ones(len(df), bool)
        for k, v in eq.items():
            m &= (df[k] == v).to_numpy()
        hit = df[m]
        if hit.empty:
            raise KeyError(f"no row with {eq}")
        return hit.iloc[0]                      # duplicates of one condition (same id in one study) are identical

    def reg(self, dataset, operator, study, condition, seed=42):
        return self.one(self.csv("matched/regret_matched.csv"), dataset=dataset, operator=operator, study=study,
                        condition=condition, seed=seed)

    def ndcg(self, dataset, operator, study, condition, seed=42):
        return self.one(self.csv("matched/ndcg_matched.csv"), dataset=dataset, operator=operator, study=study,
                        condition=condition, seed=seed)


# ----------------------------------------------------------------------------------------------- Section 5
def table04_model_size(d: Data) -> pd.DataFrame:
    """Table 4: size of the variable part per ML-1M user, median / p90 (checks/model_size_ml1m.csv, built by
    `oprec model-size --config experiments/configs/P_pairwise_ml1m.yaml --condition-index 0 8 16`)."""
    s = d.csv("checks/model_size_ml1m.csv")
    rows = []
    for op in OPS:
        g = s[s.operator == op]
        r = {"operator": OP_NAME[op]}
        for col, name in [("n_hidden", "|M_u|"), ("n_active", "|A_u|"), ("n_vary", "variable candidates"),
                          ("link_nnz", "linking size"), ("max_support", "largest support")]:
            r[f"{name} median"] = g[col].median()
            r[f"{name} p90"] = g[col].quantile(0.9)
        r["|M_u| mean"], r["|M_u| max"] = g.n_hidden.mean(), g.n_hidden.max()
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- Section 8
def table06_datasets(d: Data) -> pd.DataFrame:
    """Table 6: datasets after filtering (checks/dataset_stats.csv, from `oprec dataset-stats`)."""
    s = d.csv("checks/dataset_stats.csv")
    truth = {"ml-1m", "kuairec", "yahoo-r3", "coat"}
    return pd.DataFrame({"dataset": s.dataset, "users": s.users, "items": s["items"], "ratings": s.rated,
                         "unrated": s.consumed_unrated, "density_pct": s.density_pct.round(2),
                         "genres": s.genres, "providers": s.providers, "scale": s.rating_scale,
                         "truth": s.dataset.isin(truth)})


def table14_calibration(d: Data) -> pd.DataFrame:
    """Table 14 (Appendix A.2): calibration of the SVD anchor, from `oprec calibration` (summaries/B_calibration/
    calibration.csv: one row per dataset, pool, anchor and delta)."""
    c = d.summary("B_calibration", "calibration")
    c = c[c.anchor == "imputer"]
    cov = c.pivot_table(index=["dataset", "pool"], columns="delta", values="coverage")
    first = c.groupby(["dataset", "pool"], sort=False)[["n", "bias", "mae"]].first()
    pool = {"hidden_mnar": "hidden", "mar_test": "random", "never": "never consumed"}
    rows = []
    for (ds, pl), r in first.iterrows():
        rows.append({"dataset": ds, "pool": pool.get(pl, pl), "n": r.n, "bias": r.bias, "MAE": r.mae,
                     "cov d=0.5": cov.loc[(ds, pl), 0.5], "cov d=1": cov.loc[(ds, pl), 1.0],
                     "cov d=1.5": cov.loc[(ds, pl), 1.5], "cov d=2": cov.loc[(ds, pl), 2.0]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- RQ1 / RQ2
def figure09_data(d: Data) -> pd.DataFrame:
    """Figure 9: regret on ML-1M (fallback population, all users) with 95% bootstrap intervals. The interval of a
    method is the reference regret plus the bootstrap interval of the paired difference."""
    rows = []
    for op in OPS:
        for name, study, cond in ML1M:
            if name in ("B1 (no constraints)", "MMR"):
                continue
            r = d.reg("ml-1m", op, study, cond)
            rows.append(dict(operator=op, method=name, study=study, condition=cond, coverage=r.coverage,
                             regret=r.regret_fallback_all, lo=r.regret_ref_all + r.d_fallback_all_lo,
                             hi=r.regret_ref_all + r.d_fallback_all_hi, reference=r.regret_ref_all,
                             change=r.regret_fallback_all / r.regret_ref_all - 1,
                             regret_reference_users=r.regret_fallback, regret_own=r.regret_own))
    return pd.DataFrame(rows)


def table08_ndcg(d: Data) -> pd.DataFrame:
    """Table 8: NDCG@10 on ML-1M (fallback population, all users) and difference to the reference."""
    rows = []
    for name, study, cond in ML1M:
        r = {"method": name}
        for op in OPS:
            x = d.ndcg("ml-1m", op, study, cond)
            r[f"{op} NDCG"], r[f"{op} delta"] = x.ndcg_fallback_all, x.d_fallback_all
            r[f"{op} lo"], r[f"{op} hi"] = x.d_fallback_all_lo, x.d_fallback_all_hi
        rows.append(r)
    return pd.DataFrame(rows)


def figure10_data(d: Data) -> pd.DataFrame:
    """Figure 10: plausible as a function of lambda (D_plaus_ml1m), fallback (all users) and own users."""
    reg = d.csv("matched/regret_matched.csv")
    p = reg[(reg.dataset == "ml-1m") & (reg.seed == 42) & (reg.study == "D_plaus_ml1m")].copy()
    p["lambda"] = p.condition.str.extract(r"pl([0-9.e-]+)$")[0].astype(float)
    rows = []
    for _, r in p.sort_values(["operator", "lambda"]).iterrows():
        pt = d.reg("ml-1m", r.operator, "E_semantics_ml1m", "cp rv1 rob imd0.5")
        rows.append(dict(operator=r.operator, plaus_lambda=r["lambda"], coverage=r.coverage,
                         regret_fallback=r.regret_fallback_all, regret_own=r.regret_own,
                         reference=r.regret_ref_all, point=pt.regret_fallback_all))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- RQ3
R3_METHODS = [("point", "cp rv1 rob imd0.5", "E_semantics_ml1m"), ("robust delta=1", "cp rv1 rob imd1", "E_semantics_ml1m"),
              ("robust delta=2", "cp rv1 rob imd2", "E_semantics_ml1m"), ("plausible lambda=1", "cp rv1 opt1 pl1", "D_plaus_ml1m"),
              ("possible delta=1", "cp rv1 opt1 imd1", "B_domain_ml1m")]


def figure11_data(d: Data, dataset: str = "ml-1m") -> pd.DataFrame:
    """Figure 11 (and the noise paragraph of Section 9.3): regret (fallback, all users) with anchors shifted by
    -1 / 0 / +1 star or perturbed by Gaussian noise (sigma = 1). Shift 0 = the unshifted studies; +-1 and noise =
    R1_bias_<dataset>."""
    tag = {"ml-1m": "ml1m", "kuairec": "kuairec"}[dataset]
    rows = []
    for op in OPS:
        for name, cond, base_study in R3_METHODS:
            st0 = base_study.replace("ml1m", tag)
            for shift, study, c in [(0, st0, cond), (+1, f"R1_bias_{tag}", f"{cond} sh+1"),
                                    (-1, f"R1_bias_{tag}", f"{cond} sh-1"), ("noise", f"R1_bias_{tag}", f"{cond} nz1")]:
                # R1 labels put the perturbation after the domain: "cp rv1 opt1 pl1 sh+1"
                try:
                    r = d.reg(dataset, op, study, c)
                except KeyError:
                    continue
                rows.append(dict(operator=op, method=name, shift=shift, study=study, condition=c,
                                 regret=r.regret_fallback_all, regret_reference_users=r.regret_fallback,
                                 coverage=r.coverage, reference=r.regret_ref_all))
    return pd.DataFrame(rows)


def text_r2_natural_bias(d: Data) -> pd.DataFrame:
    """Section 9.3, "A natural bias": KuaiRec with 20 never-consumed items per user in the rating scope (R2)."""
    reg = d.csv("matched/regret_matched.csv")
    r = reg[(reg.dataset == "kuairec+unconsumed") & (reg.study == "R2_unconsumed_kuairec")]
    want = {"reference": "cp rv1 opt0 scope=hidden+unconsumed", "point": "cp rv1 rob imd0.5 scope=hidden+unconsumed",
            "robust delta=1": "cp rv1 rob imd1 scope=hidden+unconsumed",
            "plausible lambda=0.1": "cp rv1 opt1 pl0.1 scope=hidden+unconsumed"}
    rows = []
    for op in OPS:
        for name, cond in want.items():
            x = r[(r.operator == op) & (r.condition == cond)]
            if len(x):
                v = x.iloc[0].regret_fallback_all
                # this group has no B1 run, so no second fallback: every KuaiRec user is served by the reference
                v = x.iloc[0].regret_fallback if pd.isna(v) else v
                rows.append(dict(operator=op, method=name, regret=v, coverage=x.iloc[0].coverage))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- RQ4
def table09_violations(d: Data) -> pd.DataFrame:
    """Table 9: share of users whose slate violates (Cat), (Div), (Expl) on ML-1M (A_ablation_ml1m)."""
    s = d.summary("A_ablation_ml1m")
    names = {"b1_topn": "B1 (top-N)", "b3_mmr": "MMR", "b4_fair": "CPFair (greedy)"}
    rows = []
    for m, nm in names.items():
        r = {"method": nm}
        for fam in ["cat", "div", "expl"]:
            for op in OPS:
                r[f"{fam} {op}"] = d.one(s, cfg_method=m, cfg_operator=op)[f"pct_viol_{fam}"]
        rows.append(r)
    ref = s[(s.cfg_method == "cp")]
    r = {"method": "constraint model (max over CP conditions)"}
    for fam in ["cat", "div", "expl"]:
        for op in OPS:
            r[f"{fam} {op}"] = ref[ref.cfg_operator == op][f"pct_viol_{fam}"].max()
    rows.append(r)
    return pd.DataFrame(rows)


def table15_exposure(d: Data) -> pd.DataFrame:
    """Table 15 (Appendix A.3): provider exposure without (Opt), with rating variables (R5_exposure_noopt_*), and the
    slates computed without (Exp) (the reference condition of A_ablation_ml1m / A_newdata)."""
    e = d.csv("checks/exposure_table.csv")
    e = e[(~e.opt.astype(bool)) & (e.rating_vars.astype(bool))]
    rows = []
    for ds, study, nprov in [("ml-1m", "A_ablation_ml1m", 18), ("goodreads-comics", "A_newdata", 1594)]:
        s = d.summary(study)
        for op in OPS:
            ref = s[(s.cfg_method == "cp") & (s.cfg_dataset == ds) & (s.cfg_operator == op) & s.cfg_rate_vars.astype(bool)
                    & ~s.cfg_optimality.astype(bool)]
            if "cfg_ub_candidate_set" in ref:
                ref = ref[ref.cfg_ub_candidate_set.astype(bool)]
            if "cfg_expl_rating_coupling" in ref:
                ref = ref[ref.cfg_expl_rating_coupling.astype(bool)]
            ref = ref.iloc[0]
            rows.append(dict(dataset=ds, operator=op, mode="no (Exp)", infeasible=ref.pct_infeasible,
                             feasible_alone_not_in_batch=np.nan, relaxed_lower=np.nan, relaxed_upper=np.nan,
                             out_slots_pct=100 * ref.provider_exposure_dev,
                             providers_out=ref.n_providers_out_of_bounds, n_providers=nprov, d_ndcg=np.nan))
            for _, r in e[(e.dataset == ds) & (e.operator == op)].sort_values("mode").iterrows():
                rows.append(dict(dataset=ds, operator=op, mode=r["mode"], infeasible=r.pct_infeasible,
                                 feasible_alone_not_in_batch=r.pct_infeasible_due_to_exp,
                                 relaxed_lower=r.pct_seq_relaxed_lower, relaxed_upper=r.pct_seq_relaxed_upper,
                                 out_slots_pct=100 * r.exposure_dev_share_slots, providers_out=r.providers_out_of_bounds,
                                 n_providers=nprov, d_ndcg=r.d_fallback))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- RQ5
def table10_solving(d: Data) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 10. Top: MiniZinc + Gecode, native Sort vs threshold decomposition (P_mzn_ml1m, 200 users, no hints).
    Bottom: CP-SAT on all ML-1M users (P_pairwise_ml1m): timeouts without rule / Sort counting rules / pairwise rule,
    with and without the warm start; p95 solve time of PureSVD with the warm start."""
    mz = d.csv("solving/q4_minizinc_gecode_sort_vs_decomposition.csv")
    mz = mz[(mz.dataset == "ml-1m") & (mz.rate_scope == "hidden")]
    top = pd.DataFrame({"operator": mz.operator.map(OP_NAME), "infeasible dec": mz.dec_pct_infeasible,
                        "infeasible Sort": mz.sort_pct_infeasible, "unfinished dec": mz.dec_pct_unknown,
                        "unfinished Sort": mz.sort_pct_unknown, "median nodes dec": mz.dec_nodes_median,
                        "median nodes Sort": mz.sort_nodes_median}).set_index("operator").loc[
        [OP_NAME[o] for o in OPS]].reset_index()
    q = d.csv("solving/q4_cpsat_sort_pairwise_summary.csv")
    q = q[(q.dataset == "ml-1m") & (q.rate_scope == "hidden") & ~q.opt_dominance_cuts.astype(bool)]
    rows = []
    for ws in (False, True):
        for op in ["mf", "ease"]:
            r = {"warm_start": ws, "operator": op}
            for rule, sr, pw in [("no rule", False, False), ("Sort counting rules", True, False),
                                 ("pairwise rule", False, True)]:
                x = d.one(q, operator=op, warm_start=ws, opt_sort_rules=sr, opt_pairwise=pw)
                r[f"timeouts {rule}"] = x.pct_timeout
                r[f"p95 ms {rule}"] = x.solve_time_ms_p95
                r[f"infeasible {rule}"] = x.pct_infeasible
            rows.append(r)
    return top, pd.DataFrame(rows)


def text_mip(d: Data) -> pd.DataFrame:
    """Section 9.5, "A MIP solver": CP-SAT vs SCIP on the same models (Ap_mip_baseline_ml1m, fixed-score candidates)."""
    s = d.summary("Ap_mip_baseline_ml1m")
    s = s[s.cfg_rate_vars.astype(bool) & s.cfg_warm_start.astype(bool)]
    return pd.DataFrame({"solver": s.cfg_method.map({"cp": "CP-SAT", "mip": "SCIP"}), "operator": s.cfg_operator,
                         "infeasible": s.pct_infeasible, "timeouts": s.pct_timeout,
                         "median_ms": s.solve_time_ms_median, "p95_ms": s.solve_time_ms_p95}).reset_index(drop=True)


def table11_infeasibility(d: Data) -> pd.DataFrame:
    """Table 11: causes of infeasibility under (Opt) on ML-1M, from the minimal repairs (report/infeasibility_causes.py
    -> solving/infeasibility_causes_ml1m.csv; the shipped q5 file is the version used in the draft)."""
    p = "solving/infeasibility_causes_ml1m.csv"
    src = p if os.path.exists(os.path.join(d.root, p)) else "solving/q5_infeasibility_causes_ml1m.csv"
    return d.csv(src)


# ----------------------------------------------------------------------------------------------- RQ6
def table12_other_datasets(d: Data) -> pd.DataFrame:
    """Table 12: regret (%) on KuaiRec, Coat, Yahoo! R3 (fallback population, all users)."""
    src = {"kuairec": {"reference": ("B_domain_kuairec", "cp rv1 opt0"), "point": ("E_semantics_kuairec", "cp rv1 rob imd0.5"),
                       "plausible": ("D_plaus_kuairec", "cp rv1 opt1 pl1"), "robust": ("E_semantics_kuairec", "cp rv1 rob"),
                       "possible": ("B_domain_kuairec", "cp rv1 opt1"), "B5": ("C_baselines", "b5_pipeline")},
           "coat": {"reference": ("C_truth", "cp rv1 opt0"), "possible": ("C_truth", "cp rv1 opt1"),
                    "B5": ("C_truth", "b5_pipeline")},
           "yahoo-r3": {"reference": ("C_truth", "cp rv1 opt0"), "possible": ("C_truth", "cp rv1 opt1"),
                        "B5": ("C_truth", "b5_pipeline")}}
    rows = []
    for ds, ms in src.items():
        for op in OPS:
            r = {"dataset": ds, "operator": OP_NAME[op]}
            for m in ["reference", "point", "plausible", "robust", "possible", "B5"]:
                if m in ms:
                    x = d.reg(ds, op, *ms[m])
                    r[m] = 100 * x.regret_fallback_all
                    if m == "possible":
                        r["possible coverage"] = 100 * x.coverage
                else:
                    r[m] = np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def text_seeds(d: Data) -> pd.DataFrame:
    """Section 9.6, seeds 7 / 13 / 42 (S_seeds_*): mean and sd of regret per condition (matched/seed_regret.csv)."""
    return d.csv("matched/seed_regret.csv")


def table16_ndcg_notruth(d: Data) -> pd.DataFrame:
    """Table 16 (Appendix A.4): NDCG@10 on the datasets without true completions (checks/notruth_ndcg_summary.csv).
    cov. = share of all users that possible serves (100 - infeasible - timeouts)."""
    n = d.csv("checks/notruth_ndcg_summary.csv")
    rows = []
    for ds in ["ml-10m", "goodreads-comics", "bookcrossing", "amazon-vg"]:
        study = "A_ablation_ml10m" if ds == "ml-10m" else "A_newdata"
        for op in OPS:
            g = n[(n.dataset == ds) & (n.operator == op)].set_index("condition")
            ref, pos = g.loc["CP rating vars"], g.loc["CP rating vars + (Opt)"]
            rows.append({"dataset": ds, "operator": OP_NAME[op], "ref infeasible": ref.pct_infeasible,
                         "NDCG ref": ref.ndcg_reference, "possible coverage": 100 - pos.pct_infeasible - pos.pct_timeout,
                         "delta possible": pos.d_fallback, "lo": pos.d_fallback_lo, "hi": pos.d_fallback_hi,
                         "delta B1": g.loc["B1 top-N (unconstrained)"].d_fallback,
                         "delta B5": g.loc["B5 pipeline"].d_fallback, "NDCG ref all users (B1 leg)": ref.ndcg_fallback_all,
                         "study": study})
    return pd.DataFrame(rows)


TABLES = {
    "table04_model_size": table04_model_size,
    "table06_datasets": table06_datasets,
    "table08_ndcg_ml1m": table08_ndcg,
    "table09_violations_ml1m": table09_violations,
    "table11_infeasibility_causes_ml1m": table11_infeasibility,
    "table12_regret_other_datasets": table12_other_datasets,
    "table14_anchor_calibration": table14_calibration,
    "table15_provider_exposure": table15_exposure,
    "table16_ndcg_no_truth": table16_ndcg_notruth,
    "figure09_regret_ml1m": figure09_data,
    "figure10_plausible_lambda": figure10_data,
    "figure11_anchor_shift_ml1m": figure11_data,
    "text_9_3_anchor_shift_kuairec": lambda d: figure11_data(d, "kuairec"),
    "text_9_3_natural_bias_kuairec": text_r2_natural_bias,
    "text_9_5_mip_vs_cpsat": text_mip,
    "text_9_6_seeds": text_seeds,
}
