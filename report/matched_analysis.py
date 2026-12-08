#!/usr/bin/env python3
"""
analyze_v3.py -- matched-population analysis of the op-rec-cp v3 results.

Why this script exists
----------------------
The v3 summaries report regret and NDCG over "users with a slate". Conditions
that add (Opt), narrow the rating domains or switch semantics remove many users
(up to 79% on ML-1M), and the users that survive are the easy ones. So a lower
regret or a higher NDCG can come from *who* is kept rather than from the method.
This script recomputes every metric so that conditions are compared on the
same users:

  own       the metric as reported (users with a slate in that condition)
  paired    users with a slate in BOTH the condition and the reference
  fallback  all users the reference serves; a user without a slate in the
            condition gets the reference slate (the deployable reading:
            "if (Opt) fails, serve the Opt-free slate")
  fallback_all  every evaluated user: as fallback, and a user the reference
            cannot serve either gets the unconstrained top-N slate (B1) of the
            same group; for them the regret benchmark is the true unconstrained
            top-N value (no constrained slate exists). Columns *_fallback_all,
            n_all, n_b1_leg (users served by the B1 leg); NaN when the group has no B1
  core      users with a slate in every condition of the group whose coverage
            is >= --core-min-cov (one common set for a whole table)

The reference of a (dataset, operator, seed) group is the CP model with rating
variables, WITHOUT (Opt), free domains, "possible" semantics, lambda = 0,
hidden scope. For each condition, paired and fallback differences against the
reference come with a 95% bootstrap CI over users.

It also runs four checks that need no per-user data:
  * opt-monotonicity: adding (Opt) can never make more users feasible; rows
    where it does are flagged (they usually hide timeouts, e.g. the v2-scope MF
    "0.2% infeasible")
  * projection lift: is the domain projection more informative than shrinking
    the box at random?  lift = contained / (box coverage * width ratio)
  * seed spread over seeds 7, 13, 42 (S_seeds_* vs the main studies)
  * v2 dump: (Opt) rows of v2_results next to the v3 A_contrast rows

Usage
-----
  # 1. look at the column names first (prints headers, writes nothing)
  python3 analyze_v3.py --root results_for_reviewers --inspect

  # 2. full run
  python3 analyze_v3.py --root results_for_reviewers --out matched_v3

  # if a column is not detected, name it explicitly, e.g.
  python3 analyze_v3.py --root ... --col-user uid --col-best best_true \
      --col-chosen chosen_true --col-status status

Outputs (in --out):
  REPORT_matched.md            all tables, human readable
  regret_matched.csv           one row per condition (truth studies)
  ndcg_matched.csv             one row per condition (all studies with NDCG)
  projection_lift.csv, opt_monotonicity_flags.csv, seed_spread.csv,
  v2_vs_v3_opt.csv, column_map.json, validation.csv

Only needs numpy and pandas. Runs in a few minutes on the full archive.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# column detection
# --------------------------------------------------------------------------
CANDIDATES = {
    "user": [r"user", r"user_id", r"uid", r"u", r"user_idx", r"userid"],
    "status": [r"status", r"solver_status", r"cp_status", r"sol_status"],
    "ndcg": [r"ndcg", r"ndcg_at_n", r"ndcg@10", r"ndcg_at_10", r"ndcg10"],
    "best": [r"best_true(_value)?", r"true_best(_value)?", r"z_?star", r"oracle(_value)?",
             r"best_value", r"opt_true(_value)?", r"best"],
    "chosen": [r"chosen_true(_value)?", r"true_chosen(_value)?", r"true_value", r"slate_true(_value)?",
               r"chosen_value", r"value_true", r"true_obj(ective)?", r"chosen"],
    "regret": [r"regret", r"spo_regret", r"abs_regret", r"spo"],
    "contained": [r"dom_contained(_mean)?", r"contained", r"dom_contained_frac"],
    "width": [r"dom_width_ratio(_mean)?", r"width_ratio", r"dom_width"],
    "topn": [r"v_topn"],  # true value of the unconstrained true top-N over the candidates
}
EXCLUDE = re.compile(r"pess|pdom|presolve|norm", re.I)  # never use these as primary


def detect(df, kind, override=None, required=True, where=""):
    cols = list(df.columns)
    if override:
        if override in cols:
            return override
        if not required:
            return None
        sys.exit(f"[error] --col-{kind} '{override}' not in {where}: {cols}")
    for rx in CANDIDATES[kind]:  # exact (case-insensitive) match first
        for c in cols:
            if re.fullmatch(rx, c, re.I) and not EXCLUDE.search(c):
                return c
    for rx in CANDIDATES[kind]:  # then substring
        for c in cols:
            if re.search(rx, c, re.I) and not EXCLUDE.search(c):
                return c
    if required:
        sys.exit(f"[error] could not detect the '{kind}' column in {where}.\n"
                 f"        columns are: {cols}\n"
                 f"        pass it with --col-{kind} <name>")
    return None


def slate_mask(df, status_col):
    """True where the user got a slate (optimal or feasible, not infeasible/timeout)."""
    s = df[status_col].astype(str).str.lower()
    ok = s.str.contains(r"optimal|feasible|sat|solved") & ~s.str.contains(r"infeas|unsat|no_sol|timeout|unknown|error")
    return ok.values


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
KEYCOLS = ["cfg_dataset", "cfg_method", "cfg_operator", "cfg_rate_vars", "cfg_optimality",
           "cfg_semantics", "cfg_rate_scope", "cfg_rate_anchor", "cfg_rate_delta", "cfg_rate_budget",
           "cfg_plaus_lambda", "cfg_seed", "cfg_opt_pairwise", "cfg_opt_sort_rules", "cfg_warm_start",
           "cfg_rate_domain", "cfg_N", "cfg_M"]


def as_bool(x):
    return str(x).strip().lower() in ("true", "1", "yes")


def fnum(x, default=np.nan):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return default if np.isnan(v) else v


def label(r):
    parts = [str(r.get("cfg_method", "?"))]
    if r.get("cfg_method") == "cp":
        parts.append("rv1" if as_bool(r.get("cfg_rate_vars")) else "rv0")
        sem = str(r.get("cfg_semantics", "possible"))
        if sem in ("necessary", "robust"):
            parts.append(sem[:3])
        else:
            parts.append("opt1" if as_bool(r.get("cfg_optimality")) else "opt0")
        d = fnum(r.get("cfg_rate_delta"), -1)
        if d >= 0:
            parts.append(f"{str(r.get('cfg_rate_anchor', ''))[:2]}d{d:g}")
        g = fnum(r.get("cfg_rate_budget"), -1)
        if g >= 0:
            parts.append(f"G{g:g}")
        lam = fnum(r.get("cfg_plaus_lambda"), 0)
        if lam > 0:
            parts.append(f"pl{lam:g}")
        if str(r.get("cfg_rate_scope", "hidden")) != "hidden":
            parts.append(f"scope={r.get('cfg_rate_scope')}")
        sh = fnum(r.get("cfg_rate_anchor_shift"), 0)
        if sh:
            parts.append(f"sh{sh:+g}")
        nz = fnum(r.get("cfg_rate_anchor_noise"), 0)
        if nz:
            parts.append(f"nz{nz:g}")
        if as_bool(r.get("cfg_opt_pairwise")):
            parts.append("pw")
        if as_bool(r.get("cfg_opt_sort_rules")):
            parts.append("sr")
        if "cfg_warm_start" in r and not as_bool(r.get("cfg_warm_start")):
            parts.append("nows")
    else:
        if as_bool(r.get("cfg_optimality")):
            parts.append("opt1")
    return " ".join(parts)


def is_reference(r):
    return (r.get("cfg_method") == "cp" and as_bool(r.get("cfg_rate_vars"))
            and not as_bool(r.get("cfg_optimality"))
            and str(r.get("cfg_semantics", "possible")) == "possible"
            and fnum(r.get("cfg_rate_delta"), -1) < 0 and fnum(r.get("cfg_rate_budget"), -1) < 0
            and fnum(r.get("cfg_plaus_lambda"), 0) == 0
            and str(r.get("cfg_rate_scope", "hidden")) in ("hidden", "hidden+unconsumed")
            and not as_bool(r.get("cfg_opt_pairwise")) and not as_bool(r.get("cfg_opt_sort_rules"))
            and not fnum(r.get("cfg_rate_anchor_shift"), 0) and not fnum(r.get("cfg_rate_anchor_noise"), 0))


def is_reference_fallback(r):  # pipeline without rating variables, without Opt
    return (r.get("cfg_method") == "cp" and not as_bool(r.get("cfg_rate_vars"))
            and not as_bool(r.get("cfg_optimality"))
            and not as_bool(r.get("cfg_opt_pairwise")) and not as_bool(r.get("cfg_opt_sort_rules")))


def load_conditions(v3, studies):
    rows = []
    for st in studies:
        sp = os.path.join(v3, st, "summary.csv")
        if not os.path.exists(sp):
            continue
        s = pd.read_csv(sp)
        for _, r in s.iterrows():
            cid = r.get("condition_id")
            folder = os.path.join(v3, st, str(cid))
            if not os.path.isdir(folder):
                hits = glob.glob(os.path.join(v3, st, f"*{cid}*"))
                folder = hits[0] if hits else None
            if folder is None:
                continue
            d = {k: r.get(k) for k in s.columns if k.startswith("cfg_")}
            d.update(study=st, condition_id=cid, folder=folder, label=label(d),
                     per_user=os.path.join(folder, "per_user.csv"),
                     truth=os.path.join(folder, "truth_per_user.csv"),
                     rep_pct_infeasible=r.get("pct_infeasible"), rep_pct_timeout=r.get("pct_timeout"),
                     rep_ndcg=r.get("ndcg_at_n"))
            d["has_per_user"] = os.path.exists(d["per_user"])
            d["has_truth"] = os.path.exists(d["truth"])
            rows.append(d)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def boot_weights(n, rng, B):
    """B x n multinomial resampling weights (one bootstrap replicate per row)."""
    if n < 20 or B <= 0:
        return None
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)


def _pct(x):
    x = x[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)


def ratio_ci(W, num_a, num_b, den, mask=None):
    """95% CI of (sum num_a - sum num_b) / sum den over resampled users (restricted to mask)."""
    if W is None:
        return np.nan, np.nan
    m = np.ones(len(den), bool) if mask is None else mask
    a, b, d = (np.where(m, np.nan_to_num(v), 0.0) for v in (num_a, num_b, den))
    dd = W @ d
    with np.errstate(divide="ignore", invalid="ignore"):
        return _pct((W @ a - W @ b) / dd)


def mean_ci(W, x, y, mask=None):
    """95% CI of mean(x - y) over resampled users (restricted to mask)."""
    if W is None:
        return np.nan, np.nan
    m = np.ones(len(x), bool) if mask is None else mask
    diff = np.where(m, np.nan_to_num(x - y), 0.0)
    cnt = W @ m.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _pct((W @ diff) / cnt)


class Cache:
    def __init__(self, args):
        self.a = args
        self.colmap = {}
        self._pu, self._tr = {}, {}

    def per_user(self, path):
        if path not in self._pu:
            df = pd.read_csv(path)
            uc = detect(df, "user", self.a.col_user, where=path)
            sc = detect(df, "status", self.a.col_status, required=False, where=path)
            nc = detect(df, "ndcg", self.a.col_ndcg, required=False, where=path)
            self.colmap.setdefault("per_user", {"user": uc, "status": sc, "ndcg": nc})
            out = pd.DataFrame({"user": df[uc].values})
            out["slate"] = slate_mask(df, sc) if sc else True
            out["ndcg"] = pd.to_numeric(df[nc], errors="coerce").values if nc else np.nan
            if sc is None and nc is not None:
                out["slate"] = out["ndcg"].notna().values
            self._pu[path] = out.drop_duplicates("user").set_index("user")
        return self._pu[path]

    def truth(self, path):
        if path not in self._tr:
            df = pd.read_csv(path)
            uc = detect(df, "user", self.a.col_user, where=path)
            bc = detect(df, "best", self.a.col_best, required=False, where=path)
            cc = detect(df, "chosen", self.a.col_chosen, required=False, where=path)
            rc = detect(df, "regret", self.a.col_regret, required=False, where=path)
            if (bc is None or (cc is None and rc is None)) and list(df.columns) == ["user_id", "status", "n_hidden", "truth_known"][:len(df.columns)]:
                # every user without an evaluable slate (e.g. necessary top-N, all infeasible): no values at all
                self._tr[path] = pd.DataFrame({"best": np.nan, "chosen": np.nan, "topn": np.nan, "contained": np.nan,
                                               "width": np.nan}, index=pd.Index(df[uc].values, name="user"))
                return self._tr[path]
            if bc is None or (cc is None and rc is None):
                sys.exit(f"[error] truth file {path}: need a best-value column and either a chosen-value "
                         f"or a per-user regret column.\n        columns: {list(df.columns)}\n"
                         f"        use --col-best and --col-chosen (or --col-regret)")
            kc = detect(df, "contained", None, required=False, where=path)
            wc = detect(df, "width", None, required=False, where=path)
            self.colmap.setdefault("truth", {"user": uc, "best": bc, "chosen": cc, "regret": rc,
                                             "contained": kc, "width": wc})
            out = pd.DataFrame({"user": df[uc].values,
                                "best": pd.to_numeric(df[bc], errors="coerce").values})
            if cc is not None:
                out["chosen"] = pd.to_numeric(df[cc], errors="coerce").values
            else:
                out["chosen"] = out["best"] - pd.to_numeric(df[rc], errors="coerce").values
            out["contained"] = pd.to_numeric(df[kc], errors="coerce").values if kc else np.nan
            out["width"] = pd.to_numeric(df[wc], errors="coerce").values if wc else np.nan
            tc = detect(df, "topn", None, required=False, where=path)
            out["topn"] = pd.to_numeric(df[tc], errors="coerce").values if tc else np.nan
            self._tr[path] = out.drop_duplicates("user").set_index("user")
        return self._tr[path]


def pick_reference(group):
    refs = group[group.apply(is_reference, axis=1)]
    kind = "rv1-opt0-free"
    if refs.empty:
        refs = group[group.apply(is_reference_fallback, axis=1)]
        kind = "rv0-opt0"
    if refs.empty:
        return None, None
    # prefer full-box domain, then the default candidate set (upper-bound candidates on, no exposure quotas;
    # otherwise ML-10M picked its ablation row without upper-bound candidates), then the order of --studies
    col = lambda c, d: refs[c] if c in refs else pd.Series(d, index=refs.index)
    refs = refs.assign(_full=(refs.get("cfg_rate_domain", "") == "full"),
                       _ub=col("cfg_ub_candidate_set", True).fillna(True).map(as_bool),
                       _noexp=~col("cfg_provider_exposure", False).fillna(False).map(as_bool)).sort_values(
        ["_full", "_ub", "_noexp", "_order"], ascending=[False, False, False, True])
    return refs.iloc[0], kind


def pick_b1(group, need_truth=False):
    """The unconstrained top-N baseline (B1) of a group: the second fallback, for users the reference cannot serve."""
    b = group[group.get("cfg_method", pd.Series("", index=group.index)).astype(str) == "b1_topn"]
    b = b[b.has_truth] if need_truth else b[b.has_per_user]
    return None if b.empty else b.sort_values("_order").iloc[0]


def analyse_regret(conds, cache, args, rng):
    out = []
    rng2 = np.random.default_rng([args.seed, 2])  # own stream: the existing CIs stay as before
    for key, g in conds[conds.has_truth].groupby(["cfg_dataset", "cfg_operator", "cfg_seed"], dropna=False):
        ref, kind = pick_reference(g)
        if ref is None:
            print(f"[warn] regret: no reference for {key}, group skipped")
            continue
        R = cache.truth(ref.truth).join(cache.per_user(ref.per_user)[["slate"]], how="left")
        R["slate"] = R["slate"].fillna(False).astype(bool) & R["chosen"].notna() & R["best"].notna()
        Rs = R[R.slate]
        universe = Rs.index
        W = boot_weights(len(universe), rng, args.boot)
        # per-condition tables, aligned on the universe
        tabs = {}
        for _, c in g.iterrows():
            T = cache.truth(c.truth).copy()
            if c.has_per_user:
                T = T.join(cache.per_user(c.per_user)[["slate"]], how="left")
                T["slate"] = T["slate"].fillna(False).astype(bool) & T["chosen"].notna()
            else:
                T["slate"] = T["chosen"].notna()
            tabs[c.condition_id] = T
        cov = {cid: T.reindex(universe)["slate"].fillna(False).astype(bool).mean() for cid, T in tabs.items()}
        # second fallback (all users): users the reference cannot serve get the B1 slate; no constrained slate exists
        # for them, so their benchmark is the true unconstrained top-N over the candidates (B1's v_topn)
        b1 = pick_b1(g, need_truth=True)
        if b1 is not None:
            Bt = tabs[b1.condition_id]
            extra = Bt.index[Bt.slate & Bt.chosen.notna() & Bt.topn.notna()].difference(universe)
            U2 = universe.append(extra)
            inref = np.r_[np.ones(len(universe), bool), np.zeros(len(extra), bool)]
            best_all = np.r_[Rs["best"].values, Bt.topn.reindex(extra).values]
            ch_ref_all = np.r_[Rs["chosen"].values, Bt.chosen.reindex(extra).values]
            W2 = boot_weights(len(U2), rng2, args.boot)
        core = universe
        for cid, T in tabs.items():
            if cov[cid] >= args.core_min_cov:
                core = core.intersection(T.index[T.slate])
        for _, c in g.iterrows():
            T = tabs[c.condition_id]
            own = T[T.slate]
            r_own = (own.best - own.chosen).sum() / own.best.sum() if len(own) else np.nan
            A = T.reindex(universe)
            s = A["slate"].fillna(False).astype(bool).values
            best_ref = Rs["best"].values
            ch_ref = Rs["chosen"].values
            ch_c = A["chosen"].values
            # does "best" depend on the condition?  (it should not)
            bm = np.abs(A["best"].values[s] - best_ref[s]) > 1e-6 * np.maximum(1, np.abs(best_ref[s]))
            # paired
            if s.sum():
                den = best_ref[s]
                r_pair_c = (den - ch_c[s]).sum() / den.sum()
                r_pair_r = (den - ch_ref[s]).sum() / den.sum()
                lo, hi = ratio_ci(W, ch_ref, ch_c, best_ref, s)  # = regret_c - regret_r
            else:
                r_pair_c = r_pair_r = lo = hi = np.nan
            # fallback
            ch_fb = np.where(s, ch_c, ch_ref)
            r_fb = (best_ref - ch_fb).sum() / best_ref.sum()
            r_ref = (best_ref - ch_ref).sum() / best_ref.sum()
            flo, fhi = ratio_ci(W, ch_ref, ch_fb, best_ref)
            # fallback over all users: condition -> reference -> B1
            if b1 is not None:
                A2 = T.reindex(U2)
                s2 = A2["slate"].fillna(False).astype(bool).values & A2["chosen"].notna().values
                ch_fb2 = np.where(s2, A2["chosen"].values, ch_ref_all)
                r_fb2 = (best_all - ch_fb2).sum() / best_all.sum()
                r_ref2 = (best_all - ch_ref_all).sum() / best_all.sum()
                alo, ahi = ratio_ci(W2, ch_ref_all, ch_fb2, best_all)
                all_cols = dict(n_all=len(U2), n_b1_leg=int((~inref & ~s2).sum()), fallback2=b1.label,
                                regret_fallback_all=r_fb2, regret_ref_all=r_ref2, d_fallback_all=r_fb2 - r_ref2,
                                d_fallback_all_lo=alo, d_fallback_all_hi=ahi)
            else:
                all_cols = dict(n_all=np.nan, n_b1_leg=np.nan, fallback2="", regret_fallback_all=np.nan,
                                regret_ref_all=np.nan, d_fallback_all=np.nan, d_fallback_all_lo=np.nan,
                                d_fallback_all_hi=np.nan)
            # core
            K = T.reindex(core)
            Rk = Rs.reindex(core)
            r_core = ((Rk.best - K.chosen).sum() / Rk.best.sum()) if (len(core) and cov[c.condition_id] >= args.core_min_cov) else np.nan
            # projection (if present)
            cont = own["contained"].mean() if "contained" in own else np.nan
            wid = own["width"].mean() if "width" in own else np.nan
            out.append(dict(
                dataset=key[0], operator=key[1], seed=key[2], study=c.study, condition=c.label,
                condition_id=c.condition_id, is_reference=c.condition_id == ref.condition_id,
                reference=ref.label, reference_kind=kind, n_universe=len(universe),
                coverage=cov[c.condition_id], n_core=len(core),
                regret_own=r_own, regret_paired=r_pair_c, regret_paired_ref=r_pair_r,
                d_paired=r_pair_c - r_pair_r, d_paired_lo=lo, d_paired_hi=hi,
                regret_fallback=r_fb, regret_ref=r_ref, d_fallback=r_fb - r_ref,
                d_fallback_lo=flo, d_fallback_hi=fhi, regret_core=r_core,
                best_mismatch_share=bm.mean() if s.sum() else np.nan,
                dom_contained=cont, dom_width=wid,
                rep_pct_infeasible=c.rep_pct_infeasible, rep_pct_timeout=c.rep_pct_timeout, **all_cols))
    return pd.DataFrame(out)


def analyse_ndcg(conds, cache, args, rng):
    out = []
    rng2 = np.random.default_rng([args.seed, 2])  # own stream: the existing CIs stay as before
    pu = conds[conds.has_per_user]
    for key, g in pu.groupby(["cfg_dataset", "cfg_operator", "cfg_seed", "cfg_N", "cfg_M"], dropna=False):
        ref, kind = pick_reference(g)
        if ref is None:
            continue
        R = cache.per_user(ref.per_user)
        if R["ndcg"].isna().all():
            continue
        Rs = R[R.slate & R.ndcg.notna()]
        universe = Rs.index
        W = boot_weights(len(universe), rng, args.boot)
        b1 = pick_b1(g)
        if b1 is not None:  # second fallback over all users: condition -> reference -> B1
            B = cache.per_user(b1.per_user)
            Bs = B[B.slate & B.ndcg.notna()]
            extra = Bs.index.intersection(R.index).difference(universe)
            U2 = universe.append(extra)
            inref = np.r_[np.ones(len(universe), bool), np.zeros(len(extra), bool)]
            nref_all = np.r_[Rs["ndcg"].values, Bs.ndcg.reindex(extra).values]
            W2 = boot_weights(len(U2), rng2, args.boot)
        for _, c in g.iterrows():
            P = cache.per_user(c.per_user)
            own = P[P.slate & P.ndcg.notna()]
            A = P.reindex(universe)
            s = (A["slate"].fillna(False).astype(bool) & A["ndcg"].notna()).values
            nr, nc = Rs["ndcg"].values, A["ndcg"].values
            if s.sum():
                lo, hi = mean_ci(W, nc, nr, s)
                pair_c, pair_r = nc[s].mean(), nr[s].mean()
            else:
                lo = hi = pair_c = pair_r = np.nan
            fb = np.where(s, nc, nr)
            flo, fhi = mean_ci(W, fb, nr)
            if b1 is not None:
                A2 = P.reindex(U2)
                s2 = (A2["slate"].fillna(False).astype(bool) & A2["ndcg"].notna()).values
                fb2 = np.where(s2, A2["ndcg"].values, nref_all)
                alo, ahi = mean_ci(W2, fb2, nref_all)
                all_cols = dict(n_all=len(U2), n_universe_all=len(R), n_b1_leg=int((~inref & ~s2).sum()),
                                fallback2=b1.label, ndcg_fallback_all=fb2.mean(), ndcg_ref_all=nref_all.mean(),
                                d_fallback_all=fb2.mean() - nref_all.mean(), d_fallback_all_lo=alo,
                                d_fallback_all_hi=ahi)
            else:
                all_cols = dict(n_all=np.nan, n_universe_all=len(R), n_b1_leg=np.nan, fallback2="",
                                ndcg_fallback_all=np.nan, ndcg_ref_all=np.nan, d_fallback_all=np.nan,
                                d_fallback_all_lo=np.nan, d_fallback_all_hi=np.nan)
            out.append(dict(
                dataset=key[0], operator=key[1], seed=key[2], N=key[3], M=key[4], study=c.study,
                condition=c.label, condition_id=c.condition_id,
                is_reference=c.condition_id == ref.condition_id, reference=ref.label,
                reference_kind=kind, n_universe=len(universe), coverage=s.mean(),
                ndcg_own=own["ndcg"].mean() if len(own) else np.nan,
                ndcg_zero=np.nansum(np.where(s, nc, 0)) / len(universe),
                ndcg_paired=pair_c, ndcg_paired_ref=pair_r, d_paired=pair_c - pair_r,
                d_paired_lo=lo, d_paired_hi=hi,
                ndcg_fallback=fb.mean(), ndcg_ref=nr.mean(), d_fallback=fb.mean() - nr.mean(),
                d_fallback_lo=flo, d_fallback_hi=fhi,
                rep_ndcg=c.rep_ndcg, rep_pct_infeasible=c.rep_pct_infeasible,
                rep_pct_timeout=c.rep_pct_timeout, **all_cols))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# checks that need only summaries
# --------------------------------------------------------------------------
def opt_monotonicity(v3, studies):
    flags = []
    drop = {"cfg_optimality", "cfg_name", "cfg_out_dir", "cfg_n_workers", "cfg_data_dir", "cfg_semantics"}
    for st in studies:
        sp = os.path.join(v3, st, "summary.csv")
        if not os.path.exists(sp):
            continue
        s = pd.read_csv(sp)
        if "cfg_optimality" not in s:
            continue
        keys = [c for c in s.columns if c.startswith("cfg_") and c not in drop]
        s2 = s.copy()
        s2[keys] = s2[keys].astype(str)
        for k, g in s2.groupby(keys):
            on = g[g.cfg_optimality.map(as_bool)]
            off = g[~g.cfg_optimality.map(as_bool)]
            if on.empty or off.empty:
                continue
            a, b = on.iloc[0], off.iloc[0]
            if a.pct_infeasible < b.pct_infeasible - 0.1:
                flags.append(dict(study=st, condition_opt1=a.condition_id, condition_opt0=b.condition_id,
                                  infeasible_opt0=b.pct_infeasible, infeasible_opt1=a.pct_infeasible,
                                  timeout_opt0=b.pct_timeout, timeout_opt1=a.pct_timeout,
                                  note="(Opt) cannot remove infeasibility: the gap is unproven users (timeouts) "
                                       "or a model difference; report infeasible+timeout"))
    return pd.DataFrame(flags)


def projection_lift(reg, v3):
    if reg.empty or reg["dom_contained"].isna().all():
        return pd.DataFrame()
    calp = os.path.join(v3, "B_calibration", "calibration.csv")
    cal = pd.read_csv(calp) if os.path.exists(calp) else None
    rows = []
    sub = reg.dropna(subset=["dom_contained"])
    sub = sub[sub.condition.str.contains(r"opt1|nec|rob|pl")]  # projection is defined given (Opt)/semantics
    for _, r in sub.iterrows():
        m = re.search(r"(im|us)d([0-9.]+)", r.condition)
        if m is None:
            cov = 1.0  # free box always contains the true rating
        elif cal is not None:
            anchor = "imputer" if m.group(1) == "im" else "user_mean"
            q = cal[(cal.dataset == r.dataset) & (cal.anchor == anchor) &
                    (np.isclose(cal.delta.astype(float), float(m.group(2)))) &
                    (cal.pool.astype(str).str.contains("hidden"))]
            cov = float(q.coverage.iloc[0]) if len(q) else np.nan
        else:
            cov = np.nan
        chance = cov * r.dom_width
        rows.append(dict(dataset=r.dataset, operator=r.operator, condition=r.condition,
                         box_coverage=cov, width_ratio=r.dom_width, contained=r.dom_contained,
                         chance_contained=chance, lift=r.dom_contained / chance if chance else np.nan))
    return pd.DataFrame(rows)


def seed_spread(v3):
    pairs = {"S_seeds_A": ["A_ablation_ml1m"], "S_seeds_B_domain_ml1m": ["B_domain_ml1m"],
             "S_seeds_D_plaus_ml1m": ["D_plaus_ml1m"], "S_seeds_E_semantics_ml1m": ["E_semantics_ml1m"]}
    metrics = ["pct_infeasible", "pct_timeout", "ndcg_at_n", "ndcg_at_n_all"]
    drop = {"cfg_seed", "cfg_name", "cfg_out_dir", "cfg_n_workers", "cfg_data_dir", "cfg_user_sample"}
    out = []
    for sd, mains in pairs.items():
        frames = [pd.read_csv(p) for p in [os.path.join(v3, x, "summary.csv") for x in [sd] + mains]
                  if os.path.exists(p)]
        if len(frames) < 2:
            continue
        s = pd.concat(frames, ignore_index=True)
        keys = [c for c in s.columns if c.startswith("cfg_") and c not in drop]
        s[keys] = s[keys].astype(str)
        for k, g in s.groupby(keys):
            if g.cfg_seed.nunique() < 2:
                continue
            d = {"study": sd, "operator": g.iloc[0].get("cfg_operator"), "condition": label(g.iloc[0].to_dict()), "seeds": ",".join(map(str, sorted(g.cfg_seed.unique())))}
            for m in metrics:
                if m in g:
                    d[f"{m}_mean"], d[f"{m}_sd"] = g[m].mean(), g[m].std(ddof=1)
                    d[f"{m}_min"], d[f"{m}_max"] = g[m].min(), g[m].max()
            out.append(d)
    return pd.DataFrame(out)


def biased_anchor_table(reg):
    """Regret (fallback) of each method at anchor shift 0 vs the shifted reruns."""
    if reg is None or reg.empty or not reg.condition.str.contains(r" sh[+-]").any():
        return pd.DataFrame()
    r = reg[reg.cfg_like_cp].copy() if "cfg_like_cp" in reg else reg.copy()
    r["shift"] = r.condition.str.extract(r" sh([+-][0-9.]+)")[0].fillna("0")
    r = r[r.seed.isin(r.loc[r["shift"] != "0", "seed"].unique())]  # seed runs (7, 13) have no shifted rows
    r["base"] = r.condition.str.replace(r" sh[+-][0-9.]+", "", regex=True)
    keep = r.groupby(["dataset", "operator", "base"])["shift"].transform("nunique") > 1
    r = r[keep]
    if r.empty:
        return pd.DataFrame()
    p = r.pivot_table(index=["dataset", "operator", "base"], columns="shift",
                      values=["regret_fallback", "coverage"], aggfunc="first")
    p.columns = [f"{a}@shift{b}" for a, b in p.columns]
    return p.reset_index()


def seed_regret(reg):
    """Regret over seeds: mean and sd (over seeds) of the fallback regret and of d_fallback, per condition."""
    if reg is None or reg.empty or reg.seed.nunique() < 2:
        return pd.DataFrame()
    r = reg[~reg.is_reference.astype(bool)] if "is_reference" in reg else reg
    rows = []
    for (ds, op, cond), g in r.groupby(["dataset", "operator", "condition"]):
        if g.seed.nunique() < 2:
            continue
        g = g.drop_duplicates("seed")
        rows.append(dict(dataset=ds, operator=op, condition=cond, seeds=",".join(map(str, sorted(g.seed))),
                         coverage_mean=g.coverage.mean(),
                         regret_fallback_mean=g.regret_fallback.mean(), regret_fallback_sd=g.regret_fallback.std(ddof=1),
                         d_fallback_mean=g.d_fallback.mean(), d_fallback_sd=g.d_fallback.std(ddof=1),
                         d_fallback_ci_excludes0_all=bool(((g.d_fallback_hi < 0) | (g.d_fallback_lo > 0)).all())))
    return pd.DataFrame(rows)


def v2_dump(root, v3):
    cols = ["cfg_dataset", "cfg_operator", "cfg_rate_vars", "cfg_optimality", "cfg_rate_scope",
            "cfg_k_nn", "cfg_cf_norm", "cfg_eta_rate", "pct_infeasible", "pct_timeout",
            "pct_feasible_not_proven_optimal", "n_active_rate_mean", "ndcg_at_n", "condition_id"]
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "v2_results", "*", "summary.csv"))) + \
            [os.path.join(v3, "A_contrast_ml1m", "summary.csv")]:
        if not os.path.exists(p):
            continue
        s = pd.read_csv(p)
        if "cfg_optimality" not in s:
            continue
        s = s[s.cfg_optimality.map(as_bool)]
        if "cfg_dataset" in s:
            s = s[s.cfg_dataset.astype(str).str.contains("ml-1m|ml1m")]
        s = s[[c for c in cols if c in s.columns]].copy()
        s.insert(0, "source", os.path.relpath(p, root))
        rows.append(s)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def md(df, cols, fmt=None, maxrows=400):
    if df is None or df.empty:
        return "_(nothing)_\n"
    fmt = fmt or {}
    d = df[[c for c in cols if c in df.columns]].head(maxrows)
    lines = ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
    for _, r in d.iterrows():
        cells = []
        for c in d.columns:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else (fmt.get(c, "{:.4f}").format(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def ci(row, a, lo, hi, scale=1.0, digits=4):
    if pd.isna(row[a]):
        return ""
    s = f"{row[a] * scale:+.{digits}f}"
    if not pd.isna(row[lo]):
        s += f" [{row[lo] * scale:+.{digits}f}, {row[hi] * scale:+.{digits}f}]"
        if row[lo] > 0 or row[hi] < 0:
            s += " *"
    return s


def write_report(out, reg, nd, lift, mono, seeds, v2, colmap, valid, bias=None, seedreg=None):
    L = ["# Matched-population analysis of the v3 results\n",
         "Reference per (dataset, operator, seed): CP with rating variables, **without (Opt)**, free domains. "
         "`own` = as reported (users with a slate). `paired` = users with a slate in both the condition and the "
         "reference. `fallback` = every user the reference serves; users without a slate in the condition get "
         "the reference slate. `core` = users with a slate in every condition of the group with coverage >= the "
         "threshold. `fallback_all` = every evaluated user: condition slate, else the reference slate, else the "
         "unconstrained top-N (B1) for the users the reference cannot serve; their regret benchmark is the true "
         "unconstrained top-N value, since no constrained slate exists for them. "
         "Differences are condition − reference with a 95% bootstrap CI over users; `*` = CI excludes 0.\n",
         "**How to read it.** If `regret_own` falls but `d_paired` is ~0, the gain came from dropping users, "
         "not from better slates. `d_fallback` is the number to put in the paper: it is what a deployment "
         "that falls back to the Opt-free slate would gain.\n",
         f"Detected columns: `{json.dumps(colmap)}`\n"]
    if valid is not None and not valid.empty:
        L += ["## 0. Validation: recomputed own regret vs truth_summary.csv\n",
              "If `max_abs_diff` is not ~0 the column mapping is wrong: rerun with `--col-best/--col-chosen`.\n",
              md(valid, list(valid.columns))]
    if reg is not None and not reg.empty:
        r = reg.copy()
        r["d_paired [CI]"] = r.apply(lambda x: ci(x, "d_paired", "d_paired_lo", "d_paired_hi"), axis=1)
        r["d_fallback [CI]"] = r.apply(lambda x: ci(x, "d_fallback", "d_fallback_lo", "d_fallback_hi"), axis=1)
        r["d_fallback_all [CI]"] = r.apply(lambda x: ci(x, "d_fallback_all", "d_fallback_all_lo", "d_fallback_all_hi"), axis=1)
        L.append("## 1. Regret against the true completion (lower is better)\n")
        for (ds, op, sd), g in r.groupby(["dataset", "operator", "seed"], dropna=False):
            L.append(f"### {ds} · {op} · seed {sd}  (reference: `{g.reference.iloc[0]}`, "
                     f"{int(g.n_universe.iloc[0])} users, core = {int(g.n_core.iloc[0])})\n")
            L.append(md(g.sort_values(["is_reference", "condition"], ascending=[False, True]),
                        ["condition", "coverage", "regret_own", "regret_paired", "d_paired [CI]",
                         "regret_fallback", "d_fallback [CI]", "regret_fallback_all", "d_fallback_all [CI]",
                         "regret_core", "best_mismatch_share"],
                        {"coverage": "{:.3f}"}))
    if nd is not None and not nd.empty:
        n = nd.copy()
        n["d_paired [CI]"] = n.apply(lambda x: ci(x, "d_paired", "d_paired_lo", "d_paired_hi"), axis=1)
        n["d_fallback [CI]"] = n.apply(lambda x: ci(x, "d_fallback", "d_fallback_lo", "d_fallback_hi"), axis=1)
        n["d_fallback_all [CI]"] = n.apply(lambda x: ci(x, "d_fallback_all", "d_fallback_all_lo", "d_fallback_all_hi"), axis=1)
        L.append("## 2. NDCG@N (higher is better)\n")
        L.append("`ndcg_zero` counts users without a slate as 0, over the users the reference serves "
                 "(close to the summaries' `ndcg_at_n_all`).\n")
        for (ds, op, sd, N, M), g in n.groupby(["dataset", "operator", "seed", "N", "M"], dropna=False):
            L.append(f"### {ds} · {op} · seed {sd} · N={N} M={M}  (reference: `{g.reference.iloc[0]}`)\n")
            L.append(md(g.sort_values(["is_reference", "study", "condition"], ascending=[False, True, True]),
                        ["study", "condition", "coverage", "ndcg_own", "ndcg_zero", "ndcg_paired",
                         "d_paired [CI]", "ndcg_fallback", "d_fallback [CI]", "ndcg_fallback_all",
                         "d_fallback_all [CI]"], {"coverage": "{:.3f}"}))
    L += ["## 3. Projection lift (is backward inference better than chance?)\n",
          "`chance_contained` = box coverage × width ratio: what a box shrunk at random to the same width "
          "would contain. Lift ≈ 1 means the projection carries no information about the true rating.\n",
          md(lift, list(lift.columns) if not lift.empty else [])]
    L += ["## 4. (Opt) monotonicity violations\n",
          "Adding (Opt) only adds constraints, so it cannot lower proven infeasibility. Rows here hide timeouts "
          "or a model change.\n", md(mono, list(mono.columns) if not mono.empty else [])]
    L += ["## 5. Seed spread (7, 13, 42)\n", md(seeds, list(seeds.columns) if not seeds.empty else [])]
    if seedreg is not None and not seedreg.empty:
        L += ["### 5b. Regret over seeds (fallback regret and its difference to the reference, mean and sd over seeds; "
              "`ci_all` = the per-seed 95% CI of d_fallback excludes 0 for every seed)\n",
              md(seedreg, list(seedreg.columns))]
    L += ["## 6. (Opt) rows, v2 rerun vs v3 contrast (ML-1M)\n",
          "Compare with the draft's Table 3 (CP-combined + Opt: 4.4 / 2.9 / 0.5 / 0.6 %).\n",
          md(v2, list(v2.columns) if not v2.empty else [])]
    if bias is not None and not bias.empty:
        L += ["## 7. Biased anchor: regret (fallback) at shift 0 vs shifted anchors\n",
              "The method earns its keep if point imputation (`opt0 imd0`) degrades with the shift while "
              "`rob`/`pl` degrade less.\n", md(bias, list(bias.columns))]
    with open(os.path.join(out, "REPORT_matched.md"), "w") as f:
        f.write("\n".join(L))


def validate(reg, v3):
    """Compare recomputed own regret with the truth_summary.csv of each study."""
    if reg is None or reg.empty:
        return None
    rows = []
    for st, g in reg.groupby("study"):
        p = os.path.join(v3, st, "truth_summary.csv")
        if not os.path.exists(p):
            continue
        t = pd.read_csv(p)
        if "condition_id" in t and "spo_norm_regret" in t:
            m = g.merge(t[["condition_id", "spo_norm_regret"]], on="condition_id")
            if len(m):
                rows.append(dict(study=st, n=len(m),
                                 max_abs_diff=float((m.regret_own - m.spo_norm_regret).abs().max())))
        elif "spo_norm_regret" in t:
            a = np.sort(g.regret_own.dropna().round(3).values)
            b = np.sort(t.spo_norm_regret.dropna().round(3).values)
            rows.append(dict(study=st, n=len(a), max_abs_diff=np.nan,
                             note=f"no condition_id in truth_summary; {np.isin(a, b).mean():.0%} of values found"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="results_for_reviewers (contains v3_results/)")
    ap.add_argument("--out", default="matched_v3")
    ap.add_argument("--studies", nargs="*", default=None,
                    help="study folders to read (default: all in v3_results, reference-rich ones first)")
    ap.add_argument("--inspect", action="store_true", help="print column names and exit")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--core-min-cov", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-ndcg", action="store_true")
    ap.add_argument("--no-seed-regret", action="store_true", help="leave the S_seeds_* studies out of the regret analysis")
    for k in ["user", "status", "ndcg", "best", "chosen", "regret"]:
        ap.add_argument(f"--col-{k}", default=None)
    a = ap.parse_args()

    v3 = os.path.join(a.root, "v3_results")
    if not os.path.isdir(v3):
        v3 = a.root  # allow pointing directly at v3_results
    prio = ["B_domain_ml1m", "B_domain_kuairec", "B_domain_goodreads", "C_truth", "C_baselines",
            "A_contrast_ml1m", "A_ablation_ml1m", "A_ablation_ml10m", "A_newdata"]
    allst = sorted(d for d in os.listdir(v3) if os.path.exists(os.path.join(v3, d, "summary.csv")))
    studies = a.studies or ([s for s in prio if s in allst] + [s for s in allst if s not in prio])
    # seed studies: only those with a truth evaluation enter the regret analysis (S_seeds_A has none)
    studies = [s for s in studies if not s.startswith("S_seeds")
               or (not a.no_seed_regret and os.path.exists(os.path.join(v3, s, "truth_summary.csv")))]

    if a.inspect:
        for st in studies:
            for fn in ["per_user.csv", "truth_per_user.csv"]:
                hits = glob.glob(os.path.join(v3, st, "*", fn))
                if hits:
                    df = pd.read_csv(hits[0], nrows=3)
                    print(f"\n== {st}/{os.path.basename(os.path.dirname(hits[0]))}/{fn}\n   {list(df.columns)}")
                    print(df.head(2).to_string()[:1200])
        return

    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    conds = load_conditions(v3, studies)
    if conds.empty:
        sys.exit("[error] no conditions found; check --root")
    conds["_order"] = conds.study.map({s: i for i, s in enumerate(studies)})
    # R2: the never-consumed scope changes the true scores (v_star), so it gets its own groups and reference
    unc = conds.get("cfg_rate_scope", pd.Series("", index=conds.index)).astype(str) == "hidden+unconsumed"
    conds.loc[unc, "cfg_dataset"] = conds.loc[unc, "cfg_dataset"].astype(str) + "+unconsumed"
    # R4: a non-default EASE penalty is a different scoring function (different v_star): its own groups too
    if "cfg_ease_lambda" in conds:
        lam = pd.to_numeric(conds.cfg_ease_lambda, errors="coerce")
        odd = (conds.get("cfg_operator").astype(str) == "ease") & lam.notna() & (lam != 1000.0)
        conds.loc[odd, "cfg_dataset"] = conds.loc[odd, "cfg_dataset"].astype(str) + \
            " ease_lambda=" + lam[odd].map(lambda v: f"{v:g}")
    print(f"{len(conds)} conditions in {conds.study.nunique()} studies "
          f"({conds.has_truth.sum()} with truth_per_user.csv)")
    cache = Cache(a)

    print("regret ...")
    reg = analyse_regret(conds, cache, a, rng)
    nd = pd.DataFrame() if a.skip_ndcg else (print("ndcg ...") or analyse_ndcg(conds, cache, a, rng))
    print("checks ...")
    lift = projection_lift(reg, v3)
    mono = opt_monotonicity(v3, studies)
    seeds = seed_spread(v3)
    v2 = v2_dump(a.root, v3)
    valid = validate(reg, v3)
    bias = biased_anchor_table(reg)
    seedreg = seed_regret(reg)

    for name, df in [("regret_matched", reg), ("ndcg_matched", nd), ("projection_lift", lift),
                     ("opt_monotonicity_flags", mono), ("seed_spread", seeds), ("v2_vs_v3_opt", v2),
                     ("validation", valid), ("biased_anchor", bias), ("seed_regret", seedreg)]:
        if df is not None and not df.empty:
            df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    with open(os.path.join(a.out, "column_map.json"), "w") as f:
        json.dump(cache.colmap, f, indent=2)
    write_report(a.out, reg, nd, lift, mono, seeds, v2, cache.colmap, valid, bias, seedreg)
    print(f"done -> {a.out}/REPORT_matched.md")
    if valid is not None and not valid.empty and (valid.get("max_abs_diff", pd.Series([0])).fillna(0) > 1e-3).any():
        print("[warn] recomputed regret differs from truth_summary.csv; check column_map.json")


if __name__ == "__main__":
    main()
