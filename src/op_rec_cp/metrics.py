"""F8 -- evaluation metrics (Section 10.2)."""
from __future__ import annotations

import numpy as np

from .cp_model import SOLVED, exposure_bounds


def precision_recall_ndcg(slate: list[int], relevant: set[int], N: int) -> tuple[float, float, float]:
    if not relevant:
        return 0.0, 0.0, 0.0
    hits = [1.0 if i in relevant else 0.0 for i in slate[:N]]
    p = sum(hits) / N
    r = sum(hits) / len(relevant)
    dcg = sum(h / np.log2(k + 2) for k, h in enumerate(hits))
    idcg = sum(1.0 / np.log2(k + 2) for k in range(min(N, len(relevant))))
    return p, r, dcg / idcg


def intra_list_diversity(slate: list[int], emb_unit: np.ndarray) -> float:
    """Mean pairwise (1 - cosine) within the slate."""
    if len(slate) < 2:
        return float("nan")
    E = emb_unit[slate]
    S = E @ E.T
    iu = np.triu_indices(len(slate), k=1)
    return float(np.mean(1.0 - S[iu]))


def slate_violations(slate: list[int], u_history: np.ndarray, cfg, op, ds) -> dict[str, int]:
    """Does the slate violate the (Cat), (Div), (Expl/W-link) targets of `cfg`?
    Used for every method so that unconstrained baselines can be compared."""
    from .diversity import conflict_pairs
    out = {"viol_cat": 0, "viol_div": 0, "viol_expl": 0}
    if not slate:
        return out
    items = np.array(slate)
    counts = np.asarray(ds.item_genres[items].sum(axis=0)).ravel()
    present = counts > 0
    if (counts[present] > cfg.cat_upper).any() or (cfg.cat_lower > 0 and (counts[present] < cfg.cat_lower).any()):
        out["viol_cat"] = 1
    if conflict_pairs(items, cfg.diversity_mode, op, ds.item_genres, cfg.eta_sim):
        out["viol_div"] = 1
    if len(u_history):
        Wt = op.wtilde_block(u_history, items)
        support = (Wt >= cfg.eta).sum(axis=0)
        out["viol_expl"] = int((support < cfg.kappa).any())
    else:
        out["viol_expl"] = 1
    return out


def aggregate(rows: list[dict], ds, cfg, slates: dict[int, list[int]]) -> dict[str, float]:
    n = len(rows)
    solved = [r for r in rows if r["status"] in SOLVED]
    ns = len(solved)

    def mean(key, rs=solved):
        v = [r[key] for r in rs if r.get(key) is not None and not (isinstance(r[key], float) and np.isnan(r[key]))]
        return float(np.mean(v)) if v else float("nan")

    def pct(pred, rs=rows):
        return 100.0 * sum(1 for r in rs if pred(r)) / max(1, len(rs))

    m = {
        "n_users": n,
        "n_solved": ns,
        "precision_at_n": mean("precision"),
        "recall_at_n": mean("recall"),
        "ndcg_at_n": mean("ndcg"),
        # same metrics over *all* users, counting unsolved users as empty slates
        "ndcg_at_n_all": float(sum(r["ndcg"] for r in solved) / max(1, n)),
        "precision_at_n_all": float(sum(r["precision"] for r in solved) / max(1, n)),
        "intra_list_diversity": mean("ild"),
        "pct_infeasible": pct(lambda r: r["status"] == "INFEASIBLE"),
        "pct_timeout": pct(lambda r: r["status"] == "TIMEOUT"),
        "pct_error": pct(lambda r: r["status"] == "ERROR"),
        "pct_feasible_not_proven_optimal": pct(lambda r: r["status"] == "FEASIBLE"),
        "pct_dominance_satisfied": pct(lambda r: bool(r.get("dominance"))),
        "pct_candidates_certified": pct(lambda r: bool(r.get("cand_certified"))),
        "pct_ub_candidate_set_used": pct(lambda r: bool(r.get("used_ub_candidates"))),
        "pct_viol_cat": pct(lambda r: r.get("viol_cat", 0) == 1, solved),
        "pct_viol_div": pct(lambda r: r.get("viol_div", 0) == 1, solved),
        "pct_viol_expl": pct(lambda r: r.get("viol_expl", 0) == 1, solved),
        "pct_viol_prot": pct(lambda r: r.get("viol_prot", 0) == 1, solved),
        "protected_share": mean("n_protected") / max(1, cfg.N) if solved else float("nan"),
        "solve_time_ms_mean": mean("solve_time_ms", rows),
        "solve_time_ms_median": float(np.median([r["solve_time_ms"] for r in rows])) if rows else float("nan"),
        "solve_time_ms_p95": float(np.percentile([r["solve_time_ms"] for r in rows], 95)) if rows else float("nan"),
        "build_time_ms_mean": mean("build_time_ms", rows),
        "warm_start_ms_mean": mean("warm_start_ms", rows),
        "total_time_ms_mean": float(np.mean([r["solve_time_ms"] + r["build_time_ms"] + r.get("warm_start_ms", 0.0)
                                             for r in rows])) if rows else float("nan"),
        "n_active_rate_mean": mean("n_active_rate_vars", rows),
        "n_active_rate_max": float(max((r["n_active_rate_vars"] for r in rows), default=0)),
        "n_conflict_pairs_mean": mean("n_conflict_pairs", rows),
        "n_y_vars_mean": mean("n_y_vars", rows),
        "n_cp_vars_mean": mean("n_cp_vars", rows),
        "n_cp_constraints_mean": mean("n_cp_constraints", rows),
    }
    # infeasibility causes
    causes: dict[str, int] = {}
    for r in rows:
        if r["status"] == "INFEASIBLE":
            c = r.get("infeasible_constraint") or "n/a"
            causes[c] = causes.get(c, 0) + 1
    m["infeasible_causes"] = ";".join(f"{k}:{v}" for k, v in sorted(causes.items(), key=lambda kv: -kv[1]))
    # v3: minimal repairs, rule statistics, plausibility deviation
    reps: dict[str, int] = {}
    for r in rows:
        if r.get("repairs"):
            reps[r["repairs"]] = reps.get(r["repairs"], 0) + 1
    m["repairs"] = ";".join(f"{k}:{v}" for k, v in sorted(reps.items(), key=lambda kv: -kv[1]))
    for key in sorted({k for r in rows for k in r if k.startswith("st_")}):
        m[key + "_mean"] = mean(key, rows)
    m["plaus_dev_mean"] = mean("plaus_dev_mean")
    m["pct_proven_optimal"] = pct(lambda r: r["status"] == "OPTIMAL")

    # catalogue coverage
    rec = set()
    for r in solved:
        rec.update(slates.get(r["user_id"], []))
    m["catalogue_coverage"] = len(rec) / ds.n_items

    # provider exposure deviation from target bounds (global, over solved users)
    shares = np.bincount(ds.provider_of, minlength=len(ds.provider_names)) / ds.n_items
    counts = np.zeros(len(shares))
    for r in solved:
        for i in slates.get(r["user_id"], []):
            counts[ds.provider_of[i]] += 1
    T = counts.sum()
    if T > 0:
        L, U = exposure_bounds(shares, int(T), cfg)
        dev = np.maximum(0, L - counts) + np.maximum(0, counts - U)
        m["provider_exposure_dev"] = float(dev.sum() / T)          # share of slots out of bounds
        m["provider_exposure_dev_mean"] = float(np.mean(dev / T))  # mean per provider
        m["n_providers_out_of_bounds"] = int((dev > 0).sum())
    else:
        m["provider_exposure_dev"] = m["provider_exposure_dev_mean"] = float("nan")
        m["n_providers_out_of_bounds"] = 0
    return m
