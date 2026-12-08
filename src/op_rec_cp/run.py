"""Experiment runner / CLI.

    python -m op_rec_cp.run --config configs/full_ablation_ml1m.yaml --list
    python -m op_rec_cp.run --config configs/full_ablation_ml1m.yaml --prepare
    python -m op_rec_cp.run --config configs/full_ablation_ml1m.yaml --condition-index 3
    python -m op_rec_cp.run --config configs/full_ablation_ml1m.yaml            # all conditions
    python -m op_rec_cp.run --config configs/full_ablation_ml1m.yaml --aggregate
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
import yaml
from tabulate import tabulate

from . import baselines
from .config import ExperimentConfig, load_sweep
from .cp_model import SOLVED, Flags, build_and_solve, diagnose, repairs, user_extras
from .data import build_dataset, safe_name, select_users
from .metrics import aggregate, intra_list_diversity, precision_recall_ndcg, slate_violations
from .operators import get_imputer, get_operator
from .scoring import rate_domains, score_user

log = logging.getLogger("op_rec_cp")
_CTX: dict = {}


# ----------------------------------------------------------------------------- context
def data_tag(cfg: ExperimentConfig) -> str:
    return f"{safe_name(cfg.dataset)}_s{cfg.seed}_t{cfg.test_frac}_h{cfg.hide_rating_frac}_K{cfg.K}"


def setup_context(cfg: ExperimentConfig) -> dict:
    t0 = time.time()
    ds = build_dataset(cfg.dataset, cfg.data_dir, cfg.test_frac, cfg.hide_rating_frac, cfg.seed, cfg.K)
    if ds.K != cfg.K:
        # the model uses cfg.K for rating domains and anchors (Book-Crossing, 1..10, ran with the default K = 5)
        log.warning("dataset %s has ratings 1..%d but the config uses K = %d: rating domains are [1, %d]",
                    cfg.dataset, ds.K, cfg.K, cfg.K)
    cache = os.path.join(cfg.data_dir, "cache")
    tag = data_tag(cfg)
    op = get_operator(cfg.operator, ds.R_obs, cfg, cache, tag)
    eval_op = op if cfg.operator == "mf" else get_operator("mf", ds.R_obs, cfg, cache, tag)
    imputer = get_imputer(ds.R_obs, cfg, cache, tag) if needs_imputer(cfg) else None
    shares = np.bincount(ds.provider_of, minlength=len(ds.provider_names)) / ds.n_items
    # v3: protected (long-tail) items = all but the top longtail_frac by training popularity
    head = np.argsort(-ds.item_pop, kind="stable")[:int(round(cfg.longtail_frac * ds.n_items))]
    protected = np.ones(ds.n_items, bool)
    protected[head] = False
    log.info("context ready in %.1fs: %s m=%d n=%d nnz(obs)=%d nnz(hidden)=%d nnz(test)=%d",
             time.time() - t0, cfg.dataset, ds.n_users, ds.n_items, ds.R_obs.nnz, ds.hidden.nnz,
             ds.test.nnz)
    return dict(cfg=cfg, ds=ds, op=op, eval_op=eval_op, imputer=imputer, shares=shares, protected=protected)


def needs_imputer(cfg) -> bool:
    if cfg.method == "b5_pipeline":
        return True
    if not cfg.rate_vars:
        return False
    return cfg.rate_domain == "imputer_pm1" or (
        cfg.rate_anchor == "imputer" and (cfg.rate_domain == "anchor" or cfg.plaus_lambda > 0 or cfg.rate_budget >= 0))


# ----------------------------------------------------------------------------- per-user helpers
def _base_row(u):
    return dict(user_id=int(u), status="SKIPPED", infeasible_constraint=None, solve_time_ms=0.0,
                build_time_ms=0.0, warm_start_ms=0.0, n_active_rate_vars=0, n_active_rate_potential=0,
                n_conflict_pairs=0, n_y_vars=0, n_explainable=0, n_cp_vars=0, n_cp_constraints=0,
                n_candidates=0, dominance=None, delta=None, gamma=None, cand_certified=None,
                used_ub_candidates=None, n_obs=0, n_hidden=0, objective=None, best_bound=None, slate="")


def _fill_scored(row, su):
    row["cands"] = " ".join(map(str, su.candidates.tolist()))
    row.update(n_candidates=len(su.candidates), dominance=su.dominance_satisfied,
               delta=su.delta, gamma=su.gamma, cand_certified=su.cand_certified,
               used_ub_candidates=su.used_ub_candidates, n_obs=len(su.obs_idx),
               n_hidden=len(su.hidden), n_active_rate_potential=su.n_active_rate)


def _evaluate(row, u, slate, history):
    cfg, ds = _CTX["cfg"], _CTX["ds"]
    row["slate"] = " ".join(map(str, slate))
    if row["status"] not in SOLVED:
        return row
    a, b = ds.test.indptr[u], ds.test.indptr[u + 1]
    rel = set(ds.test.indices[a:b][ds.test.data[a:b] >= getattr(ds, "rel_min", 1)].tolist())
    p, r, nd = precision_recall_ndcg(slate, rel, cfg.N)
    ev = _CTX.get("eval_op")
    row.update(precision=p, recall=r, ndcg=nd,
               ild=intra_list_diversity(slate, ev.Q_unit) if ev is not None else float("nan"))
    row.update(slate_violations(slate, history, cfg, _CTX["op"], ds))
    prot = _CTX["protected"]
    row["n_protected"] = int(prot[slate].sum()) if len(slate) else 0
    if cfg.protected != "none":
        from .rules import fair_min
        row["viol_prot"] = int(row["n_protected"] < fair_min(cfg.N, cfg.fair_p, cfg.fair_alpha)[-1])
    return row


def anchor_values(cfg, ds, imputer, u) -> np.ndarray | None:
    """v3: real-valued anchor r~[u, :] (imputer prediction or user mean), or None if not needed."""
    needs = (cfg.rate_domain == "anchor" or cfg.plaus_lambda > 0 or cfg.rate_budget >= 0)
    if not (cfg.rate_vars and needs):
        return None
    obs_idx, obs_val = ds.omega(u), ds.omega_ratings(u)
    if cfg.rate_anchor == "user_mean":
        mu = float(np.mean(obs_val)) if len(obs_val) else (cfg.K + 1) / 2
        anc = np.full(ds.n_items, mu)
    else:
        anc = imputer.impute_user_raw(u, obs_idx, obs_val)
    return perturb_anchor(cfg, anc, u)


def perturb_anchor(cfg, anc: np.ndarray, u: int) -> np.ndarray:
    """R1: biased / noisy anchor, clip(r~ + shift + N(0, noise^2), 1, K). Applied before the domains and the
    plausibility term are built; the true hidden ratings and the fixed scores never see it."""
    if not (cfg.rate_anchor_shift or cfg.rate_anchor_noise):
        return anc
    out = np.asarray(anc, np.float64) + cfg.rate_anchor_shift
    if cfg.rate_anchor_noise:
        out = out + np.random.default_rng([int(cfg.seed), int(u), 1]).normal(0.0, cfg.rate_anchor_noise, out.shape)
    return np.clip(out, 1, cfg.K)


def _score(u, build_int, fixed_override=None):
    cfg, ds = _CTX["cfg"], _CTX["ds"]
    lo = hi = anc = None
    if cfg.rate_vars and fixed_override is None:
        anc = anchor_values(cfg, ds, _CTX["imputer"], u)
        if cfg.rate_domain != "full":
            imp = anc
            if cfg.rate_domain == "imputer_pm1":
                imp = _CTX["imputer"].impute_user(u, ds.omega(u), ds.omega_ratings(u))
            lo, hi = rate_domains(cfg, ds.n_items, ds.omega_ratings(u), imp)
    su = score_user(_CTX["op"], ds, u, cfg, build_int=build_int, fixed_override=fixed_override,
                    rate_lo=lo, rate_hi=hi)
    su.anchor = anc
    if su.score_const is None:
        su.score_const = su.obj_coef
    return su


def _cp_user(u):
    cfg, ds, op = _CTX["cfg"], _CTX["ds"], _CTX["op"]
    row = _base_row(u)
    try:
        sem = cfg.semantics
        su = _score(u, build_int=cfg.rate_vars or cfg.operator == "cf" or sem != "possible")
        _fill_scored(row, su)
        ex = user_extras(su, cfg, op, ds, _CTX["protected"])
        if cfg.opt_dominance_cuts:
            from .warm_start import dominance_implications
            ex.opt_implies = dominance_implications(su, cfg)
            row["n_dominance_cuts"] = len(ex.opt_implies)
        flags = Flags.from_cfg(cfg)
        flags.exp = False
        use_rates = cfg.rate_vars and sem == "possible"
        out = build_and_solve([su], [ex], cfg, flags, use_rates, cfg.time_limit_s)
        uv = out.uvs[0]
        row.update(status=out.status, solve_time_ms=out.solve_time_ms, build_time_ms=out.build_time_ms,
                   warm_start_ms=out.warm_start_ms,
                   n_active_rate_vars=su.n_active_rate if cfg.rate_vars else 0,
                   n_conflict_pairs=len(ex.conflicts), n_y_vars=uv.n_y, n_explainable=uv.n_explainable,
                   n_cp_vars=out.n_vars, n_cp_constraints=out.n_constraints,
                   objective=out.objective, best_bound=out.best_bound, prot_min=ex.prot_min,
                   cat_lower_sum=int(sum(ex.cat_lower.values())) if ex.cat_lower else 0)
        row.update({f"st_{k}": v for k, v in uv.stats.items()})
        if out.status in SOLVED and out.rates and out.rates[0]:
            rv = out.rates[0]
            row["rates"] = " ".join(f"{j}:{v}" for j, v in sorted(rv.items()))
            if su.anchor is not None:
                row["plaus_dev_mean"] = float(np.mean([abs(v - su.anchor[j]) for j, v in rv.items()]))
        if out.status == "INFEASIBLE" and cfg.diagnose_infeasible:
            row["infeasible_constraint"] = diagnose([su], [ex], cfg, flags, use_rates)
            if cfg.diagnose_mode == "mcs":
                row["repairs"] = repairs([su], [ex], cfg, flags, use_rates)
        return _evaluate(row, u, out.slates[0], su.history)
    except Exception:
        row.update(status="ERROR", infeasible_constraint=traceback.format_exc().splitlines()[-1])
        log.error("user %d failed:\n%s", u, traceback.format_exc())
        return row


def _mip_user(u):
    """Run C: same per-user model as _cp_user, solved as a MIP (mip_model.py). The warm-start hint is
    the same as for CP-SAT (computed with the cheap CP selection + LP) and timed separately."""
    from .cp_model import warm_start_hints
    from .mip_model import build_and_solve_mip
    cfg, ds, op = _CTX["cfg"], _CTX["ds"], _CTX["op"]
    row = _base_row(u)
    try:
        su = _score(u, build_int=cfg.rate_vars or cfg.operator == "cf")
        _fill_scored(row, su)
        ex = user_extras(su, cfg, op, ds, _CTX["protected"])
        flags = Flags.from_cfg(cfg)
        flags.exp = False
        hint, ws_ms = None, 0.0
        if cfg.warm_start and cfg.rate_vars:
            t0 = time.perf_counter()
            hint = warm_start_hints([su], [ex], cfg, flags, True)[0]
            ws_ms = 1000 * (time.perf_counter() - t0)
        out = build_and_solve_mip(su, ex, cfg, flags, cfg.rate_vars, cfg.time_limit_s, hint)
        row.update(status=out.status, solve_time_ms=out.solve_time_ms, build_time_ms=out.build_time_ms,
                   warm_start_ms=ws_ms, n_active_rate_vars=su.n_active_rate if cfg.rate_vars else 0,
                   n_conflict_pairs=len(ex.conflicts), n_y_vars=out.n_y, n_cp_vars=out.n_vars,
                   n_cp_constraints=out.n_constraints, objective=out.objective, best_bound=out.best_bound)
        return _evaluate(row, u, out.slates[0], su.history)
    except Exception:
        row.update(status="ERROR", infeasible_constraint=traceback.format_exc().splitlines()[-1])
        log.error("user %d failed:\n%s", u, traceback.format_exc())
        return row


def _cp_batch(users):
    """(Exp) is a cross-user constraint. Phase 1: every user is solved alone without (Exp); users that
    are infeasible on their own are excluded (with their own diagnosed cause). Phase 2: the remaining
    users are solved jointly with global provider-exposure quotas, hinted by their phase-1 solutions;
    a joint INFEASIBLE is then attributable to (Exp) by construction."""
    from .warm_start import compute_hint
    cfg, ds, op = _CTX["cfg"], _CTX["ds"], _CTX["op"]
    rows = [_base_row(u) for u in users]
    try:
        flags = Flags.from_cfg(cfg)
        solo = flags.without("exp")
        sus, exs, keep, hints = [], [], [], []
        for u, row in zip(users, rows):
            su = _score(u, build_int=cfg.rate_vars or cfg.operator == "cf")
            _fill_scored(row, su)
            ex = user_extras(su, cfg, op, ds, _CTX["protected"])
            out = build_and_solve([su], [ex], cfg, solo, cfg.rate_vars, cfg.time_limit_s)
            row.update(solve_time_ms=out.solve_time_ms, build_time_ms=out.build_time_ms,
                       warm_start_ms=out.warm_start_ms, n_active_rate_vars=su.n_active_rate if cfg.rate_vars else 0,
                       n_conflict_pairs=len(ex.conflicts), n_y_vars=out.uvs[0].n_y,
                       n_explainable=out.uvs[0].n_explainable, n_cp_vars=out.n_vars,
                       n_cp_constraints=out.n_constraints)
            if out.status in SOLVED:
                pos = [p for p, i in enumerate(su.candidates.tolist()) if i in set(out.slates[0])]
                sus.append(su)
                exs.append(ex)
                keep.append(row)
                hints.append(compute_hint(su, ex, cfg, solo, pos, cfg.rate_vars))
            else:
                row.update(status=out.status, batch_status="EXCLUDED")
                if out.status == "INFEASIBLE" and cfg.diagnose_infeasible:
                    row["infeasible_constraint"] = diagnose([su], [ex], cfg, solo, cfg.rate_vars)
                _evaluate(row, u, [], su.history)
        if sus:
            jcfg = copy.copy(cfg)
            jcfg.cp_workers = cfg.exp_cp_workers
            if cfg.rate_vars:
                # Exp-feasible slates from the cheap joint binary model (x only, no Opt), then a per-user
                # LP completion for them -> complete hint for the joint combined model.
                pre = build_and_solve(sus, exs, jcfg, flags.without("opt"), False, cfg.time_limit_s * len(sus) / 5,
                                      ds.provider_of, _CTX["shares"], warm=False)
                if pre.status in SOLVED:
                    hints = []
                    for su, ex, sl in zip(sus, exs, pre.slates):
                        pos = [p for p, i in enumerate(su.candidates.tolist()) if i in set(sl)]
                        hints.append(compute_hint(su, ex, cfg, flags, pos, True))
            out = build_and_solve(sus, exs, jcfg, flags, cfg.rate_vars, cfg.time_limit_s * len(sus) / 5,
                                  ds.provider_of, _CTX["shares"], warm=False, hints=hints)
            for row, su, sl in zip(keep, sus, out.slates):
                row.update(status=out.status, batch_status=out.status, batch_size=len(sus),
                           solve_time_ms=row["solve_time_ms"] + out.solve_time_ms / len(sus),
                           build_time_ms=row["build_time_ms"] + out.build_time_ms / len(sus),
                           infeasible_constraint="Exp" if out.status == "INFEASIBLE" else None)
                _evaluate(row, su.user_id, sl, su.history)
    except Exception:
        log.error("batch %s failed:\n%s", users[:3], traceback.format_exc())
        for row in rows:
            row.update(status="ERROR", infeasible_constraint=traceback.format_exc().splitlines()[-1])
    return rows


def _baseline_user(u):
    cfg = _CTX["cfg"]
    row = _base_row(u)
    try:
        su = _score(u, build_int=False)
        _fill_scored(row, su)
        t0 = time.perf_counter()
        if cfg.method == "b1_topn":
            slate = baselines.topn(su, cfg.N)
        elif cfg.method == "b3_mmr":
            slate = baselines.mmr(su, _CTX["op"], cfg.N, cfg.mmr_lambda)
        elif cfg.method == "b6_fairstar":
            slate = baselines.fair_star(su, _CTX["protected"], cfg.N, cfg.fair_p, cfg.fair_alpha)
        else:
            raise ValueError(cfg.method)
        row.update(status="OPTIMAL", solve_time_ms=1000 * (time.perf_counter() - t0))
        return _evaluate(row, u, slate, su.history)
    except Exception:
        row.update(status="ERROR", infeasible_constraint=traceback.format_exc().splitlines()[-1])
        return row


def _b4_score(u):
    su = _score(u, build_int=False)
    su.cf_terms = su.lat_A = su.lat_C = None
    return su


def _b4_eval(args):
    u, slate, su_meta = args
    row = _base_row(u)
    row.update(su_meta)
    row["status"] = "OPTIMAL"
    return _evaluate(row, u, slate, _CTX["ds"].history(u))


def _b5_user(u):
    """B5: MF imputation of every unobserved rating, then CP with binary x only."""
    cfg, ds, op = _CTX["cfg"], _CTX["ds"], _CTX["op"]
    row = _base_row(u)
    try:
        obs_idx, obs_val = ds.omega(u), ds.omega_ratings(u)
        full = _CTX["imputer"].impute_user(u, obs_idx, obs_val)
        full[obs_idx] = obs_val
        all_idx = np.arange(ds.n_items)
        scores = op.fixed_scores_user(all_idx, full)
        su = _score(u, build_int=False, fixed_override=scores)
        su.score_const = su.obj_coef
        _fill_scored(row, su)
        row["dominance"] = None
        ex = user_extras(su, cfg, op, ds, _CTX["protected"])
        flags = Flags.from_cfg(cfg)
        flags.exp = False
        out = build_and_solve([su], [ex], cfg, flags, False, cfg.time_limit_s)
        uv = out.uvs[0]
        row.update(status=out.status, solve_time_ms=out.solve_time_ms, build_time_ms=out.build_time_ms,
                   n_conflict_pairs=len(ex.conflicts), n_y_vars=uv.n_y, n_explainable=uv.n_explainable,
                   n_cp_vars=out.n_vars, n_cp_constraints=out.n_constraints)
        if out.status == "INFEASIBLE" and cfg.diagnose_infeasible:
            row["infeasible_constraint"] = diagnose([su], [ex], cfg, flags, False)
        return _evaluate(row, u, out.slates[0], su.history)
    except Exception:
        row.update(status="ERROR", infeasible_constraint=traceback.format_exc().splitlines()[-1])
        log.error("user %d failed:\n%s", u, traceback.format_exc())
        return row


# ----------------------------------------------------------------------------- driver
def _pool_map(fn, items, n_workers, chunksize=4, label=""):
    out = []
    t0 = time.time()
    total = len(items)
    step = max(1, total // 20)
    if n_workers <= 1:
        it = map(fn, items)
        pool = None
    else:
        pool = mp.get_context("fork").Pool(n_workers)
        it = pool.imap_unordered(fn, items, chunksize=chunksize)
    try:
        for k, r in enumerate(it, 1):
            out.append(r)
            if k % step == 0 or k == total:
                log.info("%s %d/%d (%.0fs)", label, k, total, time.time() - t0)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out


def _cp_sequential(users):
    """v3 (Biega et al.): (Exp) amortised over users in arrival order with cumulative provider counts c_p.
    User t (slots so far T = N t) gets  sum_{i in p} x_i <= ceil(exp_high share_p T) - c_p  and, for providers in
    deficit, sum_{i in p} x_i >= min(floor(exp_low share_p T) - c_p, #candidates of p); if that is infeasible the
    lower bounds are dropped (row exp_relaxed=1), then the upper bounds (exp_relaxed=2)."""
    from .cp_model import UserExtras  # noqa: F401
    cfg, ds, op = _CTX["cfg"], _CTX["ds"], _CTX["op"]
    shares = _CTX["shares"]
    count = np.zeros(len(shares), np.int64)
    rows, slots = [], 0
    order = [u for u in ds.user_order.tolist() if u in set(users)]
    flags = Flags.from_cfg(cfg)
    flags.exp = False
    use_rates = cfg.rate_vars and cfg.semantics == "possible"
    for t, u in enumerate(order, 1):
        row = _base_row(u)
        try:
            su = _score(u, build_int=cfg.rate_vars or cfg.operator == "cf")
            _fill_scored(row, su)
            ex = user_extras(su, cfg, op, ds, _CTX["protected"])
            n_u = min(cfg.N, len(su.candidates))
            T = slots + n_u
            prov = ds.provider_of[su.candidates]
            U = np.ceil(cfg.exp_high * shares * T).astype(np.int64) - count
            L = np.floor(cfg.exp_low * shares * T).astype(np.int64) - count
            out = None
            for relax in (0, 1, 2):
                ex.implies, ex.nogoods = [], []
                ex_q = []
                for pv in np.unique(prov).tolist():
                    pos = np.flatnonzero(prov == pv).tolist()
                    if relax < 2 and U[pv] < len(pos):
                        ex_q.append((pos, None, max(0, int(U[pv]))))
                    if relax < 1 and L[pv] > 0:
                        ex_q.append((pos, min(int(L[pv]), len(pos)), None))
                ex.quotas = ex_q
                out = build_and_solve([su], [ex], cfg, flags, use_rates, cfg.time_limit_s)
                if out.status in SOLVED or out.status == "TIMEOUT":
                    break
            row.update(status=out.status, solve_time_ms=out.solve_time_ms, build_time_ms=out.build_time_ms,
                       warm_start_ms=out.warm_start_ms, exp_relaxed=relax, arrival=t,
                       n_active_rate_vars=su.n_active_rate if cfg.rate_vars else 0)
            if out.status in SOLVED:
                for i in out.slates[0]:
                    count[ds.provider_of[i]] += 1
                slots = T
            rows.append(_evaluate(row, u, out.slates[0], su.history))
        except Exception:
            row.update(status="ERROR", infeasible_constraint=traceback.format_exc().splitlines()[-1])
            log.error("user %d failed:\n%s", u, traceback.format_exc())
            rows.append(row)
        if t % 500 == 0:
            log.info("sequential %d/%d", t, len(order))
    return rows


def _shard_paths(out_dir, shard):
    i, n = shard
    return (os.path.join(out_dir, f"per_user.shard{i}of{n}.csv"), os.path.join(out_dir, f"shard{i}of{n}.json"))


SHARDABLE = ("cp", "mip", "b1_topn", "b3_mmr", "b5_pipeline", "b6_fairstar")


def run_condition(cfg: ExperimentConfig, n_workers: int | None = None, force: bool = False,
                  shard: tuple[int, int] | None = None) -> dict | None:
    out_dir = os.path.join(cfg.out_dir, cfg.name, cfg.condition_id())
    mpath = os.path.join(out_dir, "metrics.json")
    if os.path.exists(mpath) and not force:
        log.info("skip %s (exists)", out_dir)
        with open(mpath) as fh:
            return json.load(fh)
    can_shard = cfg.method in SHARDABLE and not (cfg.provider_exposure and cfg.exp_mode == "sequential")
    if shard is not None and shard[1] > 1 and not can_shard:
        if shard[0] != 0:
            return None                                   # global methods run whole in shard 0
        shard = None
    if shard is not None and shard[1] <= 1:
        shard = None
    if shard is not None and os.path.exists(_shard_paths(out_dir, shard)[1]) and not force:
        log.info("skip %s shard %s (exists)", out_dir, shard)
        return None
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)

    global _CTX
    _CTX = setup_context(cfg)
    ds = _CTX["ds"]
    users = select_users(ds, cfg.N, cfg.max_users, cfg.user_sample, cfg.seed,
                         os.path.join(out_dir, "skipped_users.log"))
    if shard is not None:
        users = users[shard[0]::shard[1]]
    nw = n_workers or cfg.n_workers or len(os.sched_getaffinity(0))
    log.info("condition %s shard %s: %d users, %d workers", cfg.condition_id(), shard, len(users), nw)
    t0 = time.time()
    label = cfg.condition_id()
    if cfg.method == "cp" and cfg.provider_exposure and cfg.exp_mode == "sequential":
        rows = _cp_sequential(users)
    elif cfg.method == "cp" and cfg.provider_exposure:
        B = cfg.exp_batch_size
        batches = [users[a:a + B] for a in range(0, len(users), B)]
        npool = max(1, nw // cfg.exp_cp_workers)
        rows = [r for rs in _pool_map(_cp_batch, batches, npool, 1, label) for r in rs]
    elif cfg.method == "cp":
        rows = _pool_map(_cp_user, users, nw, 4, label)
    elif cfg.method == "mip":
        rows = _pool_map(_mip_user, users, nw, 4, label)
    elif cfg.method in ("b1_topn", "b3_mmr", "b6_fairstar"):
        rows = _pool_map(_baseline_user, users, nw, 16, label)
    elif cfg.method == "b4_fair":
        sus = _pool_map(_b4_score, users, nw, 16, label + "[score]")
        t1 = time.perf_counter()
        slates = baselines.fair_greedy(sus, ds.provider_of, _CTX["shares"], cfg, cfg.seed)
        per_user_ms = 1000 * (time.perf_counter() - t1) / max(1, len(sus))
        args = [(su.user_id, slates[su.user_id],
                 dict(n_candidates=len(su.candidates), dominance=su.dominance_satisfied,
                      cands=" ".join(map(str, su.candidates.tolist())),
                      cand_certified=su.cand_certified, used_ub_candidates=su.used_ub_candidates,
                      delta=su.delta, gamma=su.gamma, solve_time_ms=per_user_ms))
                for su in sus]
        rows = _pool_map(_b4_eval, args, nw, 16, label + "[eval]")
    elif cfg.method == "b5_pipeline":
        rows = _pool_map(_b5_user, users, nw, 4, label)
    else:
        raise ValueError(cfg.method)
    rows.sort(key=lambda r: r["user_id"])
    wall = time.time() - t0
    if shard is not None:
        csv_p, js_p = _shard_paths(out_dir, shard)
        pd.DataFrame(rows).to_csv(csv_p, index=False)
        with open(js_p, "w") as fh:
            json.dump({"wall_time_s": wall, "n_workers": nw, "n_users": len(rows)}, fh)
        if all(os.path.exists(_shard_paths(out_dir, (k, shard[1]))[1]) for k in range(shard[1])):
            return merge_condition(cfg)
        return None
    return _finish(cfg, rows, out_dir, wall, nw)


def _finish(cfg, rows, out_dir, wall, nw):
    ds = _CTX["ds"]
    slates = {r["user_id"]: [int(i) for i in r["slate"].split()] if isinstance(r.get("slate"), str) and r["slate"]
              else [] for r in rows}
    metrics = aggregate(rows, ds, cfg, slates)
    metrics["wall_time_s"] = wall
    metrics["n_workers"] = nw
    metrics["condition_id"] = cfg.condition_id()
    metrics["config"] = cfg.to_dict()
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "per_user.csv"), index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1, default=float)
    print_summary([metrics])
    return metrics


def merge_condition(cfg) -> dict | None:
    """Combine per_user.shard*of*.csv into per_user.csv + metrics.json (wall time = sum over shards)."""
    global _CTX
    out_dir = os.path.join(cfg.out_dir, cfg.name, cfg.condition_id())
    js = sorted(glob.glob(os.path.join(out_dir, "shard*of*.json")))
    if not js:
        return None
    n = int(js[0].split("of")[-1].split(".")[0])
    parts = [_shard_paths(out_dir, (k, n)) for k in range(n)]
    if not all(os.path.exists(j) for _, j in parts):
        log.warning("%s: %d/%d shards done", out_dir, sum(os.path.exists(j) for _, j in parts), n)
        return None
    if not _CTX or _CTX.get("cfg") is not cfg:
        _CTX = setup_context(cfg)
    frames = [pd.read_csv(c, dtype={"slate": str, "cands": str, "rates": str, "repairs": str}) for c, _ in parts]
    df = pd.concat(frames, ignore_index=True).sort_values("user_id")
    rows = [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
            for r in df.to_dict("records")]
    for r in rows:
        if r.get("slate") is None:
            r["slate"] = ""
    wall = sum(json.load(open(j))["wall_time_s"] for _, j in parts)
    nw = json.load(open(parts[0][1]))["n_workers"]
    return _finish(cfg, rows, out_dir, wall, nw)


# ----------------------------------------------------------------------------- reporting
SUMMARY_COLS = ["condition_id", "n_users", "precision_at_n", "recall_at_n", "ndcg_at_n", "ndcg_at_n_all",
                "intra_list_diversity", "catalogue_coverage", "provider_exposure_dev", "pct_infeasible",
                "pct_timeout", "pct_dominance_satisfied", "solve_time_ms_mean", "n_active_rate_mean"]


def print_summary(ms: list[dict]):
    tab = [[m.get(c) for c in SUMMARY_COLS] for m in ms]
    print(tabulate(tab, headers=[c.replace("_", " ") for c in SUMMARY_COLS], floatfmt=".4f"), flush=True)


def aggregate_dir(name_dir: str) -> pd.DataFrame:
    recs = []
    for p in sorted(glob.glob(os.path.join(name_dir, "*", "metrics.json"))):
        with open(p) as fh:
            m = json.load(fh)
        cfg = m.pop("config")
        rec = {f"cfg_{k}": v for k, v in cfg.items()}
        rec.update(m)
        recs.append(rec)
    if not recs:
        raise SystemExit(f"no metrics.json under {name_dir}")
    df = pd.DataFrame(recs)
    # solution quality gap vs the two-stage pipeline (B5, no Opt) with same operator & constraints
    df["quality_gap_ndcg_vs_b5"] = np.nan
    b5 = df[(df.cfg_method == "b5_pipeline") & (~df.cfg_optimality.astype(bool))]
    for idx, r in df[df.cfg_method == "cp"].iterrows():
        ref = b5[(b5.cfg_operator == r.cfg_operator) & (b5.cfg_N == r.cfg_N) & (b5.cfg_M == r.cfg_M)]
        if len(ref):
            df.loc[idx, "quality_gap_ndcg_vs_b5"] = r.ndcg_at_n - ref.iloc[0].ndcg_at_n
            df.loc[idx, "quality_gap_ndcg_all_vs_b5"] = r.ndcg_at_n_all - ref.iloc[0].ndcg_at_n_all
    df.to_csv(os.path.join(name_dir, "summary.csv"), index=False)
    print_summary(df.to_dict("records"))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(prog="op_rec_cp.run")
    ap.add_argument("--config", required=True)
    ap.add_argument("--condition-index", type=int, nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--prepare", action="store_true", help="build dataset/operator caches only")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--n-workers", type=int)
    ap.add_argument("--max-users", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="override base keys, e.g. --set M=100 N=5")
    ap.add_argument("--shard", help="i/n: run every n-th user starting at i (merged when all n are done)")
    ap.add_argument("--merge", action="store_true", help="merge finished shards of every condition")
    ap.add_argument("--data-dir", help="datasets root (default: data); does not change condition ids")
    ap.add_argument("--results-dir", help="results root (default: results); does not change condition ids")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    sweep = load_sweep(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        sweep.base[k] = yaml.safe_load(v)
    if a.max_users is not None:
        sweep.base["max_users"] = a.max_users
    if a.data_dir:
        sweep.base["data_dir"] = a.data_dir
    if a.results_dir:
        sweep.base["out_dir"] = a.results_dir
    conds = sweep.expand()
    if a.list:
        for k, c in enumerate(conds):
            print(k, c.condition_id())
        return
    if a.merge or a.aggregate:
        for c in conds:
            if not os.path.exists(os.path.join(c.out_dir, c.name, c.condition_id(), "metrics.json")):
                merge_condition(c)
    if a.aggregate:
        aggregate_dir(os.path.join(conds[0].out_dir, sweep.name))
        return
    if a.merge:
        return
    if a.prepare:
        seen = set()
        for c in conds:
            key = (c.dataset, c.seed, c.operator, c.cf_norm, c.ease_lambda, c.ease_input, needs_imputer(c))
            if key not in seen:
                seen.add(key)
                setup_context(c)
        return
    idx = a.condition_index if a.condition_index else range(len(conds))
    shard = tuple(int(v) for v in a.shard.split("/")) if a.shard else None
    for k in idx:
        run_condition(conds[k], a.n_workers, a.force, shard)


if __name__ == "__main__":
    main()
