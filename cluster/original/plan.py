"""Pack experiment conditions into short Slurm array tasks (the cluster only starts our jobs by backfill:
small CPU counts and short, accurate time limits start fastest).

  python slurm/plan.py --configs configs/v3/A_*.yaml --target-min 40 --out slurm/waves/w1  [--kind run|truth|mzn]
writes  <out>.tasks  (one line per piece: bin|kind|config|condition_index|shard|extra_args)
and     <out>.sh     (the sbatch command(s), one array per memory class).

Per-user cost = measured CPU-seconds per user of the closest pilot class (results_pilot/*/summary.csv:
wall_time_s * n_workers / n_users), times a dataset factor; unknown classes fall back to coarser keys.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from op_rec_cp.config import load_sweep  # noqa: E402

WORKERS = 8                       # default: -c 4 on Lucia batch = 8 logical CPUs (overridden by --workers)
SETUP_S = {"ml-1m": 20, "ml-10m": 90, "goodreads-comics": 40, "kuairec": 20, "yahoo-r3": 10, "coat": 5,
           "bookcrossing": 40, "amazon-vg": 40}
USERS = {"ml-1m": 6040, "ml-10m": 10000, "goodreads-comics": 10000, "kuairec": 1411, "yahoo-r3": 5400, "coat": 290,
         "bookcrossing": 10000, "amazon-vg": 10000}
MEM = {"ml-10m": "24G", "goodreads-comics": "24G", "amazon-vg": "24G", "bookcrossing": "24G"}


def special(c) -> str:
    s = []
    if c.rate_scope == "all":
        s.append("all")
    if c.opt_pairwise:
        s.append("pw")
    if c.opt_sort_rules:
        s.append("sr")
    if c.rate_domain not in ("full",):
        s.append("dom")
    if c.rate_budget >= 0:
        s.append("budget")
    if c.plaus_lambda > 0:
        s.append("plaus")
    if c.opt_floor < 1:
        s.append("floor")
    if c.semantics != "possible":
        s.append(c.semantics)
    if c.provider_exposure:
        s.append("exp_" + c.exp_mode)
    if c.method == "mip":
        s.append("mip")
    return "+".join(s)


def keys(c):
    m = c.method if c.method in ("cp", "mip") else "baseline"
    rv = int(c.rate_vars and c.method in ("cp", "mip"))
    opt = int(c.optimality)
    ws = int(c.warm_start)
    sp = special(c)
    return [f"{m}|{c.operator}|rv{rv}|opt{opt}|ws{ws}|{sp}",
            f"{m}|{c.operator}|rv{rv}|opt{opt}|ws{ws}|{sp.split('+')[0] if sp else ''}",
            f"{m}|{c.operator}|rv{rv}|opt{opt}|ws{ws}|",
            f"{m}|{c.operator}|rv{rv}|opt1|ws1|",
            f"{m}|{c.operator}|rv{rv}|"]


def load_costs(pilot_dirs):
    tab = {}
    for f in pilot_dirs:
        for p in glob.glob(os.path.join(f, "*", "summary.csv")):
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                cfg = {k[4:]: r[k] for k in df.columns if k.startswith("cfg_")}
                from op_rec_cp.config import make_config
                d = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in cfg.items()}
                d["sat_params"] = {"cp_model_presolve": False}
                try:
                    c = make_config({k: v for k, v in d.items() if v is not None})
                except Exception:
                    continue
                cost = float(r["wall_time_s"]) * float(r["n_workers"]) / max(1, float(r["n_users"]))
                for depth, k in enumerate(keys(c)):
                    tab.setdefault((depth, k), []).append(cost)
    return {k: float(np.max(v)) for k, v in tab.items()}


def per_user_cost(c, costs, ds_factor):
    if c.method in ("b1_topn", "b3_mmr", "b6_fairstar", "b4_fair"):
        return 0.02 * ds_factor.get(c.dataset, 1.0)
    if c.method == "b5_pipeline":
        return (0.3 if c.optimality else 0.08) * ds_factor.get(c.dataset, 1.0)
    for depth, k in enumerate(keys(c)):
        if (depth, k) in costs:
            base = costs[(depth, k)]
            break
    else:
        base = 2.0
    mult = 1.0
    sp = special(c)
    if "pw" in sp and "pw" not in keys(c)[2]:
        mult *= 1.0
    return base * mult * ds_factor.get(c.dataset, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--target-min", type=float, default=40)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="run", choices=["run", "truth", "mzn"])
    ap.add_argument("--extra", default="", help="extra CLI args for the task (truth: --pessimistic ...)")
    ap.add_argument("--pilot", nargs="*", default=["results_pilot"])
    ap.add_argument("--ds-factor", default="{}", help='JSON {"kuairec": 1.5, ...} per-user cost multipliers')
    ap.add_argument("--cost-mult", type=float, default=1.0, help="kind=truth/mzn: cost relative to the run")
    ap.add_argument("--min-limit", type=int, default=20)
    ap.add_argument("--partition", default="batch")
    ap.add_argument("--cpus", type=int, default=4, help="sbatch -c")
    ap.add_argument("--workers", type=int, default=8, help="worker processes per task (= logical CPUs of -c)")
    ap.add_argument("--slow", type=float, default=1.0, help="time-limit multiplier for slower nodes")
    ap.add_argument("--sbatch-extra", default="", help="extra sbatch flags, e.g. --dependency=afterok:123")
    a = ap.parse_args()
    global WORKERS
    WORKERS = a.workers
    costs = load_costs(a.pilot)
    dsf = json.loads(a.ds_factor)
    target = a.target_min * 60
    pieces = []                                       # (est_s, mem, line)
    for cf in a.configs:
        sw = load_sweep(cf)
        for idx, c in enumerate(sw.expand()):
            d = os.path.join(c.out_dir, c.name, c.condition_id())
            done = {"run": "metrics.json", "truth": "truth_per_user.csv", "mzn": "mzn_per_user.csv"}[a.kind]
            if os.path.exists(os.path.join(d, done)):
                continue
            n = min(c.max_users or USERS.get(c.dataset, 10000), USERS.get(c.dataset, 10000))
            if a.kind == "mzn":
                n = min(n, 200)
            cu = per_user_cost(c, costs, dsf) * (a.cost_mult if a.kind != "run" else 1.0)
            if a.kind == "mzn":
                cu = 2 * min(cu * 3, c.time_limit_s)          # two Gecode variants, no hints
            setup = SETUP_S.get(c.dataset, 30)
            comp = n * cu / WORKERS
            shardable = not (c.provider_exposure and c.exp_mode == "sequential") and c.method != "b4_fair"
            if c.provider_exposure and c.exp_mode == "batch" and c.method == "cp":
                comp *= 3                                         # joint batch solves
            ns = max(1, math.ceil(comp / max(60.0, target - setup))) if shardable else 1
            mem = MEM.get(c.dataset, "16G")
            for i in range(ns):
                sh = f"{i}/{ns}" if ns > 1 else "-"
                est = setup + comp / ns
                grp = mem + ("L" if est > target else "")
                pieces.append((est, grp, f"{a.kind}|{cf}|{idx}|{sh}|{a.extra}"))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    per_cfg = {}
    for est, _, line in pieces:
        k = line.split("|")[1]
        per_cfg[k] = per_cfg.get(k, 0.0) + est * WORKERS / 3600
    for k, v in sorted(per_cfg.items(), key=lambda kv: -kv[1]):
        print(f"#   {v:7.1f} CPU-h  {k}")
    lines, cmds = [], []
    for mem in sorted({p[1] for p in pieces}):
        items = sorted([p for p in pieces if p[1] == mem], key=lambda p: -p[0])
        bins: list[list] = []
        loads: list[float] = []
        for est, _, line in items:
            for b in range(len(bins)):
                if loads[b] + est <= target or not bins[b]:
                    bins[b].append(line)
                    loads[b] += est
                    break
            else:
                bins.append([line])
                loads.append(est)
        tag = f"{a.out}.{mem}"
        with open(tag + ".tasks", "w") as fh:
            for b, ls in enumerate(bins):
                for line in ls:
                    fh.write(f"{b}|{line}\n")
        mx = max(loads) if loads else 0
        memv = mem.rstrip("L")
        limit = max(a.min_limit, int(math.ceil(1.5 * a.slow * mx / 60 / 5) * 5))
        hh, mm = divmod(limit, 60)
        name = os.path.basename(a.out)
        cmds.append(f"sbatch --parsable -J {name}_{mem} -p {a.partition} -c {a.cpus} --mem={memv} -t {hh:02d}:{mm:02d}:00 "
                    f"{a.sbatch_extra + ' ' if a.sbatch_extra else ''}--array=0-{len(bins) - 1} -o logs/%x_%A_%a.out --export=ALL,TASKFILE={tag}.tasks "
                    f"slurm/tasks.sbatch")
        lines.append(f"# {mem}: {len(items)} pieces in {len(bins)} tasks, est max {mx / 60:.1f} min, "
                     f"total {sum(loads) / 3600 * WORKERS:.1f} CPU-h, limit {limit} min")
    with open(a.out + ".sh", "w") as fh:
        fh.write("\n".join(lines + cmds) + "\n")
    print("\n".join(lines + cmds))


if __name__ == "__main__":
    main()
