"""Enumerate every condition of every study config: study, config file, index (for `--condition-index`),
condition id (= results folder name) and the main settings. Writes experiments/conditions.csv.

  python experiments/list_conditions.py [--configs experiments/configs/*.yaml] [--out experiments/conditions.csv]
  python experiments/list_conditions.py --check <results root>   # every condition has a folder, and back
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd

from op_rec_cp.config import load_sweep

HERE = os.path.dirname(os.path.abspath(__file__))


def table(configs: list[str]) -> pd.DataFrame:
    rows = []
    for cf in sorted(configs):
        sw = load_sweep(cf)
        for k, c in enumerate(sw.expand()):
            rows.append(dict(study=c.name, config=os.path.relpath(cf, os.path.dirname(HERE)), index=k,
                             condition_id=c.condition_id(), dataset=c.dataset, method=c.method, operator=c.operator,
                             semantics=c.semantics, rate_vars=c.rate_vars, optimality=c.optimality,
                             rate_domain=c.rate_domain, rate_delta=c.rate_delta, plaus_lambda=c.plaus_lambda,
                             seed=c.seed, max_users=c.max_users, user_sample=c.user_sample))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=sorted(glob.glob(os.path.join(HERE, "configs", "*.yaml"))))
    ap.add_argument("--out", default=os.path.join(HERE, "conditions.csv"))
    ap.add_argument("--check", help="results root with <study>/<condition_id>/ folders (e.g. v3_results)")
    a = ap.parse_args(argv)
    df = table(a.configs)
    if a.check:
        have = {(os.path.basename(os.path.dirname(p)), os.path.basename(p))
                for p in glob.glob(os.path.join(a.check, "*", "*")) if os.path.isdir(p)}
        want = set(zip(df.study, df.condition_id))
        missing = sorted(want - have)
        extra = sorted(h for h in have - want if h[0] in set(df.study))
        print(f"{len(want)} conditions in configs, {len(want & have)} found in {a.check}")
        for s, c in missing:
            print("MISSING", s, c)
        for s, c in extra:
            print("NOT IN CONFIGS", s, c)
        sys.exit(1 if missing else 0)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} conditions in {df.study.nunique()} studies -> {a.out}")


if __name__ == "__main__":
    main()
