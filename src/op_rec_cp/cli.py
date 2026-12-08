"""`oprec` command line.

  oprec recommend --ratings ratings.csv [--items items.csv] --operator cf --semantics point -N 10 --out slates.csv
  oprec semantics                                   # list the semantics presets
  oprec run       --config experiments/configs/B_domain_ml1m.yaml [--condition-index 3] [--shard 0/4]
  oprec list      --config ...                      # enumerate the conditions of a study
  oprec prepare   --config ...                      # download / split data, fit and cache operators
  oprec aggregate --config ...                      # merge shards, write results/<study>/summary.csv
  oprec truth-eval --config ... [--condition-index 3] [--pessimistic --domains --elicit] [--merge]
  oprec mzn-compare --config experiments/configs/P_mzn_ml1m.yaml [--condition-index 0] [--merge]
  oprec calibration --datasets ml-1m kuairec ... [--shift -1 0 1] [--noise 1] --out results/B_calibration
  oprec model-size  --config ... --condition-index 0 8 16 --out sizes.csv
  oprec dataset-stats --out dataset_stats.csv

Every experiment command accepts --data-dir (default data) and --results-dir (default results); neither changes
condition ids, so results stay comparable with the released ones.
"""
from __future__ import annotations

import argparse
import logging
import sys

import yaml

from . import __version__

PASSTHROUGH = {
    "run": ("run", []), "list": ("run", ["--list"]), "prepare": ("run", ["--prepare"]),
    "aggregate": ("run", ["--aggregate"]), "merge": ("run", ["--merge"]),
    "truth-eval": ("tools.truth_eval", []), "mzn-compare": ("tools.mzn_compare", []),
    "calibration": ("tools.domain_calibration", []), "model-size": ("tools.model_size", []),
    "dataset-stats": ("tools.dataset_stats", []),
}


def _recommend(argv):
    import pandas as pd

    from .api import Recommender
    ap = argparse.ArgumentParser(prog="oprec recommend",
                                 description="Constrained top-N slates for your own rating data.")
    ap.add_argument("--ratings", required=True, help="CSV/TSV: user, item, rating[, timestamp]; empty/0 = unrated")
    ap.add_argument("--items", help="CSV/TSV: item[, genres (a|b|c)][, provider]")
    ap.add_argument("--anchors", help="CSV: user, item, anchor (your estimates of the unknown ratings)")
    ap.add_argument("--operator", default="cf", choices=["cf", "mf", "ease"])
    ap.add_argument("--semantics", default="point")
    ap.add_argument("--delta", type=float, help="half-width of anchored domains (possible / necessary / robust)")
    ap.add_argument("--lambda", dest="plaus_lambda", type=float, help="penalty of plausible")
    ap.add_argument("-N", type=int, default=10)
    ap.add_argument("-M", type=int, default=50)
    ap.add_argument("-K", type=int, help="rating scale (default: largest rating in the data)")
    ap.add_argument("--users", nargs="*", help="user ids (default: every user)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="any configuration field, e.g. category=false eta=0.3 time_limit_s=10")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", help="slates CSV (default: stdout)")
    ap.add_argument("--info-out", help="per-user status CSV")
    a = ap.parse_args(argv)
    sep = lambda p: "\t" if p.endswith(".tsv") else ","  # noqa: E731
    ratings = pd.read_csv(a.ratings, sep=sep(a.ratings))
    items = pd.read_csv(a.items, sep=sep(a.items)) if a.items else None
    anchors = pd.read_csv(a.anchors, sep=sep(a.anchors)) if a.anchors else None
    over = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    rec = Recommender(a.operator, a.semantics, delta=a.delta, plaus_lambda=a.plaus_lambda, N=a.N, M=a.M, **over)
    rec.fit(ratings, items, anchors=anchors, K=a.K)
    users = None
    if a.users:
        known = {str(u): u for u in rec.ds.user_ids.tolist()}          # ids typed on the command line are strings
        users = [known.get(u, u) for u in a.users]
    slates = rec.recommend(users, n_workers=a.workers)
    if a.out:
        slates.to_csv(a.out, index=False)
    else:
        slates.to_csv(sys.stdout, index=False)
    if a.info_out:
        rec.info.to_csv(a.info_out, index=False)
    st = rec.info.status.value_counts().to_dict()
    print(f"# {len(rec.info)} users: " + ", ".join(f"{k} {v}" for k, v in st.items()), file=sys.stderr)


def _semantics(_argv):
    from .api import SEMANTICS
    for k, v in SEMANTICS.items():
        print(f"{k:11s} " + " ".join(f"{a}={b}" for a, b in v.items()))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if argv[0] in ("-V", "--version"):
        print(f"op-rec-cp {__version__}")
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "recommend":
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
        return _recommend(rest)
    if cmd == "semantics":
        return _semantics(rest)
    if cmd not in PASSTHROUGH:
        sys.exit(f"oprec: unknown command {cmd!r}; see `oprec --help`")
    mod, extra = PASSTHROUGH[cmd]
    import importlib
    m = importlib.import_module(f".{mod}", __package__)
    return m.main(rest + extra)


if __name__ == "__main__":
    main()
