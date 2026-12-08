"""Which runs produce which result of the paper, and the exact commands to reproduce them (from studies.yaml).

  python experiments/paper_runs.py items                       # paper items and the configs behind each
  python experiments/paper_runs.py commands --item "Figure 9"  # shell commands to regenerate one paper item
  python experiments/paper_runs.py commands --config B_domain_ml1m
  python experiments/paper_runs.py commands --all [--include-supplementary]
  python experiments/paper_runs.py index                       # writes experiments/STUDIES.md and studies.csv

The printed commands run on one machine (`--workers` processes); cluster/submit_paper.sh runs the same steps as
Slurm arrays. Every command skips conditions whose output already exists, so a run can be resumed.
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRUTH = {"full": "--pessimistic --domains --elicit", "pess": "--pessimistic"}


def registry():
    with open(os.path.join(HERE, "studies.yaml")) as fh:
        return yaml.safe_load(fh)


def config_commands(name: str, c: dict, workers: int, paths: str) -> list[str]:
    cfg = f"experiments/configs/{name}.yaml"
    out = [f"# {name} -> results/{c['study']}/   ({', '.join(c['paper'])})",
           f"oprec prepare {paths}--config {cfg}"]
    if c["truth"] == "mzn":
        out += [f"oprec mzn-compare {paths}--config {cfg} --workers {workers}",
                f"oprec mzn-compare {paths}--config {cfg} --merge"]
        return out
    out.append(f"oprec run {paths}--config {cfg} --n-workers {workers}")
    if c["truth"] in TRUTH:
        out += [f"oprec truth-eval {paths}--config {cfg} --workers {workers} {TRUTH[c['truth']]}",
                f"oprec truth-eval {paths}--config {cfg} --merge"]
    out.append(f"oprec aggregate {paths}--config {cfg}")
    return out


def items(reg) -> dict[str, list[str]]:
    by: dict[str, list[str]] = {}
    for name, c in reg["configs"].items():
        for it in c["paper"]:
            by.setdefault(it, []).append(name)
    for name, s in reg["steps"].items():
        for it in s["paper"]:
            by.setdefault(it, []).append("step:" + name)
    return by


def _key(item: str):
    kind, _, num = item.partition(" ")
    order = {"Table": 0, "Figure": 1, "Sec": 2}
    try:
        n = tuple(int(x) for x in num.split("."))
    except ValueError:
        n = (99,)
    return (order.get(kind, 9), n, item)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["items", "commands", "index", "configs"])
    ap.add_argument("--truth", choices=["full", "pess", "none", "mzn", "run"],
                    help="configs: only those with this evaluation (run = every config solved by `oprec run`)")
    ap.add_argument("--item", action="append", default=[], help='paper item, e.g. "Figure 9" or "Table 12"')
    ap.add_argument("--config", action="append", default=[], help="config name (file stem in experiments/configs)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--include-supplementary", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--data-dir")
    ap.add_argument("--results-dir")
    a = ap.parse_args(argv)
    reg = registry()
    by = items(reg)
    if a.what == "items":
        for it in sorted(by, key=_key):
            print(f"{it:15s} {', '.join(by[it])}")
        return
    if a.what == "index":
        return write_index(reg, by)
    names: list[str] = []
    if a.all:
        names = [n for n, c in reg["configs"].items()
                 if a.include_supplementary or not set(c["paper"]) <= {"supplementary", "check"}]
        names += ["step:" + s for s, v in reg["steps"].items()
                  if a.include_supplementary or v["paper"] != ["supplementary"]]
    for it in a.item:
        if it not in by:
            sys.exit(f"unknown item {it!r}; see `paper_runs.py items`")
        names += by[it]
    names += a.config
    if not names:
        sys.exit("give --item, --config or --all")
    if a.what == "configs":           # config paths for cluster/driver.sbatch
        out = []
        for n in dict.fromkeys(names):
            if n.startswith("step:"):
                continue
            t = reg["configs"][n]["truth"]
            if a.truth is None or a.truth == t or (a.truth == "run" and t != "mzn"):
                out.append(f"experiments/configs/{n}.yaml")
        print(" ".join(out))
        return
    paths = (f"--data-dir {a.data_dir} " if a.data_dir else "") + (f"--results-dir {a.results_dir} " if a.results_dir else "")
    seen, lines = set(), ["set -euo pipefail", f"cd {os.path.relpath(ROOT)}" if os.getcwd() != ROOT else ":"]
    for n in names:
        if n in seen:
            continue
        seen.add(n)
        if n.startswith("step:"):
            s = reg["steps"][n[5:]]
            lines += [f"# step {n[5:]} ({', '.join(s['paper'])})", s["cmd"]]
        else:
            lines += config_commands(n, reg["configs"][n], a.workers, paths)
    print("\n".join(lines))


def write_index(reg, by):
    import glob

    import pandas as pd
    cond = pd.read_csv(os.path.join(HERE, "conditions.csv"))
    cpu = {}
    for p in glob.glob(os.path.join(ROOT, "report", "data", "summaries", "*", "summary.csv")):
        s = pd.read_csv(p)
        if {"wall_time_s", "n_workers"} <= set(s.columns):
            cpu[os.path.basename(os.path.dirname(p))] = s.set_index("condition_id").eval("wall_time_s * n_workers / 3600")
    rows = []
    for name, c in reg["configs"].items():
        g = cond[cond.config == f"experiments/configs/{name}.yaml"]
        h = cpu.get(c["study"])
        cpuh = float(h.reindex(g.condition_id).sum()) if h is not None else float("nan")
        rows.append(dict(config=name, study=c["study"], paper=", ".join(c["paper"]), conditions=len(g),
                         datasets=" ".join(sorted(g.dataset.unique())), truth_eval=c["truth"],
                         run_cpu_hours=round(cpuh, 1), what=c["what"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "studies.csv"), index=False)
    md = ["# Experiments of the paper: index", "",
          "Generated by `python experiments/paper_runs.py index` from `studies.yaml` and `conditions.csv`. "
          "`run_cpu_hours` = solving time recorded in the released results (wall time x workers; truth evaluation "
          "not included; hardware: AMD EPYC / Intel Xeon nodes, see Section 8.5). Commands: `COMMANDS.md`.", "",
          "## By paper item", "", "| Paper item | Configs (experiments/configs/*.yaml) |", "|---|---|"]
    for it in sorted(by, key=_key):
        if it in ("supplementary", "check"):
            continue
        md.append(f"| {it} | {', '.join('`' + x + '`' for x in by[it])} |")
    md += ["", "## By config", "", "| Config | Study folder | Paper | Conditions | Truth eval | Run CPU-h | What |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['config']}` | `{r['study']}` | {r['paper']} | {r['conditions']} | {r['truth_eval']} | "
                  f"{r['run_cpu_hours']} | {r['what']} |")
    md += ["", "## Steps without slates", "", "| Step | Paper | Command |", "|---|---|---|"]
    for n, s in reg["steps"].items():
        md.append(f"| {n} | {', '.join(s['paper'])} | `{s['cmd']}` |")
    with open(os.path.join(HERE, "STUDIES.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote STUDIES.md and studies.csv ({len(rows)} configs, total {df.run_cpu_hours.sum():.0f} run CPU-h)")


if __name__ == "__main__":
    main()
