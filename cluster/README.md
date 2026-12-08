# Running on a Slurm cluster

```bash
cp cluster/env.sh.example cluster/env.sh     # load Python, activate the venv where op-rec-cp is installed
cluster/submit_paper.sh                      # every experiment of the paper
cluster/submit_paper.sh --item "Figure 11"   # only what one paper item needs (see experiments/STUDIES.md)
cluster/submit_paper.sh --config R1_bias_ml1m
```

Environment variables: `PARTITION` (default `batch`), `CPUS` per task (4), `WORKERS` processes per task (8 = the
logical CPUs of 4 cores with hyper-threading; set it to `CPUS` otherwise), `TARGET_MIN` task length in minutes
(60), `SLOW` time-limit factor for slow nodes (1.5), `EXTRA_SBATCH` (e.g. `"--account=myproj"`).

What happens:

1. `driver.sbatch` (one job; all Python runs inside jobs) downloads the data (`scripts/fetch_data.sh`), builds the
   splits and operator caches (`oprec prepare`), and calls `plan.py`, which packs every unfinished condition (and
   shards of large ones) into tasks of about `TARGET_MIN` minutes, using the per-user cost measured in the released
   runs (`report/data/summaries/*/summary.csv`). Short tasks with accurate limits start quickly through backfill.
2. Array jobs run `tasks.sbatch`: `oprec run` per piece; then, after the runs, `oprec truth-eval` (flags from
   `experiments/studies.yaml`) and `oprec mzn-compare`.
3. `finish.sbatch` aggregates every study, merges truth and MiniZinc outputs, runs the steps without slates
   (Tables 4, 6, 14), rebuilds the analysis data into `report/data_rerun/`, writes the tables and figures into
   `report/out_rerun/` and prints the comparison with the paper.

Every step skips finished work: resubmit the driver after failures. Logs: `logs/`; task lists: `waves/`.

## The scripts used for the paper

`original/` holds the exact scripts of the paper's runs on the Manneback cluster (CISM, UCLouvain; partitions
`keira,cp3`), for the record: `mb_driver.sbatch` (main wave: configs → caches → run wave → truth + MiniZinc waves →
`mb_finish.sbatch`), `mb_driver_r*.sbatch` and `mb_*.sh` (the 2 December reruns R1–R5, seeds, Coat EASE λ = 100, the
sequential-exposure fix), `plan.py`, `tasks.sbatch`. They called `python -m op_rec_cp.run` and
`scripts/truth_eval.py` from a frozen code copy; these are `oprec run` and `oprec truth-eval` here. User paths are
replaced by `<scratch>`.
