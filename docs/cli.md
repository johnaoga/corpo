# Command line: `oprec`

Installed with the package (`pip install .`); `python -m op_rec_cp` is equivalent. Every experiment command takes
`--data-dir` (default `data`) and `--results-dir` (default `results`); neither changes condition ids.

## Recommending on your data

```
oprec recommend --ratings R.csv [--items I.csv] [--anchors A.csv] [--operator cf|mf|ease] [--semantics S]
                [--delta D] [--lambda L] [-N 10] [-M 50] [-K K] [--users u1 u2 ...]
                [--set key=value ...] [--workers W] [--out slates.csv] [--info-out info.csv]
oprec semantics          # the presets: reference, point, possible, necessary, robust, plausible, topn, mmr, impute_all
```

`--set` accepts any configuration field (docs/configuration.md), e.g. `--set category=false eta=0.3
time_limit_s=5 provider_exposure=true`. Output: one row per (user, rank) with the item, its zero-filled score and the
consumed item that explains it; `--info-out` writes per-user status, solve time, minimal repairs and the completion
chosen by the solver.

## Running experiments

| Command | What |
|---|---|
| `oprec list --config F.yaml` | conditions of a study, with their index and id |
| `oprec prepare --config F.yaml` | download / split the data, fit and cache the operators (no solving) |
| `oprec run --config F.yaml [--condition-index i ...] [--shard k/n] [--n-workers W] [--max-users U] [--set k=v] [--force]` | solve; writes `results/<study>/<condition_id>/{per_user.csv, metrics.json, config.yaml}`; existing conditions are skipped unless `--force`; `--shard k/n` runs every n-th user (merged when all shards are done) |
| `oprec merge --config F.yaml` | merge finished shards |
| `oprec aggregate --config F.yaml` | merge shards and write `results/<study>/summary.csv` |
| `oprec truth-eval --config F.yaml [--condition-index i] [--shard k/n] [--workers W] [--pessimistic] [--domains] [--elicit]` | evaluate the saved slates against the hidden true ratings (`truth_per_user.csv`) |
| `oprec truth-eval --config F.yaml --merge` | merge shards, write `truth_summary.csv` |
| `oprec mzn-compare --config F.yaml [--condition-index i] [--users 200] [--time-limit 30] [--merge]` | MiniZinc + Gecode, native Sort vs decomposition (needs MiniZinc: `tools/minizinc` or `$OPREC_MINIZINC_HOME` or on PATH) |
| `oprec calibration --datasets D ... [--max-users U] [--shift s ...] [--noise σ] --out DIR` | coverage, bias and MAE of anchored rating boxes (Table 14) |
| `oprec model-size --config F.yaml --condition-index i ... --out sizes.csv` | per-user model size (Table 4) |
| `oprec dataset-stats --out stats.csv [--datasets D ...]` | Table 6 |

`python -m op_rec_cp.run ...` (the command used for the paper runs) is the same as `oprec run ...`.

## Paper reproduction helpers (repository, not installed)

| Command | What |
|---|---|
| `python experiments/paper_runs.py items` | every paper item and the configs behind it |
| `python experiments/paper_runs.py commands --item "Table 12" [--workers W]` | the exact commands for one item (pipe to `bash`) |
| `python experiments/list_conditions.py [--check <results root>]` | `experiments/conditions.csv`; check a results folder against it |
| `cluster/submit_paper.sh [--item "Figure 9" \| --config X \| (all)]` | the same on Slurm |
| `report/make_all.sh [data dir]` | tables, figures and the check against the paper |
| `report/rebuild_data.sh <results root> [out]` | rebuild `report/data` from per-user results |
