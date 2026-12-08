# Experiments

Everything the paper reports comes from the study configs in `configs/` (58 files, 1,580 conditions, 42 study
folders). Nothing else is needed to regenerate a result.

| File | Contents |
|---|---|
| `configs/<config>.yaml` | one study definition each (`base` + `sweep` + `extra`, docs/configuration.md); the file names are those of the paper's runs |
| `studies.yaml` | the registry: config → study folder → paper items, truth-evaluation flags, one-line description |
| `STUDIES.md`, `studies.csv` | the index generated from it: by paper item and by config, with condition counts and recorded CPU-hours |
| `conditions.csv` | every condition: study, config, index (for `--condition-index`), condition id (= result folder), main settings |
| `COMMANDS.md` | the exact commands, for each config, and how they map to the commands of the original runs |
| `paper_runs.py` | prints the commands for a paper item / config / everything, or regenerates the index |
| `list_conditions.py` | regenerates `conditions.csv`; `--check <results root>` compares a results folder with it |

## Finding the run behind a result

1. `STUDIES.md` → "By paper item": e.g. *Table 12* ← `B_domain_kuairec`, `E_semantics_kuairec`, `D_plaus_kuairec`,
   `C_truth_baselines_kuairec`, `C_truth_extra`, `C_truth_baselines`.
2. `report/paper.py` names, for each cell, the study folder and the matched-analysis label it reads
   (e.g. KuaiRec *point* = `E_semantics_kuairec`, `cp rv1 rob imd0.5`).
3. `conditions.csv` gives the condition id, i.e. the folder `results/<study>/<condition_id>/` of the archive.

## Running

```bash
python experiments/paper_runs.py commands --item "Figure 10" --workers 8 | bash     # one machine
cluster/submit_paper.sh --item "Figure 10"                                          # Slurm
```

For one config by hand (what the generated commands do):

```bash
C=experiments/configs/D_plaus_ml1m.yaml
oprec prepare   --config $C                       # data split + operator caches
oprec run       --config $C --n-workers 8         # every condition (skips finished ones)
oprec truth-eval --config $C --workers 8 --pessimistic --domains --elicit
oprec truth-eval --config $C --merge
oprec aggregate --config $C                       # results/D_plaus_ml1m/summary.csv
```
