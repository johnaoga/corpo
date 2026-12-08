# op-rec-cp — constrained operator-based recommendation under partial observability

Code, experiments and analysis of

> John Aoga. *Constrained Operator-Based Recommendation under Partial Observability.* 2026 (submitted to JAIR).

Operator-based recommenders, from item-kNN to EASE, score items as R̂ = RW with a zero for every missing rating.
For items a user **consumed but did not rate** that zero is an impossible rating, and it demotes every candidate
these items support. `op-rec-cp` keeps those ratings as integer variables of a constraint program (CP-SAT) and selects
a slate under category caps, diversity, explanation and provider-exposure constraints, with five semantics for the
unknown ratings: **point** imputation, **possible** and **necessary** top-N, **robust** max–min and **plausible**.

```bash
pip install .                                   # or: pip install -r requirements-lock.txt && pip install -e .
python examples/01_book_club.py                 # the running example of the paper (Figure 6), < 5 s
```

## Use it on your data

```python
import pandas as pd
from op_rec_cp import Recommender

ratings = pd.read_csv("ratings.csv")   # user, item, rating   (empty rating = consumed but not rated)
items = pd.read_csv("items.csv")       # item, genres ("a|b"), provider          (optional)

rec = Recommender(operator="cf", semantics="point", N=10, M=50).fit(ratings, items)
slates = rec.recommend(users=["u1", "u2"])     # user, rank, item, score, explained_by
rec.info                                       # status, solve time, minimal repairs of infeasible users
```

```bash
oprec recommend --ratings ratings.csv --items items.csv --operator ease --semantics robust --delta 1 \
      -N 10 --set diversity=false cat_upper_frac=0.3 --out slates.csv
```

Operators: `cf` (item-kNN), `mf` (PureSVD), `ease`. Semantics: `point`, `possible`, `necessary`, `robust`,
`plausible`, `reference` (the zero-filled pipeline) and the baselines `topn`, `mmr`, `impute_all`. Every
constraint and solver parameter is a configuration field (docs/configuration.md).

## Repository

| Folder | Contents |
|---|---|
| `src/op_rec_cp/` | the package (PyPI name `op-rec-cp`): operators, scoring, CP model, semantics, baselines, runner, truth evaluation, `oprec` CLI, API |
| `examples/` | `01_book_club.py` (paper example), `02_your_data.py` / `_cli.sh` (API, CLI), `03_mini_study/` (full pipeline offline, ~5 min), `04_ml1m_smoke/` (300 MovieLens users, ~10 min) |
| `docs/` | installation, API, CLI, datasets and CSV format, paper → code map, configuration reference, output files, reproduction |
| `experiments/` | the 58 study configs, `studies.yaml` (config → study → paper item), `STUDIES.md` index, `conditions.csv` (1,580 condition ids = result folders), `COMMANDS.md`, `paper_runs.py` (commands per paper item) |
| `cluster/` | Slurm: `submit_paper.sh` (driver → packed array tasks → truth evaluation → finish), `plan.py`, the original scripts used for the paper |
| `report/` | `matched_analysis.py` (matched populations, bootstrap), table and figure scripts, `check_paper_numbers.py`, `data/` (the 6 MB of analysis tables behind every table and figure), `out/` (generated tables and figures) |
| `tests/` | unit tests (`pytest tests/unit`, ~10 s), including the book-club semantics and the stability of all condition ids |

## Reproducing the paper

| Level | Time | Command |
|---|---|---|
| Tables, figures, and a check of 527 printed numbers | seconds | `report/make_all.sh` |
| Re-analyse the released per-user results (4.9 GB archive) | ~5 min | `report/rebuild_data.sh <archive>/v3_results && report/make_all.sh report/data_rebuilt` |
| Re-run one paper item | hours | `python experiments/paper_runs.py commands --item "Table 12" \| bash` |
| Re-run everything on Slurm | ~3,000 CPU-h + truth evaluation | `cluster/submit_paper.sh` |

`report/check_paper_numbers.py` reports `522 / 527 numbers of the paper reproduced exactly; 5 known draft issues`
(rounding slips listed by the script). See docs/reproducing.md for what is exact and what depends on hardware (time
limits), and for the known gaps of the archive.

The released per-user results (every condition's `per_user.csv`, `truth_per_user.csv`, configs) are archived
separately: **[link to the results archive, e.g. Zenodo DOI]**.

## Citation

See `CITATION.cff`. MIT licence (`LICENSE`).
