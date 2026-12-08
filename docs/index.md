# op-rec-cp documentation

Companion code of *Constrained Operator-Based Recommendation under Partial Observability* (J. Aoga, 2026).

Operator-based recommenders (item-kNN, PureSVD, EASE, …) score items as R̂ = RW with a zero for every missing
rating, including the items a user consumed but did not rate. This package keeps those ratings as integer variables
of a constraint program and selects a constrained slate (category caps, diversity, explanations, provider exposure)
under one of five semantics: point imputation, possible and necessary top-N, robust max–min, and plausible.

| Page | Read it to |
|---|---|
| [installation.md](installation.md) | install the package, the pinned versions, MiniZinc; build for PyPI |
| [api.md](api.md) | use the Python API on your data |
| [cli.md](cli.md) | use the `oprec` command |
| [datasets.md](datasets.md) | bring your own data (CSV format); get the datasets of the paper |
| [concepts.md](concepts.md) | find where each notion of the paper lives in the code |
| [configuration.md](configuration.md) | write a study (YAML) and look up every configuration field |
| [outputs.md](outputs.md) | read `per_user.csv`, `summary.csv`, `truth_per_user.csv` and the matched analysis |
| [reproducing.md](reproducing.md) | regenerate the tables and figures, re-analyse the archive, or rerun everything |

Repository map: `src/op_rec_cp/` (the package), `examples/` (runnable in seconds to minutes),
`experiments/` (every study config, an index by paper item, the exact commands), `cluster/` (Slurm submission),
`report/` (analysis, tables, figures, the check against the paper), `tests/`.
