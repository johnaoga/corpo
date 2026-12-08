# Installation

Python ≥ 3.11 on Linux or macOS (the parallel runner uses `fork`).

```bash
pip install op-rec-cp                       # from PyPI, once published
# or from this folder
pip install .                               # library + `oprec` command
pip install ".[report]"                     # + matplotlib for report/make_figures.py
pip install -e ".[dev]"                     # editable, with pytest, ruff, matplotlib, build
```

To use the exact versions of the paper's runs:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e .
pytest tests/unit                           # ~10 s
python examples/01_book_club.py             # the running example of the paper
```

Optional:

- **MiniZinc 2.11 + Gecode 6.6**, only for Table 10 (top): `scripts/fetch_data.sh` unpacks it into
  `tools/minizinc`; otherwise set `OPREC_MINIZINC_HOME` or put `minizinc` on the PATH.
- **R** (`Rscript`, package Matrix), only to convert Book-Crossing.

## On a cluster

Never compute on login nodes: run installs, tests and experiments inside jobs. On EasyBuild clusters build the
venv with the same Python module that the jobs load (`cluster/env.sh.example`); a venv built against another Python
fails with `Bus error`. CP-SAT runs one worker per model and the runner parallelises over users, so many small
tasks (`-c 4`) schedule faster than a few large ones.

## Building the distribution

```bash
python -m build                             # dist/op_rec_cp-1.0.0.tar.gz and .whl
twine check dist/*                          # then: twine upload dist/*
```

The wheel contains `src/op_rec_cp` (with the MiniZinc model). The PyPI source archive adds the tests, docs and
examples (`MANIFEST.in`); `experiments/`, `report/` and `cluster/` are distributed with the repository / release zip.
