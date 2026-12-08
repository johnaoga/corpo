# Python API

```python
from op_rec_cp import Recommender, recommend, SEMANTICS, semantics_config, AnchorTable
```

## `Recommender(operator="cf", semantics="point", *, delta=None, plaus_lambda=None, N=10, M=50, **overrides)`

| Argument | Meaning |
|---|---|
| `operator` | `"cf"` item-kNN, `"mf"` PureSVD, `"ease"` |
| `semantics` | `"point"`, `"possible"`, `"necessary"`, `"robust"`, `"plausible"`, `"reference"` (zero-filled pipeline with the slate constraints), or a baseline: `"topn"` (B1, no constraints), `"mmr"` (B3), `"impute_all"` (B5) |
| `delta` | half-width of the anchored domains [r̂ − δ, r̂ + δ] for possible / necessary / robust (`None` = free {1..K}) |
| `plaus_lambda` | penalty of plausible (fixed-score units per star) |
| `N`, `M` | slate size, number of candidates |
| `**overrides` | any configuration field (docs/configuration.md): `category`, `cat_upper_frac`, `diversity`, `eta_sim`, `explanation`, `eta`, `kappa`, `eta_rate`, `provider_exposure`, `exp_mode`, `k_nn`, `k_latent`, `ease_lambda`, `time_limit_s`, `seed`, ... |

### `.fit(ratings, items=None, *, anchors=None, K=None, test=None) -> self`

- `ratings`: DataFrame `user, item, rating[, timestamp]` (empty / 0 rating = consumed but not rated), a CSV path, a
  `datasets.Raw` or a `data.Dataset` (e.g. from `build_dataset("ml-1m")`, to reuse an experiment split).
- `items`: DataFrame `item[, genres][, provider]`.
- `anchors`: your estimates of the unknown ratings, DataFrame `user, item, anchor` or `{(user, item): value}`;
  default: the rank-50 SVD imputer of the paper (Section 8.3).
- Nothing is held out: every known rating is used to learn the operator.

### `.recommend(users=None, n_workers=1) -> DataFrame`

One row per recommended item: `user, rank, item, score` (zero-filled score R̂_fix), `explained_by` (strongest
supporting consumed item). Per-user information is in `.info`: `status` (`OPTIMAL`, `FEASIBLE`, `INFEASIBLE`,
`TIMEOUT`), `solve_time_ms`, `n_rate_vars`, `infeasible_cause`, `repairs` (minimal sets of constraint families whose
removal restores a slate), `completion` (ratings chosen by the solver under possible / plausible).

Attributes after `fit`: `cfg` (the `ExperimentConfig`), `ds` (the `Dataset`), `operator` (`operator.W` holds W for
item-kNN (sparse) and EASE (dense); PureSVD keeps its factors, W = `operator.V @ operator.V.T`).

```python
import pandas as pd
from op_rec_cp import Recommender

ratings = pd.read_csv("ratings.csv")
items = pd.read_csv("items.csv")

rec = Recommender("ease", "robust", delta=1.0, N=10, category=True, diversity=False).fit(ratings, items)
slates = rec.recommend(["u1", "u2"])
print(rec.info[["user", "status", "repairs"]])
```

`recommend(ratings, items, users=..., operator=..., semantics=..., **kw)` is the one-call form.

## Lower level

| Object | Use |
|---|---|
| `ExperimentConfig`, `make_config(dict)`, `load_sweep(path)` | configurations and studies (`config.py`) |
| `build_dataset(name, data_dir, test_frac, hide_rating_frac, seed, K)` | the split of the paper (`data.py`) |
| `datasets.frames_to_raw(ratings, items, test, K)` and `data.split_raw(name, raw, ..., holdout=True)` | the same split for your own frames |
| `CFOperator.fit(R, k_nn, K)`, `MFOperator.fit(R, k, K)`, `EASEOperator.fit(R, lam, K)` | operators; `fixed_scores_user(idx, val)` gives R̂_fix of one user |
| `scoring.score_user(op, ds, u, cfg)` | candidates, fixed scores, score bounds and the integer linking of one user (`ScoredUser`) |
| `cp_model.user_extras`, `cp_model.build_and_solve`, `cp_model.repairs` | build and solve one model (or a joint batch) |
| `rules.pair_gaps` | the pairwise margins of Proposition 5.4 |
| `run.run_condition(cfg)` | one condition of a study, as `oprec run` |
