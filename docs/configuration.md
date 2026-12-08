# Configuration

An experiment ("study") is a YAML file that expands into conditions. Each condition is an `ExperimentConfig`
(`src/op_rec_cp/config.py`). The same fields can be passed to the API (`Recommender(..., field=value)`), to
`oprec recommend --set field=value`, and to `oprec run --set field=value` (which overrides `base`).

## Study files

```yaml
name: B_domain_ml1m                    # results/<name>/ (several configs may share a name)
base: {dataset: ml-1m, max_users: 10000, user_sample: stratified, rate_domain: anchor}
sweep:                                 # Cartesian product, merged onto base
  operator: [cf, mf, ease]
  rate_delta: [0.0, 0.5, 1.0, 2.0]
  optimality: [true, false]
extra:                                 # explicit conditions, each merged onto base
  - {operator: cf, rate_delta: -1.0, optimality: true}
```

Conditions are `sweep` combinations followed by `extra` entries, duplicates removed. **With `extra` and no `sweep`,
the base itself is condition 0** (this is why `R1_bias_ml1m.yaml` lists 81 extras but has 82 conditions).
`oprec list --config <file>` prints every index and condition id; `--condition-index i j ...` runs a subset.

### Condition ids

`<dataset>_<method>_<operator>_rv<0|1>_opt<0|1>_wr<0|1>_ub<0|1>[tags]_N<N>_M<M>_<hash>`, e.g.
`cp_cf_rv1_opt0_wr1_ub1_rdanchor_Ai0.5_rob_N10_M50_1bd79a` (dataset omitted for ML-1M). The hash covers every
field except `data_dir`, `out_dir` and `n_workers`. Fields added after the first runs enter the hash only when they
differ from their default, so the ids of the released results are stable: `experiments/conditions.csv` lists all of
them and `tests/unit/test_condition_ids.py` checks them. Tags: `rd<domain>`, `A<anchor><delta>` (anchored domain;
`Ai` = imputer, `Au` = user mean, `free` = no bound), `G<Γ>` budget, `sh±s` / `nz<σ>` anchor shift / noise,
`rs<scope>`, `mix<f>`, `sr` Sort rules, `pw` pairwise rule, `dc` dominance cuts, `nec` / `rob` semantics,
`pl<λ>` plausible, `fl<f>` floor, `nows` no warm start, `prot<p>`, `cat<rule>`, `expseq`, `s<seed>`.

## Fields

### Data

| Field | Default | Meaning |
|---|---|---|
| `dataset` | `ml-1m` | `ml-1m`, `ml-10m`, `goodreads-comics`, `kuairec`, `yahoo-r3`, `coat`, `bookcrossing`, `amazon-vg`, or `csv:<path>` (docs/datasets.md) |
| `data_dir` | `data` | raw files, splits and operator caches (`raw/`, `processed/`, `cache/`) |
| `test_frac` | 0.2 | per-user share of ratings held out for NDCG (not used when the dataset has a fixed test set) |
| `hide_rating_frac` | 0.2 | share of the remaining ratings that stay consumed but lose their rating (M_u; the true completion) |
| `max_users`, `user_sample` | None, `first` | evaluate a subset: the first users or a `stratified` sample by number of ratings |
| `seed` | 42 | split, SVD start vector, CP-SAT seed, noise, user order |
| `K` | 5 | rating scale 1..K used by the model (domains, anchors). Set it to your scale for other data. |

### Method and operator

| Field | Default | Meaning |
|---|---|---|
| `method` | `cp` | `cp`, `mip` (SCIP / HiGHS via OR-Tools), `b1_topn`, `b3_mmr`, `b4_fair`, `b5_pipeline`, `b6_fairstar` |
| `operator` | `cf` | `cf` (item-kNN), `mf` (PureSVD), `ease` |
| `N`, `M` | 10, 50 | slate size, number of candidates |
| `k_nn`, `cf_norm` | 20, `column` | item-kNN neighbours and normalisation (`global` = raw cosine ranking) |
| `k_latent` | 50 | rank of PureSVD and of the anchor imputer |
| `ease_lambda`, `ease_input` | 1000, `binary` | EASE penalty and Gram matrix input |
| `SCALE`, `mf_link_scale` | 1000, 1000 | integer scaling of scores and weights |
| `mip_solver` | `SCIP` | for `method: mip` |
| `mmr_lambda`, `fair_lambda` | 0.5, 0.5 | baselines B3, B4 |

### Unknown ratings and semantics

| Field | Default | Meaning |
|---|---|---|
| `rate_vars` | true | unknown ratings of consumed items are variables (false = zero-filled scores) |
| `rate_scope` | `hidden` | which unknown ratings: `hidden` (consumed, not rated), `hidden+unconsumed` (+ `rate_unconsumed_k` never-consumed items with known truth, KuaiRec), `all` (every unobserved item; v2 scope) |
| `rate_domain` | `full` | `full` {1..K}, `anchor` [r̂ − δ, r̂ + δ], `user_range`, `imputer_pm1` (v2-era) |
| `rate_anchor` | `imputer` | anchor r̂: SVD prediction or `user_mean` |
| `rate_delta` | −1 | δ of the anchored domain; < 0 = free (no bound) |
| `rate_budget` | −1 | ≥ 0: at most Γ ratings leave their rounded anchor (budgeted uncertainty) |
| `rate_anchor_shift`, `rate_anchor_noise` | 0, 0 | biased / noisy anchors (RQ3); the truth and the fixed scores never see them |
| `semantics` | `possible` | `possible`, `necessary`, `robust` |
| `optimality` | true | post (Opt), the top-N requirement |
| `plaus_lambda` | 0 | > 0: plausible, penalty per star of deviation from the anchor |
| `opt_pairwise`, `opt_sort_rules`, `opt_dominance_cuts` | false | propagation rules for (Opt) (Section 7.4, Table 10) |
| `opt_floor` | 1 | < 1: quality floor instead of (Opt) (supplementary) |
| `ub_candidate_set`, `cand_mix` | true, 0 | candidates ranked by R̂_fix + UB (optimistic); `cand_mix` = share ranked by R̂_fix |

### Slate constraints

| Field | Default | Meaning |
|---|---|---|
| `category`, `cat_upper_frac`, `cat_lower`, `cat_rule` | true, 0.5, 0, `fixed` | at most ⌈frac · N⌉ items per category; `fair` = FA*IR lower bounds |
| `diversity`, `diversity_mode`, `eta_sim` | true, `embedding`, 0.8 | no two candidates whose embedding cosine exceeds η_sim (`genre`, `both`) |
| `explanation`, `eta`, `kappa` | true, 0.3, 1 | κ supporting consumed items with W̃ ≥ η |
| `expl_rating_coupling`, `eta_rate` | true, 1.2 | (W-Rate): an unrated support needs W̃ · Rate ≥ η_rate |
| `provider_exposure`, `exp_mode`, `exp_low`, `exp_high`, `exp_batch_size`, `exp_cp_workers` | false, `batch`, 0.5, 2.0, 50, 8 | provider quotas [⌊0.5 s_p T⌋, ⌈2 s_p T⌉] |
| `protected`, `fair_p`, `fair_alpha`, `longtail_frac` | `none`, 0.5, 0.1, 0.2 | FA*IR minimum of long-tail items |

### Solver

| Field | Default | Meaning |
|---|---|---|
| `time_limit_s` | 30 | per user (per batch: 30 · B / 5) |
| `cp_workers` | 1 | CP-SAT workers per model (parallelism is across users) |
| `search_strategy`, `warm_start` | true, true | branching order; LP warm start |
| `sat_params` | `{cp_model_presolve: false}` | extra CP-SAT parameters |
| `diagnose_infeasible`, `diagnose_mode`, `diag_time_limit_s` | true, `mcs`, 5 | minimal repairs of infeasible users |
| `n_workers` | None | processes (default: every CPU of the job); not part of the condition |
| `name`, `out_dir` | `""`, `results` | study folder: `<out_dir>/<name>/<condition_id>/` |
