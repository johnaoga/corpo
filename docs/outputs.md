# Output files

```
results/<study>/summary.csv                     one row per condition: every config field (cfg_*) + metrics
results/<study>/truth_summary.csv               truth evaluation per condition
results/<study>/<condition_id>/config.yaml      the exact configuration
results/<study>/<condition_id>/metrics.json     aggregate metrics (= the summary row)
results/<study>/<condition_id>/per_user.csv     one row per user
results/<study>/<condition_id>/truth_per_user.csv
results/<study>/<condition_id>/mzn_per_user.csv (mzn-compare)
results/<study>/<condition_id>/skipped_users.log   users with fewer than N + 1 training interactions
```

## `per_user.csv`

| Column | Meaning |
|---|---|
| `user_id` | internal user index (row of the matrices) |
| `status` | `OPTIMAL`, `FEASIBLE` (time limit, slate found), `INFEASIBLE`, `TIMEOUT` (no slate within the limit), `ERROR` |
| `slate`, `cands` | item indices of the slate and of the M candidates (space-separated) |
| `rates` | completion chosen by the solver, `item:rating` (possible / plausible) |
| `infeasible_constraint`, `repairs` | first family whose removal helps; all minimal repairs (`Cat\|Opt` = Cat alone or Opt alone) |
| `solve_time_ms`, `build_time_ms`, `warm_start_ms` | CP-SAT wall time, model building, warm start |
| `n_active_rate_vars`, `n_hidden`, `n_obs` | rating variables, consumed-but-unrated items, rated items |
| `n_cp_vars`, `n_cp_constraints`, `n_y_vars`, `n_conflict_pairs` | model size |
| `objective`, `best_bound` | solver objective (integer units) |
| `precision`, `recall`, `ndcg`, `ild` | against the test items |
| `viol_cat`, `viol_div`, `viol_expl` | 1 if the slate violates the family (baselines) |
| `st_*` | counts of the propagation rules (fixed to 0/1, implications, reified margins) |

## `summary.csv` / `metrics.json` (selected)

`n_users`, `ndcg_at_n` (users with a slate), `ndcg_at_n_all` (users without a slate count 0), `pct_infeasible`,
`pct_timeout`, `pct_feasible_not_proven_optimal`, `pct_viol_cat|div|expl`, `solve_time_ms_mean|median|p95`,
`n_active_rate_mean`, `catalogue_coverage`, `provider_exposure_dev` (share of slots outside the provider bounds),
`n_providers_out_of_bounds`, `infeasible_causes`, `repairs` (counts), `wall_time_s`, `n_workers`.

## `truth_per_user.csv`

| Column | Meaning |
|---|---|
| `v_slate`, `v_star` | value of the slate and of the oracle slate under the true completion |
| `regret`, `regret_norm` | v* − v, and (v* − v) / v* |
| `pess_regret` | regret of the worst slate among the solver's optimal ones (`--pessimistic`) |
| `topn_true`, `overlap_true` | is the slate top-N under the truth; overlap with the true top-N |
| `dom_contained`, `dom_width_ratio` | exact projected domains given the slate (`--domains`) |
| `el_certifiable`, `el_q_exact`, `el_q_greedy` | ratings to elicit to certify the slate (`--elicit`) |

The paper aggregates regret as a ratio of sums over users (`report/matched_analysis.py`), not as the mean of
`regret_norm`.

## Matched analysis (`report/matched_analysis.py` → `report/data/matched/`)

`regret_matched.csv` / `ndcg_matched.csv`, one row per condition and seed: `coverage`, and the metric over four
populations (Section 8.5): `*_own`, `*_paired` (+ reference), `*_fallback` (users the reference serves),
`*_fallback_all` (every user, with B1 for users the reference cannot serve: the headline), `*_core`; differences
`d_*` with 95 % bootstrap bounds `d_*_lo`, `d_*_hi`. Labels: `cp rv1 opt1` = possible, `cp rv1 rob imd0.5` = point,
`cp rv1 rob imd1` = robust δ = 1, `cp rv1 opt1 pl1` = plausible λ = 1, `sh+1` / `nz1` = shifted / noisy anchors.
Also `seed_regret.csv`, `biased_anchor.csv`, `REPORT_matched.md`.
