# From the paper to the code

This page maps every notion of the paper (*Constrained Operator-Based Recommendation under Partial
Observability*, J. Aoga, 2026) to the code that implements it. Section numbers refer to the paper.

## Data: what is known, what is unknown (Sections 2.1, 4.2, 8.1)

| Paper | Code |
|---|---|
| Ω_u, items rated by u (known ratings) | `Dataset.R_obs` row u (`data.py`; `ds.omega(u)`, `ds.omega_ratings(u)`) |
| M_u = H_u \ Ω_u, consumed but not rated | `Dataset.hidden` row u (`ds.hidden_items(u)`); value = true rating if known (protocol), −1 if the data has no rating (Goodreads, Book-Crossing) |
| I \ H_u, never consumed (zero, never a variable) | everything else |
| test items (NDCG) | `Dataset.test` |
| true completion τ* | the values in `Dataset.hidden` (and `Dataset.truth` on KuaiRec) |
| protocol: 80/20 split, then 20 % of the training ratings hidden | `data.build_dataset` / `data.split_raw` (`test_frac`, `hide_rating_frac`, `seed`) |

## Operators R̂ = RW (Section 2, Table 1)

| Paper | Code (`operators.py`) | Config |
|---|---|---|
| item-kNN, cosine, k_nn neighbours, column-normalised (Eq. 2) | `CFOperator.fit` | `operator: cf`, `k_nn: 20`, `cf_norm: column` |
| PureSVD, W = VVᵀ (Lemma 2.2) | `MFOperator.fit` | `operator: mf`, `k_latent: 50` |
| EASE (Eq. 3) | `EASEOperator.fit` | `operator: ease`, `ease_lambda: 1000`, `ease_input: binary` |
| W̃_ji = W_ji / max_j' W_j'i (explanations) | `Operator.wtilde_block` | `eta` |
| rating anchor r̂ (rank-50 SVD of mean-centred ratings, Section 8.3) | `Imputer.impute_user_raw` | `rate_anchor: imputer` (or `user_mean`) |

## Scores under partial observability (Section 5)

| Paper | Code |
|---|---|
| affine decomposition Score = R̂_fix + Σ_j W_ji Rate_j (Theorem 5.1) | `scoring.score_user` (fixed part) and `scoring._hidden_link` (integer coefficients of the active ratings) |
| active unknown ratings A_u (Section 5.5) | `ScoredUser.active_rate` (`n_active_rate_vars` in `per_user.csv`) |
| exact score bounds LB / UB (Proposition 5.2) | `scoring.var_bounds_items`, `rules.interval_bounds` |
| pairwise margins (Proposition 5.4) | `rules.pair_gaps` |
| domains D_j: free {1..K} or anchored [r̂ − δ, r̂ + δ] | `scoring.rate_domains` — `rate_domain: anchor`, `rate_delta: δ` (< 0 = free) |
| biased / noisy anchors (RQ3) | `run.perturb_anchor` — `rate_anchor_shift`, `rate_anchor_noise` |
| never-consumed items in the scope (R2) | `scoring.unconsumed_sample` — `rate_scope: hidden+unconsumed`, `rate_unconsumed_k` |
| the v2 scope (every unobserved item is a variable) | `rate_scope: all` (A_contrast_ml1m only) |
| integer scaling (×10³ item-kNN, ×10⁶ dense) | `SCALE`, `mf_link_scale` |

## The five semantics (Section 6, Table 5)

`api.SEMANTICS` gives the configuration of each; the experiments set the same fields in their configs.

| Semantics | Configuration | Encoding (`cp_model.add_user`) |
|---|---|---|
| zero-filled reference | `rate_vars: true, optimality: false` (free domain), or `rate_vars: false` (same slates) | fixed scores |
| point | `semantics: robust, rate_domain: anchor, rate_delta: 0.5` (one integer per domain) | robust over a one-value box (Proposition 6.2c) |
| possible | `optimality: true` (+ `rate_domain: anchor, rate_delta: δ`) | (Opt): threshold θ, `x_i ⇒ Score_i ≥ θ`, `¬x_i ⇒ Score_i ≤ θ` (Proposition 7.1) |
| necessary | `semantics: necessary` | clauses `¬x_i ∨ x_k` for every pair with negative margin (Proposition 6.3) |
| robust | `semantics: robust` (+ δ) | max rel(S) + Σ_j z_j, z_j ≤ a_j l_j, z_j ≤ a_j h_j (Theorem 6.4) |
| plausible | `optimality: true, plaus_lambda: λ` | objective rel(S) − λ Σ_j d_j, d_j ≥ ±(Rate_j − r̂_j) |

Baselines (Table 7): `method: b1_topn` (B1), `b3_mmr` (MMR), `b4_fair` (greedy CPFair), `b5_pipeline` (B5,
impute every missing rating), and `method: mip` (the same model solved by SCIP, Section 9.5).

## Constraint families (Section 7.2)

| Family | Switch | Parameters |
|---|---|---|
| (Card) slate of N among M candidates | always | `N`, `M`, `ub_candidate_set` (candidates ranked by R̂_fix + UB; all paper runs), `cand_mix` |
| (Cat) category caps | `category` | `cat_upper_frac` (U = ⌈frac · N⌉), `cat_lower`, `cat_rule` |
| (Div) no two near-duplicates | `diversity` | `diversity_mode`, `eta_sim` |
| (Expl) κ supports with W̃ ≥ η | `explanation` | `kappa`, `eta` |
| (W-Rate) an unrated support counts only if W̃·Rate ≥ η_rate | `expl_rating_coupling` | `eta_rate` |
| (Exp) provider exposure, across users | `provider_exposure` | `exp_mode` (batch / sequential), `exp_low`, `exp_high`, `exp_batch_size` |
| (Opt) top-N requirement | `optimality` | `opt_pairwise` (pairwise-margin rule, Section 7.4), `opt_sort_rules` (Sort counting rules), `opt_dominance_cuts`, `opt_floor` |
| FA*IR protected group (supplementary) | `protected` | `fair_p`, `fair_alpha`, `longtail_frac` |

Provider exposure couples users: `run._cp_batch` (joint batches of 50 after removing individually infeasible
users) and `run._cp_sequential` (users in arrival order with cumulative quotas, relaxed when unmeetable).

## Solving and diagnosing (Section 7.6)

| Paper | Code |
|---|---|
| CP-SAT, 1 worker, 30 s per user | `cp_model.build_and_solve` — `cp_workers`, `time_limit_s`, `sat_params` |
| search: selections first, best fixed score first | `search_strategy` |
| warm start: fixed-score slate + LP completion (Theorem 6.5b), up to 8 slates | `warm_start.compute_hint`, `cp_model.warm_start_hints` — `warm_start` |
| minimal repairs (sets of families whose removal restores feasibility, size ≤ 3) | `cp_model.repairs` — `diagnose_mode: mcs` (`repairs` column) |
| MiniZinc / Gecode export, native Sort vs decomposition | `tools/mzn_compare.py`, `mzn/opt_topn.mzn` |
| SCIP through OR-Tools | `mip_model.py` (`method: mip`) |

## Evaluation (Section 8.5)

| Paper | Code |
|---|---|
| value of a slate under τ*, oracle slate S*, regret (Eq. 4) | `tools/truth_eval.py` (`v_slate`, `v_star`, `regret_norm` in `truth_per_user.csv`) |
| pessimistic regret (worst of the solver's optimal slates) | `truth_eval --pessimistic` (`pess_regret`) |
| projected domains, elicitation | `truth_eval --domains --elicit` (`dom_*`, `el_*`) |
| ratio-of-sums regret, populations own / paired / fallback / core, bootstrap CIs | `report/matched_analysis.py` |
| NDCG@10, coverage, violations, exposure deviation | `metrics.py` (`per_user.csv`, `metrics.json`) |

## The running example

`examples/01_book_club.py` builds Chloé's book club (Table 2) and reproduces Figure 6 with the public API;
`tests/unit/test_book_club.py` asserts it.
