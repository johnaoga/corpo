# Reproducing the paper

Three levels, from seconds to the full ~5,200 CPU-hours. Each level checks itself against the numbers printed in the
paper (`report/check_paper_numbers.py`: 527 numbers from Tables 4, 6, 8–12, 14–16, Figure 9 and Sections 9.1–9.6).

| Level | Input | Time | Command |
|---|---|---|---|
| 0. Tables and figures | `report/data/` (shipped, 6 MB) | seconds, laptop | `report/make_all.sh` |
| 1. Re-analyse the released per-user results | results archive (4.9 GB) | ~5 min, 4 cores, 48 GB RAM | `report/rebuild_data.sh <archive>/v3_results && report/make_all.sh report/data_rebuilt` |
| 2. Re-run the experiments | datasets | ~3,000 CPU-h of solving + truth evaluation | `cluster/submit_paper.sh` or `python experiments/paper_runs.py commands --all \| bash` |

Expected result of level 0 and level 1: `522 / 527 numbers of the paper reproduced exactly; 5 known draft issues;
0 unexplained differences`. The five known issues are rounding or definition slips in the draft, listed by the
script (e.g. a (Cat) violation rate of 77.55 % printed as 77.6). Level 1 reproduces `report/data/` exactly (every
common row identical); the shipped matched tables also contain 28 rows of a sanity-check study
(`R1_sanity_kuairec`) that is not in the archive.

## Level 2: re-running

Install (docs/installation.md), then get the data: `scripts/fetch_data.sh` (Yahoo! R3 by hand, see
docs/datasets.md). MovieLens is downloaded on first use.

**One paper item.** `python experiments/paper_runs.py items` lists the items; for one of them:

```bash
python experiments/paper_runs.py commands --item "Figure 9" --workers 16 > fig9.sh
bash fig9.sh                                    # run, truth-eval, aggregate every config Figure 9 reads
report/rebuild_data.sh results report/data_rerun && report/make_all.sh report/data_rerun
```

**Everything, on Slurm.** `cp cluster/env.sh.example cluster/env.sh` (adapt), then `cluster/submit_paper.sh`.
A driver job builds the caches, packs every condition into short array tasks sized from the measured per-user cost
of the released runs (`cluster/plan.py`), submits the run wave, the truth-evaluation and MiniZinc waves (after the
runs), and a finish job that aggregates, runs the steps without slates (Table 6, Table 14, Table 4), rebuilds the
analysis data and checks the paper numbers. `cluster/submit_paper.sh --item "Table 12"` does the same for one item.
Every command skips finished conditions, so the driver can be resubmitted after failures.

**Cost.** `experiments/STUDIES.md` gives the recorded solving time per config (2,974 CPU-h over the 58 configs;
the paper reports ~5,200 CPU-h including truth evaluation, MiniZinc and pilots). The expensive configs are the ML-1M
studies with dense operators and (Opt): `R1_bias_ml1m`, `S_seeds_B_domain_ml1m`, `B_domain_ml1m`, `D_plaus_ml1m`.

## What reproduces exactly, and what does not

- **Exact:** data splits, operators, candidate sets, anchors, condition ids, and every result that does not depend on
  hitting the 30 s time limit: feasibility statuses, slates of users solved to optimality, regret, NDCG, coverage.
- **Hardware-dependent:** time-limited quantities — timeout rates, solve times, and the slates of the few users that
  time out (1.4–1.6 % of the dense-operator users under (Opt) with the warm start). The paper's runs used mixed AMD
  EPYC (Rome, Milan) and Intel Xeon (Skylake, Cascade Lake) nodes; expect a few percent of noise on these numbers
  (Section 8.5).
- **Pinned versions:** `requirements-lock.txt` (OR-Tools 9.15, NumPy 2.5, pandas 3.1, SciPy 1.18, Python 3.12).
  Other OR-Tools versions may change tie-breaking among equally good slates.

## Known differences between the archive and the paper's runs

- `R1_sanity_kuairec` (a check that the R1 code with shift 0 reproduces B/D/E on KuaiRec) is not in the archive; its
  rows appear in the shipped matched tables only.
- One condition of `A_ablation_ml10m` (EASE, no rating variables, with (Opt)) is missing from the archive. No table
  of the paper uses it; `oprec run` recreates it.
- Book-Crossing (ratings 1–10) was run with the default `K = 5`, so its rating domains and anchors were clipped to
  [1, 5]. Only its rows of Table 16 are affected. The code now warns when the data scale and `K` differ.
- The draft says the candidates are "the highest zero-filled scores"; the runs rank candidates by R̂_fix + UB
  (`ub_candidate_set: true`, Section 9.5 mentions the fixed-score variant for the MIP comparison).
- Seed studies (`S_seeds_*`) and the two v2-scope PureSVD conditions of `A_contrast_ml1m` were truth-evaluated with
  `--pessimistic` only (no domain projection or elicitation), for cost.

## Provenance

The code in `src/op_rec_cp/` is the snapshot that produced the released results, with additions that change no
result: a public API and CLI, `csv:` datasets, path options, packaging. `tests/unit/test_condition_ids.py` checks that
every condition id (= result folder) is unchanged; `cluster/original/` holds the exact Slurm scripts used on the
Manneback cluster (CISM, UCLouvain), with user paths replaced by `<scratch>`.
