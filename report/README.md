# Report: tables, figures and the check against the paper

```bash
report/make_all.sh                 # report/data -> report/out/{tables,figures}, then check the paper's numbers
```

| Script | Output |
|---|---|
| `make_tables.py` | `out/tables/<item>.csv` for Tables 4, 6, 8, 9, 10, 11, 12, 14, 15, 16, the data of Figures 9–11 and the numbers quoted in Sections 9.3–9.6, plus `ALL_TABLES.md` |
| `make_figures.py` | `out/figures/figure09_regret_ml1m`, `figure10_plausible_lambda`, `figure11_anchor_shift_ml1m` (+ KuaiRec), PDF and PNG (needs matplotlib) |
| `check_paper_numbers.py` | compares 527 numbers printed in the draft with the regenerated values; `out/paper_number_check.csv` |
| `paper.py` | one builder per table / figure; each names its source rows (study, condition) |

## Where the numbers come from

`data/` (6 MB) holds the analysis tables, computed from the per-user results by `rebuild_data.sh`:

| `data/...` | Made by | Feeds |
|---|---|---|
| `matched/regret_matched.csv`, `ndcg_matched.csv`, `seed_regret.csv`, `biased_anchor.csv` | `matched_analysis.py` (matched populations, ratio-of-sums regret, 1,000 bootstrap replicates) | Figures 9–11, Tables 8, 12, Sections 9.1–9.3, 9.6 |
| `summaries/<study>/summary.csv`, `truth_summary.csv`, `mzn_summary.csv`, `calibration.csv` | `oprec aggregate`, `oprec truth-eval --merge`, `oprec mzn-compare --merge`, `oprec calibration` | Tables 9, 14, 15, Section 9.5 |
| `checks/exposure_table.csv`, `notruth_ndcg_summary.csv` | `summarize_exposure_notruth.py` | Tables 15, 16 |
| `checks/model_size_ml1m.csv`, `dataset_stats.csv` | `oprec model-size`, `oprec dataset-stats` | Tables 4, 6 |
| `solving/q4_*.csv`, `q2_*.csv` | `summarize_solving.py` | Table 10, Section 7.4 |
| `solving/infeasibility_causes_ml1m.csv` | `infeasibility_causes.py` (from the minimal repairs) | Table 11 |
| `checks/r1_robust_shift.csv` | `checks/r1_robust_shift.py` | Section 9.3 (robust δ vs point at shifted anchors) |

To recompute `data/` from per-user results (the released archive or your rerun):

```bash
report/rebuild_data.sh <results root> report/data_rebuilt     # ~5 min on the full archive
report/make_all.sh report/data_rebuilt
```

On the released archive this reproduces `data/` exactly (the shipped `matched/` tables have 28 extra rows from the
`R1_sanity_kuairec` check, which is not in the archive).
