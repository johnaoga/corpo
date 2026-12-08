# Examples

Run from the repository root after `pip install .` (or `pip install -e .`).

| Example | Time | Needs | Shows |
|---|---|---|---|
| `python examples/01_book_club.py` | < 5 s | nothing | the running example of the paper: Chloé's book club (Table 2), the item-kNN weights of Figure 2, and the slate of every semantics (Figure 6) |
| `python examples/02_your_data.py` | ~1 min | nothing | the API on a CSV shop (`data/synthetic/`): every operator × semantics, coverage, explanations, minimal repairs of infeasible users |
| `bash examples/02_your_data_cli.sh` | ~10 s | nothing | the same with `oprec recommend` |
| `bash examples/03_mini_study/run.sh` | ~5 min, 4 cores | nothing | the full protocol of the paper on `data/synthetic_rated/` (`dataset: csv:...`): run → truth evaluation → aggregate → matched regret analysis |
| `bash examples/04_ml1m_smoke/run.sh` | ~10 min, 8 cores | internet (MovieLens-1M, 6 MB) | the same on 300 MovieLens-1M users; the regret reductions are close to Figure 9 |

Data: `data/book_club/` (Table 2; "Chloe" without accent), `data/synthetic/` (600 users, 400 items, 8 genres,
25 providers, 15 % of consumed items unrated) and `data/synthetic_rated/` (same, every consumed item rated, so the
hidden ratings have a known truth); both made by `data/make_synthetic.py`.

Expected output of `03_mini_study` (regret on the fallback population; the pattern of Figure 9):

```
operator         condition  coverage  regret_fallback_all  change_vs_reference
      cf cp rv1 rob imd0.5     1.000               0.0032   -91%     (point)
      cf   cp rv1 rob imd1     1.000               0.0036   -90%     (robust, delta = 1)
      cf   cp rv1 opt1 pl1     0.389               0.0226   -36%     (plausible, lambda = 1)
      cf       cp rv1 opt1     0.389               0.0280   -21%     (possible)
      cf       cp rv1 opt0     1.000               0.0355    +0%     (zero-filled reference)
      cf       b5_pipeline     1.000               0.2756  +676%     (impute every missing rating)
```

and of `04_ml1m_smoke` (300 users; paper, all 6,040 users: −86 %, −83 %, −55 %, −22 %, ×5.6):

```
      cf cp rv1 rob imd0.5     1.0000   0.0047   -87%
      cf   cp rv1 rob imd1     1.0000   0.0062   -83%
      cf   cp rv1 opt1 pl1     0.5674   0.0167   -55%
      cf       cp rv1 opt1     0.5674   0.0288   -22%
      cf       b5_pipeline     0.9716   0.2286  +521%
```
