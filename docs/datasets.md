# Datasets

## Your own data

Any rating table works, through the API (`Recommender.fit(ratings, items)`), the command line
(`oprec recommend --ratings ... --items ...`) or a study config (`dataset: "csv:<path>"`).

**ratings** (CSV or TSV) — one row per interaction:

| column (aliases) | meaning |
|---|---|
| `user` (`user_id`, `userId`, `uid`) | user id (any type) |
| `item` (`item_id`, `itemId`, `movieId`, `iid`) | item id |
| `rating` (`r`, `score`, `value`) | rating; **empty or 0 = consumed but not rated** (the set M_u of the paper) |
| `timestamp` (`ts`, `time`, `date`) | optional; gives the arrival order of users for sequential provider exposure |

Ratings are mapped to integers 1..K by rounding up; K is the largest rating unless you give it (`K=`, `-K`). In a
study config set the field `K` to your scale as well (the model uses `cfg.K` for the rating domains).

**items** (optional) — `item`, `genres` (separated by `|`, used by the category caps (Cat)), `provider` (one label per
item, used by provider exposure (Exp)). Items without metadata get the category / provider `UNKNOWN`.

**test** (optional, configs only) — a fixed test set (`user, item, rating`), e.g. ratings on randomly assigned
items. Without it, `test_frac` of each user's ratings are held out.

With `dataset: "csv:<dir>"` the directory holds `ratings.csv` and optionally `items.csv` and `test.csv`; with
`dataset: "csv:<file>"` only ratings. The split (test / hidden / observed) is the one of the paper, so `oprec
truth-eval` computes regret against the hidden ratings exactly as for the built-in datasets
(`examples/03_mini_study`). Rows with an empty rating stay consumed-but-unrated with an unknown truth; users who
have such rows are skipped by the truth evaluation.

## Datasets of the paper (Table 6)

| Name (`dataset:`) | Source | Download | Notes |
|---|---|---|---|
| `ml-1m` | GroupLens MovieLens 1M | automatic on first use | genres; provider = first genre |
| `ml-10m` | GroupLens MovieLens 10M | automatic | half stars rounded up; 10,000 stratified users in the paper |
| `kuairec` | KuaiRec 2.0, small matrix (Zenodo 18164998) | `scripts/fetch_data.sh` | 99.6 % dense; watch ratio binned into 5 levels; consumption simulated (log-normal, ∝ level²), so every rating has a truth |
| `yahoo-r3` | Yahoo! Webscope R3 | **by hand** (licence): `data/raw/yahoo_r3/user.txt`, `random.txt` | 5,400 users with random-item test ratings; relevant = rating ≥ 4 |
| `coat` | Schnabel et al. 2016 (Cornell) | `scripts/fetch_data.sh` | random-item test set; category = jacket type |
| `goodreads-comics` | UCSD Goodreads, comics & graphic | `scripts/fetch_data.sh` | real consumed-but-unrated reads; 15-core, ≤ 10,000 items; provider = first author |
| `bookcrossing` | Book-Crossing via recommenderlabBX (R data) | `scripts/fetch_data.sh` (+ Rscript) | ratings 1–10 and implicit rows; provider = publisher. **Caveat:** the paper's runs used the default K = 5, so its rating domains and anchors were clipped to [1, 5] (Table 16 only); set `K: 10` for new runs. |
| `amazon-vg` | Amazon Reviews 2023, Video Games (5-core) | `scripts/fetch_data.sh` | category = platform, provider = store |

`scripts/fetch_data.sh` downloads into `data/raw/<name>/` (or `$OPREC_DATA/raw`), and MiniZinc 2.11 into
`tools/minizinc` (only for Table 10, top). `oprec prepare --config <study>` builds the split and the operator caches
(`data/processed/`, `data/cache/`); `oprec dataset-stats` regenerates Table 6.

All loaders are in `src/op_rec_cp/datasets.py` (filtering: 15-core and item caps as in Table 6) and the split in
`src/op_rec_cp/data.py`. Splits are deterministic given `seed`, `test_frac` and `hide_rating_frac`.
