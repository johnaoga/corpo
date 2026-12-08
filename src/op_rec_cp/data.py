"""F1 -- data pipeline: download, load, split MovieLens 1M / 10M."""
from __future__ import annotations

import logging
import math
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)

URLS = {
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "ml-10m": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
}
FOLDERS = {"ml-1m": "ml-1m", "ml-10m": "ml-10M100K"}


@dataclass
class ItemMeta:
    item_id: int        # original MovieLens id
    genres: list[str]
    provider: str       # first genre (proxy, see README)


@dataclass
class Dataset:
    name: str
    n_users: int
    n_items: int
    K: int
    R_obs: sp.csr_matrix            # observed (visible) training ratings, 0 = unobserved
    hidden: sp.csr_matrix           # consumed-but-unrated training items (value = true rating)
    test: sp.csr_matrix             # held-out ratings (value = rating)
    item_meta: list[ItemMeta]
    user_ids: np.ndarray            # original ids
    genre_names: list[str] = field(default_factory=list)
    item_genres: sp.csr_matrix | None = None   # n x d binary
    provider_of: np.ndarray | None = None      # n -> provider index
    provider_names: list[str] = field(default_factory=list)
    # v3 additions
    rel_min: int = 1                           # test items with rating >= rel_min are relevant
    truth: np.ndarray | None = None            # dense true ratings (KuaiRec), 0 = unknown
    user_order: np.ndarray | None = None       # arrival order (first interaction time), for sequential (Exp)
    item_pop: np.ndarray | None = None         # training consumption count per item
    # release 1.0: original item ids (index k of the matrices -> id), set for generic / custom datasets
    item_ids: np.ndarray | None = None

    def hidden_truth(self, u: int) -> np.ndarray:
        """True ratings of the hidden items of u (-1 = consumed, never rated: truth unknown)."""
        return self.hidden.data[self.hidden.indptr[u]:self.hidden.indptr[u + 1]]

    # ---- convenience --------------------------------------------------------
    def omega(self, u: int) -> np.ndarray:
        return self.R_obs.indices[self.R_obs.indptr[u]:self.R_obs.indptr[u + 1]]

    def omega_ratings(self, u: int) -> np.ndarray:
        return self.R_obs.data[self.R_obs.indptr[u]:self.R_obs.indptr[u + 1]]

    def hidden_items(self, u: int) -> np.ndarray:
        return self.hidden.indices[self.hidden.indptr[u]:self.hidden.indptr[u + 1]]

    def history(self, u: int) -> np.ndarray:
        """H_u: all consumed training items (observed rating or not)."""
        return np.union1d(self.omega(u), self.hidden_items(u))

    def test_items(self, u: int) -> np.ndarray:
        return self.test.indices[self.test.indptr[u]:self.test.indptr[u + 1]]

    @property
    def omega_set(self) -> set[tuple[int, int]]:
        coo = self.R_obs.tocoo()
        return set(zip(coo.row.tolist(), coo.col.tolist()))


def safe_name(name: str) -> str:
    """Dataset name usable in a file name (`csv:/path/to/dir` -> `csv__path_to_dir`); built-in names are unchanged."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def download(name: str, data_dir: str) -> str:
    raw = os.path.join(data_dir, "raw")
    os.makedirs(raw, exist_ok=True)
    folder = os.path.join(raw, FOLDERS[name])
    if os.path.isdir(folder):
        return folder
    zpath = os.path.join(raw, f"{name}.zip")
    if not os.path.exists(zpath):
        log.info("Downloading %s", URLS[name])
        urllib.request.urlretrieve(URLS[name], zpath)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(raw)
    return folder


def _read_dat(path: str, names: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep="::", engine="python", names=names, encoding="latin-1")


def load_raw(name: str, data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = download(name, data_dir)
    cache = os.path.join(data_dir, "processed", f"{name}_raw.parquet.pkl")
    if os.path.exists(cache):
        r, m = pd.read_pickle(cache)
        return r, m
    r = _read_dat(os.path.join(folder, "ratings.dat"), ["user", "item", "rating", "ts"])
    m = _read_dat(os.path.join(folder, "movies.dat"), ["item", "title", "genres"])
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pd.to_pickle((r, m), cache)
    return r, m


def _to_int_rating(x: np.ndarray, K: int) -> np.ndarray:
    # ML-10M uses half stars (0.5..5); map to {1..K} by rounding up.
    return np.clip(np.ceil(x), 1, K).astype(np.int8)


def build_dataset(name: str, data_dir: str = "data", test_frac: float = 0.2,
                  hide_rating_frac: float = 0.2, seed: int = 42, K: int = 5) -> Dataset:
    tag = f"{safe_name(name)}_s{seed}_t{test_frac}_h{hide_rating_frac}_K{K}"
    cache = os.path.join(data_dir, "processed", tag + ".pkl")
    if os.path.exists(cache):
        ds = pd.read_pickle(cache)
        _v3_fields(ds)
        return ds
    if name not in URLS:
        ds = build_generic(name, data_dir, test_frac, hide_rating_frac, seed)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        pd.to_pickle(ds, cache)
        return ds

    ratings, movies = load_raw(name, data_dir)
    ratings = ratings.copy()
    ratings["r"] = _to_int_rating(ratings["rating"].to_numpy(), K)

    uids = np.sort(ratings["user"].unique())
    iids = np.sort(ratings["item"].unique())
    u_index = {u: k for k, u in enumerate(uids)}
    i_index = {i: k for k, i in enumerate(iids)}
    ratings["u"] = ratings["user"].map(u_index).astype(np.int64)
    ratings["i"] = ratings["item"].map(i_index).astype(np.int64)
    m, n = len(uids), len(iids)

    # ---- per-user random split: test / hidden-train / observed-train ------
    rng = np.random.default_rng(seed)
    ratings = ratings.sort_values(["u", "i"]).reset_index(drop=True)
    role = np.zeros(len(ratings), dtype=np.int8)       # 0 obs, 1 hidden, 2 test
    starts = np.r_[0, np.flatnonzero(np.diff(ratings["u"].to_numpy())) + 1, len(ratings)]
    for a, b in zip(starts[:-1], starts[1:]):
        cnt = b - a
        perm = rng.permutation(cnt)
        n_test = max(1, int(round(test_frac * cnt)))
        n_train = cnt - n_test
        n_hidden = min(int(round(hide_rating_frac * n_train)), max(0, n_train - 1))
        role[a + perm[:n_test]] = 2
        role[a + perm[n_test:n_test + n_hidden]] = 1
    u_arr, i_arr, r_arr = (ratings[c].to_numpy() for c in ("u", "i", "r"))

    def mk(mask):
        return sp.csr_matrix((r_arr[mask].astype(np.float64), (u_arr[mask], i_arr[mask])),
                             shape=(m, n))

    R_obs, hidden, test = mk(role == 0), mk(role == 1), mk(role == 2)

    # ---- item metadata ------------------------------------------------------
    movies = movies.set_index("item")
    meta: list[ItemMeta] = []
    missing = 0
    for iid in iids:
        if iid in movies.index:
            g = str(movies.loc[iid, "genres"]).split("|")
            g = [x for x in g if x and x != "(no genres listed)"] or ["UNKNOWN"]
        else:
            g, missing = ["UNKNOWN"], missing + 1
        meta.append(ItemMeta(int(iid), g, g[0]))
    if missing:
        log.warning("%d items without metadata -> genre/provider UNKNOWN", missing)
    genre_names = sorted({g for im in meta for g in im.genres})
    g_index = {g: k for k, g in enumerate(genre_names)}
    rows, cols = [], []
    for k, im in enumerate(meta):
        for g in im.genres:
            rows.append(k)
            cols.append(g_index[g])
    item_genres = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, len(genre_names)))
    provider_names = sorted({im.provider for im in meta})
    p_index = {p: k for k, p in enumerate(provider_names)}
    provider_of = np.array([p_index[im.provider] for im in meta], dtype=np.int64)

    ds = Dataset(name=name, n_users=m, n_items=n, K=K, R_obs=R_obs, hidden=hidden, test=test,
                 item_meta=meta, user_ids=uids, genre_names=genre_names,
                 item_genres=item_genres, provider_of=provider_of,
                 provider_names=provider_names)
    first_ts = ratings.groupby("u")["ts"].min().reindex(range(m)).fillna(0).to_numpy()
    ds.user_order = np.lexsort((np.arange(m), first_ts))
    _v3_fields(ds)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pd.to_pickle(ds, cache)
    return ds


def _v3_fields(ds: Dataset) -> None:
    """Fill v3 attributes on datasets pickled by the v2 harness (same split, same arrays)."""
    for k, v in (("rel_min", 1), ("truth", None), ("user_order", None), ("item_pop", None), ("item_ids", None)):
        if not hasattr(ds, k):
            setattr(ds, k, v)
    if ds.item_pop is None:
        ds.item_pop = (np.bincount(ds.R_obs.indices, minlength=ds.n_items)
                       + np.bincount(ds.hidden.indices, minlength=ds.n_items))
    if ds.user_order is None:
        ds.user_order = np.arange(ds.n_users)


def build_generic(name: str, data_dir: str, test_frac: float, hide_rating_frac: float, seed: int) -> Dataset:
    """Split for the v3 datasets (datasets.py). Per user:
      * natural consumed-but-unrated rows (r = 0) -> hidden, true value unknown (stored as -1);
      * rated rows -> test (test_frac) unless the dataset has its own MAR test set, then hidden (hide_rating_frac
        of the rated training rows; true value known), the rest observed."""
    from . import datasets
    return split_raw(name, datasets.load(name, data_dir, seed), test_frac, hide_rating_frac, seed)


def split_raw(name: str, raw, test_frac: float = 0.2, hide_rating_frac: float = 0.2, seed: int = 42,
              holdout: bool = True) -> Dataset:
    """Turn a `datasets.Raw` record into a `Dataset` (the split of `build_generic`). With holdout=False nothing is
    held out (deployment): every rating is observed, unrated rows stay consumed-but-unrated, the test set is empty."""
    df = raw.ratings.copy()
    K = raw.K
    uids = np.sort(df.user.unique())
    iids = np.sort(df.item.unique())
    if raw.test is not None:
        iids = np.union1d(iids, raw.test.item.unique())
    u_index = pd.Series(np.arange(len(uids)), index=uids)
    i_index = pd.Series(np.arange(len(iids)), index=iids)
    df["u"] = u_index.reindex(df.user).to_numpy()
    df["i"] = i_index.reindex(df.item).to_numpy()
    m, n = len(uids), len(iids)
    rng = np.random.default_rng(seed)
    df = df.sort_values(["u", "i"]).reset_index(drop=True)
    role = np.zeros(len(df), np.int8)                   # 0 obs, 1 hidden (known), 2 test, 3 hidden (unknown)
    rated = df.r.to_numpy() > 0
    role[~rated] = 3
    starts = np.r_[0, np.flatnonzero(np.diff(df.u.to_numpy())) + 1, len(df)]
    for a, b in (zip(starts[:-1], starts[1:]) if holdout else ()):
        idx = a + np.flatnonzero(rated[a:b])
        perm = rng.permutation(idx)
        n_test = 0 if raw.test is not None else max(1, int(round(test_frac * len(idx))))
        n_train = len(idx) - n_test
        n_hidden = min(int(round(hide_rating_frac * n_train)), max(0, n_train - 1))
        role[perm[:n_test]] = 2
        role[perm[n_test:n_test + n_hidden]] = 1
    u_arr, i_arr = df.u.to_numpy(), df.i.to_numpy()
    r_arr = df.r.to_numpy().astype(np.float64)

    def mk(mask, vals=None):
        v = r_arr[mask] if vals is None else vals
        return sp.csr_matrix((v, (u_arr[mask], i_arr[mask])), shape=(m, n))

    R_obs = mk(role == 0)
    hid_mask = (role == 1) | (role == 3)
    hidden = mk(hid_mask, np.where(role[hid_mask] == 3, -1.0, r_arr[hid_mask]))
    if raw.test is not None:
        t = raw.test[raw.test.user.isin(uids)]
        test = sp.csr_matrix((t.r.to_numpy().astype(np.float64),
                              (u_index.reindex(t.user).to_numpy(), i_index.reindex(t.item).to_numpy())),
                             shape=(m, n))
    else:
        test = mk(role == 2)

    items = raw.items.reindex(iids)
    meta = []
    for k, iid in enumerate(iids):
        g = items.iloc[k]["genres"]
        g = g if isinstance(g, list) and g else ["UNKNOWN"]
        p = items.iloc[k]["provider"]
        meta.append(ItemMeta(int(k), [str(x) for x in g], str(p) if isinstance(p, str) else "UNKNOWN"))
    genre_names = sorted({g for im in meta for g in im.genres if g != "UNKNOWN"})
    g_index = {g: k for k, g in enumerate(genre_names)}
    rows, cols = [], []
    for k, im in enumerate(meta):
        for g in im.genres:
            if g in g_index:
                rows.append(k)
                cols.append(g_index[g])
    item_genres = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, max(1, len(genre_names))))
    provider_names = sorted({im.provider for im in meta})
    p_index = {p: k for k, p in enumerate(provider_names)}
    provider_of = np.array([p_index[im.provider] for im in meta], dtype=np.int64)
    ds = Dataset(name=name, n_users=m, n_items=n, K=K, R_obs=R_obs, hidden=hidden, test=test,
                 item_meta=meta, user_ids=uids, genre_names=genre_names or ["NONE"],
                 item_genres=item_genres, provider_of=provider_of, provider_names=provider_names)
    ds.rel_min = raw.rel_min
    ds.item_ids = iids
    if raw.truth is not None:
        tu = pd.Series(np.arange(len(raw.truth_users)), index=raw.truth_users).reindex(uids).to_numpy()
        ti = pd.Series(np.arange(len(raw.truth_items)), index=raw.truth_items).reindex(iids).to_numpy()
        ds.truth = raw.truth[np.ix_(tu, ti)]
    first_ts = df.groupby("u")["ts"].min().reindex(range(m)).fillna(0).to_numpy()
    if np.all(first_ts == first_ts[0]):
        ds.user_order = np.random.default_rng(seed).permutation(m)
    else:
        ds.user_order = np.lexsort((np.arange(m), first_ts))
    _v3_fields(ds)
    log.info("%s: m=%d n=%d obs=%d hidden=%d (unknown truth %d) test=%d genres=%d providers=%d", name, m, n,
             R_obs.nnz, hidden.nnz, int((hidden.data < 0).sum()), test.nnz, len(genre_names), len(provider_names))
    return ds


def select_users(ds: Dataset, N: int, max_users: int | None, mode: str, seed: int,
                 skipped_log: str | None = None) -> list[int]:
    """Users eligible for evaluation (>= N+1 training ratings), optionally sub-sampled."""
    n_train = np.diff(ds.R_obs.indptr) + np.diff(ds.hidden.indptr)
    eligible = np.flatnonzero(n_train >= N + 1)
    skipped = np.setdiff1d(np.arange(ds.n_users), eligible)
    if skipped_log is not None and len(skipped):
        with open(skipped_log, "w") as fh:
            for u in skipped:
                fh.write(f"{u}\tinsufficient_ratings\t{n_train[u]}\n")
    if max_users is None or max_users >= len(eligible):
        return eligible.tolist()
    if mode == "first":
        return eligible[:max_users].tolist()
    if mode == "stratified":
        rng = np.random.default_rng(seed)
        counts = n_train[eligible]
        qs = np.quantile(counts, np.linspace(0, 1, 11))
        strata = np.clip(np.searchsorted(qs, counts, side="right") - 1, 0, 9)
        chosen = []
        for s in range(10):
            members = eligible[strata == s]
            take = int(math.floor(max_users * len(members) / len(eligible)))
            chosen.extend(rng.choice(members, size=min(take, len(members)), replace=False))
        rest = np.setdiff1d(eligible, chosen)
        chosen.extend(rng.choice(rest, size=max_users - len(chosen), replace=False))
        return sorted(int(u) for u in chosen)
    raise ValueError(f"unknown user_sample mode {mode}")
