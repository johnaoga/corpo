"""v3 dataset loaders (review 2026-11-30). Each loader returns a `Raw` record in a common format; the
split into observed / hidden / test is done by data.build_dataset.

  ratings  DataFrame [user, item, r, ts]  r in 1..K = rated, r = 0 = consumed but not rated (natural H_u \\ Omega_u)
  items    DataFrame index=item, columns [genres (list[str]), provider (str)]
  test     optional fixed test DataFrame [user, item, r] (MAR random ratings: Yahoo! R3, Coat)
  truth    optional dense true-rating matrix over (users, items) of `ratings` (KuaiRec small matrix), 0 = unknown
  rel_min  test items with r >= rel_min are relevant (1 = every held-out consumed item, as for MovieLens)

Downloaded files are only parsed as data (scripts/fetch_data.sh puts each dataset in data/raw/<name>/).
"""
from __future__ import annotations

import gzip
import json
import logging
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

MAX_ITEMS = 10_000          # dense EASE / MF blocks stay < 1 GB


@dataclass
class Raw:
    ratings: pd.DataFrame
    items: pd.DataFrame
    K: int
    test: pd.DataFrame | None = None
    truth: np.ndarray | None = None
    truth_users: np.ndarray | None = None
    truth_items: np.ndarray | None = None
    rel_min: int = 1


def _core(df: pd.DataFrame, min_user: int, min_item: int, rated_user: int = 0, rounds: int = 5) -> pd.DataFrame:
    for _ in range(rounds):
        n0 = len(df)
        ic = df.groupby("item").size()
        df = df[df.item.isin(ic.index[ic >= min_item])]
        uc = df.groupby("user").size()
        keep = uc.index[uc >= min_user]
        if rated_user:
            rc = df[df.r > 0].groupby("user").size()
            keep = keep.intersection(rc.index[rc >= rated_user])
        df = df[df.user.isin(keep)]
        if len(df) == n0:
            break
    return df


def _cap_items(df: pd.DataFrame, n: int = MAX_ITEMS) -> pd.DataFrame:
    ic = df.groupby("item").size().sort_values(ascending=False)
    return df[df.item.isin(ic.index[:n])]


def _jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            yield json.loads(line)


# ----------------------------------------------------------------------------- Goodreads (comics & graphic)
def goodreads_comics(data_dir: str) -> Raw:
    d = os.path.join(data_dir, "raw", "goodreads")
    cols = ["user_id", "book_id", "is_read", "rating", "date_added"]
    chunks = []
    for ch in pd.read_json(os.path.join(d, "goodreads_interactions_comics_graphic.json.gz"), lines=True,
                           chunksize=500_000, dtype={"user_id": str, "book_id": str}):
        ch = ch[ch.is_read.astype(bool)][cols]
        chunks.append(ch)
    df = pd.concat(chunks, ignore_index=True)
    df = df.rename(columns={"user_id": "user", "book_id": "item", "rating": "r"})
    df["ts"] = pd.to_datetime(df.pop("date_added"), format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
    df["ts"] = df["ts"].astype("int64") // 10**9
    df = df.drop(columns="is_read").drop_duplicates(["user", "item"])
    df = _core(df, min_user=15, min_item=30, rated_user=15)
    df = _cap_items(df)
    df = _core(df, min_user=15, min_item=5, rated_user=15)
    books = set(df.item.unique())
    prov, genres = {}, {}
    for b in _jsonl(os.path.join(d, "goodreads_books_comics_graphic.json.gz")):
        if b["book_id"] in books:
            a = [x["author_id"] for x in b.get("authors", []) if x.get("author_id")]
            prov[b["book_id"]] = a[0] if a else "UNKNOWN"
    for g in _jsonl(os.path.join(d, "goodreads_book_genres_initial.json.gz")):
        if g["book_id"] in books:
            votes = {k: v for k, v in (g.get("genres") or {}).items() if k not in ("comics, graphic", "fiction")}
            tot = sum(votes.values())
            # dropped: the subset-defining genre (every book) and "fiction" (81% of the books: a (Cat) cap of
            # ceil(N/2) on it is infeasible for almost every user); keep genres with >= 10% of the votes
            genres[g["book_id"]] = [k for k, v in votes.items() if tot and v >= 0.1 * tot] or ["comics-only"]
    items = pd.DataFrame({"genres": pd.Series(genres), "provider": pd.Series(prov)}).reindex(sorted(books))
    items["genres"] = items["genres"].apply(lambda v: v if isinstance(v, list) else ["UNKNOWN"])
    items["provider"] = items["provider"].fillna("UNKNOWN")
    log.info("goodreads-comics: %d users, %d books, %d reads (%d rated)", df.user.nunique(), len(books), len(df),
             int((df.r > 0).sum()))
    return Raw(df[["user", "item", "r", "ts"]].reset_index(drop=True), items, K=5)


# ----------------------------------------------------------------------------- KuaiRec (fully observed small matrix)
def _kuairec_dir(data_dir):
    base = os.path.join(data_dir, "raw", "kuairec")
    for root, _, files in os.walk(base):
        if "small_matrix.csv" in files:
            return root
    raise FileNotFoundError("KuaiRec small_matrix.csv not found under " + base)


def kuairec(data_dir: str, seed: int, K: int = 5) -> Raw:
    """Ground truth: the small matrix (1,411 users x 3,327 videos, ~99.6% observed), watch_ratio binned into K
    global quantile levels. Consumption is simulated MNAR: each user consumes n_u items (log-normal, median 120)
    drawn with probability proportional to level^2, so (as in Yahoo! R3 / Coat) users mostly consume what they
    like. Every hidden rating -- and every never-consumed one -- has a known true value."""
    d = _kuairec_dir(data_dir)
    sm = pd.read_csv(os.path.join(d, "small_matrix.csv"), usecols=["user_id", "video_id", "watch_ratio", "timestamp"])
    sm = sm.dropna(subset=["watch_ratio"]).drop_duplicates(["user_id", "video_id"])
    qs = np.quantile(sm.watch_ratio.to_numpy(), np.linspace(0, 1, K + 1)[1:-1])
    sm["r"] = (np.searchsorted(qs, sm.watch_ratio.to_numpy(), side="right") + 1).astype(np.int8)
    users = np.sort(sm.user_id.unique())
    items = np.sort(sm.video_id.unique())
    ui = {u: k for k, u in enumerate(users)}
    ii = {i: k for k, i in enumerate(items)}
    truth = np.zeros((len(users), len(items)), np.int8)
    truth[sm.user_id.map(ui).to_numpy(), sm.video_id.map(ii).to_numpy()] = sm.r.to_numpy()
    ts = np.zeros((len(users), len(items)), np.int64)
    ts[sm.user_id.map(ui).to_numpy(), sm.video_id.map(ii).to_numpy()] = sm.timestamp.fillna(0).astype(np.int64)
    rng = np.random.default_rng(seed)
    rows = []
    for a, u in enumerate(users):
        known = np.flatnonzero(truth[a] > 0)
        n_u = int(np.clip(np.rint(rng.lognormal(np.log(120), 0.6)), 20, 400))
        p = truth[a, known].astype(float) ** 2
        pick = rng.choice(known, size=min(n_u, len(known)), replace=False, p=p / p.sum())
        rows.append(pd.DataFrame({"user": u, "item": items[pick], "r": truth[a, pick], "ts": ts[a, pick]}))
    df = pd.concat(rows, ignore_index=True)
    cat = pd.read_csv(os.path.join(d, "item_categories.csv"))
    genres = {int(v): [f"c{x}" for x in json.loads(f)] or ["UNKNOWN"] for v, f in zip(cat.video_id, cat.feat)}
    prov = {}
    fpath = os.path.join(d, "item_daily_features.csv")
    if os.path.exists(fpath):
        f = pd.read_csv(fpath, usecols=["video_id", "author_id"]).dropna()
        prov = f.groupby("video_id").author_id.agg(lambda s: str(int(s.mode().iloc[0]))).to_dict()
    else:
        log.warning("KuaiRec item_daily_features.csv missing -> provider UNKNOWN")
    meta = pd.DataFrame({"genres": [genres.get(int(i), ["UNKNOWN"]) for i in items],
                         "provider": [prov.get(int(i), "UNKNOWN") for i in items]}, index=items)
    return Raw(df, meta, K=K, truth=truth, truth_users=users, truth_items=items)


# ----------------------------------------------------------------------------- Yahoo! R3 / Coat (MNAR train, MAR test)
def yahoo_r3(data_dir: str) -> Raw:
    d = os.path.join(data_dir, "raw", "yahoo_r3")
    def read(f):  # comma-separated copy used for the paper; the Webscope originals are tab-separated
        df = pd.read_csv(os.path.join(d, f), names=["user", "item", "r"])
        return pd.read_csv(os.path.join(d, f), names=["user", "item", "r"], sep="\t") if df.r.isna().all() else df
    tr = read("user.txt")
    te = read("random.txt")
    keep = np.sort(te.user.unique())                 # the 5,400 users with randomly sampled test ratings
    tr = tr[tr.user.isin(keep)].copy()
    tr["ts"] = 0
    items = np.union1d(tr.item.unique(), te.item.unique())
    meta = pd.DataFrame({"genres": [["UNKNOWN"]] * len(items), "provider": "UNKNOWN"}, index=items)
    return Raw(tr, meta, K=5, test=te[te.user.isin(keep)], rel_min=4)


def coat(data_dir: str) -> Raw:
    d = os.path.join(data_dir, "raw", "coat")
    for root, _, files in os.walk(d):
        if "train.ascii" in files:
            d = root
            break
    tr = np.loadtxt(os.path.join(d, "train.ascii"), dtype=int)
    te = np.loadtxt(os.path.join(d, "test.ascii"), dtype=int)

    def frame(m):
        u, i = np.nonzero(m)
        return pd.DataFrame({"user": u, "item": i, "r": m[u, i]})
    trf, tef = frame(tr), frame(te)
    trf["ts"] = 0
    n = tr.shape[1]
    feat_path = None
    for root, _, files in os.walk(os.path.join(data_dir, "raw", "coat")):
        if "item_features.ascii" in files:
            feat_path = os.path.join(root, "item_features.ascii")
    genres = [["UNKNOWN"]] * n
    if feat_path:
        F = np.loadtxt(feat_path, dtype=int)     # one-hot: gender(2) jacket type(16) color(13) front page(2)
        genres = [[f"type{np.argmax(F[i, 2:18])}"] for i in range(n)]
    meta = pd.DataFrame({"genres": genres, "provider": "UNKNOWN"}, index=np.arange(n))
    return Raw(trf, meta, K=5, test=tef, rel_min=4)


# ----------------------------------------------------------------------------- Book-Crossing / Amazon
def bookcrossing(data_dir: str) -> Raw:
    d = os.path.join(data_dir, "raw", "bookcrossing")
    df = pd.read_csv(os.path.join(d, "ratings.csv"), dtype={"user": str, "isbn": str})
    df = df.rename(columns={"isbn": "item", "rating": "r"})
    df["r"] = df["r"].astype(int)                  # 1..10 explicit, 0 = implicit interaction (no rating)
    df["ts"] = 0
    df = _core(df, min_user=15, min_item=10, rated_user=12)
    df = _cap_items(df)
    df = _core(df, min_user=15, min_item=3, rated_user=12)
    books = pd.read_csv(os.path.join(d, "books.csv"), dtype=str)
    key = [c for c in books.columns if c.lower() in ("isbn", "item")][0]
    pub = [c for c in books.columns if "publisher" in c.lower()]
    books = books.drop_duplicates(key).set_index(key)
    ids = np.sort(df.item.unique())
    provider = books.reindex(ids)[pub[0]].fillna("UNKNOWN").astype(str) if pub else pd.Series("UNKNOWN", ids)
    meta = pd.DataFrame({"genres": [["UNKNOWN"]] * len(ids), "provider": provider.to_numpy()}, index=ids)
    return Raw(df[["user", "item", "r", "ts"]].reset_index(drop=True), meta, K=10)


def amazon_vg(data_dir: str) -> Raw:
    d = os.path.join(data_dir, "raw", "amazon_vg")
    df = pd.read_csv(os.path.join(d, "Video_Games.csv"))
    df = df.rename(columns={"user_id": "user", "parent_asin": "item", "rating": "r", "timestamp": "ts"})
    df["r"] = np.clip(np.rint(df["r"]), 1, 5).astype(int)
    df = df.drop_duplicates(["user", "item"])
    df = _core(df, min_user=15, min_item=10)
    df = _cap_items(df)
    df = _core(df, min_user=15, min_item=3)
    ids = set(df.item.unique())
    store, cats = {}, {}
    for m in _jsonl(os.path.join(d, "meta_Video_Games.jsonl")):
        a = m.get("parent_asin")
        if a in ids:
            store[a] = m.get("store") or "UNKNOWN"
            c = m.get("categories") or []
            cats[a] = [c[1]] if len(c) > 1 else ["UNKNOWN"]       # platform level (PC, PlayStation 4, ...)
    order = np.sort(list(ids))
    meta = pd.DataFrame({"genres": [cats.get(a, ["UNKNOWN"]) for a in order],
                         "provider": [store.get(a, "UNKNOWN") for a in order]}, index=order)
    return Raw(df[["user", "item", "r", "ts"]].reset_index(drop=True), meta, K=5)


# ----------------------------------------------------------------------------- your own data (release 1.0)
_ALIASES = {"user": ("user", "user_id", "userId", "uid"), "item": ("item", "item_id", "itemId", "movieId", "iid"),
            "r": ("rating", "r", "score", "value"), "ts": ("timestamp", "ts", "time", "date")}


def _pick(df: pd.DataFrame, key: str, required: bool = True):
    for c in _ALIASES[key]:
        if c in df.columns:
            return c
    if required:
        raise ValueError(f"column for '{key}' not found; expected one of {_ALIASES[key]}, got {list(df.columns)}")
    return None


def frames_to_raw(ratings: pd.DataFrame, items: pd.DataFrame | None = None, test: pd.DataFrame | None = None,
                  K: int | None = None, rel_min: int = 1, genre_sep: str = "|") -> Raw:
    """Common format from user-supplied frames.

    ratings  columns user, item, rating[, timestamp]; a missing or zero rating marks an item the user consumed but
             did not rate (the set M_u of the paper). Ratings are mapped to integers 1..K by rounding up.
    items    optional columns item[, genres][, provider]; genres separated by `genre_sep` (category caps (Cat));
             provider = one label per item (provider exposure (Exp)). Missing -> UNKNOWN.
    test     optional fixed test set (user, item, rating), e.g. ratings on randomly assigned items.
    K        rating scale; default: the largest rating in `ratings`."""
    df = pd.DataFrame({"user": ratings[_pick(ratings, "user")].to_numpy(),
                       "item": ratings[_pick(ratings, "item")].to_numpy()})
    rc = _pick(ratings, "r", required=False)
    r = pd.to_numeric(ratings[rc], errors="coerce").to_numpy(dtype=float) if rc else np.zeros(len(df))
    r = np.where(np.isnan(r), 0.0, r)
    if K is None:
        K = int(np.ceil(r.max())) if (r > 0).any() else 5
    df["r"] = np.where(r > 0, np.clip(np.ceil(r), 1, K), 0).astype(int)
    tc = _pick(ratings, "ts", required=False)
    ts = pd.to_numeric(ratings[tc], errors="coerce") if tc else None
    if tc and ts.isna().all():
        ts = pd.to_datetime(ratings[tc], errors="coerce", utc=True).astype("int64") // 10**9
    df["ts"] = ts.fillna(0).astype("int64").to_numpy() if ts is not None else 0
    df = df.drop_duplicates(["user", "item"], keep="last")
    ids = np.sort(df.item.unique())
    if test is not None:
        test = pd.DataFrame({"user": test[_pick(test, "user")].to_numpy(), "item": test[_pick(test, "item")].to_numpy(),
                             "r": np.clip(np.ceil(pd.to_numeric(test[_pick(test, "r")]).to_numpy()), 1, K).astype(int)})
        ids = np.union1d(ids, test.item.unique())
    genres = {i: ["UNKNOWN"] for i in ids}
    prov = {i: "UNKNOWN" for i in ids}
    if items is not None:
        ic = _pick(items, "item")
        if "genres" in items.columns:
            for i, g in zip(items[ic], items["genres"]):
                if isinstance(g, str) and g.strip():
                    genres[i] = [x.strip() for x in g.split(genre_sep) if x.strip()] or ["UNKNOWN"]
        if "provider" in items.columns:
            for i, p in zip(items[ic], items["provider"]):
                if pd.notna(p) and str(p).strip():
                    prov[i] = str(p)
    meta = pd.DataFrame({"genres": [genres[i] for i in ids], "provider": [prov[i] for i in ids]}, index=ids)
    return Raw(df[["user", "item", "r", "ts"]].reset_index(drop=True), meta, K=int(K), test=test, rel_min=rel_min)


def custom(spec: str) -> Raw:
    """`csv:<path>`: <path> is a ratings CSV, or a directory with ratings.csv and optional items.csv / test.csv
    (formats in `frames_to_raw`; docs/datasets.md). Tab-separated files (.tsv) are accepted too."""
    path = spec.split(":", 1)[1]

    def read(p):
        return pd.read_csv(p, sep="\t" if p.endswith(".tsv") else ",")
    if os.path.isdir(path):
        find = {k: next((os.path.join(path, k + e) for e in (".csv", ".tsv") if os.path.exists(os.path.join(path, k + e))),
                        None) for k in ("ratings", "items", "test")}
        if find["ratings"] is None:
            raise FileNotFoundError(f"{path}: no ratings.csv")
        return frames_to_raw(read(find["ratings"]), read(find["items"]) if find["items"] else None,
                             read(find["test"]) if find["test"] else None)
    return frames_to_raw(read(path))


def load(name: str, data_dir: str, seed: int) -> Raw:
    if name.startswith("csv:"):
        return custom(name)
    if name == "goodreads-comics":
        return goodreads_comics(data_dir)
    if name == "kuairec":
        return kuairec(data_dir, seed)
    if name == "yahoo-r3":
        return yahoo_r3(data_dir)
    if name == "coat":
        return coat(data_dir)
    if name == "bookcrossing":
        return bookcrossing(data_dir)
    if name == "amazon-vg":
        return amazon_vg(data_dir)
    raise ValueError(f"unknown dataset {name}")
