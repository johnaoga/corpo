"""High-level API: constrained top-N slates from your own rating data, under the semantics of the paper.

    import pandas as pd
    from op_rec_cp import Recommender

    ratings = pd.read_csv("ratings.csv")          # user, item, rating (empty / 0 = consumed but not rated)
    items = pd.read_csv("items.csv")              # item, genres ("a|b"), provider   (optional)
    rec = Recommender(operator="cf", semantics="point", N=10, M=50).fit(ratings, items)
    slates = rec.recommend(users=[1, 2, 3])       # one row per (user, rank)
    rec.info                                      # one row per user: status, solve time, repairs, ...

The per-user work is done by the same functions as the experiments (`run._cp_user`, `run._baseline_user`,
`run._b5_user`), so a slate computed here is the slate the experiment harness would compute for the same data
and configuration. Nothing is held out: every known rating is used to learn the operator and to score.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from . import run as _run
from .config import ExperimentConfig, make_config
from .cp_model import user_extras
from .data import Dataset, split_raw
from .datasets import Raw, frames_to_raw
from .operators import CFOperator, EASEOperator, Imputer, MFOperator

log = logging.getLogger("op_rec_cp")

# Paper semantics (Section 6, Table 5 / Table 7) -> configuration fields. `delta` is the half-width of the anchored
# rating domain [r~ - delta, r~ + delta] (None = free domain 1..K); `plaus_lambda` the penalty of `plausible`.
SEMANTICS: dict[str, dict] = {
    "reference": dict(method="cp", rate_vars=False, optimality=False),            # zero-filled pipeline + constraints
    "point": dict(method="cp", semantics="robust", rate_domain="anchor", rate_delta=0.5),   # one integer per domain
    "possible": dict(method="cp", optimality=True, rate_domain="anchor", rate_delta=-1.0),
    "necessary": dict(method="cp", semantics="necessary", optimality=False, rate_domain="anchor", rate_delta=-1.0),
    "robust": dict(method="cp", semantics="robust", optimality=False, rate_domain="anchor", rate_delta=-1.0),
    "plausible": dict(method="cp", optimality=True, plaus_lambda=1.0),
    # baselines (Table 7)
    "topn": dict(method="b1_topn"),                                                # B1: no slate constraints
    "mmr": dict(method="b3_mmr"),                                                  # B3
    "impute_all": dict(method="b5_pipeline", optimality=False),                    # B5: impute every missing rating
}


def semantics_config(semantics: str, delta: float | None = None, plaus_lambda: float | None = None) -> dict:
    """Configuration overrides for one of `SEMANTICS` (see docs/concepts.md)."""
    if semantics not in SEMANTICS:
        raise ValueError(f"unknown semantics {semantics!r}; choose from {sorted(SEMANTICS)}")
    d = dict(SEMANTICS[semantics])
    if delta is not None:
        if semantics in ("possible", "necessary", "robust"):
            d["rate_delta"] = float(delta)
        elif semantics != "point":
            raise ValueError(f"delta does not apply to {semantics!r}")
    if plaus_lambda is not None:
        if semantics != "plausible":
            raise ValueError("plaus_lambda applies to 'plausible' only")
        d["plaus_lambda"] = float(plaus_lambda)
    return d


class AnchorTable:
    """User-supplied anchors r~ (estimates of the unknown ratings) in place of the built-in SVD imputer.
    Unlisted (user, item) pairs get the user's mean rating."""

    def __init__(self, values: dict[tuple[int, int], float], K: int):
        self.K = K
        self.by_user: dict[int, dict[int, float]] = {}
        for (u, i), v in values.items():
            self.by_user.setdefault(int(u), {})[int(i)] = float(v)
        self.n_items = None

    def impute_user_raw(self, u, row_idx, row_val):
        mu = float(np.mean(row_val)) if len(row_val) else (self.K + 1) / 2
        out = np.full(self.n_items, mu)
        for i, v in self.by_user.get(int(u), {}).items():
            out[i] = v
        return np.clip(out, 1, self.K)

    def impute_user(self, u, row_idx, row_val):
        return np.clip(np.rint(self.impute_user_raw(u, row_idx, row_val)), 1, self.K)


def _fit_operator(cfg: ExperimentConfig, R_obs):
    if cfg.operator == "cf":
        return CFOperator.fit(R_obs, cfg.k_nn, cfg.K, cfg.cf_norm)
    if cfg.operator == "mf":
        return MFOperator.fit(R_obs, min(cfg.k_latent, min(R_obs.shape) - 1), cfg.K, seed=cfg.seed)
    if cfg.operator == "ease":
        return EASEOperator.fit(R_obs, cfg.ease_lambda, cfg.K, binary=cfg.ease_input == "binary")
    raise ValueError(f"unknown operator {cfg.operator!r} (cf | mf | ease)")


class Recommender:
    """Constrained top-N selection under unknown ratings of consumed items.

    operator   "cf" (item-kNN), "mf" (PureSVD, W = V V^T) or "ease"
    semantics  "point" | "possible" | "necessary" | "robust" | "plausible" | "reference" (zero-filled pipeline)
               | baselines "topn" (B1), "mmr" (B3), "impute_all" (B5)
    delta      half-width of the anchored domains for possible / necessary / robust (None = free 1..K)
    plaus_lambda  penalty of plausible (fixed-score units per star of deviation)
    N, M       slate size and number of candidates per user
    **overrides  any field of `ExperimentConfig` (docs/configuration.md), e.g. category=False, eta=0.3,
                 cat_upper_frac=0.5, diversity=False, provider_exposure=True, time_limit_s=10, k_nn=20, ...
    """

    def __init__(self, operator: str = "cf", semantics: str = "point", *, delta: float | None = None,
                 plaus_lambda: float | None = None, N: int = 10, M: int = 50, **overrides):
        self.params = dict(operator=operator, N=N, M=M)
        self.params.update(semantics_config(semantics, delta, plaus_lambda))
        self.params.update(overrides)
        self.semantics = semantics
        self.cfg: ExperimentConfig | None = None
        self.ds: Dataset | None = None
        self.info: pd.DataFrame | None = None
        self._ctx: dict | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, ratings, items: pd.DataFrame | None = None, *, anchors=None, K: int | None = None,
            test: pd.DataFrame | None = None) -> "Recommender":
        """ratings: DataFrame (user, item, rating[, timestamp]; rating empty or 0 = consumed but not rated), a path to
        such a CSV, a `datasets.Raw` or a `data.Dataset`. items: optional (item, genres, provider).
        anchors: optional estimates of the unknown ratings, DataFrame (user, item, anchor) or {(user, item): value}
        with original ids; default: the SVD imputer of the paper (Section 8.3)."""
        if isinstance(ratings, (str, os.PathLike)):
            ratings = pd.read_csv(ratings, sep="\t" if str(ratings).endswith(".tsv") else ",")
        if isinstance(ratings, Dataset):
            ds = ratings
        else:
            raw = ratings if isinstance(ratings, Raw) else frames_to_raw(ratings, items, test, K=K)
            ds = split_raw(self.params.get("dataset", "custom"), raw, seed=self.params.get("seed", 42), holdout=False)
        p = dict(self.params)
        p.setdefault("dataset", ds.name)
        p["K"] = int(K or ds.K)
        cfg = make_config(p)
        op = _fit_operator(cfg, ds.R_obs)
        imputer = None
        if anchors is not None:
            imputer = AnchorTable(self._anchor_dict(anchors, ds), cfg.K)
            imputer.n_items = ds.n_items
        elif _run.needs_imputer(cfg):
            imputer = Imputer.fit(ds.R_obs, cfg.k_latent, cfg.K, seed=cfg.seed)
        shares = np.bincount(ds.provider_of, minlength=len(ds.provider_names)) / ds.n_items
        head = np.argsort(-ds.item_pop, kind="stable")[:int(round(cfg.longtail_frac * ds.n_items))]
        protected = np.ones(ds.n_items, bool)
        protected[head] = False
        self.cfg, self.ds = cfg, ds
        self._ctx = dict(cfg=cfg, ds=ds, op=op, eval_op=None, imputer=imputer, shares=shares, protected=protected)
        return self

    @staticmethod
    def _anchor_dict(anchors, ds: Dataset) -> dict:
        uix = {u: k for k, u in enumerate(ds.user_ids.tolist())}
        iix = {i: k for k, i in enumerate((ds.item_ids if ds.item_ids is not None else np.arange(ds.n_items)).tolist())}
        if isinstance(anchors, pd.DataFrame):
            col = "anchor" if "anchor" in anchors.columns else anchors.columns[2]
            anchors = {(u, i): v for u, i, v in zip(anchors.iloc[:, 0], anchors.iloc[:, 1], anchors[col])}
        return {(uix[u], iix[i]): v for (u, i), v in anchors.items() if u in uix and i in iix}

    # ------------------------------------------------------------------ recommend
    @property
    def operator(self):
        return self._ctx["op"] if self._ctx else None

    def user_index(self, user) -> int:
        hits = np.flatnonzero(self.ds.user_ids == user)
        if not len(hits):
            raise KeyError(f"unknown user {user!r}")
        return int(hits[0])

    def item_id(self, k: int):
        return self.ds.item_ids[k] if self.ds.item_ids is not None else k

    def recommend(self, users=None, n_workers: int = 1) -> pd.DataFrame:
        """Slates for `users` (original ids; default: every user). Returns one row per recommended item:
        user, rank, item, score (zero-filled score R_fix), explained_by (strongest supporting consumed item with
        W~ >= eta, if (Expl) is on). Per-user status (OPTIMAL / FEASIBLE / INFEASIBLE / TIMEOUT), solve time,
        minimal repairs of infeasible users and the solver's completion are in `self.info`."""
        if self._ctx is None:
            raise RuntimeError("call fit() first")
        cfg = self.cfg
        idx = list(range(self.ds.n_users)) if users is None else [self.user_index(u) for u in users]
        _run._CTX = self._ctx
        if cfg.method == "cp" and cfg.provider_exposure:
            if cfg.exp_mode == "sequential":
                rows = _run._cp_sequential(idx)
            else:
                B = cfg.exp_batch_size
                rows = [r for a in range(0, len(idx), B) for r in _run._cp_batch(idx[a:a + B])]
        else:
            fn = {"cp": _run._cp_user, "b1_topn": _run._baseline_user, "b3_mmr": _run._baseline_user,
                  "b6_fairstar": _run._baseline_user, "b5_pipeline": _run._b5_user}.get(cfg.method)
            if fn is None:
                raise ValueError(f"method {cfg.method!r} is not available through the API")
            rows = _run._pool_map(fn, idx, n_workers, 4, "recommend")
        rows.sort(key=lambda r: r["user_id"])
        out, info = [], []
        for r in rows:
            u = r["user_id"]
            slate = [int(i) for i in str(r.get("slate") or "").split()]
            fixed = self.operator.fixed_scores_user(self.ds.omega(u), self.ds.omega_ratings(u))
            expl = self._explanations(u, slate, r) if cfg.explanation and slate else {}
            for rank, i in enumerate(sorted(slate, key=lambda i: (-fixed[i], i)), 1):
                out.append(dict(user=self.ds.user_ids[u], rank=rank, item=self.item_id(i), score=float(fixed[i]),
                                explained_by=expl.get(i)))
            info.append(dict(user=self.ds.user_ids[u], status=r.get("status"), n_items=len(slate),
                             solve_time_ms=r.get("solve_time_ms"), n_rate_vars=r.get("n_active_rate_vars"),
                             infeasible_cause=r.get("infeasible_constraint"), repairs=r.get("repairs"),
                             completion=self._completion(r.get("rates"))))
        self.info = pd.DataFrame(info)
        return pd.DataFrame(out, columns=["user", "rank", "item", "score", "explained_by"])

    def _completion(self, rates):
        if not isinstance(rates, str) or not rates:
            return None
        return " ".join(f"{self.item_id(int(j))}:{v}" for j, v in (t.split(":") for t in rates.split()))

    def _explanations(self, u: int, slate: list[int], row: dict) -> dict:
        """Strongest support (largest W~ >= eta) of each pick; an unrated item counts only if its rating in the
        solver's completion (or its anchor) passes the W-Rate threshold."""
        cfg = self.cfg
        su = _run._score(u, build_int=False)
        ex = user_extras(su, cfg, self.operator, self.ds, self._ctx["protected"])
        rates = {int(j): int(v) for j, v in (t.split(":") for t in str(row.get("rates") or "").split() if ":" in t)}
        pos = {int(i): p for p, i in enumerate(su.candidates.tolist())}
        out = {}
        for i in slate:
            best = None
            for j, wt, hidden in ex.supports[pos[i]] if i in pos and pos[i] < len(ex.supports) else []:
                if hidden and cfg.coupling_effective:
                    r = rates.get(j, su.anchor[j] if su.anchor is not None else cfg.K)
                    if wt * r < cfg.eta_rate:
                        continue
                if best is None or wt > best[1]:
                    best = (j, wt)
            out[i] = self.item_id(best[0]) if best else None
        return out


def recommend(ratings, items=None, *, users=None, operator="cf", semantics="point", **kw) -> pd.DataFrame:
    """One-call form of `Recommender(operator, semantics, **kw).fit(ratings, items).recommend(users)`."""
    return Recommender(operator, semantics, **kw).fit(ratings, items).recommend(users)
