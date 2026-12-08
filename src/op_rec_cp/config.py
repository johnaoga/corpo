"""Experiment configuration and ablation sweep expansion."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import itertools
import json
import os
import re
from dataclasses import dataclass, field, fields
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    # --- data -------------------------------------------------------------
    dataset: str = "ml-1m"              # ml-1m | ml-10m | goodreads-comics | kuairec | yahoo-r3 | coat | bookcrossing | amazon-vg
    data_dir: str = "data"
    test_frac: float = 0.2              # per-user random hold-out (F1)
    hide_rating_frac: float = 0.2       # consumed-but-unrated share of train (see README)
    max_users: int | None = None        # None = all users
    user_sample: str = "first"          # "first" | "stratified" (by #ratings)
    seed: int = 42

    # --- method -----------------------------------------------------------
    method: str = "cp"                  # "cp" | "mip" | "b1_topn" | "b3_mmr" | "b4_fair" | "b5_pipeline"
    mip_solver: str = "SCIP"            # method=mip: pywraplp backend ("SCIP" | "HIGHS")
    operator: str = "cf"                # "cf" | "mf" | "ease" (fixed-score conditions only)
    N: int = 10
    M: int = 50
    K: int = 5
    k_latent: int = 50
    k_nn: int = 20
    cf_norm: str = "column"             # "column" (sum_j W_ji = 1, spec) | "global" (W / max column sum)
    SCALE: int = 1000                   # Lambda (Remark 7.1)
    mf_link_scale: int = 1000           # integer scale of L-Lat / L-MF coefficients
    ease_lambda: float = 1000.0         # EASE L2 penalty (Steck 2019); 1000 = value used in the v2 tables
    ease_input: str = "binary"          # EASE Gram matrix from "binary" consumption or "ratings"

    # --- ablation axes (F7) -------------------------------------------------
    rate_vars: bool = True
    optimality: bool = True
    expl_rating_coupling: bool = True
    ub_candidate_set: bool = True
    rate_domain: str = "full"           # "full" [1,K] | "user_range" [min,max] of r_u. | "imputer_pm1" tau_hat +- 1
    opt_dominance_cuts: bool = False    # post x_a => x_b when Score_b > Score_a for every completion (pairwise test)
    # ---- v3 (review 2026-11-30) ------------------------------------------------
    rate_scope: str = "hidden"          # Rate vars for "hidden" = H_u minus Omega_u only (never-consumed = 0) | "all" unobserved (v2)
    rate_anchor: str = "imputer"        # anchor r~ of a hidden rating: "imputer" (raw MF prediction) | "user_mean"
    rate_delta: float = -1.0            # rate_domain="anchor": [r~ - delta, r~ + delta] cap [1,K]; < 0 = free [1,K]
    rate_budget: int = -1               # >= 0: at most Gamma ratings leave their (rounded) anchor (Bertsimas-Sim)
    rate_anchor_shift: float = 0.0      # R1: added to every anchor r~ (biased imputer); truth/fixed scores unchanged
    rate_anchor_noise: float = 0.0      # R1: std of Gaussian noise added to r~ (seeded by seed and user)
    rate_unconsumed_k: int = 20         # R2: rate_scope="hidden+unconsumed" adds k never-consumed items with a known
                                        #     truth (KuaiRec) per user; they leave the candidate pool (no self-term)
    cand_mix: float = 0.0               # ub_candidate_set: share of M filled by fixed score, rest by optimistic score
    opt_sort_rules: bool = False        # Sort bounds-consistency counting rules (theta bounds + interval fixing)
    opt_pairwise: bool = False          # pairwise-margin rule: reified x_i & ~x_j => Score_i - Score_j >= 0 over Rate + counting
    semantics: str = "possible"         # "possible" (Opt) | "necessary" top-N | "robust" max-min relevance
    plaus_lambda: float = 0.0           # objective - lambda * sum |Rate - r~| (score units per rating unit)
    opt_floor: float = 1.0              # < 1: quality floor (Biega) sum_S Score >= floor * top-N sum, replaces Opt-X
    protected: str = "none"             # "none" | "longtail": FA*IR minimum of protected (non-head) items in the slate
    fair_p: float = 0.5                 # FA*IR target proportion p
    fair_alpha: float = 0.1             # FA*IR significance (adjusted for the N prefix tests)
    longtail_frac: float = 0.2          # head = top 20% items by training popularity
    cat_rule: str = "fixed"             # "fixed" L=cat_lower | "fair": FA*IR binomial lower bound from u's genre shares
    exp_mode: str = "batch"             # provider exposure: "batch" (v2) | "sequential" (arrival order, cumulative)
    diagnose_mode: str = "mcs"          # "first" (v2) | "mcs": all minimal sets of families to relax (repairs)

    # --- constraint families ----------------------------------------------
    explanation: bool = True
    category: bool = True
    diversity: bool = True
    provider_exposure: bool = False

    eta: float = 0.3                    # W-link threshold on column-max-normalised weight
    eta_rate: float = 1.2               # W-Rate threshold: Wtilde_ji * Rate[u,j] >= eta_rate
    kappa: int = 1
    cat_lower: int = 0                  # L_uc
    cat_upper_frac: float = 0.5         # U_uc = ceil(frac * N)
    diversity_mode: str = "embedding"   # "embedding" | "genre" | "both"
    eta_sim: float = 0.8
    exp_low: float = 0.5                # L_p = floor(exp_low * share_p * slots)
    exp_high: float = 2.0               # U_p = ceil(exp_high * share_p * slots)
    exp_batch_size: int = 50            # users solved jointly when provider_exposure=True
    exp_cp_workers: int = 8             # CP-SAT workers for a joint (Exp) batch model

    # --- baselines ----------------------------------------------------------
    mmr_lambda: float = 0.5
    fair_lambda: float = 0.5

    # --- solver -------------------------------------------------------------
    time_limit_s: float = 30.0
    diag_time_limit_s: float = 5.0
    diagnose_infeasible: bool = True
    cp_workers: int = 1                 # CP-SAT search workers per model
    search_strategy: bool = True        # branch on x, then Rate (Lat/Score fixed by propagation)
    warm_start: bool = True             # LP-witness solution hint for rate-variable models
    sat_params: dict = field(default_factory=lambda: {"cp_model_presolve": False})  # extra CP-SAT params
    n_workers: int | None = None        # process pool size (None = cpu count)

    # --- bookkeeping -----------------------------------------------------------
    name: str = ""
    out_dir: str = "results"

    def __post_init__(self):
        if self.method not in ("cp", "mip", "b5_pipeline"):
            # non-CP baselines: fixed-score candidate set, no CP-only switches
            self.ub_candidate_set = False
            self.rate_vars = self.optimality = self.expl_rating_coupling = False
        elif self.method == "b5_pipeline":
            self.ub_candidate_set = False
            self.rate_vars = self.expl_rating_coupling = False
        if self.method != "mip":
            self.mip_solver = "SCIP"                # meaningless outside method=mip
        if self.operator == "ease" and self.method in ("cp", "mip") and self.rate_vars and self.rate_scope == "all":
            raise ValueError("operator=ease with rate_scope=all is not supported (dense W, ~3.5k Rate vars)")
        if not (self.rate_vars and self.optimality):
            self.opt_dominance_cuts = False         # the cuts only strengthen (Opt) over Rate variables
            self.opt_sort_rules = self.opt_pairwise = False
        if self.semantics != "possible":
            self.optimality = False                 # necessary / robust replace (Opt)
            self.opt_sort_rules = self.opt_pairwise = self.opt_dominance_cuts = False
        if not self.rate_vars:
            self.plaus_lambda = 0.0
            self.rate_budget = -1
        if not (self.rate_vars and ((self.rate_domain == "anchor" and self.rate_delta >= 0)
                                    or self.plaus_lambda > 0 or self.rate_budget >= 0)):
            self.rate_anchor_shift = self.rate_anchor_noise = 0.0   # the anchor is not used
        if self.rate_scope != "hidden+unconsumed":
            self.rate_unconsumed_k = 20

    @property
    def cat_upper(self) -> int:
        import math
        return int(math.ceil(self.cat_upper_frac * self.N))

    @property
    def coupling_effective(self) -> bool:
        return self.expl_rating_coupling and self.rate_vars and self.explanation

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def condition_id(self) -> str:
        """Short, stable, human readable id for a condition."""
        if self.method in ("cp", "mip"):
            m = "cp" if self.method == "cp" else f"mip{self.mip_solver.lower()}"
            tag = (f"{m}_{self.operator}_rv{int(self.rate_vars)}_opt{int(self.optimality)}"
                   f"_wr{int(self.expl_rating_coupling)}_ub{int(self.ub_candidate_set)}")
            if self.rate_domain != "full":
                tag += f"_rd{self.rate_domain}"
            if self.opt_dominance_cuts:
                tag += "_dc"
            if self.rate_vars and self.rate_scope != "hidden":
                tag += f"_rs{self.rate_scope}"
            if self.rate_domain == "anchor":
                tag += f"_A{self.rate_anchor[0]}{'free' if self.rate_delta < 0 else f'{self.rate_delta:g}'}"
            if self.rate_budget >= 0:
                tag += f"_G{self.rate_budget}"
            if self.rate_anchor_shift:
                tag += f"_sh{self.rate_anchor_shift:+g}"
            if self.rate_anchor_noise:
                tag += f"_nz{self.rate_anchor_noise:g}"
            if self.cand_mix > 0:
                tag += f"_mix{self.cand_mix:g}"
            if self.opt_sort_rules:
                tag += "_sr"
            if self.opt_pairwise:
                tag += "_pw"
            if self.semantics != "possible":
                tag += f"_{self.semantics[:3]}"
            if self.plaus_lambda > 0:
                tag += f"_pl{self.plaus_lambda:g}"
            if self.opt_floor < 1:
                tag += f"_fl{self.opt_floor:g}"
            if not self.warm_start and self.rate_vars:
                tag += "_nows"
        else:
            tag = f"{self.method}_{self.operator}"
            if self.method == "b5_pipeline":
                tag += f"_opt{int(self.optimality)}"
        if self.protected != "none":
            tag += f"_prot{self.fair_p:g}"
        if self.cat_rule != "fixed":
            tag += f"_cat{self.cat_rule}"
        if self.provider_exposure and self.exp_mode != "batch":
            tag += f"_exp{self.exp_mode[:3]}"
        if self.dataset != "ml-1m":
            tag = f"{dataset_tag(self.dataset)}_" + tag
        if self.seed != 42:
            tag += f"_s{self.seed}"
        # fields added after the first runs are hashed only when non-default, so earlier ids stay valid
        d = {k: v for k, v in self.to_dict().items() if not (k in _LATE_DEFAULTS and v == _LATE_DEFAULTS[k])}
        if not self.provider_exposure:
            d.pop("exp_cp_workers")                 # irrelevant without (Exp); added after the first runs
        # release 1.0: where data and results live (and the pool size) never changes a condition. They are
        # hashed at the values every published run used, so ids match the released results from any directory.
        d.update(_PATH_DEFAULTS)
        h = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:6]
        return f"{tag}_N{self.N}_M{self.M}_{h}"


_LATE_DEFAULTS = {"rate_domain": "full", "mip_solver": "SCIP", "ease_lambda": 1000.0, "ease_input": "binary",
                  "opt_dominance_cuts": False, "rate_scope": "hidden", "rate_anchor": "imputer", "rate_delta": -1.0,
                  "rate_budget": -1, "rate_anchor_shift": 0.0, "rate_anchor_noise": 0.0, "rate_unconsumed_k": 20, "cand_mix": 0.0, "opt_sort_rules": False, "opt_pairwise": False,
                  "semantics": "possible", "plaus_lambda": 0.0, "opt_floor": 1.0, "protected": "none",
                  "fair_p": 0.5, "fair_alpha": 0.1, "longtail_frac": 0.2, "cat_rule": "fixed", "exp_mode": "batch",
                  "diagnose_mode": "mcs"}
def dataset_tag(name: str) -> str:
    """Dataset part of a condition id. Built-in names are used as is; `csv:<path>` becomes `csv-<file or folder name>`
    (the full path still enters the hash), so ids never contain a path separator."""
    if name.startswith("csv:"):
        base = os.path.basename(os.path.normpath(name.split(":", 1)[1]))
        name = "csv-" + os.path.splitext(base)[0]
    return re.sub(r"[^A-Za-z0-9._+-]", "_", name)


_PATH_DEFAULTS = {"data_dir": "data", "out_dir": "results", "n_workers": None}
_FIELD_NAMES = {f.name for f in fields(ExperimentConfig)}


def make_config(d: dict[str, Any]) -> ExperimentConfig:
    unknown = set(d) - _FIELD_NAMES
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return ExperimentConfig(**d)


@dataclass
class SweepSpec:
    """YAML layout:

    name: full_ablation_ml1m
    base: {dataset: ml-1m, ...}          # ExperimentConfig overrides
    sweep: {rate_vars: [true,false], ...} # Cartesian product
    extra: [ {method: b1_topn, ...}, ...] # additional explicit conditions (merged onto base)
    """
    name: str
    base: dict[str, Any] = field(default_factory=dict)
    sweep: dict[str, list[Any]] = field(default_factory=dict)
    extra: list[dict[str, Any]] = field(default_factory=list)

    def expand(self) -> list[ExperimentConfig]:
        out: list[ExperimentConfig] = []
        keys = list(self.sweep)
        combos = itertools.product(*[self.sweep[k] for k in keys]) if keys else [()]
        for combo in combos:
            d = copy.deepcopy(self.base)
            d.update(dict(zip(keys, combo)))
            d.setdefault("name", self.name)
            out.append(make_config(d))
        for e in self.extra:
            d = copy.deepcopy(self.base)
            d.update(e)
            d.setdefault("name", self.name)
            out.append(make_config(d))
        # de-duplicate identical conditions while preserving order
        seen, uniq = set(), []
        for c in out:
            key = json.dumps(c.to_dict(), sort_keys=True)
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        return uniq


def load_sweep(path: str) -> SweepSpec:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return SweepSpec(name=raw.get("name", "experiment"), base=raw.get("base", {}) or {},
                     sweep=raw.get("sweep", {}) or {}, extra=raw.get("extra", []) or [])


def add_path_args(ap) -> None:
    """--data-dir / --results-dir for every command that reads a sweep (they never change condition ids)."""
    ap.add_argument("--data-dir", help="datasets root (default: data)")
    ap.add_argument("--results-dir", help="results root (default: results)")


def apply_paths(sweep: SweepSpec, args) -> SweepSpec:
    if getattr(args, "data_dir", None):
        sweep.base["data_dir"] = args.data_dir
    if getattr(args, "results_dir", None):
        sweep.base["out_dir"] = args.results_dir
    return sweep
