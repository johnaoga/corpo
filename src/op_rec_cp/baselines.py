"""F6 -- non-CP baselines (Section 10.1). B5 (two-stage pipeline) lives in run.py since it
reuses the CP builder with binary selection variables only."""
from __future__ import annotations

import heapq

import numpy as np

from .cp_model import exposure_bounds
from .scoring import ScoredUser


def topn(su: ScoredUser, N: int) -> list[int]:
    """B1 (CF) / B2 (MF): sort C_u by R_fixed, take top-N."""
    order = np.lexsort((su.candidates, -su.fixed))
    return [int(su.candidates[k]) for k in order[:N]]


def mmr(su: ScoredUser, op, N: int, lam: float) -> list[int]:
    """B3: MMR greedy diversity re-ranking over C_u with operator-embedding cosine similarity."""
    f = su.fixed
    rel = (f - f.min()) / (f.max() - f.min()) if f.max() > f.min() else np.ones_like(f)
    S = op.embedding_cosine(su.candidates)
    chosen: list[int] = []
    maxsim = np.full(len(f), -np.inf)
    avail = np.ones(len(f), bool)
    for _ in range(min(N, len(f))):
        div = np.where(np.isfinite(maxsim), maxsim, 0.0)
        val = lam * rel - (1 - lam) * div
        val[~avail] = -np.inf
        p = int(np.argmax(val))
        chosen.append(p)
        avail[p] = False
        maxsim = np.maximum(maxsim, S[p])
    return [int(su.candidates[p]) for p in chosen]


def fair_greedy(sus: list[ScoredUser], provider_of: np.ndarray, shares: np.ndarray, cfg,
                seed: int = 0) -> dict[int, list[int]]:
    """B4: CPFair-style provider-exposure re-ranking (proxy, see README / spec open question 1).

    Phase 1: users in random order take their best candidates, skipping providers already at
             their global upper bound U_p.
    Phase 2: for providers below L_p, apply the globally cheapest swaps (score loss) that replace
             a slate item of a provider above its lower bound by a candidate of the deficit provider.
    """
    N = cfg.N
    slots = sum(min(N, len(su.candidates)) for su in sus)
    L, U = exposure_bounds(shares, slots, cfg)
    count = np.zeros(len(shares), int)
    rng = np.random.default_rng(seed)
    slates: dict[int, list[int]] = {}
    score_of: dict[int, dict[int, float]] = {}
    for k in rng.permutation(len(sus)):
        su = sus[k]
        order = np.lexsort((su.candidates, -su.fixed))
        chosen, skipped = [], []
        for p in order:
            i = int(su.candidates[p])
            if len(chosen) == min(N, len(su.candidates)):
                break
            if count[provider_of[i]] >= U[provider_of[i]]:
                skipped.append(i)
                continue
            chosen.append(i)
            count[provider_of[i]] += 1
        for i in skipped:                      # cannot fill without violating U: fill anyway
            if len(chosen) == min(N, len(su.candidates)):
                break
            chosen.append(i)
            count[provider_of[i]] += 1
        slates[su.user_id] = chosen
        score_of[su.user_id] = dict(zip(su.candidates.tolist(), su.fixed.tolist()))

    # Phase 2 -- lower bounds
    by_user = {su.user_id: su for su in sus}
    for prov in np.flatnonzero(count < L):
        need = int(L[prov] - count[prov])
        heap = []
        for uid, sl in slates.items():
            sc = score_of[uid]
            cand = [i for i in by_user[uid].candidates.tolist()
                    if provider_of[i] == prov and i not in sl]
            if not cand:
                continue
            best_in = max(cand, key=lambda i: sc[i])
            removable = [i for i in sl if count[provider_of[i]] > L[provider_of[i]] and provider_of[i] != prov]
            if not removable:
                continue
            worst = min(removable, key=lambda i: sc[i])
            heapq.heappush(heap, (sc[worst] - sc[best_in], uid, worst, best_in))
        while need > 0 and heap:
            _, uid, out_i, in_i = heapq.heappop(heap)
            if count[provider_of[out_i]] <= L[provider_of[out_i]] or out_i not in slates[uid]:
                continue
            sl = slates[uid]
            sl[sl.index(out_i)] = in_i
            count[provider_of[out_i]] -= 1
            count[prov] += 1
            need -= 1
    # keep slates ordered by score
    for uid, sl in slates.items():
        sl.sort(key=lambda i: -score_of[uid][i])
    return slates


def fair_star(su: ScoredUser, protected: np.ndarray, N: int, p: float, alpha: float) -> list[int]:
    """B6: FA*IR (Zehlike et al., CIKM 2017) ranked group fairness for one binary protected group
    (long-tail items): position k takes the best protected candidate while the top-k holds fewer than
    m(k) protected items (adjusted binomial table), otherwise the best remaining candidate."""
    from .rules import fair_min
    k = min(N, len(su.candidates))
    m = fair_min(k, p, alpha)
    order = np.lexsort((su.candidates, -su.fixed))
    prot = [int(su.candidates[o]) for o in order if protected[su.candidates[o]]]
    other = [int(su.candidates[o]) for o in order if not protected[su.candidates[o]]]
    score = dict(zip(su.candidates.tolist(), su.fixed.tolist()))
    out, n_prot = [], 0
    for pos in range(k):
        if n_prot < m[pos] and prot:
            out.append(prot.pop(0))
            n_prot += 1
        else:
            cand = [c for c in (prot[:1] + other[:1])]
            best = max(cand, key=lambda i: score[i])
            (prot if best in prot[:1] else other).pop(0)
            n_prot += int(protected[best])
            out.append(best)
    return out
