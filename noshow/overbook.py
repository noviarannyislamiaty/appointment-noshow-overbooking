"""Overbooking optimizer based on the Poisson-binomial distribution of arrivals.

Utility of a session with capacity C when N patients arrive:
    U(N) = revenue * min(N, C + max_overtime)
         - overtime_cost * min((N - C)+, max_overtime)
         - idle_cost * (C - N)+
         - turnaway_cost * (N - C - max_overtime)+
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class Costs:
    revenue: float = 100.0        # value of serving one patient
    overtime_cost: float = 120.0  # staff overtime cost per patient seen beyond capacity
    idle_cost: float = 40.0       # fixed-cost waste per empty slot
    max_overtime: int = 3         # patients that can be absorbed in overtime
    turnaway_cost: float = 150.0  # goodwill cost per patient who must be rebooked

    def __post_init__(self):
        for k, v in asdict(self).items():
            if v < 0:
                raise ValueError(f"{k} must be non-negative")


def poisson_binomial_pmf(show_probs) -> np.ndarray:
    """Exact PMF of the number of arrivals; pmf[k] = P(N = k). O(n^2) DP."""
    p = np.asarray(show_probs, dtype=float).ravel()
    if np.any((p < 0) | (p > 1)) or np.any(np.isnan(p)):
        raise ValueError("probabilities must be within [0, 1]")
    pmf = np.zeros(len(p) + 1)
    pmf[0] = 1.0
    for i, q in enumerate(p):
        pmf[1:i + 2] = pmf[1:i + 2] * (1 - q) + pmf[0:i + 1] * q
        pmf[0] *= (1 - q)
    return pmf


def session_utility(arrivals, capacity: int, costs: Costs) -> np.ndarray:
    n = np.asarray(arrivals, dtype=float)
    over = np.maximum(n - capacity, 0)
    ot = np.minimum(over, costs.max_overtime)
    turned = over - ot
    idle = np.maximum(capacity - n, 0)
    served = np.minimum(n, capacity + costs.max_overtime)
    return costs.revenue * served - costs.overtime_cost * ot - costs.idle_cost * idle - costs.turnaway_cost * turned


def expected_outcomes(show_probs, capacity: int, costs: Costs) -> dict:
    pmf = poisson_binomial_pmf(show_probs)
    k = np.arange(len(pmf))
    over = np.maximum(k - capacity, 0)
    return {
        "expected_arrivals": float(pmf @ k),
        "expected_utility": float(pmf @ session_utility(k, capacity, costs)),
        "expected_overtime": float(pmf @ np.minimum(over, costs.max_overtime)),
        "expected_idle": float(pmf @ np.maximum(capacity - k, 0)),
        "p_overtime": float(pmf[k > capacity].sum()),
        "expected_turnaway": float(pmf @ np.maximum(over - costs.max_overtime, 0)),
    }


def optimize_overbooking(booked_noshow_probs, candidate_noshow_probs, capacity: int,
                         costs: Costs = Costs(), max_extra: int | None = None) -> dict:
    """Choose k extra bookings (from candidates, most-likely-to-show first) maximizing E[U].

    Returns the best k, the order of candidates used and the full utility table.
    """
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    booked = 1 - np.asarray(booked_noshow_probs, dtype=float)
    cand = np.asarray(candidate_noshow_probs, dtype=float)
    order = np.argsort(cand, kind="stable")
    cand_show = 1 - cand[order]
    limit = len(cand) if max_extra is None else min(max_extra, len(cand))
    table = []
    for k in range(limit + 1):
        res = expected_outcomes(np.concatenate([booked, cand_show[:k]]), capacity, costs)
        res["extra"] = k
        table.append(res)
    best = max(table, key=lambda r: (round(r["expected_utility"], 9), -r["extra"]))
    return {"best_extra": best["extra"], "candidate_order": order[:best["extra"]].tolist(),
            "best": best, "table": table}


def simulate_arrivals(show_probs, n_sims: int, rng: np.random.Generator) -> np.ndarray:
    p = np.asarray(show_probs, dtype=float)
    return (rng.random((n_sims, len(p))) < p).sum(axis=1)
