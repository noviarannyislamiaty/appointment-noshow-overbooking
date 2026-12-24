"""Policy evaluation on held-out sessions using the synthetic oracle probabilities.

Because the data are synthetic, each appointment's true no-show probability is
known, so policies can be scored by exact expected outcomes (Poisson-binomial)
as well as by the single realized outcome stored in the dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .overbook import Costs, expected_outcomes, optimize_overbooking, session_utility


def choose_extras(policy: str, booked: pd.DataFrame, cands: pd.DataFrame, capacity: int,
                  costs: Costs, flat_extra: int = 2) -> list[int]:
    """Return positional indices into ``cands`` of the extra bookings for a policy."""
    if policy == "no_overbooking":
        return []
    if policy == "flat_rule":
        return list(range(min(flat_extra, len(cands))))
    if policy == "model_optimizer":
        r = optimize_overbooking(booked["p_pred"], cands["p_pred"], capacity, costs)
        return r["candidate_order"]
    if policy == "oracle_optimizer":
        r = optimize_overbooking(booked["true_p_noshow"], cands["true_p_noshow"], capacity, costs)
        return r["candidate_order"]
    raise ValueError(f"unknown policy {policy}")


def evaluate_overbooking(appts: pd.DataFrame, waitlist: pd.DataFrame, costs: Costs,
                         policies=("no_overbooking", "flat_rule", "model_optimizer", "oracle_optimizer"),
                         capacity: int = 12, flat_extra: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score policies per session. Both frames need p_pred, true_p_noshow and no_show."""
    rows = []
    wl_groups = {k: g.sort_values("candidate_rank") for k, g in waitlist.groupby("session_id")}
    for sid, booked in appts.groupby("session_id"):
        cands = wl_groups.get(sid, waitlist.iloc[0:0])
        for pol in policies:
            idx = choose_extras(pol, booked, cands, capacity, costs, flat_extra)
            chosen = cands.iloc[idx]
            true_show = np.concatenate([1 - booked["true_p_noshow"].to_numpy(), 1 - chosen["true_p_noshow"].to_numpy()])
            exp = expected_outcomes(true_show, capacity, costs)
            realized = int((booked["no_show"] == 0).sum() + (chosen["no_show"] == 0).sum())
            rows.append({
                "session_id": sid, "policy": pol, "extra": len(idx),
                "exp_utility": exp["expected_utility"],
                "exp_utilization": (exp["expected_arrivals"] - exp["expected_overtime"] - exp["expected_turnaway"]) / capacity,
                "exp_overtime": exp["expected_overtime"], "exp_idle": exp["expected_idle"],
                "p_overtime": exp["p_overtime"], "exp_turnaway": exp["expected_turnaway"],
                "real_arrivals": realized,
                "real_utilization": min(realized, capacity) / capacity,
                "real_overtime": int(min(max(realized - capacity, 0), costs.max_overtime)),
                "real_idle": int(max(capacity - realized, 0)),
                "real_utility": float(session_utility(realized, capacity, costs)),
            })
    per_session = pd.DataFrame(rows)
    summary = per_session.groupby("policy", sort=False).agg(
        sessions=("session_id", "count"), mean_extra=("extra", "mean"),
        exp_utility=("exp_utility", "mean"), exp_utilization=("exp_utilization", "mean"),
        exp_overtime=("exp_overtime", "mean"), exp_idle=("exp_idle", "mean"),
        p_overtime=("p_overtime", "mean"), exp_turnaway=("exp_turnaway", "mean"),
        real_utility=("real_utility", "mean"), real_utilization=("real_utilization", "mean"),
        real_overtime=("real_overtime", "mean"), real_idle=("real_idle", "mean"),
    ).reset_index()
    return per_session, summary


def frontier(appts, waitlist, base_costs: Costs, overtime_costs, capacity: int = 12) -> pd.DataFrame:
    """Utilization vs overtime trade-off for the model optimizer as overtime cost varies."""
    out = []
    for oc in overtime_costs:
        c = Costs(base_costs.revenue, float(oc), base_costs.idle_cost, base_costs.max_overtime, base_costs.turnaway_cost)
        _, s = evaluate_overbooking(appts, waitlist, c, policies=("model_optimizer",), capacity=capacity)
        r = s.iloc[0]
        out.append({"overtime_cost": float(oc), "exp_utilization": r.exp_utilization,
                    "exp_overtime": r.exp_overtime, "mean_extra": r.mean_extra})
    return pd.DataFrame(out)


def flat_points(appts, waitlist, costs: Costs, extras=(0, 1, 2, 3, 4), capacity: int = 12) -> pd.DataFrame:
    out = []
    for e in extras:
        _, s = evaluate_overbooking(appts, waitlist, costs, policies=("flat_rule",), capacity=capacity, flat_extra=e)
        r = s.iloc[0]
        out.append({"flat_extra": e, "exp_utilization": r.exp_utilization, "exp_overtime": r.exp_overtime})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- reminders
def select_reminders(df: pd.DataFrame, policy: str, budget_per_group: int,
                     group_col: str = "call_group", seed: int = 0) -> np.ndarray:
    """Boolean mask of who gets a reminder call. ``df`` needs p_pred0 (risk without
    reminder) and uplift_pred columns for the model-based policies."""
    if budget_per_group < 0:
        raise ValueError("budget must be non-negative")
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(df), dtype=bool)
    if policy == "none" or budget_per_group == 0:
        return mask
    pos = np.arange(len(df))
    for _, g in df.groupby(group_col, sort=False):
        gi = pos[df.index.get_indexer(g.index)]
        k = min(budget_per_group, len(gi))
        if policy == "random":
            pick = rng.choice(gi, size=k, replace=False)
        elif policy == "top_risk":
            pick = gi[np.argsort(-g["p_pred0"].to_numpy(), kind="stable")[:k]]
        elif policy == "top_uplift":
            pick = gi[np.argsort(-g["uplift_pred"].to_numpy(), kind="stable")[:k]]
        elif policy == "oracle_uplift":
            true_u = (g["true_p_noshow_no_reminder"] - g["true_p_noshow_reminder"]).to_numpy()
            pick = gi[np.argsort(-true_u, kind="stable")[:k]]
        else:
            raise ValueError(f"unknown policy {policy}")
        mask[pick] = True
    return mask


def evaluate_reminders(df: pd.DataFrame, budgets, policies=("none", "random", "top_risk", "top_uplift", "oracle_uplift"),
                       group_col: str = "call_group", seed: int = 0) -> pd.DataFrame:
    """Expected no-shows (oracle) under each targeting policy and daily call budget."""
    p0 = df["true_p_noshow_no_reminder"].to_numpy()
    p1 = df["true_p_noshow_reminder"].to_numpy()
    base = p0.sum()
    out = []
    for b in budgets:
        for pol in policies:
            m = select_reminders(df, pol, b, group_col, seed)
            exp_ns = float(np.where(m, p1, p0).sum())
            out.append({"budget_per_group": b, "policy": pol, "calls": int(m.sum()),
                        "expected_noshows": exp_ns, "noshows_prevented": float(base - exp_ns),
                        "prevented_per_100_calls": float(100 * (base - exp_ns) / m.sum()) if m.sum() else 0.0})
    return pd.DataFrame(out)
