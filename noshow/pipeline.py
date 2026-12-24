"""End-to-end pipeline: load data -> train/select calibrated model -> evaluate policies."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .model import NoShowModel, evaluate, temporal_split, train_and_select
from .overbook import Costs
from .policies import evaluate_overbooking, evaluate_reminders, flat_points, frontier

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def load_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    appts = pd.read_csv(Path(data_dir) / "appointments.csv")
    wl = pd.read_csv(Path(data_dir) / "waitlist.csv")
    return appts, wl


def run_pipeline(appts: pd.DataFrame, waitlist: pd.DataFrame, costs: Costs = Costs(),
                 budgets=(0, 2, 4, 6, 8, 12), frontier_costs=None, seed: int = 0) -> dict:
    train, valid, test = temporal_split(appts)
    model, selection = train_and_select(train, valid, seed=seed)
    test = test.copy()
    test["p_pred"] = model.predict_proba(test)
    wl_test = waitlist[waitlist["session_id"].isin(test["session_id"].unique())].copy()
    wl_test["p_pred"] = model.predict_proba(wl_test)

    metrics = evaluate(test["no_show"], test["p_pred"])
    train_rate = float(pd.concat([train, valid])["no_show"].mean())
    flat_extra = int(round(12 * train_rate))
    per_session, summary = evaluate_overbooking(test, wl_test, costs, flat_extra=flat_extra)

    if frontier_costs is None:
        frontier_costs = [0, 20, 50, 80, 110, 120, 150, 220, 320, 500]
    front = frontier(test, wl_test, costs, frontier_costs)
    flats = flat_points(test, wl_test, costs)

    # reminder targeting: assume none reminded yet, budget per clinic-day
    rem = test.copy()
    rem["call_group"] = rem["clinic"] + "|" + rem["date"]
    d0 = rem.copy()
    d0["reminder_sent"] = 0
    rem["p_pred0"] = model.predict_proba(d0)
    rem["uplift_pred"] = model.uplift(rem)
    rem_eval = evaluate_reminders(rem, budgets)
    true_u = rem["true_p_noshow_no_reminder"] - rem["true_p_noshow_reminder"]
    uplift_corr = float(np.corrcoef(true_u, rem["uplift_pred"])[0, 1])

    return {
        "model": model, "selection": selection, "train_rows": len(train), "valid_rows": len(valid),
        "test_rows": len(test), "test": test, "waitlist_test": wl_test, "metrics": metrics,
        "train_noshow_rate": train_rate, "flat_extra": flat_extra, "costs": costs,
        "overbooking_per_session": per_session, "overbooking_summary": summary,
        "frontier": front, "flat_points": flats, "reminders": rem_eval,
        "uplift_corr": uplift_corr,
        "uplift_pred_mean": float(rem["uplift_pred"].mean()), "uplift_true_mean": float(true_u.mean()),
    }
