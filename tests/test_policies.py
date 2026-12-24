import numpy as np
import pytest

from noshow.overbook import Costs
from noshow.policies import evaluate_overbooking, evaluate_reminders, select_reminders


@pytest.fixture(scope="module")
def scored(small, lr_model):
    appts, wl = small
    a = appts.copy()
    a["p_pred"] = lr_model.predict_proba(a)
    w = wl.copy()
    w["p_pred"] = lr_model.predict_proba(w)
    return a, w


def test_overbooking_summary_shape(scored):
    per, summ = evaluate_overbooking(*scored, Costs())
    assert list(summ["policy"]) == ["no_overbooking", "flat_rule", "model_optimizer", "oracle_optimizer"]
    assert len(per) == 4 * scored[0]["session_id"].nunique()


def test_model_optimizer_beats_no_overbooking(scored):
    _, summ = evaluate_overbooking(*scored, Costs())
    s = summ.set_index("policy")
    assert s.loc["model_optimizer", "exp_utility"] > s.loc["no_overbooking", "exp_utility"]
    assert s.loc["model_optimizer", "exp_utilization"] > s.loc["no_overbooking", "exp_utilization"]
    assert s.loc["no_overbooking", "exp_overtime"] == 0


def test_oracle_is_upper_bound(scored):
    _, summ = evaluate_overbooking(*scored, Costs())
    s = summ.set_index("policy")["exp_utility"]
    assert s["oracle_optimizer"] >= s.max() - 1e-9


def test_unknown_policy(scored):
    with pytest.raises(ValueError):
        evaluate_overbooking(*scored, Costs(), policies=("magic",))


def test_select_reminders_budget(scored):
    a = scored[0].copy()
    a["call_group"] = a["clinic"] + a["date"]
    a["p_pred0"] = a["p_pred"]
    a["uplift_pred"] = 0.1
    m = select_reminders(a, "top_risk", 3)
    assert (a.assign(m=m).groupby("call_group")["m"].sum() == 3).all()
    assert select_reminders(a, "none", 3).sum() == 0
    with pytest.raises(ValueError):
        select_reminders(a, "top_risk", -1)
    with pytest.raises(ValueError):
        select_reminders(a, "psychic", 2)


def test_uplift_targeting_beats_random(scored, lr_model):
    a = scored[0].copy()
    a["call_group"] = a["clinic"] + a["date"]
    a["p_pred0"] = lr_model.predict_proba(a.assign(reminder_sent=0))
    a["uplift_pred"] = lr_model.uplift(a)
    r = evaluate_reminders(a, [4]).set_index("policy")["noshows_prevented"]
    assert r["none"] == 0
    assert r["top_uplift"] > r["random"]
    assert r["oracle_uplift"] >= r["top_uplift"] - 1e-9
