import numpy as np
import pytest
from scipy.stats import binom

from noshow.overbook import (Costs, expected_outcomes, optimize_overbooking, poisson_binomial_pmf,
                             session_utility, simulate_arrivals)


def test_pmf_equals_binomial_when_equal_probs():
    pmf = poisson_binomial_pmf([0.3] * 10)
    np.testing.assert_allclose(pmf, binom.pmf(np.arange(11), 10, 0.3), atol=1e-12)


def test_pmf_sums_to_one_and_mean():
    p = np.random.default_rng(1).random(20)
    pmf = poisson_binomial_pmf(p)
    assert pmf.sum() == pytest.approx(1.0)
    assert pmf @ np.arange(21) == pytest.approx(p.sum())


def test_pmf_degenerate_and_empty():
    np.testing.assert_allclose(poisson_binomial_pmf([1, 1, 0]), [0, 0, 1, 0])
    np.testing.assert_allclose(poisson_binomial_pmf([]), [1.0])


@pytest.mark.parametrize("bad", [[1.2], [-0.1], [np.nan]])
def test_pmf_rejects_invalid(bad):
    with pytest.raises(ValueError):
        poisson_binomial_pmf(bad)


def test_pmf_matches_simulation():
    p = np.random.default_rng(2).uniform(0.6, 0.95, 14)
    sims = simulate_arrivals(p, 200_000, np.random.default_rng(3))
    emp = np.bincount(sims, minlength=15) / len(sims)
    np.testing.assert_allclose(emp, poisson_binomial_pmf(p), atol=0.005)


def test_session_utility_cases():
    c = Costs(revenue=100, overtime_cost=120, idle_cost=40, max_overtime=2, turnaway_cost=150)
    assert session_utility(10, 12, c) == pytest.approx(1000 - 80)
    assert session_utility(12, 12, c) == pytest.approx(1200)
    assert session_utility(13, 12, c) == pytest.approx(1300 - 120)
    assert session_utility(16, 12, c) == pytest.approx(1400 - 240 - 300)


def test_costs_validation():
    with pytest.raises(ValueError):
        Costs(overtime_cost=-1)


def test_no_overbooking_when_everyone_shows():
    r = optimize_overbooking([0.0] * 12, [0.1] * 5, 12)
    assert r["best_extra"] == 0


def test_overbook_more_when_noshows_high():
    lo = optimize_overbooking([0.05] * 12, [0.1] * 8, 12)["best_extra"]
    hi = optimize_overbooking([0.35] * 12, [0.1] * 8, 12)["best_extra"]
    assert hi > lo


def test_higher_overtime_cost_means_fewer_extras():
    cheap = optimize_overbooking([0.2] * 12, [0.1] * 8, 12, Costs(overtime_cost=0))["best_extra"]
    dear = optimize_overbooking([0.2] * 12, [0.1] * 8, 12, Costs(overtime_cost=500))["best_extra"]
    assert cheap >= dear


def test_optimizer_picks_most_reliable_candidates_first():
    r = optimize_overbooking([0.3] * 12, [0.5, 0.05, 0.2], 12)
    assert r["best_extra"] >= 1
    assert r["candidate_order"][0] == 1


def test_optimizer_is_argmax_of_table():
    r = optimize_overbooking([0.2] * 12, [0.1] * 6, 12)
    best = max(t["expected_utility"] for t in r["table"])
    assert r["best"]["expected_utility"] == pytest.approx(best)
    assert len(r["table"]) == 7


def test_max_extra_and_no_candidates():
    r = optimize_overbooking([0.3] * 12, [0.1] * 6, 12, max_extra=1)
    assert r["best_extra"] <= 1 and len(r["table"]) == 2
    r = optimize_overbooking([0.3] * 12, [], 12)
    assert r["best_extra"] == 0


def test_invalid_capacity():
    with pytest.raises(ValueError):
        optimize_overbooking([0.1], [], 0)


def test_expected_outcomes_consistency():
    show = [0.8] * 14
    e = expected_outcomes(show, 12, Costs())
    assert e["expected_arrivals"] == pytest.approx(11.2)
    assert 0 <= e["p_overtime"] <= 1
    assert e["expected_overtime"] >= 0 and e["expected_idle"] >= 0
