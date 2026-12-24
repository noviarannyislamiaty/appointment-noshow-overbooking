import numpy as np
import pandas as pd
import pytest

from noshow.model import (evaluate, expected_calibration_error, temporal_split, train_and_select,
                          validate_features)


def test_temporal_split_is_ordered(split):
    tr, va, te = split
    assert tr["date"].max() < va["date"].min()
    assert va["date"].max() < te["date"].min()
    assert len(tr) > len(te) > 0


def test_split_needs_enough_dates():
    df = pd.DataFrame({"date": ["2026-01-01", "2026-01-02"]})
    with pytest.raises(ValueError):
        temporal_split(df)


def test_validate_features_missing_column(bundled):
    with pytest.raises(ValueError, match="missing"):
        validate_features(bundled[0].drop(columns=["hour"]))


def test_validate_features_bad_category(bundled):
    df = bundled[0].head(3).copy()
    df.loc[df.index[0], "weekday"] = "Sun"
    with pytest.raises(ValueError, match="weekday"):
        validate_features(df)


def test_validate_features_negative(bundled):
    df = bundled[0].head(3).copy()
    df.loc[df.index[0], "distance_km"] = -1
    with pytest.raises(ValueError):
        validate_features(df)


def test_validate_features_bad_reminder(bundled):
    df = bundled[0].head(3).copy()
    df.loc[df.index[0], "reminder_sent"] = 2
    with pytest.raises(ValueError):
        validate_features(df)


def test_ece_perfect_and_bad():
    y = np.array([0, 1] * 50)
    assert expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_ece_empty_raises():
    with pytest.raises(ValueError):
        expected_calibration_error([], [])


def test_evaluate_keys_and_ranges():
    rng = np.random.default_rng(0)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(int)
    m = evaluate(y, p)
    assert 0.5 < m["auc"] <= 1
    assert m["brier"] < m["brier_baseline_constant"]
    assert len(m["calibration_curve"]["mean_predicted"]) > 0


def test_model_probabilities_valid(lr_model, bundled):
    p = lr_model.predict_proba(bundled[0].head(200))
    assert p.shape == (200,)
    assert np.all((p > 0) & (p < 1))


def test_model_beats_constant_and_is_calibrated(split):
    tr, va, te = split
    model, scores = train_and_select(tr, va)
    p = model.predict_proba(te)
    m = evaluate(te["no_show"], p)
    assert m["auc"] > 0.6
    assert m["brier"] < m["brier_baseline_constant"]
    assert m["ece"] < 0.03
    assert set(scores) == {"logistic_regression", "gbm_isotonic"}
    assert model.name == min(scores, key=lambda k: scores[k]["valid_brier"])


def test_risk_monotone_in_prior_noshows(lr_model, bundled):
    row = bundled[0].head(1).copy()
    rows = pd.concat([row.assign(prior_visits=6, prior_noshows=k) for k in range(5)])
    p = lr_model.predict_proba(rows)
    assert np.all(np.diff(p) > 0)


def test_uplift_positive_and_larger_for_long_lead(lr_model, bundled):
    row = bundled[0].head(1).copy()
    short = row.assign(lead_time_days=2, prior_noshows=0)
    long_ = row.assign(lead_time_days=40, prior_noshows=0)
    u = lr_model.uplift(pd.concat([short, long_]))
    assert np.all(u > 0)
    assert u[1] > u[0]


def test_predict_ignores_oracle_columns(lr_model, bundled):
    df = bundled[0].head(50)
    p1 = lr_model.predict_proba(df)
    p2 = lr_model.predict_proba(df.assign(true_p_noshow=0.99, no_show=1))
    np.testing.assert_allclose(p1, p2)
