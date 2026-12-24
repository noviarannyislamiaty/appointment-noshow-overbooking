import numpy as np
import pandas as pd
import pytest

from noshow import data as D


def test_generator_is_deterministic():
    a = D.generate_appointments(n_days=5, seed=1)
    b = D.generate_appointments(n_days=5, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = D.generate_appointments(n_days=5, seed=1)
    b = D.generate_appointments(n_days=5, seed=2)
    assert not a["no_show"].equals(b["no_show"]) or not a["lead_time_days"].equals(b["lead_time_days"])


def test_bundled_csv_matches_generator(bundled):
    appts, wl = bundled
    regen = D.generate_appointments()
    assert len(appts) == len(regen)
    np.testing.assert_array_equal(appts["no_show"].to_numpy(), regen["no_show"].to_numpy())
    np.testing.assert_allclose(appts["true_p_noshow"].to_numpy(), regen["true_p_noshow"].to_numpy(), atol=1e-6)
    regen_wl = D.generate_waitlist(regen)
    np.testing.assert_array_equal(wl["no_show"].to_numpy(), regen_wl["no_show"].to_numpy())


def test_sessions_are_fully_booked(bundled):
    appts, _ = bundled
    sizes = appts.groupby("session_id").size()
    assert (sizes == D.CAPACITY).all()


def test_schema_and_ranges(bundled):
    appts, _ = bundled
    for c in D.FEATURE_COLUMNS + ["no_show", "true_p_noshow"]:
        assert c in appts.columns
    assert appts["lead_time_days"].between(0, 90).all()
    assert (appts["prior_noshows"] <= appts["prior_visits"]).all()
    assert set(appts["weekday"]) <= set(D.WEEKDAYS)
    assert appts["true_p_noshow"].between(0, 1).all()


def test_noshow_rate_is_realistic(bundled):
    rate = bundled[0]["no_show"].mean()
    assert 0.10 < rate < 0.25


def test_reminders_reduce_true_risk(bundled):
    appts, _ = bundled
    assert (appts["true_p_noshow_reminder"] <= appts["true_p_noshow_no_reminder"]).all()
    obs = appts.groupby("reminder_sent")["no_show"].mean()
    assert obs[1] < obs[0]


def test_reminder_effect_heterogeneous():
    eff = D.reminder_effect([3, 30, 30], [0, 0, 2])
    assert eff[0] < eff[1] < eff[2]


def test_waitlist_short_lead_and_reminded(bundled):
    _, wl = bundled
    assert wl["lead_time_days"].max() <= 3
    assert (wl["reminder_sent"] == 1).all()
    assert (wl.groupby("session_id").size() == 6).all()


def test_no_real_identifiers(bundled):
    appts, _ = bundled
    assert not any(c.lower() in {"name", "patient_name", "phone", "address", "email"} for c in appts.columns)
    assert appts["clinic"].str.startswith("Lumora").all()


def test_invalid_days_raises():
    with pytest.raises(ValueError):
        D.generate_appointments(n_days=0)


def test_cli_writes_files(tmp_path):
    D.main(["--out", str(tmp_path)])
    assert (tmp_path / "appointments.csv").exists() and (tmp_path / "waitlist.csv").exists()
