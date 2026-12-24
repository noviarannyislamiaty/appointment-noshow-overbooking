"""Seeded synthetic appointment generator for the fictional Lumora Clinic network.

No real patient data is used. Every row is drawn from a known data-generating
process, so the "oracle" no-show probabilities (with and without a reminder) are
available for honest evaluation of overbooking and reminder policies. The oracle
columns (prefixed ``true_``) are never used as model features.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLINICS = ["Lumora North", "Lumora Harbor", "Lumora Hillside", "Lumora Central"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
VISIT_TYPES = ["new_patient", "follow_up", "procedure", "screening"]
AGE_BANDS = ["0-17", "18-29", "30-44", "45-64", "65+"]
CAPACITY = 12  # slots per half-day session
AM_HOURS = [8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11, 11]
PM_HOURS = [13, 13, 13, 14, 14, 14, 15, 15, 15, 16, 16, 16]

FEATURE_COLUMNS = [
    "lead_time_days", "weekday", "hour", "prior_noshows", "prior_visits",
    "reminder_sent", "distance_km", "visit_type", "age_band",
]

_WEEKDAY_EFFECT = {"Mon": 0.15, "Tue": 0.0, "Wed": -0.05, "Thu": 0.0, "Fri": 0.25}
_VISIT_EFFECT = {"new_patient": 0.35, "follow_up": 0.0, "procedure": -0.45, "screening": 0.15}
_AGE_EFFECT = {"0-17": 0.10, "18-29": 0.45, "30-44": 0.15, "45-64": 0.0, "65+": -0.25}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _hour_effect(hour):
    hour = np.asarray(hour)
    return np.where(hour <= 8, 0.20, np.where(hour >= 16, 0.15, 0.0))


def reminder_effect(lead_time_days, prior_noshows):
    """True (oracle) log-odds reduction from a reminder call. Heterogeneous:
    larger for long lead times and patients with prior no-shows."""
    lead = np.asarray(lead_time_days, dtype=float)
    prior = np.asarray(prior_noshows, dtype=float)
    return 0.10 + 0.55 * (lead > 14) + 0.25 * np.minimum(prior, 2)


def base_logit(df: pd.DataFrame) -> np.ndarray:
    """True no-show log-odds *without* a reminder."""
    lead = np.minimum(df["lead_time_days"].to_numpy(dtype=float), 60)
    z = (
        -2.55
        + 0.028 * lead
        + 0.42 * np.minimum(df["prior_noshows"].to_numpy(dtype=float), 4)
        - 0.05 * np.minimum(df["prior_visits"].to_numpy(dtype=float), 10)
        + df["weekday"].map(_WEEKDAY_EFFECT).to_numpy()
        + _hour_effect(df["hour"].to_numpy())
        + 0.018 * df["distance_km"].to_numpy(dtype=float)
        + df["visit_type"].map(_VISIT_EFFECT).to_numpy()
        + df["age_band"].map(_AGE_EFFECT).to_numpy()
    )
    return z


def _draw_patients(rng: np.random.Generator, n: int, short_lead: bool = False) -> pd.DataFrame:
    if short_lead:  # waitlist / same-week fill-ins
        lead = rng.integers(0, 4, size=n)
    else:
        lead = np.minimum(rng.gamma(shape=1.3, scale=11.0, size=n).round().astype(int), 90)
    prior_visits = rng.poisson(3.0, size=n)
    latent = rng.beta(1.5, 9.0, size=n)  # patient-level propensity
    prior_noshows = rng.binomial(prior_visits, np.clip(latent * 1.6, 0, 1))
    distance = np.round(rng.gamma(2.0, 6.0, size=n), 1)
    visit = rng.choice(VISIT_TYPES, size=n, p=[0.2, 0.45, 0.15, 0.2])
    age = rng.choice(AGE_BANDS, size=n, p=[0.12, 0.2, 0.25, 0.27, 0.16])
    return pd.DataFrame({
        "lead_time_days": lead,
        "prior_visits": prior_visits,
        "prior_noshows": prior_noshows,
        "distance_km": distance,
        "visit_type": visit,
        "age_band": age,
        "_latent": latent,
    })


def _finalize(rng, df, reminder_rate):
    df["reminder_sent"] = (rng.random(len(df)) < reminder_rate).astype(int)
    z0 = base_logit(df) + 1.2 * (df["_latent"].to_numpy() - 0.14)  # unobserved part
    eff = reminder_effect(df["lead_time_days"], df["prior_noshows"])
    df["true_p_noshow_no_reminder"] = np.round(_sigmoid(z0), 6)
    df["true_p_noshow_reminder"] = np.round(_sigmoid(z0 - eff), 6)
    df["true_p_noshow"] = np.where(df["reminder_sent"] == 1,
                                   df["true_p_noshow_reminder"], df["true_p_noshow_no_reminder"])
    df["no_show"] = (rng.random(len(df)) < df["true_p_noshow"]).astype(int)
    return df.drop(columns="_latent")


def generate_appointments(n_days: int = 130, seed: int = 42, reminder_rate: float = 0.5,
                          start: str = "2026-01-05") -> pd.DataFrame:
    """Generate fully booked half-day sessions (CAPACITY slots each) across clinics.

    Historical reminders are randomized (``reminder_rate``), like an A/B rollout,
    which is what makes uplift estimation possible.
    """
    if n_days <= 0:
        raise ValueError("n_days must be positive")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    rows = []
    for d in dates:
        wd = WEEKDAYS[d.weekday()]
        for clinic in CLINICS:
            for half, hours in (("AM", AM_HOURS), ("PM", PM_HOURS)):
                sid = f"{clinic.split()[1][:3].upper()}-{d.date()}-{half}"
                for slot, h in enumerate(hours):
                    rows.append((sid, clinic, str(d.date()), wd, half, slot, h))
    meta = pd.DataFrame(rows, columns=["session_id", "clinic", "date", "weekday", "half", "slot", "hour"])
    pats = _draw_patients(rng, len(meta))
    df = pd.concat([meta, pats], axis=1)
    df = _finalize(rng, df, reminder_rate)
    df.insert(0, "appointment_id", [f"A{i:06d}" for i in range(len(df))])
    return df


def generate_waitlist(sessions: pd.DataFrame, per_session: int = 6, seed: int = 7) -> pd.DataFrame:
    """Waitlist candidates (short lead time, always reminded) for each session.

    ``sessions`` needs columns session_id, weekday, half.
    """
    rng = np.random.default_rng(seed)
    sess = sessions[["session_id", "weekday", "half"]].drop_duplicates("session_id").reset_index(drop=True)
    n = len(sess) * per_session
    pats = _draw_patients(rng, n, short_lead=True)
    rep = sess.loc[sess.index.repeat(per_session)].reset_index(drop=True)
    rep["candidate_rank"] = np.tile(np.arange(per_session), len(sess))
    rep["hour"] = np.where(rep["half"] == "AM", 11, 16)
    df = pd.concat([rep, pats], axis=1)
    df = _finalize(rng, df, reminder_rate=1.0)
    df.insert(0, "candidate_id", [f"W{i:06d}" for i in range(len(df))])
    return df


def main(argv=None):
    p = argparse.ArgumentParser(description="Regenerate the bundled synthetic dataset")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    appts = generate_appointments()
    appts.to_csv(out / "appointments.csv", index=False)
    wl = generate_waitlist(appts)
    wl.to_csv(out / "waitlist.csv", index=False)
    print(f"wrote {len(appts)} appointments, {len(wl)} waitlist rows to {out}")


if __name__ == "__main__":
    main()
