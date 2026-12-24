import pytest

from noshow.data import generate_appointments, generate_waitlist
from noshow.model import fit_logistic, temporal_split
from noshow.pipeline import load_data


@pytest.fixture(scope="session")
def bundled():
    return load_data()


@pytest.fixture(scope="session")
def small():
    appts = generate_appointments(n_days=30, seed=3)
    wl = generate_waitlist(appts, seed=4)
    return appts, wl


@pytest.fixture(scope="session")
def lr_model(bundled):
    appts, _ = bundled
    return fit_logistic(appts)


@pytest.fixture(scope="session")
def split(bundled):
    return temporal_split(bundled[0])
