import pytest
from fastapi.testclient import TestClient

from noshow.api import create_app

APPT = {"appointment_id": "X1", "lead_time_days": 30, "weekday": "Fri", "hour": 8, "prior_noshows": 2,
        "prior_visits": 4, "reminder_sent": 0, "distance_km": 18.0, "visit_type": "new_patient", "age_band": "18-29"}
LOW = {**APPT, "appointment_id": "X2", "lead_time_days": 1, "weekday": "Wed", "hour": 10, "prior_noshows": 0,
       "reminder_sent": 1, "distance_km": 2.0, "visit_type": "procedure", "age_band": "65+"}


@pytest.fixture(scope="module")
def client(lr_model):
    return TestClient(create_app(lr_model))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_orders_risk(client):
    r = client.post("/predict", json={"appointments": [APPT, LOW]})
    assert r.status_code == 200
    p = [x["p_noshow"] for x in r.json()["predictions"]]
    assert p[0] > p[1]
    assert all(0 < x < 1 for x in p)


@pytest.mark.parametrize("patch", [{"weekday": "Sun"}, {"lead_time_days": -3}, {"reminder_sent": 5},
                                   {"visit_type": "surgery"}])
def test_predict_validation_errors(client, patch):
    r = client.post("/predict", json={"appointments": [{**APPT, **patch}]})
    assert r.status_code == 422


def test_predict_empty_list(client):
    assert client.post("/predict", json={"appointments": []}).status_code == 422


def test_overbook_endpoint(client):
    booked = [APPT] * 6 + [LOW] * 6
    cands = [{**LOW, "appointment_id": f"W{i}"} for i in range(4)]
    r = client.post("/overbook", json={"capacity": 12, "booked": booked, "candidates": cands})
    assert r.status_code == 200
    j = r.json()
    assert j["recommended_extra"] >= 1
    assert len(j["chosen_candidates"]) == j["recommended_extra"]
    assert len(j["table"]) == 5


def test_overbook_expensive_overtime_reduces_extra(client):
    booked = [APPT] * 6 + [LOW] * 6
    cands = [{**LOW, "appointment_id": f"W{i}"} for i in range(4)]
    base = client.post("/overbook", json={"capacity": 12, "booked": booked, "candidates": cands}).json()
    dear = client.post("/overbook", json={"capacity": 12, "booked": booked, "candidates": cands,
                                          "costs": {"overtime_cost": 5000, "turnaway_cost": 5000}}).json()
    assert dear["recommended_extra"] <= base["recommended_extra"]


def test_overbook_bad_capacity(client):
    assert client.post("/overbook", json={"capacity": 0, "booked": [APPT]}).status_code == 422


def test_reminders_endpoint(client):
    appts = [{**APPT, "appointment_id": "long"}, {**LOW, "appointment_id": "short", "reminder_sent": 0}]
    r = client.post("/reminders", json={"budget": 1, "appointments": appts})
    j = r.json()
    assert r.status_code == 200 and j["calls"] == 1
    assert j["call_list"][0]["appointment_id"] == "long"
    r2 = client.post("/reminders", json={"budget": 10, "appointments": appts, "strategy": "risk"})
    assert r2.json()["calls"] == 2
