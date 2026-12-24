"""FastAPI service: /health, /predict, /overbook, /reminders.

Run: uvicorn noshow.api:app --port 8000
The model is a logistic regression fitted at startup on the bundled synthetic data
(deterministic, ~1 s), so no pickled artifact is needed.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model import NoShowModel, fit_logistic
from .overbook import Costs, optimize_overbooking
from .pipeline import load_data


class Appointment(BaseModel):
    appointment_id: str | None = None
    lead_time_days: int = Field(ge=0, le=365)
    weekday: Literal["Mon", "Tue", "Wed", "Thu", "Fri"]
    hour: int = Field(ge=6, le=21)
    prior_noshows: int = Field(ge=0, le=100)
    prior_visits: int = Field(ge=0, le=500)
    reminder_sent: int = Field(ge=0, le=1)
    distance_km: float = Field(ge=0, le=500)
    visit_type: Literal["new_patient", "follow_up", "procedure", "screening"]
    age_band: Literal["0-17", "18-29", "30-44", "45-64", "65+"]


class PredictRequest(BaseModel):
    appointments: list[Appointment] = Field(min_length=1, max_length=5000)


class CostsIn(BaseModel):
    revenue: float = Field(100.0, ge=0)
    overtime_cost: float = Field(120.0, ge=0)
    idle_cost: float = Field(40.0, ge=0)
    max_overtime: int = Field(3, ge=0, le=50)
    turnaway_cost: float = Field(150.0, ge=0)


class OverbookRequest(BaseModel):
    capacity: int = Field(ge=1, le=200)
    booked: list[Appointment] = Field(min_length=1, max_length=500)
    candidates: list[Appointment] = Field(default_factory=list, max_length=100)
    costs: CostsIn = Field(default_factory=CostsIn)


class ReminderRequest(BaseModel):
    budget: int = Field(ge=0, le=5000)
    appointments: list[Appointment] = Field(min_length=1, max_length=5000)
    strategy: Literal["uplift", "risk"] = "uplift"


def _frame(items: list[Appointment]) -> pd.DataFrame:
    return pd.DataFrame([a.model_dump() for a in items])


@lru_cache(maxsize=1)
def default_model() -> NoShowModel:
    appts, _ = load_data()
    return fit_logistic(appts)


def create_app(model: NoShowModel | None = None) -> FastAPI:
    app = FastAPI(title="Lumora Clinic (fictional) no-show & overbooking API", version="1.0.0")

    def get_model() -> NoShowModel:
        return model if model is not None else default_model()

    @app.get("/health")
    def health():
        return {"status": "ok", "model": get_model().name}

    @app.post("/predict")
    def predict(req: PredictRequest):
        df = _frame(req.appointments)
        p = get_model().predict_proba(df)
        return {"predictions": [
            {"appointment_id": a.appointment_id, "p_noshow": round(float(q), 6)} for a, q in zip(req.appointments, p)
        ], "mean_p_noshow": round(float(p.mean()), 6)}

    @app.post("/overbook")
    def overbook(req: OverbookRequest):
        m = get_model()
        pb = m.predict_proba(_frame(req.booked))
        pc = m.predict_proba(_frame(req.candidates)) if req.candidates else np.array([])
        try:
            r = optimize_overbooking(pb, pc, req.capacity, Costs(**req.costs.model_dump()))
        except ValueError as e:  # pragma: no cover - guarded by pydantic
            raise HTTPException(status_code=422, detail=str(e))
        chosen = [req.candidates[i].appointment_id for i in r["candidate_order"]]
        return {
            "recommended_extra": r["best_extra"], "chosen_candidates": chosen,
            "booked_expected_noshows": round(float(pb.sum()), 4),
            "best": {k: round(v, 4) if isinstance(v, float) else v for k, v in r["best"].items()},
            "table": [{k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()} for t in r["table"]],
        }

    @app.post("/reminders")
    def reminders(req: ReminderRequest):
        m = get_model()
        df = _frame(req.appointments)
        df["reminder_sent"] = 0
        risk = m.predict_proba(df)
        upl = m.uplift(df)
        score = upl if req.strategy == "uplift" else risk
        k = min(req.budget, len(df))
        idx = np.argsort(-score, kind="stable")[:k]
        return {"strategy": req.strategy, "calls": int(k), "call_list": [
            {"index": int(i), "appointment_id": req.appointments[i].appointment_id,
             "p_noshow_without_call": round(float(risk[i]), 6), "predicted_uplift": round(float(upl[i]), 6)}
            for i in idx], "expected_noshows_prevented": round(float(upl[idx].sum()), 4)}

    return app


app = create_app()
