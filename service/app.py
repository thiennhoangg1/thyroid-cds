"""FastAPI service: POST /predict, GET /health.

Run:  THYROID_MODEL_DIR=data/processed/results/model uvicorn service.app:app --port 8000
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .model import Arm2Model

DEFAULT_MODEL_DIR = "data/processed/results/model"


class PredictRequest(BaseModel):
    """One TSH result drawn while the patient is on levothyroxine."""
    model_config = ConfigDict(extra="forbid")

    tsh: float = Field(gt=0, le=500, description="Current TSH, mIU/L")
    prev_tsh: float | None = Field(None, gt=0, le=500, description="Previous TSH, mIU/L")
    days_since_prev_tsh: float | None = Field(None, ge=0, le=20000)
    n_prior_tsh: int = Field(0, ge=0, le=1000)
    free_t4: float | None = Field(None, gt=0, le=20, description="Free T4, ng/dL")
    current_dose_mcg: float = Field(gt=0, le=1000, description="Levothyroxine daily dose, mcg")
    weeks_since_dose_change: float | None = Field(None, ge=0, le=5000)
    age: int = Field(ge=18, le=120)
    female: bool
    outpatient: bool = True
    in_icu: bool = False
    prior_thyroid_dx: bool = False
    tpo_positive: bool = False
    hypo_symptoms: int = Field(0, ge=0, le=100)
    hyper_symptoms: int = Field(0, ge=0, le=100)
    rx_amiodarone: bool = False
    rx_glucocorticoid: bool = False
    rx_dopamine: bool = False
    rx_lithium: bool = False
    rx_binder: bool = False
    rx_ppi: bool = False


class Contribution(BaseModel):
    feature: str
    label: str
    value: float | None
    shap_log_odds: float


class PredictResponse(BaseModel):
    risk: float = Field(description="Calibrated probability that the next TSH (28-365 days) is out of range")
    raw_score: float = Field(description="Uncalibrated XGBoost probability")
    guideline_flag: bool = Field(description="Guideline rule: current TSH outside the target range")
    target_range: tuple[float, float]
    top_contributions: list[Contribution]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = Arm2Model(os.environ.get("THYROID_MODEL_DIR", DEFAULT_MODEL_DIR))
    yield


app = FastAPI(title="Thyroid CDS - Arm 2 risk API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health(request: Request) -> dict:
    m: Arm2Model | None = getattr(request.app.state, "model", None)
    if m is None:
        raise HTTPException(503, "model not loaded")
    return {"status": "ok", "n_features": len(m.features), "target_range": list(m.target)}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest, request: Request) -> PredictResponse:
    # Scoring is ~0.1 ms of CPU, so it runs inline on the event loop; a threadpool hop costs more
    # than the model and added tail latency under concurrency in the load test.
    m: Arm2Model = request.app.state.model
    p = m.predict(req.model_dump())
    return PredictResponse(risk=p.risk, raw_score=p.raw_score, guideline_flag=p.guideline_flag,
                           target_range=m.target, top_contributions=p.contributions)
