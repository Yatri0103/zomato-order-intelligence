"""FastAPI service: ETA, cancellation risk and the support assistant.

Run:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Both saved pipelines start with src.features.build_features, so serving uses the training feature code.
"""
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from mlops.monitoring import monitor
from src.features import CAT_FEATURES, INPUT_COLUMNS, NUM_FEATURES
from src.utils import sha256_file

ROOT = Path(__file__).resolve().parents[1]
STATE = {}


class OrderRequest(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", description="YYYY-MM-DD HH:MM")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=100)
    rider_load: int = Field(ge=0, le=50)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _frame(req: OrderRequest) -> pd.DataFrame:
    return pd.DataFrame([req.model_dump()])[INPUT_COLUMNS]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Models are loaded once at start-up."""
    STATE["eta"] = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    STATE["cancel"] = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    STATE["threshold"] = json.load(open(ROOT / "models" / "cancel_threshold.json"))
    STATE["eta_version"] = "eta_pipeline-" + sha256_file(ROOT / "models" / "eta_pipeline.joblib")[:8]
    STATE["cancel_version"] = "cancel_pipeline-" + sha256_file(ROOT / "models" / "cancel_pipeline.joblib")[:8]
    log = pd.read_csv(ROOT / "experiments" / "experiment_log.csv")
    STATE["eta_rmse"] = float(log.loc[log.run_id == "FINAL", "test_rmse"].iloc[0])
    from app.support import SupportAssistant
    STATE["support"] = SupportAssistant()
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _validation(request: Request, exc: RequestValidationError):
    monitor.record_error()
    return await request_validation_exception_handler(request, exc)


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API: delivery-time estimate, cancellation risk and support assistant."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": "eta_pipeline.joblib", "version": STATE["eta_version"], "estimator": type(STATE["eta"][-1]).__name__},
                       "cancel_risk": {"name": "cancel_pipeline.joblib", "version": STATE["cancel_version"], "estimator": type(STATE["cancel"][-1]).__name__,
                                       "threshold": STATE["threshold"]["threshold"]}},
            "request_fields": INPUT_COLUMNS, "numeric_features": NUM_FEATURES, "categorical_features": CAT_FEATURES,
            "first_pipeline_step": "build_features (src/features.py)"}


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    try:
        eta = float(STATE["eta"].predict(_frame(req))[0])
    except Exception:
        monitor.record_error(); raise HTTPException(500, "prediction failed")
    conf = max(0.0, min(1.0, 1 - STATE["eta_rmse"] / max(eta, 1e-9)))      # heuristic: typical error relative to the estimate
    monitor.record("/predict/eta", STATE["eta_version"], round(eta, 3), conf, (time.perf_counter() - t0) * 1000)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    try:
        p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
    except Exception:
        monitor.record_error(); raise HTTPException(500, "prediction failed")
    thr = STATE["threshold"]["threshold"]
    flag = int(p >= thr)
    monitor.record("/predict/cancel-risk", STATE["cancel_version"], flag, max(p, 1 - p), (time.perf_counter() - t0) * 1000, flagged=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": thr, "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: SupportRequest):
    t0 = time.perf_counter()
    try:
        out = STATE["support"].ask(req.question)
    except Exception:
        monitor.record_error(); raise HTTPException(500, "support assistant failed")
    sim = out["guardrails"].get("top_dense_similarity")
    monitor.record("/support/ask", "support-assistant-v1", "refused" if out["refused"] else "answered", sim, (time.perf_counter() - t0) * 1000)
    return out
