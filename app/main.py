"""FoodDash ML API: delivery-time estimate, cancellation risk and the support assistant.

Run from the repository root:  uvicorn app.main:app --host 0.0.0.0 --port 8000

The saved Part B pipelines start with build_features, so serving runs the same feature code as training.
Serving follows the Part B leakage decision: prep_time_min is NOT accepted (unknown when the order is placed),
rider_load is accepted (the dispatcher knows it at that moment).
"""
import json
import math
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from guardrails.input_guard import guard_input
from guardrails.output_guard import guard_output
from mlops.monitoring import Monitor
from src.features import (CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS,
                          RESTAURANTS_PATH)

ETA_PATH, CANCEL_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib"
CITIES = Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
NUMERIC_INPUTS = ["restaurant_id", "items", "order_value_inr", "distance_km", "rider_load", "promo_used"]
SUPPORT_VERSION = "support-qwen2.5-0.5b-instruct"

STATE = {}


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _warm_assistant():
    """Load the embedding model and open the Chroma index once. The LLM loads on the first answered question."""
    try:
        from app import retrieval
        retrieval.embed(["warm up"])
        retrieval.dense_search("warm up", 1)
        return "ready"
    except Exception as exc:  # e.g. no chroma_store/ yet, or no model download inside a container
        return f"unavailable: {type(exc).__name__}: {exc}"


@asynccontextmanager
async def lifespan(app):
    STATE["eta"] = joblib.load(ETA_PATH)
    STATE["cancel"] = joblib.load(CANCEL_PATH)
    STATE["eta_meta"] = _load_json("models/eta_meta.json")
    STATE["cancel_meta"] = _load_json("models/cancel_meta.json")
    STATE["threshold"] = float(_load_json("models/cancel_threshold.json")["threshold"])
    STATE["restaurant_ids"] = set(pd.read_csv(RESTAURANTS_PATH)["restaurant_id"].astype(int))
    STATE["monitor"] = Monitor()
    STATE["assistant_status"] = _warm_assistant()
    yield
    STATE.clear()


app = FastAPI(title="FoodDash ML API", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        STATE["monitor"].record_error()
        raise
    if response.status_code >= 400 and "monitor" in STATE:
        STATE["monitor"].record_error()
    return response


# ---------------------------------------------------------------- request / response schemas
class OrderRequest(BaseModel):
    """What is known when the order is placed. Optional fields are imputed by the pipeline (training medians)."""
    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(description="Order time, e.g. 2026-02-11 13:47:00")
    city: CITIES
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=1_000_000)
    distance_km: Optional[float] = Field(default=None, gt=0, le=100)
    rider_load: Optional[float] = Field(default=None, ge=0, le=20)
    weather: Optional[Literal["clear", "rain", "heavy_rain"]] = None
    payment_mode: Literal["card", "cod", "upi", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def _valid_ts(cls, v):
        datetime.fromisoformat(v)  # raises ValueError -> 422
        return v

    @field_validator("restaurant_id")
    @classmethod
    def _known_restaurant(cls, v):
        known = STATE.get("restaurant_ids")
        if known is not None and v not in known:
            raise ValueError("unknown restaurant_id")
        return v


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrails: dict


def to_frame(order: OrderRequest):
    """One-row DataFrame with the same columns and dtypes as data/test.csv."""
    df = pd.DataFrame([order.model_dump()])[RAW_INPUT_COLUMNS]
    for col in NUMERIC_INPUTS:
        df[col] = pd.to_numeric(df[col]).astype(float if col in ("distance_km", "rider_load",
                                                                 "order_value_inr") else "int64")
    df["weather"] = df["weather"].astype(object).where(df["weather"].notna(), np.nan)
    return df


# ---------------------------------------------------------------- endpoints
@app.get("/")
def root():
    return {"message": "Welcome to the FoodDash ML API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {
            "eta": {"name": STATE["eta_meta"]["model"], "version": STATE["eta_meta"]["version"],
                    "file": ETA_PATH},
            "cancel_risk": {"name": STATE["cancel_meta"]["model"], "version": STATE["cancel_meta"]["version"],
                            "threshold": STATE["threshold"], "file": CANCEL_PATH},
            "support": {"name": SUPPORT_VERSION, "status": STATE["assistant_status"]},
        },
        "request_fields": RAW_INPUT_COLUMNS,
        "model_features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES,
                           "count": len(MODEL_FEATURES)},
        "excluded_at_serving": {"prep_time_min": "only known after the food is ready (leakage register)"},
    }


@app.get("/metrics")
def metrics():
    return STATE["monitor"].summary()


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(order: OrderRequest):
    start = time.perf_counter()
    eta = float(STATE["eta"].predict(to_frame(order))[0])
    version = STATE["eta_meta"]["version"]
    STATE["monitor"].log_prediction("/predict/eta", version, round(eta, 4), None,
                                    (time.perf_counter() - start) * 1000)
    return {"eta_minutes": eta, "model_version": version}


@app.post("/predict/cancel-risk", response_model=CancelResponse)
def predict_cancel(order: OrderRequest):
    start = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(to_frame(order))[0, 1])
    if not math.isfinite(p):
        raise ValueError("model returned a non-finite probability")
    flag = int(p >= STATE["threshold"])
    version = STATE["cancel_meta"]["version"]
    STATE["monitor"].log_prediction("/predict/cancel-risk", version, flag, p,
                                    (time.perf_counter() - start) * 1000, flag=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"], "model_version": version}


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(req: SupportRequest):
    """Input guard -> retrieval + similarity threshold -> grounded answer -> output guard."""
    start = time.perf_counter()
    gin = guard_input(req.question)
    rails = {"input": {k: gin[k] for k in ("decision", "harm_category", "level1", "level2")},
             "threshold": None, "output_actions": []}
    if gin["decision"] != "allow":
        result = {"answer": gin["message"], "refused": True, "sources": []}
        confidence = None
    elif not STATE["assistant_status"].startswith("ready"):
        result = {"answer": "The support assistant is not available right now. Please contact support.",
                  "refused": True, "sources": []}
        rails["threshold"] = STATE["assistant_status"]
        confidence = None
    else:
        from app.assistant import answer
        out = answer(req.question)
        rails["threshold"] = {"top_similarity": out["top_similarity"],
                              "decision": "refused" if out["refused"] else "passed"}
        text, actions = guard_output(out["answer"])
        if gin["harm_action"] == "answer_professionally" and not out["refused"]:
            from guardrails.input_guard import ANGRY_PREFIX
            text = ANGRY_PREFIX + text
        rails["output_actions"] = actions
        result = {"answer": text, "refused": out["refused"], "sources": out["sources"]}
        confidence = out["top_similarity"]
    STATE["monitor"].log_prediction("/support/ask", SUPPORT_VERSION, "refused" if result["refused"] else "answered",
                                    confidence, (time.perf_counter() - start) * 1000)
    return {**result, "guardrails": rails}
