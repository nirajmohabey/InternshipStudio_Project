"""FastAPI service: scoring, tiered decisions, and budgeted campaign simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Annotated
import asyncio
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from api.limits import Admission, Limits, SYNC_ROWS, JOB_ROWS
from pydantic import BaseModel, Field, FiniteFloat, ConfigDict

from configs import load_config
from decision_engine.campaign_simulation import simulate_campaign
from decision_engine.policy import apply_policy, explain_decision_structured
from evaluation.inference import predict_proba_batched
from evaluation.metrics import positive_class_probs

_REPO = Path(__file__).resolve().parent.parent
_CONFIG = _REPO / "configs" / "default.yaml"

_cfg: dict[str, Any] | None = None
_artifact: dict[str, Any] | None = None


@asynccontextmanager
async def lifespan(app):
    app.state.limits = Limits()
    _load()
    try:
        yield
    finally:
        tasks = list(app.state.limits.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title="Customer Targeting Intelligence", version="1.2.0", lifespan=lifespan)
app.add_middleware(Admission)


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    return JSONResponse(status_code=422, content={"detail": "Check feature values and row limits. Use /jobs for larger cohorts."})


Row = Annotated[dict[str, FiniteFloat], Field(min_length=1, max_length=32)]


class FeaturePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: Row


class BatchFeaturePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[Row] = Field(min_length=1, max_length=SYNC_ROWS)


class SimulateCampaignPayload(BatchFeaturePayload):
    budget: int = Field(ge=0, le=JOB_ROWS)
    strategy: Literal["threshold", "top_k"]
    actual_outcomes: list[Literal[0, 1]] | None = Field(None, max_length=SYNC_ROWS)


class BatchJob(BatchFeaturePayload):
    rows: list[Row] = Field(min_length=1, max_length=JOB_ROWS)


class CampaignJob(SimulateCampaignPayload):
    rows: list[Row] = Field(min_length=1, max_length=JOB_ROWS)
    actual_outcomes: list[Literal[0, 1]] | None = Field(None, max_length=JOB_ROWS)


def _load() -> None:
    global _cfg, _artifact
    import joblib

    _cfg = load_config(_CONFIG)
    path = _cfg["paths"]["model_artifact"]
    if not path.is_file():
        raise RuntimeError(
            f"Model artifact missing at {path}. Run `python run.py` from the repository root first."
        )
    _artifact = joblib.load(path)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _frame_from_rows(rows: list[dict[str, float]]) -> pd.DataFrame:
    assert _artifact is not None
    cols = list(_artifact["feature_columns"])
    for i, row in enumerate(rows):
        missing = [c for c in cols if c not in row]
        if missing:
            raise HTTPException(status_code=400, detail=f"Row {i}: missing keys {missing}")
    mat = [[float(r[c]) for c in cols] for r in rows]
    return pd.DataFrame(mat, columns=cols)


def predict(body: FeaturePayload) -> dict[str, float]:
    if _artifact is None:
        _load()
    assert _artifact is not None
    cols = list(_artifact["feature_columns"])
    missing = [c for c in cols if c not in body.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing feature keys: {missing}")
    row = [[float(body.features[c]) for c in cols]]
    X = pd.DataFrame(row, columns=cols)
    prob = float(positive_class_probs(_artifact["pipeline"], X)[0])
    return {"probability": prob}


def predict_batch(body: BatchFeaturePayload) -> dict[str, list[float]]:
    """Vectorized scoring with optional chunked/parallel inference from config."""
    if _artifact is None:
        _load()
    assert _artifact is not None and _cfg is not None
    X = _frame_from_rows(body.rows)
    chunk = int(_cfg["inference"]["batch_chunk_size"])
    n_jobs = int(_cfg["inference"]["parallel_chunk_jobs"])
    probs = predict_proba_batched(_artifact["pipeline"], X, chunk_size=chunk, n_jobs=n_jobs)
    return {"probabilities": probs.tolist()}


def decide(body: FeaturePayload) -> dict[str, str | float | bool]:
    if _artifact is None:
        _load()
    assert _artifact is not None
    cols = list(_artifact["feature_columns"])
    missing = [c for c in cols if c not in body.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing feature keys: {missing}")
    row = [[float(body.features[c]) for c in cols]]
    X = pd.DataFrame(row, columns=cols)
    prob = float(positive_class_probs(_artifact["pipeline"], X)[0])
    t1 = float(_artifact["t1"])
    t2 = float(_artifact["t2"])
    decision = str(apply_policy(np.array([prob]), t1, t2)[0])
    structured = explain_decision_structured(prob, t1, t2)
    return {
        "probability": prob,
        "decision": decision,
        "reason_code": structured["reason_code"],
        "reason": structured["reason"],
        "threshold_comparison": structured["threshold_comparison"],
        "below_t1": structured["below_t1"],
        "between_t1_and_t2": structured["between_t1_and_t2"],
        "at_or_above_t2": structured["at_or_above_t2"],
    }


def simulate_campaign_endpoint(body: SimulateCampaignPayload) -> dict[str, Any]:
    if _artifact is None:
        _load()
    assert _artifact is not None and _cfg is not None
    if body.actual_outcomes is not None and len(body.actual_outcomes) != len(body.rows):
        raise HTTPException(
            status_code=400,
            detail="actual_outcomes length must match rows when provided",
        )
    X = _frame_from_rows(body.rows)
    chunk = int(_cfg["inference"]["batch_chunk_size"])
    n_jobs = int(_cfg["inference"]["parallel_chunk_jobs"])
    probs = predict_proba_batched(_artifact["pipeline"], X, chunk_size=chunk, n_jobs=n_jobs)
    t1 = float(_artifact["t1"])
    t2 = float(_artifact["t2"])
    y_true = np.asarray(body.actual_outcomes, dtype=np.int32) if body.actual_outcomes is not None else None
    result = simulate_campaign(
        probs,
        _cfg,
        t1,
        t2,
        body.strategy,
        body.budget,
        y_true=y_true,
    )
    return result

def check_payload(body):
    rows = [body.features] if isinstance(body, FeaturePayload) else body.rows
    columns = set(_artifact["feature_columns"])
    if any(row.keys() != columns for row in rows):
        raise HTTPException(400, "Use exactly the configured feature columns")
    labels = getattr(body, "actual_outcomes", None)
    if labels is not None and len(labels) != len(rows):
        raise HTTPException(400, "Outcome count must match row count")


async def score(request, function, body):
    check_payload(body)
    limits = request.app.state.limits
    owner = request.state.owner
    limits.reserve(owner)
    return await limits.run(owner, function, body)


@app.post("/predict")
async def single(request: Request, body: FeaturePayload):
    return await score(request, predict, body)


@app.post("/decide")
async def decision(request: Request, body: FeaturePayload):
    return await score(request, decide, body)


@app.post("/predict_batch")
async def batch(request: Request, body: BatchFeaturePayload):
    return await score(request, predict_batch, body)


@app.post("/simulate_campaign")
async def campaign(request: Request, body: SimulateCampaignPayload):
    return await score(request, simulate_campaign_endpoint, body)


@app.post("/jobs/predict_batch", status_code=202)
async def submit_batch(request: Request, body: BatchJob):
    check_payload(body)
    return request.app.state.limits.submit(request.state.owner, predict_batch, body)


@app.post("/jobs/simulate_campaign", status_code=202)
async def submit_campaign(request: Request, body: CampaignJob):
    check_payload(body)
    return request.app.state.limits.submit(request.state.owner, simulate_campaign_endpoint, body)


@app.get("/jobs/{job_id}")
async def get_result(request: Request, job_id: str):
    current = request.app.state.limits.jobs.get(request.state.owner)
    if not current or current[0] != job_id:
        raise HTTPException(404, "Job unavailable")
    return JSONResponse(current[1], headers={"Cache-Control": "private, no-store"})
