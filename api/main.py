"""FastAPI service: scoring, tiered decisions, and budgeted campaign simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from configs import load_config
from decision_engine.campaign_simulation import simulate_campaign
from decision_engine.policy import apply_policy, explain_decision_structured
from evaluation.inference import predict_proba_batched
from evaluation.metrics import positive_class_probs

_REPO = Path(__file__).resolve().parent.parent
_CONFIG = _REPO / "configs" / "default.yaml"

_cfg: dict[str, Any] | None = None
_artifact: dict[str, Any] | None = None

app = FastAPI(title="Customer Targeting Intelligence", version="1.1.0")


class FeaturePayload(BaseModel):
    features: dict[str, float] = Field(..., description="Keyed by configured feature column names")


class BatchFeaturePayload(BaseModel):
    rows: list[dict[str, float]] = Field(..., min_length=1, description="Each dict: feature name -> value")


class SimulateCampaignPayload(BaseModel):
    budget: int = Field(..., ge=0, description="Max contacts (top_k k, or threshold cap)")
    strategy: Literal["threshold", "top_k"]
    rows: list[dict[str, float]] = Field(..., min_length=1)
    actual_outcomes: list[int] | None = Field(
        default=None,
        description="Optional 0/1 labels aligned to rows for realized KPIs",
    )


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


@app.on_event("startup")
def startup() -> None:
    _load()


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


@app.post("/predict")
def predict(body: FeaturePayload) -> dict[str, float]:
    assert _artifact is not None
    cols = list(_artifact["feature_columns"])
    missing = [c for c in cols if c not in body.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing feature keys: {missing}")
    row = [[float(body.features[c]) for c in cols]]
    X = pd.DataFrame(row, columns=cols)
    prob = float(positive_class_probs(_artifact["pipeline"], X)[0])
    return {"probability": prob}


@app.post("/predict_batch")
def predict_batch(body: BatchFeaturePayload) -> dict[str, list[float]]:
    """Vectorized scoring with optional chunked/parallel inference from config."""
    assert _artifact is not None and _cfg is not None
    X = _frame_from_rows(body.rows)
    chunk = int(_cfg["inference"]["batch_chunk_size"])
    n_jobs = int(_cfg["inference"]["parallel_chunk_jobs"])
    probs = predict_proba_batched(_artifact["pipeline"], X, chunk_size=chunk, n_jobs=n_jobs)
    return {"probabilities": probs.tolist()}


@app.post("/decide")
def decide(body: FeaturePayload) -> dict[str, str | float | bool]:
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


@app.post("/simulate_campaign")
def simulate_campaign_endpoint(body: SimulateCampaignPayload) -> dict[str, Any]:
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
