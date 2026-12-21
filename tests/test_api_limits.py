import asyncio
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import limits, main
from evaluation.inference import predict_proba_batched


def auth(letter="a"):
    return {"Authorization": "Bearer " + letter * 32}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SCORING_CLIENT_KEYS", "a" * 32 + "," + "b" * 32)
    monkeypatch.setattr(main, "_load", lambda: None)
    monkeypatch.setattr(main, "_artifact", {"feature_columns": ["age"]})

    async def synthetic(fn, body, *, cancellable):
        assert cancellable
        return {"count": len(body.rows)}

    monkeypatch.setattr(limits.to_process, "run_sync", synthetic)
    with TestClient(main.app) as session:
        yield session


def test_auth_and_row_limits(client):
    payload = {"rows": [{"age": 42}] * 512}
    assert client.post("/predict_batch", json=payload).status_code == 401
    assert client.post("/predict_batch", json=payload, headers=auth()).json() == {"count": 512}
    payload["rows"].append({"age": 40})
    assert client.post("/predict_batch", json=payload, headers=auth()).status_code == 422
    assert client.post("/jobs/predict_batch", json={"rows": payload["rows"] * 4}, headers=auth()).status_code == 422


def test_payload_size_before_json(client):
    headers = dict(auth(), **{"Content-Type": "application/json"})
    for data in (b"x" * 262145, iter([b"a" * 170000, b"b" * 100000])):
        assert client.post("/predict_batch", content=data, headers=headers).status_code == 413


def test_outcome_limits(client):
    body = {"rows": [{"age": 30}], "actual_outcomes": [0] * 513, "strategy": "top_k", "budget": 1}
    assert client.post("/simulate_campaign", headers=auth(), json=body).status_code == 422
    body["actual_outcomes"] = [0, 1]
    assert client.post("/simulate_campaign", headers=auth(), json=body).status_code == 400


def test_job_owner(client):
    response = client.post("/jobs/predict_batch", headers=auth(), json={"rows": [{"age": 20}] * 800})
    assert response.status_code == 202
    url = "/jobs/" + response.json()["job_id"]
    assert client.get(url, headers=auth("b")).status_code == 404
    for _ in range(5):
        status = client.get(url, headers=auth()).json()
        if status["status"] == "complete":
            break
        time.sleep(0.02)
    assert status["result"]["count"] == 800


def test_rate_per_client(client, monkeypatch):
    monkeypatch.setattr(limits, "MAX_CALLS", 1)
    assert client.get("/jobs/missing", headers=auth()).status_code == 404
    assert client.get("/jobs/missing", headers=auth()).status_code == 429
    assert client.get("/jobs/missing", headers=auth("b")).status_code == 404


def test_timeout_and_release(client, monkeypatch):
    async def slow(*args, **kwargs):
        await asyncio.sleep(1)

    monkeypatch.setattr(limits.to_process, "run_sync", slow)
    monkeypatch.setattr(limits, "TIMEOUT", 0.02)
    response = client.post("/predict_batch", json={"rows": [{"age": 10}]}, headers=auth())
    assert response.status_code == 504
    assert not main.app.state.limits.active


def test_slots(client):
    admission = main.app.state.limits
    admission.reserve("one")
    with pytest.raises(main.HTTPException):
        admission.reserve("one")
    admission.reserve("two")
    with pytest.raises(main.HTTPException):
        admission.reserve("three")


def test_single_worker_really_chunks():
    sizes = []

    class Model:
        def predict_proba(self, X):
            sizes.append(len(X))
            return np.column_stack((1-X, X))

    values = np.arange(11) / 11
    actual = predict_proba_batched(Model(), values, chunk_size=4, n_jobs=1)
    assert sizes == [4, 4, 3]
    np.testing.assert_allclose(actual, values)
