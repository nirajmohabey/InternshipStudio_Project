"""Model training: pipelines produce valid probabilities on synthetic data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from configs import load_config
from evaluation.metrics import positive_class_probs
from models.train import build_logistic_pipeline, train_models


@pytest.fixture
def config():
    root = Path(__file__).resolve().parent.parent
    return load_config(root / "configs" / "default.yaml")


def _synthetic(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "Age": rng.integers(25, 70, n),
            "Income": rng.integers(20, 200, n),
            "Family": rng.integers(1, 5, n),
            "CCAvg": rng.random(n) * 5,
            "Education": rng.integers(1, 4, n),
            "Mortgage": rng.integers(0, 300, n),
            "Securities Account": rng.integers(0, 2, n),
            "CD Account": rng.integers(0, 2, n),
            "Online": rng.integers(0, 2, n),
            "CreditCard": rng.integers(0, 2, n),
        }
    )
    z = (
        0.01 * (X["Income"] - 100)
        + 0.5 * (X["CCAvg"] - 2)
        + rng.normal(0, 1, n)
    )
    y = (z > 0).astype(np.int64)
    return X, y


def test_probabilities_in_unit_interval(config):
    X, y = _synthetic()
    tr = 240
    pipe = build_logistic_pipeline(config)
    pipe.fit(X.iloc[:tr], y[:tr])
    p = positive_class_probs(pipe, X.iloc[tr:])
    assert np.all(p >= 0) and np.all(p <= 1)


def test_train_models_selects(config):
    X, y = _synthetic(600)
    pipe_lr = build_logistic_pipeline(config)
    pipe_lr.fit(X.iloc[:300], y[:300])
    p = positive_class_probs(pipe_lr, X.iloc[300:450])
    assert p.shape == (150,)

    artifacts, best = train_models(
        X.iloc[:300],
        y[:300],
        X.iloc[300:450],
        y[300:450],
        config,
    )
    assert best in artifacts["pipelines"]
