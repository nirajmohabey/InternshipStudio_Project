"""Interpretability smoke: pipelines expose RF importance and LR coefficients."""

from __future__ import annotations

from pathlib import Path

from configs import load_config
from evaluation.interpretability import build_interpretability_report
from models.train import build_logistic_pipeline, build_random_forest_pipeline
import numpy as np
import pandas as pd


def _tiny_xy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "Age": rng.integers(25, 60, 80),
            "Income": rng.integers(20, 120, 80),
            "Family": rng.integers(1, 4, 80),
            "CCAvg": rng.random(80) * 3,
            "Education": rng.integers(1, 4, 80),
            "Mortgage": rng.integers(0, 100, 80),
            "Securities Account": rng.integers(0, 2, 80),
            "CD Account": rng.integers(0, 2, 80),
            "Online": rng.integers(0, 2, 80),
            "CreditCard": rng.integers(0, 2, 80),
        }
    )
    y = rng.integers(0, 2, 80)
    return X, y


def test_interpretability_report():
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "configs" / "default.yaml")
    X, y = _tiny_xy()
    plr = build_logistic_pipeline(cfg)
    prf = build_random_forest_pipeline(cfg)
    plr.fit(X, y)
    prf.fit(X, y)
    rep = build_interpretability_report({"logistic_regression": plr, "random_forest": prf}, top_n=5)
    assert rep["logistic_regression"] is not None
    assert len(rep["logistic_regression"]["top_features_by_abs_coefficient"]) <= 5
    assert rep["random_forest"] is not None
    assert len(rep["random_forest"]["top_features"]) <= 5
