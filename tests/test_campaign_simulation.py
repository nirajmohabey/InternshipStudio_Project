"""Campaign simulation: expected profit path without labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from configs import load_config
from decision_engine.campaign_simulation import simulate_campaign


def test_simulate_top_k_expected_breakdown():
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "configs" / "default.yaml")
    p = np.array([0.9, 0.1, 0.55, 0.05])
    out = simulate_campaign(p, cfg, t1=0.2, t2=0.7, strategy="top_k", budget=2, y_true=None)
    assert out["strategy"] == "top_k"
    assert out["breakdown"]["n_contacted"] == 2
    assert "expected_profit" in out["breakdown"]
