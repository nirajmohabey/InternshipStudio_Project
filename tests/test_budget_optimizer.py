"""Budget cap on validation contacts influences selected (t1, t2)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from configs import load_config
from decision_engine.threshold_optimizer import contact_count, optimize_thresholds


def test_contact_count_matches_policy():
    p = np.array([0.1, 0.3, 0.5, 0.7])
    assert contact_count(p, 0.25, 0.6) == 3


def test_feasible_budget_respects_cap_when_grid_allows():
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "configs" / "default.yaml")
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 400)
    prob = rng.random(400)

    cfg_tight = deepcopy(cfg)
    cfg_tight["targeting_budget"] = {"enabled": True, "max_contact_fraction": 0.08}

    result = optimize_thresholds(y, prob, cfg_tight)
    cap = result["max_contacts_limit"]
    assert cap is not None
    bc = result.get("budget_constrained") or {}
    if "budget_relaxation_note" not in bc:
        assert result["n_contacts_validation"] <= cap
