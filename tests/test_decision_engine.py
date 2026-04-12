"""Decision policy, cost vectorization equivalence, business aggregates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from configs import load_config
from decision_engine.policy import HIGH_PRIORITY_CALL, MARKETING_EMAIL, NO_ACTION, apply_policy
from decision_engine.threshold_optimizer import expected_misallocation_cost, vectorized_expected_cost
from decision_engine.business_metrics import summarize_campaign


@pytest.fixture
def config():
    root = Path(__file__).resolve().parent.parent
    return load_config(root / "configs" / "default.yaml")


def test_policy_tiers_ordering():
    p = np.array([0.0, 0.1, 0.35, 0.8])
    d = apply_policy(p, t1=0.2, t2=0.5)
    assert d[0] == NO_ACTION and d[1] == NO_ACTION
    assert d[2] == MARKETING_EMAIL
    assert d[3] == HIGH_PRIORITY_CALL


def test_vectorized_cost_matches_loop(config):
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 200)
    pr = rng.random(200)
    t1, t2 = 0.2, 0.55
    a = expected_misallocation_cost(y, pr, t1, t2, config)
    b = vectorized_expected_cost(y, pr, t1, t2, config)
    assert abs(a - b) < 1e-9


def test_summarize_campaign_zero_contacts(config):
    y = np.array([0, 1, 0, 1])
    decisions = np.array([NO_ACTION] * 4, dtype=object)
    s = summarize_campaign(y, decisions, config)
    assert s["n_targeted"] == 0
    assert s["total_campaign_cost"] == 0.0
