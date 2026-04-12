"""Top-k selection, precision/recall@k, threshold vs top-k comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from configs import load_config
from evaluation.targeting import (
    compare_threshold_vs_top_k,
    precision_at_k,
    recall_at_k,
    top_k_indices,
    top_k_selection,
)


def test_top_k_selection_mask():
    p = np.array([0.1, 0.9, 0.5, 0.2])
    m = top_k_selection(p, 2)
    assert m.sum() == 2
    assert m[1] and m[2]


def test_top_k_indices_order():
    p = np.array([0.3, 0.8, 0.5])
    idx = top_k_indices(p, 2)
    assert set(idx.tolist()) == {1, 2}


def test_precision_recall_at_k():
    y = np.array([0, 1, 0, 1, 1])
    pr = np.array([0.1, 0.9, 0.2, 0.8, 0.5])
    assert precision_at_k(y, pr, 2) == 1.0
    assert recall_at_k(y, pr, 2) == pytest.approx(2 / 3)


def test_compare_threshold_vs_top_k_smoke():
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "configs" / "default.yaml")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)
    out = compare_threshold_vs_top_k(y, p, 0.2, 0.6, [0.1, 0.2], cfg)
    assert "threshold_tiered_policy" in out
    assert "top_10pct" in out["top_k_policies"]
