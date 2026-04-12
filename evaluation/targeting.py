"""Top-k ranking metrics and comparison of threshold-tier vs volume-capped top-k targeting."""

from __future__ import annotations

from typing import Any

import numpy as np

from decision_engine.policy import HIGH_PRIORITY_CALL, MARKETING_EMAIL, NO_ACTION, apply_policy


def top_k_selection(probabilities: np.ndarray, k: int) -> np.ndarray:
    """
    Return a boolean mask: True for the k highest-probability rows (ties broken by stable sort).
    """
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    n = len(p)
    k = min(max(int(k), 0), n)
    mask = np.zeros(n, dtype=bool)
    if k == 0 or n == 0:
        return mask
    idx = np.argsort(-p, kind="stable")[:k]
    mask[idx] = True
    return mask


def top_k_indices(probabilities: np.ndarray, k: int) -> np.ndarray:
    """Indices of top-k rows by descending probability (stable tie-break by lower index)."""
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    n = len(p)
    k = min(max(int(k), 0), n)
    if k == 0:
        return np.array([], dtype=np.int64)
    order = np.argsort(-p, kind="stable")
    return order[:k]


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Precision among the k highest predicted probabilities."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    mask = top_k_selection(y_prob, k)
    if not np.any(mask):
        return 0.0
    return float(np.mean(y_true[mask] == 1))


def recall_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Recall: fraction of all positives captured in the top-k set."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    pos = int(np.sum(y_true == 1))
    if pos == 0:
        return 0.0
    mask = top_k_selection(y_prob, k)
    tp_in_k = int(np.sum((y_true == 1) & mask))
    return float(tp_in_k / pos)


def decisions_top_k_volume(
    probabilities: np.ndarray,
    k: int,
    t1: float,
    t2: float,
) -> np.ndarray:
    """
    Contact exactly the top-k by score (unless k > n). Among contacted rows, assign
    email vs call using the same absolute thresholds as the tiered policy; if a row
    is pulled in by k but p < t1, use low-cost email (forced inclusion under volume target).
    """
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    n = len(p)
    decisions = np.full(n, NO_ACTION, dtype=object)
    k = min(max(int(k), 0), n)
    if k == 0:
        return decisions
    idx = top_k_indices(p, k)
    for i in idx:
        pi = p[i]
        if pi >= t2:
            decisions[i] = HIGH_PRIORITY_CALL
        elif pi >= t1:
            decisions[i] = MARKETING_EMAIL
        else:
            decisions[i] = MARKETING_EMAIL
    return decisions


def simulate_top_k_fractions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fractions: list[float],
    t1: float,
    t2: float,
) -> dict[str, Any]:
    """Precision@k, recall@k, and contact counts for each volume fraction."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    n = len(y_true)
    out: dict[str, Any] = {}
    for f in fractions:
        k = max(1, int(round(n * float(f))))
        key = f"top_{int(f * 100)}pct"
        out[key] = {
            "k": k,
            "precision_at_k": precision_at_k(y_true, y_prob, k),
            "recall_at_k": recall_at_k(y_true, y_prob, k),
            "n_contacted": k,
        }
    return out


def compare_threshold_vs_top_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    t1: float,
    t2: float,
    fractions: list[float],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Side-by-side tiered threshold policy vs fixed top-% volume policies (same economics)."""
    from decision_engine.business_metrics import summarize_campaign

    y = np.asarray(y_true, dtype=np.int32).ravel()
    p = np.asarray(y_prob, dtype=np.float64).ravel()
    n = len(y)

    thresh_dec = apply_policy(p, t1, t2)
    thresh_summary = summarize_campaign(y, thresh_dec, config)
    n_thresh_contacts = thresh_summary["n_targeted"]

    topk_block: dict[str, Any] = {}
    for f in fractions:
        k = max(1, int(round(n * float(f))))
        label = f"top_{int(f * 100)}pct"
        dec = decisions_top_k_volume(p, k, t1, t2)
        topk_block[label] = {
            "campaign": summarize_campaign(y, dec, config),
            "ranking_metrics": {
                "precision_at_k": precision_at_k(y, p, k),
                "recall_at_k": recall_at_k(y, p, k),
            },
        }

    return {
        "threshold_tiered_policy": {
            "summary": thresh_summary,
            "n_contacts": n_thresh_contacts,
        },
        "top_k_policies": topk_block,
        "note": "Top-k enforces exact volume; threshold policy enforces score cutoffs. Compare under the same cost model.",
    }
