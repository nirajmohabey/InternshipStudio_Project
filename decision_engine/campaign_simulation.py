"""Campaign-level simulation from scores: budget caps, threshold vs top-k, expected vs realized KPIs."""

from __future__ import annotations

from typing import Any

import numpy as np

from decision_engine.business_metrics import summarize_campaign
from decision_engine.policy import HIGH_PRIORITY_CALL, MARKETING_EMAIL, NO_ACTION, apply_policy
from evaluation.targeting import decisions_top_k_volume


def _expected_conversions(contact_mask: np.ndarray, probabilities: np.ndarray) -> float:
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    m = np.asarray(contact_mask, dtype=bool).ravel()
    return float(np.sum(p[m]))


def _threshold_decisions_with_budget_cap(
    probabilities: np.ndarray,
    t1: float,
    t2: float,
    budget: int | None,
) -> np.ndarray:
    """Tiered policy; if contacts exceed budget, keep only the highest-probability contacts up to budget."""
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    n = len(p)
    d = apply_policy(p, t1, t2)
    if budget is None:
        return d
    contacted = d != NO_ACTION
    n_c = int(np.sum(contacted))
    if n_c <= budget:
        return d
    idx = np.flatnonzero(contacted)
    sub_p = p[idx]
    order = idx[np.argsort(-sub_p, kind="stable")[:budget]]
    keep = np.zeros(n, dtype=bool)
    keep[order] = True
    out = np.full(n, NO_ACTION, dtype=object)
    for i in order:
        out[i] = d[i]
    return out


def simulate_campaign(
    probabilities: np.ndarray,
    config: dict[str, Any],
    t1: float,
    t2: float,
    strategy: str,
    budget: int | None,
    y_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    strategy: 'threshold' | 'top_k'
    budget: max contacts (required for top_k as k; for threshold caps volume after scoring).

    Without y_true: reports expected conversions (sum of p over contacted) and expected profit.
    With y_true: adds realized conversions, revenue, profit from summarize_campaign.
    """
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    n = len(p)
    strategy = strategy.lower().strip()
    biz = config["business"]
    rev = float(biz["revenue_per_conversion"])
    c_email = float(biz["contact_cost_email"])
    c_call = float(biz["contact_cost_call"])

    if strategy == "top_k":
        k = int(budget) if budget is not None else n
        k = min(max(k, 0), n)
        decisions = decisions_top_k_volume(p, k, t1, t2)
    elif strategy == "threshold":
        decisions = _threshold_decisions_with_budget_cap(p, t1, t2, budget)
    else:
        raise ValueError("strategy must be 'threshold' or 'top_k'")

    contacted = decisions != NO_ACTION
    n_contacted = int(np.sum(contacted))
    costs = np.zeros(n, dtype=np.float64)
    costs[decisions == MARKETING_EMAIL] = c_email
    costs[decisions == HIGH_PRIORITY_CALL] = c_call
    total_cost = float(np.sum(costs))

    exp_conv = _expected_conversions(contacted, p)
    exp_revenue = exp_conv * rev
    exp_profit = exp_revenue - total_cost

    breakdown = {
        "n_customers": n,
        "n_contacted": n_contacted,
        "n_email": int(np.sum(decisions == MARKETING_EMAIL)),
        "n_high_priority_call": int(np.sum(decisions == HIGH_PRIORITY_CALL)),
        "total_contact_cost": total_cost,
        "expected_conversions": exp_conv,
        "expected_revenue": exp_revenue,
        "expected_profit": exp_profit,
    }

    out: dict[str, Any] = {
        "strategy": strategy,
        "budget_applied": budget,
        "breakdown": breakdown,
    }

    if y_true is not None:
        y = np.asarray(y_true, dtype=np.int32).ravel()
        realized = summarize_campaign(y, decisions, config)
        out["realized"] = realized

    return out
