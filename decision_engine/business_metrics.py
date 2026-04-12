"""Campaign economics: model policy vs random / none / full baseline (vectorized)."""

from __future__ import annotations

from typing import Any

import numpy as np

from decision_engine.policy import HIGH_PRIORITY_CALL, MARKETING_EMAIL, NO_ACTION, apply_policy


def _channel_costs(decisions: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Per-row contact spend for email vs call vs none."""
    biz = config["business"]
    c_email = float(biz["contact_cost_email"])
    c_call = float(biz["contact_cost_call"])
    out = np.zeros(len(decisions), dtype=np.float64)
    out[decisions == MARKETING_EMAIL] = c_email
    out[decisions == HIGH_PRIORITY_CALL] = c_call
    return out


def summarize_campaign(
    y_true: np.ndarray,
    decisions: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Single-scenario KPIs: targeted count, conversion among contacted, cost, revenue, profit, ROI."""
    y = np.asarray(y_true, dtype=np.int32).ravel()
    contacted = decisions != NO_ACTION
    n = len(y)
    n_targeted = int(np.sum(contacted))
    costs = _channel_costs(decisions, config)
    total_cost = float(np.sum(costs))
    conv_among_targeted = y[contacted] == 1
    conversions = int(np.sum(conv_among_targeted))
    conv_rate = float(conversions / n_targeted) if n_targeted else 0.0

    rev_per = float(config["business"]["revenue_per_conversion"])
    revenue = float(conversions * rev_per)
    net_profit = revenue - total_cost
    roi = float(net_profit / total_cost) if total_cost > 0 else None

    return {
        "n_customers": n,
        "n_targeted": n_targeted,
        "targeting_rate": float(n_targeted / n) if n else 0.0,
        "conversions_among_targeted": conversions,
        "conversion_rate_among_targeted": conv_rate,
        "total_campaign_cost": total_cost,
        "expected_revenue": revenue,
        "net_profit": net_profit,
        "roi": roi,
    }


def _random_policy_mask(y_true: np.ndarray, targeting_rate: float, seed: int) -> np.ndarray:
    """Bernoulli contact mask with fixed rate (same expected contacts as benchmark)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    k = int(round(n * targeting_rate))
    k = min(max(k, 0), n)
    idx = rng.choice(n, size=k, replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def random_benchmark(
    y_true: np.ndarray,
    targeting_rate: float,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Randomly target the same fraction as model; split contacts 50/50 email/call for cost realism."""
    y = np.asarray(y_true, dtype=np.int32).ravel()
    mask = _random_policy_mask(y, targeting_rate, seed)
    decisions = np.full(len(y), NO_ACTION, dtype=object)
    rng = np.random.default_rng(seed + 1)
    contacted_idx = np.where(mask)[0]
    if len(contacted_idx):
        half = rng.random(len(contacted_idx)) < 0.5
        decisions[contacted_idx[half]] = MARKETING_EMAIL
        decisions[contacted_idx[~half]] = HIGH_PRIORITY_CALL
    return summarize_campaign(y, decisions, config)


def no_targeting_benchmark(y_true: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    decisions = np.full(len(y_true), NO_ACTION, dtype=object)
    return summarize_campaign(np.asarray(y_true), decisions, config)


def full_targeting_benchmark(y_true: np.ndarray, config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Everyone gets email (conservative full-blast cost floor)."""
    n = len(y_true)
    decisions = np.full(n, MARKETING_EMAIL, dtype=object)
    return summarize_campaign(np.asarray(y_true), decisions, config)


def compare_strategies(
    y_true: np.ndarray,
    model_probabilities: np.ndarray,
    t1: float,
    t2: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Model tiered policy vs baselines on the same cohort (e.g. holdout test)."""
    y = np.asarray(y_true, dtype=np.int32).ravel()
    p = np.asarray(model_probabilities, dtype=np.float64).ravel()
    model_decisions = apply_policy(p, t1, t2)
    model_summary = summarize_campaign(y, model_decisions, config)
    rate = model_summary["targeting_rate"]
    seed = int(config["random_seed"])

    return {
        "model_tiered": model_summary,
        "random_same_volume": random_benchmark(y, rate, config, seed),
        "no_targeting": no_targeting_benchmark(y, config),
        "full_email_blast": full_targeting_benchmark(y, config, seed),
    }
