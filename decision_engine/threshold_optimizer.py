"""Grid search for (t1, t2): misallocation cost minimization + optional validation contact budget."""

from __future__ import annotations

from typing import Any

import numpy as np

from decision_engine.policy import HIGH_PRIORITY_CALL, MARKETING_EMAIL, NO_ACTION, apply_policy


def contact_count(probabilities: np.ndarray, t1: float, t2: float) -> int:
    """Number of rows with any contact (email or call): p >= t1."""
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    return int(np.sum(p >= t1))


def expected_misallocation_cost(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    t1: float,
    t2: float,
    config: dict[str, Any],
) -> float:
    """
    Additive cost model aligned with business.yaml-style economics:
    - False stimulation: contact (email/call) when y=0 → channel-specific contact cost
    - Missed conversion: y=1 but no_action → cost_false_negative (forgone revenue proxy)

    Does not double-count successful contacts (y=1 with email/call incur no penalty here);
    upside is captured separately in business_metrics net profit.
    """
    y = np.asarray(y_true).ravel().astype(np.int32)
    decisions = apply_policy(probabilities, t1, t2)
    biz = config["business"]

    c_email = float(biz["contact_cost_email"])
    c_call = float(biz["contact_cost_call"])
    c_fn = float(biz["cost_false_negative"])

    cost = 0.0
    for i in range(len(y)):
        a = decisions[i]
        if y[i] == 0:
            if a == MARKETING_EMAIL:
                cost += c_email
            elif a == HIGH_PRIORITY_CALL:
                cost += c_call
        elif y[i] == 1:
            if a == NO_ACTION:
                cost += c_fn
    return float(cost)


def vectorized_expected_cost(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    t1: float,
    t2: float,
    config: dict[str, Any],
) -> float:
    """Vectorized equivalent to expected_misallocation_cost (performance-critical in grid search)."""
    y = np.asarray(y_true, dtype=np.int32).ravel()
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    biz = config["business"]
    c_email = float(biz["contact_cost_email"])
    c_call = float(biz["contact_cost_call"])
    c_fn = float(biz["cost_false_negative"])

    low = p < t1
    mid = (p >= t1) & (p < t2)
    high = p >= t2

    cost = 0.0
    y0 = y == 0
    cost += np.sum(y0 & mid) * c_email
    cost += np.sum(y0 & high) * c_call
    cost += np.sum((y == 1) & low) * c_fn
    return float(cost)


def _max_contacts_from_config(n_val: int, config: dict[str, Any]) -> int | None:
    tb = config.get("targeting_budget", {})
    if not tb.get("enabled"):
        return None
    frac = float(tb["max_contact_fraction"])
    return max(0, int(np.floor(n_val * frac)))


def optimize_thresholds(
    y_val: np.ndarray,
    val_probabilities: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Unconstrained: minimize expected misallocation cost on validation grid.
    If targeting_budget.enabled: pick among pairs with validation contacts <= cap;
    if none exist on the grid, fall back to the pair with the smallest contact count, then lowest cost.
    """
    t1s = [float(x) for x in config["threshold_search"]["t1_values"]]
    t2s = [float(x) for x in config["threshold_search"]["t2_values"]]

    grid: list[dict[str, Any]] = []
    for t1 in t1s:
        for t2 in t2s:
            if t1 >= t2:
                continue
            c = vectorized_expected_cost(y_val, val_probabilities, t1, t2, config)
            cnt = contact_count(val_probabilities, t1, t2)
            grid.append(
                {
                    "t1": t1,
                    "t2": t2,
                    "expected_misallocation_cost": c,
                    "n_contacts_val": cnt,
                }
            )

    if not grid:
        raise ValueError("No valid (t1, t2) pairs; check threshold_search grids.")

    unconstrained = min(grid, key=lambda d: d["expected_misallocation_cost"])
    max_c = _max_contacts_from_config(len(y_val), config)

    budget_constrained: dict[str, Any] | None = None
    operating_mode = "unconstrained"
    operating = dict(unconstrained)

    if max_c is not None:
        operating_mode = "budget_constrained"
        feasible = [d for d in grid if d["n_contacts_val"] <= max_c]
        if feasible:
            budget_constrained = dict(
                min(
                    feasible,
                    key=lambda d: (d["expected_misallocation_cost"], d["n_contacts_val"]),
                )
            )
        else:
            min_cnt = min(d["n_contacts_val"] for d in grid)
            candidates = [d for d in grid if d["n_contacts_val"] == min_cnt]
            picked = min(candidates, key=lambda d: d["expected_misallocation_cost"])
            budget_constrained = {
                **picked,
                "budget_relaxation_note": (
                    "No (t1,t2) on grid satisfied contact cap; using minimum-contact grid point "
                    f"(n_contacts_val={picked['n_contacts_val']}, cap={max_c})."
                ),
            }
        operating = {k: v for k, v in budget_constrained.items() if k != "budget_relaxation_note"}

    return {
        "operating_mode": operating_mode,
        "optimal_t1": float(operating["t1"]),
        "optimal_t2": float(operating["t2"]),
        "optimal_expected_misallocation_cost": float(operating["expected_misallocation_cost"]),
        "n_contacts_validation": int(operating["n_contacts_val"]),
        "unconstrained": {
            "t1": float(unconstrained["t1"]),
            "t2": float(unconstrained["t2"]),
            "expected_misallocation_cost": float(unconstrained["expected_misallocation_cost"]),
            "n_contacts_val": int(unconstrained["n_contacts_val"]),
        },
        "budget_constrained": budget_constrained,
        "max_contacts_limit": max_c,
        "grid_results": sorted(grid, key=lambda d: d["expected_misallocation_cost"])[:20],
    }
