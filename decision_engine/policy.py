"""Three-tier decision policy + structured explanations (threshold comparison + business-facing reason)."""

from __future__ import annotations

import numpy as np

NO_ACTION = "no_action"
MARKETING_EMAIL = "marketing_email"
HIGH_PRIORITY_CALL = "high_priority_call"

REASON_LOW_ROI = "low_expected_roi"
REASON_BORDERLINE = "borderline_candidate"
REASON_HIGH_CONVERSION = "high_probability_of_conversion"


def apply_policy(probabilities: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """
    IF p < t1 → no_action
    IF t1 ≤ p < t2 → marketing_email
    IF p ≥ t2 → high_priority_call
    Requires t1 < t2 for a well-formed tier ordering.
    """
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    decisions = np.empty(p.shape[0], dtype=object)
    low = p < t1
    mid = (p >= t1) & (p < t2)
    high = p >= t2
    decisions[low] = NO_ACTION
    decisions[mid] = MARKETING_EMAIL
    decisions[high] = HIGH_PRIORITY_CALL
    return decisions


def apply_policy_vectorized(probabilities: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """Alias for apply_policy (explicit name for performance-sensitive call sites)."""
    return apply_policy(probabilities, t1, t2)


def _reason_for_tier(p: float, t1: float, t2: float) -> tuple[str, str]:
    if p < t1:
        return (
            REASON_LOW_ROI,
            "Low expected ROI: score below engagement floor; suppress contact spend.",
        )
    if p < t2:
        return (
            REASON_BORDERLINE,
            "Borderline candidate: score in mid band; favor low-cost digital touch over call.",
        )
    return (
        REASON_HIGH_CONVERSION,
        "High probability of conversion: score at or above call tier; prioritize high-touch outreach.",
    )


def explain_decision_structured(probability: float, t1: float, t2: float) -> dict[str, str | float]:
    """Probability, explicit threshold comparisons, and a concise business reason."""
    p = float(probability)
    code, reason = _reason_for_tier(p, t1, t2)
    return {
        "probability": p,
        "t1": float(t1),
        "t2": float(t2),
        "below_t1": p < t1,
        "between_t1_and_t2": (p >= t1) and (p < t2),
        "at_or_above_t2": p >= t2,
        "threshold_comparison": (
            f"p={p:.4f} vs t1={t1:.4f} (floor) and t2={t2:.4f} (call ceiling)"
        ),
        "reason_code": code,
        "reason": reason,
    }


def explain_decision(probability: float, t1: float, t2: float) -> str:
    """Single-line narrative (API backward compatibility)."""
    s = explain_decision_structured(probability, t1, t2)
    return f"{s['reason']} ({s['threshold_comparison']})"
