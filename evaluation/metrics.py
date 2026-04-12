"""Classification metrics: ROC-AUC from predict_proba, precision@k, optional calibration bins."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from evaluation.targeting import precision_at_k


def positive_class_probs(model: Any, X: Any) -> np.ndarray:
    """Extract P(class=1); requires predict_proba."""
    proba = model.predict_proba(X)
    if proba.shape[1] < 2:
        raise ValueError("Model must expose binary predict_proba with two columns")
    return proba[:, 1].astype(np.float64, copy=False)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """ROC-AUC always uses y_prob (scores), never hard predictions."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred).ravel()

    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = None
    try:
        p, r, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = float(auc(r, p))
    except Exception:
        pr_auc = None

    out: dict[str, Any] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_positive": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_positive": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_positive": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    return out


def precision_at_k_fractions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fractions: list[float],
) -> dict[str, float]:
    n = len(y_true)
    return {f"p_at_{int(f * 100)}pct": precision_at_k(y_true, y_prob, max(1, int(round(n * f)))) for f in fractions}


def calibration_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int,
) -> dict[str, Any]:
    """Reliability bins: mean predicted prob vs fraction of positives per bin."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    return {
        "n_bins": n_bins,
        "bin_mean_predicted_prob": prob_pred.tolist(),
        "bin_fraction_positives": prob_true.tolist(),
    }
