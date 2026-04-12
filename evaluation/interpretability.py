"""Post-hoc interpretability: Random Forest importance + Logistic Regression coefficients (transformed feature space)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _feature_names_after_preprocess(pipe: Pipeline) -> list[str]:
    pre = pipe.named_steps["preprocess"]
    return list(pre.get_feature_names_out())


def random_forest_importance(pipe: Pipeline, top_n: int = 15) -> list[dict[str, Any]]:
    clf = pipe.named_steps["clf"]
    if not isinstance(clf, RandomForestClassifier):
        return []
    names = _feature_names_after_preprocess(pipe)
    imp = clf.feature_importances_
    order = np.argsort(-imp)
    top_n = min(top_n, len(names))
    return [
        {"feature": names[i], "importance": float(imp[i]), "rank": r + 1}
        for r, i in enumerate(order[:top_n])
    ]


def logistic_coefficients(pipe: Pipeline, top_n: int = 15) -> list[dict[str, Any]]:
    clf = pipe.named_steps["clf"]
    if not isinstance(clf, LogisticRegression):
        return []
    names = _feature_names_after_preprocess(pipe)
    coef = np.asarray(clf.coef_[0])
    abs_c = np.abs(coef)
    order = np.argsort(-abs_c)
    top_n = min(top_n, len(names))
    return [
        {
            "feature": names[i],
            "coefficient": float(coef[i]),
            "abs_coefficient": float(abs_c[i]),
            "rank": r + 1,
        }
        for r, i in enumerate(order[:top_n])
    ]


def build_interpretability_report(
    pipelines: dict[str, Pipeline],
    top_n: int = 15,
) -> dict[str, Any]:
    """Collect RF (if present) and LR (if present) explanations from fitted pipelines."""
    report: dict[str, Any] = {
        "random_forest": None,
        "logistic_regression": None,
    }
    if "random_forest" in pipelines:
        report["random_forest"] = {
            "top_features": random_forest_importance(pipelines["random_forest"], top_n=top_n),
        }
    if "logistic_regression" in pipelines:
        report["logistic_regression"] = {
            "top_features_by_abs_coefficient": logistic_coefficients(
                pipelines["logistic_regression"],
                top_n=top_n,
            ),
        }
    return report
