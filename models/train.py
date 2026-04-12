"""Train baseline (Logistic Regression) and primary (Random Forest) with sklearn Pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation.metrics import positive_class_probs


def _build_preprocess(config: dict[str, Any]) -> ColumnTransformer:
    feats = list(config["features"]["columns"])
    scale_cols = [c for c in config["features"]["scale_columns"] if c in feats]
    pass_cols = [c for c in config["features"]["passthrough_columns"] if c in feats]
    missing = set(feats) - set(scale_cols) - set(pass_cols)
    if missing:
        raise ValueError(f"features.columns must partition into scale and passthrough; missing: {missing}")
    extra = (set(scale_cols) | set(pass_cols)) - set(feats)
    if extra:
        raise ValueError(f"scale/passthrough lists contain unknown features: {extra}")

    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), scale_cols),
            ("pass", "passthrough", pass_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_logistic_pipeline(config: dict[str, Any]) -> Pipeline:
    mc = config["models"]["logistic_regression"]
    pre = _build_preprocess(config)
    seed = int(config["random_seed"])
    clf = LogisticRegression(
        class_weight=mc["class_weight"],
        max_iter=int(mc["max_iter"]),
        solver=mc["solver"],
        C=float(mc["C"]),
        random_state=seed,
    )
    return Pipeline([("preprocess", pre), ("clf", clf)])


def build_random_forest_pipeline(config: dict[str, Any]) -> Pipeline:
    mc = config["models"]["random_forest"]
    pre = _build_preprocess(config)
    seed = int(config["random_seed"])
    clf = RandomForestClassifier(
        class_weight=mc["class_weight"],
        n_estimators=int(mc["n_estimators"]),
        max_depth=int(mc["max_depth"]),
        min_samples_leaf=int(mc["min_samples_leaf"]),
        n_jobs=int(mc["n_jobs"]),
        random_state=seed,
    )
    return Pipeline([("preprocess", pre), ("clf", clf)])


def _val_scores(
    pipe: Pipeline,
    X_val: Any,
    y_val: np.ndarray,
    pos_label: int = 1,
) -> dict[str, float]:
    proba = positive_class_probs(pipe, X_val)
    roc = float(roc_auc_score(y_val, proba))
    pred = (proba >= 0.5).astype(np.int32)
    f1 = float(f1_score(y_val, pred, pos_label=pos_label, zero_division=0))
    return {"roc_auc": roc, "f1_positive": f1}


def train_models(
    X_train: Any,
    y_train: np.ndarray,
    X_val: Any,
    y_val: np.ndarray,
    config: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """
    Fit LR and RF pipelines; select best by validation ROC-AUC, tie-break F1 (positive class).
    Returns (artifacts dict, winning model name).
    """
    pipelines = {
        "logistic_regression": build_logistic_pipeline(config),
        "random_forest": build_random_forest_pipeline(config),
    }
    metrics: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        metrics[name] = _val_scores(pipe, X_val, y_val)
        fitted[name] = pipe

    primary = config["models"]["selection"]["primary_metric"]
    tie = config["models"]["selection"]["tie_break_metric"]

    def sort_key(n: str) -> tuple[float, float]:
        return (metrics[n][primary], metrics[n][tie])

    best_name = max(metrics.keys(), key=sort_key)
    artifacts = {
        "pipelines": fitted,
        "val_metrics": metrics,
        "best_model": best_name,
    }
    return artifacts, best_name
