"""Stratified train / validation / test split (no leakage — split before any fit)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_train_val_test(
    X: pd.DataFrame,
    y: np.ndarray,
    ids: np.ndarray,
    config: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """60/20/20 stratified by default; fractions from config. Splits ids in lockstep (no leakage)."""
    seed = int(config["random_seed"])
    tr = float(config["split"]["train_fraction"])
    va = float(config["split"]["val_fraction"])
    te = float(config["split"]["test_fraction"])
    if abs(tr + va + te - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1.0")

    stratify = y if config["split"].get("stratify", True) else None

    X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
        X,
        y,
        ids,
        train_size=tr,
        random_state=seed,
        stratify=stratify,
    )
    ratio_val = va / (va + te)
    strat_temp = y_temp if stratify is not None else None
    X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
        X_temp,
        y_temp,
        id_temp,
        train_size=ratio_val,
        random_state=seed,
        stratify=strat_temp,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, id_train, id_val, id_test
