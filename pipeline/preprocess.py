"""Build feature matrix and target vector (drops / column order only — scaling in sklearn Pipeline)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_xy(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Drop configured columns; return X, y (1d int 0/1), and customer ids for reporting."""
    drop_cols = list(config["data"]["drop_columns"])
    target = config["data"]["target_column"]
    feature_cols = list(config["features"]["columns"])
    id_col = config["data"].get("id_column")

    if id_col and id_col in df.columns:
        ids = pd.to_numeric(df[id_col], errors="coerce").fillna(-1).astype(np.int64).values
    else:
        ids = np.arange(len(df), dtype=np.int64)

    data = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    if target not in data.columns:
        raise ValueError(f"Target column missing: {target}")

    missing_x = [c for c in feature_cols if c not in data.columns]
    if missing_x:
        raise ValueError(f"Feature columns missing after drop: {missing_x}")

    X = data[feature_cols].astype(np.float64).reset_index(drop=True)
    y = data[target].astype(np.int64).values.ravel()
    return X, y, ids
