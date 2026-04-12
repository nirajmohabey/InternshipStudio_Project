"""Load dataset and validate schema (fail fast)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load CSV from resolved path in config."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    return df


def validate_schema(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Require all configured columns; drop rows with missing target or features."""
    required = list(config["data"]["required_columns"])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    target = config["data"]["target_column"]
    feature_cols = list(config["features"]["columns"])

    df = df.copy()
    id_col = config["data"].get("id_column")
    if id_col and id_col in df.columns:
        df[id_col] = pd.to_numeric(df[id_col], errors="coerce")

    subset = [target] + [c for c in feature_cols if c in df.columns]
    before = len(df)
    df = df.dropna(subset=[target])
    df = df.dropna(subset=feature_cols)
    dropped = before - len(df)
    if dropped:
        # Surface data quality without failing (config-driven behavior could be strict mode)
        pass

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=feature_cols)

    return df
