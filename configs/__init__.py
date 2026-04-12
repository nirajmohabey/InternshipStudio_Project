"""Configuration loading: YAML + resolved absolute paths (no hardcoded filesystem paths in modules)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """
    Load YAML from an explicit path (typically repo_root / 'configs/default.yaml').
    Repository root = parent directory of 'configs/'.
    """
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open(encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    if path.parent.name != "configs":
        raise ValueError(f"Config file must live under a 'configs/' directory; got {path}")

    root = path.parent.parent
    cfg["_project_root"] = root
    cfg["_config_path"] = path

    rel_data = cfg["paths"]["data_relative"]
    rel_out = cfg["paths"]["outputs_dir_relative"]
    rel_model = cfg["paths"]["model_artifact_relative"]

    cfg["paths"]["data"] = (root / rel_data).resolve()
    cfg["paths"]["outputs_dir"] = (root / rel_out).resolve()
    cfg["paths"]["model_artifact"] = (root / rel_model).resolve()

    return cfg
