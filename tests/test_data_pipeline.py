"""Data pipeline: schema validation, X/y shapes, stratified split sizes."""

from __future__ import annotations

from pathlib import Path

import pytest

from configs import load_config
from pipeline.data_io import load_dataset, validate_schema
from pipeline.preprocess import build_xy
from pipeline.split import stratified_train_val_test


@pytest.fixture
def config():
    root = Path(__file__).resolve().parent.parent
    return load_config(root / "configs" / "default.yaml")


def test_load_and_validate(config):
    df = load_dataset(config["paths"]["data"])
    out = validate_schema(df, config)
    assert len(out) > 100
    assert config["data"]["target_column"] in out.columns


def test_build_xy_shape(config):
    df = validate_schema(load_dataset(config["paths"]["data"]), config)
    X, y, ids = build_xy(df, config)
    assert X.shape[0] == len(y) == len(ids)
    assert X.shape[1] == len(config["features"]["columns"])
    assert set(y.tolist()) <= {0, 1}


def test_split_fractions(config):
    df = validate_schema(load_dataset(config["paths"]["data"]), config)
    X, y, ids = build_xy(df, config)
    X_train, X_val, X_test, y_train, y_val, y_test, *_ = stratified_train_val_test(X, y, ids, config)
    n = len(y)
    assert len(y_train) + len(y_val) + len(y_test) == n
    assert abs(len(y_train) / n - 0.6) < 0.02
    assert abs(len(y_val) / n - 0.2) < 0.02
    assert abs(len(y_test) / n - 0.2) < 0.02
