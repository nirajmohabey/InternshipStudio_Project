#!/usr/bin/env python3
"""End-to-end Customer Targeting Intelligence run: train → optimize → evaluate → business case."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from configs import load_config
from decision_engine.business_metrics import compare_strategies
from decision_engine.policy import apply_policy, explain_decision_structured
from decision_engine.threshold_optimizer import optimize_thresholds
from evaluation.inference import predict_proba_batched
from evaluation.interpretability import build_interpretability_report
from evaluation.metrics import (
    calibration_summary,
    compute_metrics,
    precision_at_k_fractions,
)
from evaluation.targeting import compare_threshold_vs_top_k, simulate_top_k_fractions
from models.train import train_models
from pipeline.data_io import load_dataset, validate_schema
from pipeline.preprocess import build_xy
from pipeline.split import stratified_train_val_test


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    config_path = repo_root / "configs" / "default.yaml"
    config = load_config(config_path)

    out_dir: Path = config["paths"]["outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_dataset(config["paths"]["data"])
    df = validate_schema(raw, config)
    X, y, ids = build_xy(df, config)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        id_train,
        id_val,
        id_test,
    ) = stratified_train_val_test(X, y, ids, config)

    artifacts, best_name = train_models(X_train, y_train, X_val, y_val, config)
    best_pipe = artifacts["pipelines"][best_name]

    chunk = int(config["inference"]["batch_chunk_size"])
    n_jobs = int(config["inference"]["parallel_chunk_jobs"])

    val_prob = predict_proba_batched(best_pipe, X_val, chunk_size=chunk, n_jobs=n_jobs)
    test_prob = predict_proba_batched(best_pipe, X_test, chunk_size=chunk, n_jobs=n_jobs)

    thresh_info = optimize_thresholds(y_val, val_prob, config)
    t1 = float(thresh_info["optimal_t1"])
    t2 = float(thresh_info["optimal_t2"])

    test_pred = (test_prob >= 0.5).astype(np.int32)
    metrics = compute_metrics(y_test, test_prob, test_pred)
    p_at = precision_at_k_fractions(
        y_test,
        test_prob,
        list(config["business"]["precision_at_k_fractions"]),
    )
    metrics["precision_at_k"] = p_at
    metrics["calibration"] = calibration_summary(
        y_test,
        test_prob,
        int(config["calibration"]["n_bins"]),
    )
    metrics["model_selection"] = {
        "best_model": best_name,
        "val_metrics_all_models": artifacts["val_metrics"],
    }
    metrics["threshold_optimization"] = thresh_info

    tk_frac = list(config["targeting_evaluation"]["top_k_fractions"])
    metrics["targeting"] = {
        "top_k_ranking_curves": simulate_top_k_fractions(y_test, test_prob, tk_frac, t1, t2),
        "threshold_vs_top_k": compare_threshold_vs_top_k(y_test, test_prob, t1, t2, tk_frac, config),
    }

    test_decisions = apply_policy(test_prob, t1, t2)

    pred_df = pd.DataFrame(
        {
            "customer_id": id_test,
            "acceptance_probability": test_prob,
            "actual_loan": y_test,
        }
    )
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    struct = [explain_decision_structured(float(p), t1, t2) for p in test_prob]
    dec_df = pred_df.copy()
    dec_df["decision"] = test_decisions
    dec_df["reason_code"] = [s["reason_code"] for s in struct]
    dec_df["reason"] = [s["reason"] for s in struct]
    dec_df["threshold_comparison"] = [s["threshold_comparison"] for s in struct]
    dec_df["rationale"] = [f"{s['reason']} ({s['threshold_comparison']})" for s in struct]
    dec_df.to_csv(out_dir / "decisions.csv", index=False)

    business = compare_strategies(y_test, test_prob, t1, t2, config)

    top_n = int(config["interpretability"]["top_n_features"])
    interp = build_interpretability_report(artifacts["pipelines"], top_n=top_n)
    interp["best_model_used_for_operations"] = best_name

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with (out_dir / "business_summary.json").open("w", encoding="utf-8") as f:
        json.dump(business, f, indent=2)

    with (out_dir / "feature_importance.json").open("w", encoding="utf-8") as f:
        json.dump(interp, f, indent=2)

    model_path: Path = config["paths"]["model_artifact"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": best_pipe,
        "config_path": str(config_path),
        "best_model": best_name,
        "t1": t1,
        "t2": t2,
        "feature_columns": list(config["features"]["columns"]),
        "operating_mode": thresh_info["operating_mode"],
        "max_contacts_limit": thresh_info["max_contacts_limit"],
    }
    joblib.dump(artifact, model_path)

    print(
        json.dumps(
            {
                "status": "ok",
                "outputs_dir": str(out_dir),
                "best_model": best_name,
                "operating_mode": thresh_info["operating_mode"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
