"""Batch and optional parallel inference (single predict_proba path, chunked for memory/CPU)."""

from __future__ import annotations

from typing import Any

import numpy as np
from joblib import Parallel, delayed

from evaluation.metrics import positive_class_probs


def predict_proba_batched(
    model: Any,
    X: Any,
    chunk_size: int = 4096,
    n_jobs: int = 1,
) -> np.ndarray:
    """
    Vectorized scoring in chunks. If n_jobs > 1 and more than one chunk, score chunks in parallel.
    Avoids redundant transforms by delegating full batches to sklearn (Pipeline handles column blocks).
    """
    n = len(X)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if n <= chunk_size:
        return positive_class_probs(model, X)

    starts = list(range(0, n, chunk_size))

    def _chunk(s: int) -> np.ndarray:
        end = min(s + chunk_size, n)
        return positive_class_probs(model, X.iloc[s:end] if hasattr(X, "iloc") else X[s:end])

    if n_jobs <= 1:
        parts = [_chunk(s) for s in starts]
    else:
        parts = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_chunk)(s) for s in starts
        )
    return np.concatenate(parts, axis=0)
