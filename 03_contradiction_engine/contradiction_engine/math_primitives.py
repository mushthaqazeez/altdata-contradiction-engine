"""Polars and NumPy robust statistical primitives for empirical anomaly detection."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl

MAD_CONSISTENCY_CONSTANT = 0.6745


def robust_mad_zscore(
    observed: float,
    baseline: Sequence[float] | np.ndarray | pl.Series,
    eps: float = 1e-6,
) -> float:
    """Compute Robust MAD Z-score: 0.6745 * (x - med) / (mad + eps)."""
    arr = np.asarray(baseline, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("baseline must contain at least one observation")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return float(MAD_CONSISTENCY_CONSTANT * (float(observed) - med) / (mad + eps))


def robust_mad_zscore_series(series: pl.Series, eps: float = 1e-6) -> pl.Series:
    """Compute element-wise Robust MAD Z-score over a Polars Series."""
    if series.is_empty():
        return pl.Series(name=series.name, values=[], dtype=pl.Float64)
    med = float(series.median())  # type: ignore[arg-type]
    mad = float((series - med).abs().median())  # type: ignore[arg-type]
    return (MAD_CONSISTENCY_CONSTANT * (series.cast(pl.Float64) - med) / (mad + eps)).rename(
        series.name
    )
