"""Gower distance for mixed numeric / categorical data.

Numeric features use range-normalised absolute difference.
Categorical features use simple matching (0 if equal, 1 if different).
Missing values are skipped: the distance is averaged over the features
that are observed on both sides, weighted by the feature weights.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def gower_matrix(
    left: pd.DataFrame,
    right: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    ranges: Mapping[str, float] | None = None,
    weights: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Return an (len(left), len(right)) matrix of Gower distances in [0, 1].

    Parameters
    ----------
    ranges : feature -> range used to normalise numeric differences. If omitted
        the range is taken from the pooled min/max of both frames.
    weights : feature -> weight (default 1.0 for every feature).
    """
    weights = dict(weights or {})
    ranges = dict(ranges or {})
    n, m = len(left), len(right)
    num = np.zeros((n, m))
    den = np.zeros((n, m))

    for col in numeric_cols:
        w = weights.get(col, 1.0)
        a = pd.to_numeric(left[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(right[col], errors="coerce").to_numpy(dtype=float)
        if col in ranges:
            rng = float(ranges[col])
        else:
            pooled = np.concatenate([a, b])
            pooled = pooled[~np.isnan(pooled)]
            rng = float(pooled.max() - pooled.min()) if pooled.size else 1.0
        rng = rng if rng > 0 else 1.0
        diff = np.abs(a[:, None] - b[None, :]) / rng
        ok = ~np.isnan(diff)
        num += np.where(ok, np.clip(diff, 0, 1), 0.0) * w
        den += ok * w

    for col in categorical_cols:
        w = weights.get(col, 1.0)
        a = left[col].to_numpy(dtype=object)
        b = right[col].to_numpy(dtype=object)
        a_ok = pd.notna(a)
        b_ok = pd.notna(b)
        ok = a_ok[:, None] & b_ok[None, :]
        diff = (a[:, None] != b[None, :]).astype(float)
        num += np.where(ok, diff, 0.0) * w
        den += ok * w

    with np.errstate(invalid="ignore", divide="ignore"):
        dist = np.where(den > 0, num / den, 1.0)
    return dist
