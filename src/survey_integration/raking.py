"""Iterative proportional fitting (raking) of survey weights to known margins."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


def rake(
    df: pd.DataFrame,
    margins: Mapping[str, pd.Series],
    max_iter: int = 200,
    tol: float = 1e-8,
    weight_cap: float | None = None,
    base_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Rake weights so weighted category shares match target margins.

    Parameters
    ----------
    margins : column -> Series of target proportions indexed by category.
    weight_cap : if given, weights are trimmed to ``weight_cap`` times the mean
        weight after convergence and the margins are re-fitted a few times.
        Trimming trades some margin accuracy for lower variance.

    Returns
    -------
    weights (mean 1.0) and a diagnostics dict.
    """
    n = len(df)
    w = np.ones(n) if base_weights is None else np.asarray(base_weights, float).copy()

    targets = {}
    for col, target in margins.items():
        target = target.astype(float)
        target = target / target.sum()
        present = set(df[col].dropna().unique())
        missing = set(target.index[target > 0]) - present
        if missing:
            raise ValueError(f"Column '{col}' has no respondents in categories: {sorted(missing)}")
        targets[col] = target

    def _iterate(w):
        for it in range(max_iter):
            w_old = w.copy()
            for col, target in targets.items():
                total = w.sum()
                shares = pd.Series(w).groupby(df[col].to_numpy()).sum() / total
                factor = (target / shares).replace([np.inf, -np.inf], np.nan).fillna(1.0)
                w = w * df[col].map(factor).fillna(1.0).to_numpy()
            w = w / w.mean()
            if np.max(np.abs(w - w_old)) < tol:
                return w, it + 1, True
        return w, max_iter, False

    w, iters, converged = _iterate(w)

    trimmed = 0
    if weight_cap is not None:
        for _ in range(5):
            cap = weight_cap * w.mean()
            trimmed = int((w > cap).sum())
            if trimmed == 0:
                break
            w = np.minimum(w, cap)
            w, _, _ = _iterate(w)
        # Final guarantee: clip and re-normalise until no weight exceeds the cap
        # (a mean-1 rescale can push clipped weights back above it).
        for _ in range(200):
            w = np.minimum(w, weight_cap * w.mean())
            w = w / w.mean()
            if w.max() <= weight_cap * w.mean() + 1e-9:
                break

    ess = float(w.sum() ** 2 / (w ** 2).sum())
    diag = {
        "iterations": iters,
        "converged": converged,
        "n_trimmed_last_round": trimmed,
        "max_weight": float(w.max()),
        "min_weight": float(w.min()),
        "effective_sample_size": ess,
        "design_effect": float(n / ess),
    }
    return w, diag


def margin_gaps(df: pd.DataFrame, margins: Mapping[str, pd.Series], weights=None) -> pd.DataFrame:
    """Return per-category sample share, target share and gap in percentage points."""
    w = np.ones(len(df)) if weights is None else np.asarray(weights, float)
    rows = []
    for col, target in margins.items():
        target = target / target.sum()
        shares = pd.Series(w).groupby(df[col].to_numpy()).sum() / w.sum()
        for cat, tgt in target.items():
            share = float(shares.get(cat, 0.0))
            rows.append(
                {
                    "dimension": col,
                    "category": cat,
                    "sample_share": share,
                    "target_share": float(tgt),
                    "gap_pp": (share - float(tgt)) * 100,
                }
            )
    return pd.DataFrame(rows)
