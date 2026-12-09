"""Distance-based record linkage between two harmonised survey tables."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .gower import gower_matrix


@dataclass
class LinkageConfig:
    block_cols: list[str] = field(default_factory=lambda: ["region"])
    numeric_cols: list[str] = field(
        default_factory=lambda: ["age", "weekly_hours", "household_size", "tenure_months"]
    )
    categorical_cols: list[str] = field(
        default_factory=lambda: ["gender", "income_band", "primary_device"]
    )
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "age": 1.0, "weekly_hours": 2.0, "household_size": 1.0, "tenure_months": 2.0,
            "gender": 1.0, "income_band": 1.0, "primary_device": 1.0,
        }
    )
    ranges: dict[str, float] = field(
        default_factory=lambda: {"age": 52.0, "weekly_hours": 30.0,
                                 "household_size": 5.0, "tenure_months": 95.0}
    )


def candidate_links(
    a: pd.DataFrame, b: pd.DataFrame, id_a: str, id_b: str, cfg: LinkageConfig
) -> pd.DataFrame:
    """Best one-to-one assignment inside each block, with its Gower distance.

    Blocking keeps the pairwise distance matrices small: only records that
    share the blocking keys are ever compared. The assignment itself is solved
    with the Hungarian algorithm so each record is used at most once.
    A distance threshold is applied afterwards (see ``apply_threshold``).
    """
    rows = []
    def _blocks(df):
        return {(k if isinstance(k, tuple) else (k,)): g
                for k, g in df.groupby(cfg.block_cols, dropna=True)}

    b_blocks = _blocks(b)
    for key, a_blk in _blocks(a).items():
        if key not in b_blocks:
            continue
        b_blk = b_blocks[key]
        dist = gower_matrix(
            a_blk, b_blk, cfg.numeric_cols, cfg.categorical_cols, cfg.ranges, cfg.weights
        )
        r, c = linear_sum_assignment(dist)
        for i, j in zip(r, c):
            rows.append(
                {
                    id_a: a_blk.iloc[i][id_a],
                    id_b: b_blk.iloc[j][id_b],
                    "distance": float(dist[i, j]),
                    "block_size_a": len(a_blk),
                    "block_size_b": len(b_blk),
                }
            )
    return pd.DataFrame(rows)


def apply_threshold(pairs: pd.DataFrame, threshold: float) -> pd.DataFrame:
    return pairs[pairs["distance"] <= threshold].copy()


def choose_threshold(
    pairs: pd.DataFrame, is_correct: pd.Series, target_precision: float = 0.95
) -> float:
    """Pick the largest threshold whose precision on a labelled sample meets the target."""
    labelled = pairs.assign(correct=is_correct.to_numpy()).sort_values("distance")
    best = float(labelled["distance"].min()) if len(labelled) else 0.0
    cum_correct = labelled["correct"].cumsum().to_numpy()
    counts = np.arange(1, len(labelled) + 1)
    precision = cum_correct / counts
    ok = np.where(precision >= target_precision)[0]
    if ok.size:
        best = float(labelled["distance"].iloc[ok.max()])
    return best
