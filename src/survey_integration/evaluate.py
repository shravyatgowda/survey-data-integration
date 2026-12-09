"""Evaluation helpers: link quality, naive exact-key baseline, skew metrics and plots."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .harmonize import REGION_CODE_TO_NAME, age_to_bracket


def link_quality(pairs: pd.DataFrame, truth: pd.DataFrame, n_true_total: int) -> dict:
    """Precision / recall of accepted links against ground-truth links."""
    truth_set = set(zip(truth["respondent_id"], truth["record_id"]))
    correct = np.array([(a, b) in truth_set for a, b in zip(pairs["respondent_id"], pairs["record_id"])])
    tp = int(correct.sum())
    precision = tp / len(pairs) if len(pairs) else 0.0
    recall = tp / n_true_total if n_true_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accepted_links": int(len(pairs)), "true_positives": tp,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def naive_exact_join(raw_a: pd.DataFrame, raw_b: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Baseline: exact join on raw strings, no cleaning, only unique keys kept.

    Key = (region, gender, age bracket, income) using each table's own raw
    formatting. Formatting differences make most true pairs fail the join.
    """
    name_to_code = {v: k for k, v in REGION_CODE_TO_NAME.items()}
    tier = {1: "Low", 2: "Medium", 3: "High"}
    a = pd.DataFrame({"respondent_id": raw_a["respondent_id"],
                      "key": list(zip(raw_a["region_code"], raw_a["gender"],
                                      raw_a["age_bracket"], raw_a["income_band"]))})
    b = pd.DataFrame({"record_id": raw_b["record_id"],
                      "key": list(zip(raw_b["region_name"].map(name_to_code),
                                      raw_b["gender"].replace({"Male": "M", "Female": "F"}),
                                      raw_b["age"].map(age_to_bracket),
                                      raw_b["income_tier"].map(tier)))})
    a_unique = a[~a["key"].duplicated(keep=False)]
    b_unique = b[~b["key"].duplicated(keep=False)]
    joined = a_unique.merge(b_unique, on="key")
    q = link_quality(joined, truth, len(truth))
    q["note"] = "exact raw-string join, unique keys only"
    return q


def skew_summary(gaps: pd.DataFrame) -> dict:
    return {
        "mean_abs_gap_pp": round(float(gaps["gap_pp"].abs().mean()), 3),
        "max_abs_gap_pp": round(float(gaps["gap_pp"].abs().max()), 3),
        "largest_gap_category": f"{gaps.loc[gaps['gap_pp'].abs().idxmax(), 'dimension']}="
                                f"{gaps.loc[gaps['gap_pp'].abs().idxmax(), 'category']}",
    }


def plot_skew(before: pd.DataFrame, after: pd.DataFrame, path: str) -> None:
    labels = [f"{d}: {c}" for d, c in zip(before["dimension"], before["category"])]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(y - 0.2, before["gap_pp"], height=0.4, label="Before raking")
    ax.barh(y + 0.2, after["gap_pp"], height=0.4, label="After raking")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Sample share minus benchmark share (percentage points)")
    ax.set_title("Representation gap vs. benchmark (synthetic data)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
