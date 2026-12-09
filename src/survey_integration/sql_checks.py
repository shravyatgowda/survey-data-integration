"""Run SQL data-quality checks and the benchmark-gap query on the weighted sample.

Uses the standard-library sqlite3 module, so no database server is needed. The
queries live in the repository's ``sql/`` folder and are plain, portable SQL.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"

# check name -> (max allowed value, description)
THRESHOLDS = {
    "duplicate_respondent_ids": (0, "no respondent linked twice"),
    "duplicate_record_ids": (0, "no telemetry record linked twice"),
    "pct_rows_missing_weighting_keys": (0.0, "all weighting keys present"),
    "abs_diff_weight_sum_vs_row_count": (1e-6, "weights sum to the sample size"),
    "max_weight_to_mean_ratio": (5.0, "no extreme weights"),
}
GAP_TOLERANCE_PP = 0.5


def _connect(linked: pd.DataFrame, benchmarks: pd.DataFrame) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    linked.to_sql("linked", conn, index=False)
    benchmarks.to_sql("benchmarks", conn, index=False)
    return conn


def run_checks(linked: pd.DataFrame, benchmarks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (checks table with pass/fail, benchmark gap table)."""
    conn = _connect(linked, benchmarks)
    try:
        frames = [
            pd.read_sql_query((SQL_DIR / name).read_text(), conn)
            for name in ["01_duplicate_checks.sql", "02_completeness_and_weights.sql"]
        ]
        gaps = pd.read_sql_query((SQL_DIR / "03_benchmark_gap.sql").read_text(), conn)
    finally:
        conn.close()

    checks = pd.concat(frames, ignore_index=True)
    checks["max_allowed"] = checks["check_name"].map(lambda c: THRESHOLDS.get(c, (None, ""))[0])
    checks["description"] = checks["check_name"].map(lambda c: THRESHOLDS.get(c, (None, ""))[1])
    checks["status"] = [
        "info" if m is None or pd.isna(m) else ("pass" if v <= m else "FAIL")
        for v, m in zip(checks["value"], checks["max_allowed"])
    ]
    max_gap = float(gaps["weighted_gap_pp"].abs().max())
    checks.loc[len(checks)] = [
        "max_abs_weighted_gap_pp", round(max_gap, 4), GAP_TOLERANCE_PP,
        "weighted shares match benchmarks", "pass" if max_gap <= GAP_TOLERANCE_PP else "FAIL",
    ]
    return checks, gaps
