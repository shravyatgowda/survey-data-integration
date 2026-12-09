import numpy as np
import pandas as pd

from survey_integration.sql_checks import run_checks
from survey_integration.stats import regression_comparison, representativeness_test, weighted_means


def _linked(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "respondent_id": [f"A{i}" for i in range(n)],
        "record_id": [f"B{i}" for i in range(n)],
        "age_bracket": rng.choice(["18-24", "25-34"], n),
        "region": rng.choice(["X", "Y"], n),
        "gender": rng.choice(["F", "M"], n),
        "household_size": rng.integers(1, 5, n),
        "weekly_hours_measured": rng.gamma(4, 3, n),
        "weight": np.ones(n),
    })


def _bench():
    return pd.DataFrame({
        "dimension": ["age_bracket"] * 2 + ["region"] * 2 + ["gender"] * 2,
        "category": ["18-24", "25-34", "X", "Y", "F", "M"],
        "share": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    })


def test_sql_checks_pass_on_clean_data_and_catch_duplicates():
    df = _linked()
    checks, gaps = run_checks(df, _bench())
    assert (checks["status"] != "FAIL").sum() >= 5
    assert len(gaps) == 6

    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dup["weight"] = 1.0
    bad, _ = run_checks(dup, _bench())
    row = bad[bad["check_name"] == "duplicate_respondent_ids"].iloc[0]
    assert row["value"] == 1 and row["status"] == "FAIL"


def test_weighted_means_equal_unweighted_when_weights_are_one():
    out = weighted_means(_linked(), "weekly_hours_measured", "age_bracket")
    all_row = out[out["group"] == "ALL"].iloc[0]
    assert np.isclose(all_row["unweighted_mean"], all_row["weighted_mean"])


def test_regression_and_chi_square_run():
    df = _linked()
    reg = regression_comparison(df, "weekly_hours_measured ~ C(age_bracket) + household_size")
    assert {"ols_coef", "wls_coef"} <= set(reg.columns)
    chi = representativeness_test(df, _bench(), "age_bracket")
    assert chi["dof"] == 1 and 0 <= chi["p_value"] <= 1
