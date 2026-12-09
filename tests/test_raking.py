import numpy as np
import pandas as pd
import pytest

from survey_integration.raking import margin_gaps, rake


def _sample():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.choice(["young", "old"], 1000, p=[0.7, 0.3]),
            "sex": rng.choice(["F", "M"], 1000, p=[0.6, 0.4]),
        }
    )


def test_weighted_shares_match_targets():
    df = _sample()
    margins = {
        "age": pd.Series({"young": 0.4, "old": 0.6}),
        "sex": pd.Series({"F": 0.5, "M": 0.5}),
    }
    w, diag = rake(df, margins)
    gaps = margin_gaps(df, margins, w)
    assert diag["converged"]
    assert gaps["gap_pp"].abs().max() < 1e-4
    assert np.isclose(w.mean(), 1.0)


def test_weight_cap_limits_max_weight():
    df = _sample()
    margins = {"age": pd.Series({"young": 0.1, "old": 0.9})}
    w, diag = rake(df, margins, weight_cap=2.0)
    assert w.max() <= 2.0 * w.mean() + 1e-9


def test_missing_category_raises():
    df = _sample()
    with pytest.raises(ValueError):
        rake(df, {"age": pd.Series({"young": 0.3, "old": 0.3, "mid": 0.4})})
