import numpy as np
import pandas as pd

from survey_integration.gower import gower_matrix


def test_identical_rows_have_zero_distance():
    df = pd.DataFrame({"x": [1.0, 5.0], "c": ["a", "b"]})
    d = gower_matrix(df, df, ["x"], ["c"], ranges={"x": 10.0})
    assert d[0, 0] == 0 and d[1, 1] == 0


def test_numeric_is_range_normalised_and_categorical_is_simple_matching():
    a = pd.DataFrame({"x": [0.0], "c": ["a"]})
    b = pd.DataFrame({"x": [5.0], "c": ["b"]})
    d = gower_matrix(a, b, ["x"], ["c"], ranges={"x": 10.0})
    # numeric 0.5, categorical 1.0 -> mean 0.75
    assert np.isclose(d[0, 0], 0.75)


def test_missing_values_are_skipped_not_penalised():
    a = pd.DataFrame({"x": [np.nan], "c": ["a"]})
    b = pd.DataFrame({"x": [3.0], "c": ["a"]})
    d = gower_matrix(a, b, ["x"], ["c"], ranges={"x": 10.0})
    assert d[0, 0] == 0.0


def test_weights_change_the_distance():
    a = pd.DataFrame({"x": [0.0], "c": ["a"]})
    b = pd.DataFrame({"x": [10.0], "c": ["a"]})
    plain = gower_matrix(a, b, ["x"], ["c"], ranges={"x": 10.0})[0, 0]
    heavy = gower_matrix(a, b, ["x"], ["c"], ranges={"x": 10.0}, weights={"x": 3.0})[0, 0]
    assert heavy > plain
