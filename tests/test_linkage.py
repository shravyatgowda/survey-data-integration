import pandas as pd

from survey_integration.linkage import (
    LinkageConfig, apply_threshold, candidate_links, choose_threshold,
)


def _frames():
    a = pd.DataFrame(
        {"respondent_id": ["a1", "a2"], "region": ["X", "X"], "age": [20.0, 60.0],
         "gender": ["F", "M"], "weekly_hours": [5.0, 20.0]}
    )
    b = pd.DataFrame(
        {"record_id": ["b2", "b1", "b3"], "region": ["X", "X", "Y"], "age": [61.0, 21.0, 40.0],
         "gender": ["M", "F", "F"], "weekly_hours": [19.0, 5.5, 3.0]}
    )
    return a, b


def _cfg():
    return LinkageConfig(numeric_cols=["age", "weekly_hours"], categorical_cols=["gender"],
                         weights={}, ranges={"age": 50.0, "weekly_hours": 30.0})


def test_links_are_found_inside_blocks_only():
    a, b = _frames()
    pairs = candidate_links(a, b, "respondent_id", "record_id", _cfg())
    got = set(zip(pairs["respondent_id"], pairs["record_id"]))
    assert got == {("a1", "b1"), ("a2", "b2")}


def test_threshold_filters_pairs_and_choice_meets_precision():
    a, b = _frames()
    pairs = candidate_links(a, b, "respondent_id", "record_id", _cfg())
    assert len(apply_threshold(pairs, 0.0)) == 0
    t = choose_threshold(pairs, pd.Series([True] * len(pairs)), 0.95)
    assert len(apply_threshold(pairs, t)) == len(pairs)
