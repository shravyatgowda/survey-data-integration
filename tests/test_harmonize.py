import numpy as np

from survey_integration.harmonize import (
    age_to_bracket, clean_age_bracket, clean_gender, clean_income, clean_region,
)


def test_age_bracket_variants_resolve_to_one_label():
    for raw in ["18-24", "18 - 24", "18 to 24", "18\u201324", "18-24 yrs"]:
        assert clean_age_bracket(raw) == "18-24"
    for raw in ["65+", "65 +", "65 plus", "65 and over"]:
        assert clean_age_bracket(raw) == "65+"


def test_numeric_age_to_bracket_edges():
    assert age_to_bracket(24) == "18-24"
    assert age_to_bracket(25) == "25-34"
    assert age_to_bracket(65) == "65+"


def test_region_codes_and_typos():
    assert clean_region("r04") == "Delhi"
    assert clean_region("Karnatka") == "Karnataka"
    assert clean_region("maharashtra ") == "Maharashtra"
    assert clean_region("Atlantis") is np.nan or str(clean_region("Atlantis")) == "nan"


def test_gender_and_income_maps():
    assert clean_gender("female") == "F"
    assert clean_income("med") == "Medium"
    assert clean_income(3) == "High"
