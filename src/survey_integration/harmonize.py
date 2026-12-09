"""Clean and harmonise two survey tables onto a common schema."""
from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd

REGION_CODE_TO_NAME = {
    "R01": "Karnataka",
    "R02": "Maharashtra",
    "R03": "Tamil Nadu",
    "R04": "Delhi",
    "R05": "Kerala",
}
REGION_NAMES = list(REGION_CODE_TO_NAME.values())

AGE_BRACKETS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
AGE_MIDPOINT = {
    "18-24": 21.0,
    "25-34": 29.5,
    "35-44": 39.5,
    "45-54": 49.5,
    "55-64": 59.5,
    "65+": 70.0,
}

_GENDER_MAP = {
    "m": "M", "male": "M", "man": "M",
    "f": "F", "female": "F", "woman": "F",
    "o": "Other", "other": "Other", "nb": "Other", "non-binary": "Other",
}
_INCOME_MAP = {
    "low": "Low", "l": "Low", "1": "Low",
    "med": "Medium", "medium": "Medium", "mid": "Medium", "m": "Medium", "2": "Medium",
    "high": "High", "h": "High", "3": "High",
}


def age_to_bracket(age):
    """Map a numeric age to the canonical bracket label."""
    if pd.isna(age):
        return np.nan
    age = float(age)
    if age < 25:
        return "18-24"
    if age < 35:
        return "25-34"
    if age < 45:
        return "35-44"
    if age < 55:
        return "45-54"
    if age < 65:
        return "55-64"
    return "65+"


def clean_age_bracket(value):
    """Parse messy bracket strings ('18 - 24', '18 to 24', '65 plus') to a canonical label."""
    if pd.isna(value):
        return np.nan
    text = str(value).lower().strip()
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    nums = re.findall(r"\d+", text)
    if not nums:
        return np.nan
    low = int(nums[0])
    if "+" in text or "plus" in text or "over" in text or ">" in text:
        return "65+"
    for bracket in AGE_BRACKETS:
        if bracket != "65+" and int(bracket.split("-")[0]) == low:
            return bracket
    return np.nan


def clean_region(value):
    """Map region codes and (possibly misspelt) names to the canonical name."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    code = text.upper().replace(" ", "")
    if code in REGION_CODE_TO_NAME:
        return REGION_CODE_TO_NAME[code]
    match = difflib.get_close_matches(text.title(), REGION_NAMES, n=1, cutoff=0.75)
    return match[0] if match else np.nan


def clean_gender(value):
    if pd.isna(value):
        return np.nan
    return _GENDER_MAP.get(str(value).strip().lower(), np.nan)


def clean_income(value):
    if pd.isna(value):
        return np.nan
    return _INCOME_MAP.get(str(value).strip().lower(), np.nan)


def harmonize_survey_a(df: pd.DataFrame) -> pd.DataFrame:
    """Survey A stores age as a bracket string and region as a code."""
    out = pd.DataFrame({"respondent_id": df["respondent_id"]})
    out["age_bracket"] = df["age_bracket"].map(clean_age_bracket)
    out["age"] = out["age_bracket"].map(AGE_MIDPOINT)
    out["region"] = df["region_code"].map(clean_region)
    out["gender"] = df["gender"].map(clean_gender)
    out["income_band"] = df["income_band"].map(clean_income)
    out["weekly_hours"] = pd.to_numeric(df["weekly_hours_reported"], errors="coerce")
    out["household_size"] = pd.to_numeric(df["household_size"], errors="coerce")
    out["primary_device"] = df["primary_device"].astype("string").str.strip().str.lower()
    out["tenure_months"] = pd.to_numeric(df["tenure_years_reported"], errors="coerce") * 12
    return out


def harmonize_survey_b(df: pd.DataFrame) -> pd.DataFrame:
    """Survey B stores numeric age, region names and numeric income tiers."""
    out = pd.DataFrame({"record_id": df["record_id"]})
    out["age"] = pd.to_numeric(df["age"], errors="coerce")
    out["age_bracket"] = out["age"].map(age_to_bracket)
    out["region"] = df["region_name"].map(clean_region)
    out["gender"] = df["gender"].map(clean_gender)
    out["income_band"] = df["income_tier"].map(clean_income)
    out["weekly_hours"] = pd.to_numeric(df["weekly_hours_measured"], errors="coerce")
    out["household_size"] = pd.to_numeric(df["household_size"], errors="coerce")
    out["primary_device"] = df["primary_device"].astype("string").str.strip().str.lower()
    out["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    return out
