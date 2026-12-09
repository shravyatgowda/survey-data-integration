"""Generate the SYNTHETIC demo datasets shipped in data/raw.

No real respondent data is used anywhere in this repository. The population is
simulated, Survey A over-samples young urban respondents on purpose, and both
surveys get realistic formatting noise so exact-key joins break.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .harmonize import AGE_BRACKETS, REGION_CODE_TO_NAME

SEED = 42
N_POP = 20000
N_A = 2500
N_B_OVERLAP = 1200
N_B_EXTRA = 600


def build_population(rng: np.random.Generator) -> pd.DataFrame:
    age_probs = [0.13, 0.22, 0.20, 0.17, 0.12, 0.16]
    bracket = rng.choice(AGE_BRACKETS, size=N_POP, p=age_probs)
    bounds = {"18-24": (18, 24), "25-34": (25, 34), "35-44": (35, 44),
              "45-54": (45, 54), "55-64": (55, 64), "65+": (65, 80)}
    age = np.array([rng.integers(bounds[b][0], bounds[b][1] + 1) for b in bracket])
    region = rng.choice(list(REGION_CODE_TO_NAME), size=N_POP, p=[0.25, 0.28, 0.18, 0.12, 0.17])
    gender = rng.choice(["M", "F", "Other"], size=N_POP, p=[0.49, 0.49, 0.02])
    income = rng.choice(["Low", "Medium", "High"], size=N_POP, p=[0.35, 0.45, 0.20])
    household = rng.choice([1, 2, 3, 4, 5, 6], size=N_POP, p=[0.12, 0.25, 0.25, 0.22, 0.11, 0.05])
    device = rng.choice(["mobile", "tv", "laptop", "tablet"], size=N_POP, p=[0.45, 0.30, 0.17, 0.08])
    tenure = rng.integers(1, 97, size=N_POP)
    base = np.where(age < 25, 18, np.where(age < 35, 15, np.where(age < 55, 11, 8)))
    hours = np.clip(rng.gamma(shape=4.0, scale=base / 4.0), 0.5, 40)
    return pd.DataFrame(
        {"person_id": [f"P{i:05d}" for i in range(N_POP)], "age": age, "age_bracket": bracket,
         "region_code": region, "gender": gender, "income_band": income, "weekly_hours": hours,
         "household_size": household, "primary_device": device, "tenure_months": tenure}
    )


def _messy_bracket(label: str, rng: np.random.Generator) -> str:
    r = rng.random()
    if label == "65+":
        return label if r < 0.7 else str(rng.choice(["65 +", "65 plus", "65 and over"]))
    lo, hi = label.split("-")
    if r < 0.7:
        return label
    return str(rng.choice([f"{lo} - {hi}", f"{lo} to {hi}", f"{lo}\u2013{hi}", f"{lo}-{hi} yrs"]))


def _typo(name: str, rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.78:
        return name
    if r < 0.88:
        return name.lower()
    if r < 0.94:
        return name + " "
    i = int(rng.integers(1, len(name) - 1))
    return name[:i] + name[i + 1:]  # dropped character


def make_surveys(pop: pd.DataFrame, rng: np.random.Generator):
    # Survey A: deliberately biased towards young respondents and one metro region.
    p = np.ones(len(pop))
    p[pop["age_bracket"] == "18-24"] *= 3.0
    p[pop["region_code"] == "R04"] *= 2.0
    p = p / p.sum()
    a_idx = rng.choice(len(pop), size=N_A, replace=False, p=p)
    a_pop = pop.iloc[a_idx].reset_index(drop=True)

    survey_a = pd.DataFrame(
        {
            "respondent_id": [f"A{i:04d}" for i in range(len(a_pop))],
            "age_bracket": [_messy_bracket(b, rng) for b in a_pop["age_bracket"]],
            "region_code": [
                c if rng.random() < 0.9 else c.lower() for c in a_pop["region_code"]
            ],
            "gender": [
                g if rng.random() < 0.7 else {"M": "Male", "F": "female", "Other": "other"}[g]
                for g in a_pop["gender"]
            ],
            "income_band": [
                i if rng.random() < 0.75 else {"Low": "low", "Medium": "med", "High": "HIGH"}[i]
                for i in a_pop["income_band"]
            ],
            "weekly_hours_reported": np.round(
                a_pop["weekly_hours"] * np.exp(rng.normal(0, 0.2, len(a_pop))) * 2
            ) / 2,
            "household_size": [
                int(max(1, h + rng.choice([-1, 1]))) if rng.random() < 0.08 else int(h)
                for h in a_pop["household_size"]
            ],
            "primary_device": [
                d if rng.random() < 0.9 else str(rng.choice(["mobile", "tv", "laptop", "tablet"]))
                for d in a_pop["primary_device"]
            ],
            "tenure_years_reported": np.round(a_pop["tenure_months"] / 12 * 2) / 2,
        }
    )

    # Survey B: telemetry/panel table. 1,200 people also appear in A, 600 do not.
    overlap = rng.choice(len(a_pop), size=N_B_OVERLAP, replace=False)
    not_in_a = pop.index.difference(a_idx)
    extra = rng.choice(not_in_a, size=N_B_EXTRA, replace=False)
    b_pop = pd.concat([a_pop.iloc[overlap], pop.loc[extra]], ignore_index=True)
    b_source = ["A%04d" % i for i in overlap] + [None] * N_B_EXTRA
    order = rng.permutation(len(b_pop))
    b_pop = b_pop.iloc[order].reset_index(drop=True)
    b_source = [b_source[i] for i in order]

    tier = {"Low": 1, "Medium": 2, "High": 3}
    survey_b = pd.DataFrame(
        {
            "record_id": [f"B{i:04d}" for i in range(len(b_pop))],
            "age": np.clip(np.round(b_pop["age"] + rng.normal(0, 0.7, len(b_pop))), 18, 90).astype(int),
            "region_name": [_typo(REGION_CODE_TO_NAME[c], rng) for c in b_pop["region_code"]],
            "gender": [
                {"M": rng.choice(["M", "Male"]), "F": rng.choice(["F", "Female"]), "Other": "Other"}[g]
                for g in b_pop["gender"]
            ],
            "income_tier": [tier[i] for i in b_pop["income_band"]],
            "weekly_hours_measured": np.round(
                np.clip(b_pop["weekly_hours"] + rng.normal(0, 0.6, len(b_pop)), 0, None), 1
            ),
            "household_size": b_pop["household_size"].astype(int),
            "primary_device": b_pop["primary_device"],
            "tenure_months": b_pop["tenure_months"].astype(int),
        }
    )
    truth = pd.DataFrame({"record_id": survey_b["record_id"], "respondent_id": b_source}).dropna()
    return survey_a, survey_b, truth


def census_benchmarks(pop: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dim, col in [("age_bracket", "age_bracket"), ("region", "region_code"), ("gender", "gender")]:
        shares = pop[col].value_counts(normalize=True)
        for cat, share in shares.items():
            if dim == "region":
                cat = REGION_CODE_TO_NAME[cat]
            rows.append({"dimension": dim, "category": cat, "share": round(float(share), 6)})
    return pd.DataFrame(rows)


def main(out_dir: str = "data/raw") -> None:
    rng = np.random.default_rng(SEED)
    pop = build_population(rng)
    survey_a, survey_b, truth = make_surveys(pop, rng)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    survey_a.to_csv(out / "survey_a.csv", index=False)
    survey_b.to_csv(out / "survey_b_telemetry.csv", index=False)
    truth.to_csv(out / "ground_truth_links.csv", index=False)
    census_benchmarks(pop).to_csv(out / "census_benchmarks.csv", index=False)
    print(f"survey_a={len(survey_a)} survey_b={len(survey_b)} true_links={len(truth)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/raw")
    main(parser.parse_args().out_dir)
