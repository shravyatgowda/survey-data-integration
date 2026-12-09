"""Weighted estimation and tests with statsmodels / scipy.

Shows what the raking weights change downstream: weighted versus unweighted means,
and unweighted OLS versus weighted least squares on the linked sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chisquare
from statsmodels.stats.weightstats import DescrStatsW


def weighted_means(df: pd.DataFrame, value: str, by: str) -> pd.DataFrame:
    """Unweighted and weighted mean of ``value`` (with 95% CI) overall and by group."""
    rows = []
    groups = [("ALL", df)] + [(str(k), g) for k, g in df.groupby(by)]
    for name, g in groups:
        x = g[value].to_numpy(float)
        un = DescrStatsW(x)
        wt = DescrStatsW(x, weights=g["weight"].to_numpy(float))
        un_lo, un_hi = un.tconfint_mean()
        wt_lo, wt_hi = wt.tconfint_mean()
        rows.append({
            "group": name, "n": len(g),
            "unweighted_mean": un.mean, "unweighted_ci_low": un_lo, "unweighted_ci_high": un_hi,
            "weighted_mean": wt.mean, "weighted_ci_low": wt_lo, "weighted_ci_high": wt_hi,
        })
    return pd.DataFrame(rows).round(4)


def regression_comparison(df: pd.DataFrame, formula: str) -> pd.DataFrame:
    """Coefficients from OLS (unweighted) and WLS (raking weights) side by side."""
    ols = smf.ols(formula, data=df).fit()
    wls = smf.wls(formula, data=df, weights=df["weight"]).fit(cov_type="HC1")
    out = pd.DataFrame({
        "ols_coef": ols.params, "ols_se": ols.bse, "ols_pvalue": ols.pvalues,
        "wls_coef": wls.params, "wls_se": wls.bse, "wls_pvalue": wls.pvalues,
    }).round(5)
    out.index.name = "term"
    return out.reset_index()


def representativeness_test(df: pd.DataFrame, benchmarks: pd.DataFrame, dimension: str) -> dict:
    """Chi-square goodness-of-fit of the UNWEIGHTED sample against benchmark shares."""
    target = benchmarks[benchmarks["dimension"] == dimension].set_index("category")["share"]
    observed = df[dimension].value_counts().reindex(target.index).fillna(0).to_numpy()
    expected = target.to_numpy() / target.sum() * observed.sum()
    stat, p = chisquare(observed, expected)
    return {"dimension": dimension, "chi2": round(float(stat), 2), "p_value": float(p),
            "dof": int(len(target) - 1)}
