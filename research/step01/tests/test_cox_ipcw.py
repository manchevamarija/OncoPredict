"""Tests for the Cox-IPCW sensitivity analysis (E7). Run: python -m pytest -q tests/"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oncopredict.cox_ipcw import CoxCensoring, brier_weighted, ibs_cox, weight_diagnostics   # noqa: E402
from oncopredict.metrics import IPCWSupportError, brier_ipcw                                  # noqa: E402


def data(n=400, seed=0, depend=True, ties=True):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"dx_year": rng.integers(1998, 2014, n).astype(float),
                       "stage_group": rng.choice(["I", "II", "III", "IV"], n, p=[.5, .1, .25, .15])})
    T = rng.exponential(1500, n)
    rate = np.exp(0.6 * (df.dx_year.values - 2006) / 3 + (0.8 if depend else 0) * (df.stage_group.values == "IV")) / 1500
    Cc = rng.exponential(1 / rate)
    t = np.minimum(T, Cc); d = (T <= Cc).astype(int)
    if ties:
        t = np.ceil(t / 10) * 10
    return df, t, d


def test_constant_covariates_give_nelson_aalen_with_events_first_ties():
    t = np.array([1., 2., 2., 3., 4., 5.]); d = np.array([1, 0, 1, 0, 1, 0])
    df = pd.DataFrame({"dx_year": [2005.] * 6, "stage_group": ["I"] * 6})
    cc = CoxCensoring(df, t, d)
    assert np.allclose(cc.coef_, 0, atol=1e-8)
    # censorings at 2 (risk 5 - 1 event at 2 = 4), 3 (risk 3), 5 (risk 1)
    H = {1.5: 0.0, 2.0: 1 / 4, 3.0: 1 / 4 + 1 / 3, 5.0: 1 / 4 + 1 / 3 + 1}
    for x, h in H.items():
        assert np.isclose(cc.G_at(df.iloc[:1], np.array([x]))[0], np.exp(-h))
    assert np.isclose(cc.G_at(df.iloc[:1], np.array([2.0]), left=True)[0], 1.0)     # left limit excludes c = 2
    assert np.isclose(cc.G_at(df.iloc[:1], np.array([3.0]), left=True)[0], np.exp(-1 / 4))


def test_weighted_brier_matches_frozen_km_brier_code_with_same_weights():
    df, t, d = data(seed=1, depend=False)
    df["dx_year"] = 2005.0; df["stage_group"] = "I"                                # no covariate effect
    cc = CoxCensoring(df, t, d)
    grid = np.array([100., 400., 900., 1095.])
    S = np.random.default_rng(2).uniform(size=(len(t), len(grid)))

    class Wrap:                                                                       # KM-style interface
        def __call__(self, x, left=False):
            return cc.G_at(df.iloc[np.zeros(np.size(x), int)], np.asarray(x, float), left=left)
    ref = brier_ipcw(S, t, d, grid, Wrap())
    ours = brier_weighted(S, t, d, grid, cc.G_grid(df, grid), cc.G_at(df, t, left=True))
    assert np.allclose(ours, ref, rtol=1e-12)


def test_recovers_censoring_dependence_on_year_and_stage():
    df, t, d = data(n=4000, seed=3, depend=True, ties=False)
    cc = CoxCensoring(df, t, d)
    year_per_sd_true = 0.6 / 3 * df.dx_year.std(ddof=0)
    assert abs(cc.coef_[0] - year_per_sd_true) < 0.1 and abs(cc.coef_[3] - 0.8) < 0.2 and cc.converged_


def test_fit_uses_training_rows_only():
    df, t, d = data(seed=4)
    tr = np.arange(300)
    a = CoxCensoring(df.iloc[tr], t[tr], d[tr])
    df2 = df.copy(); df2.loc[300:, "dx_year"] = 1900.0; df2.loc[300:, "stage_group"] = "IV"
    t2 = t.copy(); t2[300:] = 1.0
    b = CoxCensoring(df2.iloc[tr], t2[tr], d[tr])
    assert np.array_equal(a.coef_, b.coef_) and a.year_mu_ == b.year_mu_


def test_G_is_monotone_and_left_limit_not_below_right():
    df, t, d = data(seed=5)
    cc = CoxCensoring(df, t, d)
    grid = np.linspace(10, 3000, 60)
    Gg = cc.G_grid(df.iloc[:50], grid)
    assert np.all(np.diff(Gg, axis=1) <= 1e-15) and np.all((Gg > 0) & (Gg <= 1))
    x = t[:50]
    assert np.all(cc.G_at(df.iloc[:50], x, left=True) >= cc.G_at(df.iloc[:50], x) - 1e-15)


def test_support_error_instead_of_floor_and_ibs_runs():
    df, t, d = data(seed=6)
    cc = CoxCensoring(df, t, d)
    grid = np.array([100., 1095.])
    S = np.full((len(t), 2), 0.5)
    with pytest.raises(IPCWSupportError):
        brier_weighted(S, t, d, grid, np.zeros((len(t), 2)), np.ones(len(t)))
    assert np.isfinite(ibs_cox(S, df, t, d, grid, cc))
    w = weight_diagnostics(df, t, d, grid, cc, 1095)
    assert w["w_max"] >= w["w_median"] >= 1.0 and w["n_weights"] > 0
