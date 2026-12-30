"""Unit and analytic tests for the Step 1 implementation. Run: python -m pytest -q tests/"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oncopredict import controls as C               # noqa: E402
from oncopredict import pipeline as P               # noqa: E402
from oncopredict.cohort import landmark             # noqa: E402
from oncopredict.coxridge import RidgeCox, neg_loglik_grad   # noqa: E402
from oncopredict.metrics import (IPCWSupportError, KMCensoring, brier_ipcw, harrell_c, ibs,  # noqa: E402
                                 ipcw_support, uno_c)
from oncopredict import simulate as SIM             # noqa: E402
from oncopredict.preprocess import Preprocessor     # noqa: E402
from oncopredict.simulate import CensoringSampler   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config_step1.json")))


def surv_data(n=300, p=4, seed=0, ties=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.linspace(-0.8, 0.8, p)
    T = rng.exponential(1 / np.exp(X @ beta))
    Cc = rng.exponential(1.5, size=n)
    t = np.minimum(T, Cc); d = (T <= Cc).astype(int)
    if ties:
        t = np.round(t, 1) + 0.1
    return X, t, d, beta


# ------------------------------------------------------------------ Cox
def test_gradient_matches_finite_differences():
    X, t, d, _ = surv_data(ties=True)
    pen = np.array([0.0, 0.1, 0.5, 2.0])
    m = RidgeCox(pen)
    b = np.array([0.3, -0.2, 0.1, 0.05])
    f, g = m._obj(b, X, t, d, len(t))
    eps = 1e-6
    fd = np.array([(m._obj(b + eps * e, X, t, d, len(t))[0] - m._obj(b - eps * e, X, t, d, len(t))[0]) / (2 * eps)
                   for e in np.eye(4)])
    assert np.allclose(g, fd, atol=1e-6)


def test_unpenalized_matches_statsmodels_breslow():
    sm = pytest.importorskip("statsmodels.duration.hazard_regression")
    X, t, d, _ = surv_data(ties=True)
    ours = RidgeCox(np.zeros(4)).fit(X, t, d)
    ref = sm.PHReg(t, X, status=d, ties="breslow").fit()
    assert np.allclose(ours.coef_, ref.params, atol=1e-5)
    assert np.isclose(-neg_loglik_grad(ours.coef_, X, t, d)[0], ref.llf, atol=1e-6)


def test_breslow_baseline_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.duration.hazard_regression")
    X, t, d, _ = surv_data(ties=True)
    ours = RidgeCox(np.zeros(4)).fit(X, t, d)
    ref = sm.PHReg(t, X, status=d, ties="breslow").fit()
    times, cumhaz, _ = ref.baseline_cumulative_hazard[0]
    # statsmodels reports the left limit H(t_k-) at each event time; ours is right-continuous H(t_k)
    assert np.allclose(ours.event_times_, times)
    assert cumhaz[0] == 0 and np.allclose(ours.cumhaz_[:-1], cumhaz[1:], rtol=1e-6)


def test_ridge_block_penalty_matches_statsmodels_regularized():
    sm = pytest.importorskip("statsmodels.duration.hazard_regression")
    X, t, d, _ = surv_data(ties=True)
    pen = np.array([0.0, 0.05, 0.2, 1.0])
    ours = RidgeCox(pen).fit(X, t, d)
    ref = sm.PHReg(t, X, status=d, ties="breslow").fit_regularized(alpha=pen, L1_wt=0.0)
    assert np.allclose(ours.coef_, ref.params, atol=2e-4)


def test_no_ties_matches_lifelines():
    ll = pytest.importorskip("lifelines")
    X, t, d, _ = surv_data(ties=False)
    ours = RidgeCox(np.zeros(4)).fit(X, t, d)
    df = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"]); df["time"] = t; df["event"] = d
    ref = ll.CoxPHFitter().fit(df, "time", "event")
    assert np.allclose(ours.coef_, ref.params_.values, atol=1e-4)


def test_ridge_stationarity_and_shrinkage():
    X, t, d, _ = surv_data(ties=True)
    norms = []
    for lam in [0.0, 0.1, 1.0, 100.0]:
        m = RidgeCox(np.full(4, lam)).fit(X, t, d)
        assert m.converged_ and m.grad_norm_ < 1e-5
        norms.append(np.linalg.norm(m.coef_))
    assert all(a > b for a, b in zip(norms, norms[1:])) and norms[-1] < 0.02


def test_recovers_true_coefficients():
    X, t, d, beta = surv_data(n=4000, seed=3, ties=False)
    m = RidgeCox(np.zeros(4)).fit(X, t, d)
    assert np.allclose(m.coef_, beta, atol=0.08)


# ------------------------------------------------------------------ metrics
def test_km_censoring_left_right_limits_and_ties_events_first():
    # at t=2 one event and one censoring: the event leaves first, so the censoring risk set is 4 - 1 = 3
    t = np.array([1., 2., 2., 3., 4.]); d = np.array([1, 0, 1, 0, 1])
    G = KMCensoring(t, d)
    assert G(1.5) == 1.0 and np.isclose(G(2.0), 1 - 1 / 3) and G(2.0, left=True) == 1.0
    assert np.isclose(G(3.0), (2 / 3) * (1 - 1 / 2))
    assert list(G.n_risk) == [3, 2]


def test_reverse_km_equals_km_with_censorings_moved_just_after_events():
    """Events-before-censoring at ties = the censoring KM after shifting every censored time by +eps."""
    X, t, d, _ = surv_data(n=400, seed=11, ties=True)
    assert len(set(t[d == 1]) & set(t[d == 0])) > 5          # the data really have mixed ties
    eps = 1e-7
    G = KMCensoring(t, d)
    G_shift = KMCensoring(np.where(d == 0, t + eps, t), d)
    q = np.unique(t)
    assert np.allclose(G(q + 2 * eps), G_shift(q + 2 * eps)) and np.allclose(G(q - eps), G_shift(q - eps))


def test_ipcw_raises_without_support_instead_of_flooring():
    t_tr = np.array([1., 2., 3.]); d_tr = np.array([1, 1, 0])      # last time is a censoring: G(3) = 0
    G = KMCensoring(t_tr, d_tr)
    assert G(3.0) == 0.0
    t_te = np.array([1.5, 4.0]); d_te = np.array([1, 0])
    with pytest.raises(IPCWSupportError):
        brier_ipcw(np.full((2, 1), 0.5), t_te, d_te, np.array([3.5]), G)
    with pytest.raises(IPCWSupportError):
        uno_c(np.array([1.0, 0.0]), np.array([3.0, 4.0]), np.array([1, 0]), 10.0, G)
    # where no weight needs G(3) the metric is defined
    assert np.isfinite(brier_ipcw(np.full((2, 1), 0.5), t_te, d_te, np.array([2.5]), G)).all()
    assert ipcw_support(G, t_te, d_te, 2.5)["G_tau"] > 0


def test_brier_equals_plain_brier_without_censoring():
    rng = np.random.default_rng(1)
    t = rng.exponential(1, 200); d = np.ones(200, int)
    grid = np.array([0.3, 0.7, 1.2])
    S = rng.uniform(size=(200, 3))
    G = KMCensoring(t, d)
    plain = ((t[:, None] > grid[None, :]).astype(float) - S) ** 2
    assert np.allclose(brier_ipcw(S, t, d, grid, G), plain.mean(0))


def test_brier_of_km_equals_s_times_one_minus_s():
    """Analytic identity: with KM-IPCW weights estimated on the same data and the marginal KM as the
    prediction, IPCW Brier(t) = S_KM(t) * (1 - S_KM(t)) (no ties)."""
    rng = np.random.default_rng(2)
    T = rng.exponential(1, 500); Cc = rng.exponential(1.2, 500)
    t = np.minimum(T, Cc); d = (T <= Cc).astype(int)
    grid = np.array([0.2, 0.5, 1.0])
    Skm = KMCensoring(t, 1 - d)(grid)       # KM of the event = 'censoring' KM with indicators swapped
    G = KMCensoring(t, d)
    bs = brier_ipcw(np.tile(Skm, (len(t), 1)), t, d, grid, G)
    assert np.allclose(bs, Skm * (1 - Skm), atol=1e-10)


def test_uno_equals_harrell_without_censoring_and_is_rank_invariant():
    rng = np.random.default_rng(4)
    t = rng.exponential(1, 150); d = np.ones(150, int); r = -np.log(t) + rng.normal(0, 1, 150)
    G = KMCensoring(t, d)
    assert np.isclose(uno_c(r, t, d, np.inf, G), harrell_c(r, t, d))
    assert np.isclose(uno_c(np.exp(r), t, d, np.inf, G), uno_c(r, t, d, np.inf, G))
    assert uno_c(r, t, d, 0.5, G) != uno_c(r, t, d, np.inf, G)


def test_ibs_uses_common_grid_ending_at_tau():
    g = np.asarray(CFG["time_grid"])
    assert g[-1] == CFG["tau"] == 1095 and g[0] == 30 and np.all(np.diff(g) > 0)


# ------------------------------------------------------------------ preprocessing
def toy_df(n=120, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"age": rng.normal(60, 10, n), "sex": rng.choice(["MALE", "FEMALE"], n),
                         "stage_group": rng.choice(["I", "II", "III", "IV"], n),
                         "grade_model": rng.choice(["G1-2", "G3", "G4"], n),
                         "grade": rng.choice(["G2", "G3", "G4"], n),
                         "tss_code": rng.choice(["A1", "B2", "C3", "D4", "E5"], n, p=[.4, .3, .2, .06, .04])}), \
        rng.normal(size=(n, 20))


def test_preprocessor_fits_on_train_only():
    df, E = toy_df()
    tr, te = np.arange(80), np.arange(80, 120)
    p1 = Preprocessor(["clin", "tss", "img"], k=5).fit(df.iloc[tr], E[tr])
    df2, E2 = df.copy(), E.copy()
    df2.loc[te, "age"] += 100; E2[te] += 50; df2.loc[te, "tss_code"] = "ZZ"
    p2 = Preprocessor(["clin", "tss", "img"], k=5).fit(df2.iloc[tr], E2[tr])
    assert p1.age_mu_ == p2.age_mu_ and np.allclose(p1.emb_mu_, p2.emb_mu_)
    assert np.allclose(p1.pca_.components_, p2.pca_.components_)
    X, lab = p1.transform(df.iloc[tr], E[tr])
    assert abs(X[:, 0].mean()) < 1e-9 and (lab == "img").sum() == 5


def test_pca_slicing_equals_separate_fit():
    df, E = toy_df()
    big = Preprocessor(["clin", "img"], k=10).fit(df, E)
    small = Preprocessor(["clin", "img"], k=4).fit(df, E)
    Xb, lb = big.transform(df, E, k=4)
    Xs, ls = small.transform(df, E)
    assert np.allclose(Xb, Xs, atol=1e-8) and list(lb) == list(ls)


def test_warm_start_reaches_same_optimum():
    X, t, d, _ = surv_data(ties=True)
    pen = np.full(4, 0.3)
    a = RidgeCox(pen).fit(X, t, d)
    b = RidgeCox(pen).fit(X, t, d, beta0=np.ones(4))
    assert np.allclose(a.coef_, b.coef_, atol=1e-5)


def test_tss_pooling_and_unseen_levels():
    df, E = toy_df(n=100, seed=5)
    p = Preprocessor(["tss"], min_tss=10).fit(df, E)
    m = p._map_tss(np.array(["ZZ", "A1"]))
    assert m[0] in ("other", p.tss_ref_) and m[1] == "A1"
    assert p.tss_ref_ not in p.tss_levels_


# ------------------------------------------------------------------ controls
def test_swaps_valid_fixed_S_and_outcome_independent():
    df, E = toy_df(n=150, seed=7)
    df["age"] = np.round(df["age"])
    M = C.compat(df, "C4_sex")
    S = C.fixed_subset(M)
    assert len(S) > 0
    dS = df.iloc[S].reset_index(drop=True)
    rng = np.random.default_rng(0)
    for rule in ["C3_sex", "C4_sex"]:
        perms, _ = C.sample_mcmc(C.compat(dS, rule), 20, rng, burn=500, thin=50)
        assert all(C.check_derangement(p, C.compat(dS, rule)) for p in perms)
    for p in C.sample_C1(len(S), 20, rng):
        assert C.check_derangement(p, C.compat(dS, "C1"))
    blocks = [np.flatnonzero(dS["tss_code"].values == v) for v in dS["tss_code"].unique()]
    for p in C.sample_C2(blocks, len(S), 20, rng):
        assert C.check_derangement(p, C.compat(dS, "C2"))
    # S depends on covariates only: adding outcome columns changes nothing
    df2 = df.assign(PFI=np.random.default_rng(1).integers(0, 2, len(df)), t=np.random.default_rng(2).uniform(size=len(df)))
    assert np.array_equal(C.fixed_subset(C.compat(df2, "C4_sex")), S)


# ------------------------------------------------------------------ nested CV leak audit + landmark
def test_nested_cv_never_fits_on_test_rows():
    df, E = toy_df(n=150, seed=9)
    df["age"] = np.round(df["age"])
    rng = np.random.default_rng(3)
    t = rng.exponential(800, 150) + 1; d = (rng.uniform(size=150) < 0.4).astype(int)
    cfg = dict(CFG, outer_repeats=1, inner_folds=3, swap_B=3, mcmc_burn=50, mcmc_thin=5,
               grid={"k": [3], "lam_img": [0.1], "lam_tss": [0.1]})
    P.AUDIT = []
    try:
        rows = P.run_cv(df, E, t, d, cfg, models=("M1", "M3"), repeats=1)
    finally:
        log, P.AUDIT = P.AUDIT, None
    test = None
    n_fits = 0
    for kind, idx in log:
        if kind == "fold":
            test = set(idx)
        else:
            n_fits += 1
            assert test is not None and not (set(idx) & test)
    assert n_fits > 0 and len(rows) == 3


def _toy_cv_data(n=150, seed=9):
    df, E = toy_df(n=n, seed=seed)
    df["age"] = np.round(df["age"])
    rng = np.random.default_rng(3)
    t = rng.exponential(800, n) + 1; d = (rng.uniform(size=n) < 0.4).astype(int)
    return df, E, t, d


def test_image_off_is_identical_to_m1_and_swaps_give_zero():
    df, E, t, d = _toy_cv_data()
    cfg = dict(CFG, inner_folds=3, swap_B=5, mcmc_burn=50, mcmc_thin=5)
    grid = np.asarray(cfg["time_grid"], float)
    tr, te = np.arange(100), np.arange(100, 150)
    p = {"img_off": True, "lam_tss": 1.0}
    pre3, cox3 = P.fit_model("M3", df.iloc[tr], E[tr], t[tr], d[tr], p, cfg)
    pre1, cox1 = P.fit_model("M1", df.iloc[tr], E[tr], t[tr], d[tr], {"lam_tss": 1.0}, cfg)
    s3, r3 = P.predict_surv(pre3, cox3, df.iloc[te], E[te], grid)
    s1, r1 = P.predict_surv(pre1, cox1, df.iloc[te], E[te], grid)
    assert np.array_equal(cox3.coef_, cox1.coef_) and np.array_equal(s3, s1) and np.array_equal(r3, r1)
    s3b, _ = P.predict_surv(pre3, cox3, df.iloc[te], E[te][::-1], grid)    # embeddings are ignored
    assert np.array_equal(s3, s3b)
    G = KMCensoring(t[tr], d[tr])
    sw = P.swap_eval(pre3, cox3, df.iloc[te], E[te], t[te], d[te], G, dict(cfg, swap_B=50), np.random.default_rng(0))
    assert "IBS_C0" in sw
    if "IBS_C0" in sw:
        assert all(sw[f"dC_C{k}"] == 0.0 for k in range(1, 5))


def test_image_off_in_inner_grid_and_selected_m3_equals_m1():
    df, E, t, d = _toy_cv_data()
    E = np.random.default_rng(5).normal(size=E.shape)          # pure-noise embeddings
    cfg = dict(CFG, outer_repeats=1, inner_folds=3, swap_B=3, mcmc_burn=50, mcmc_thin=5,
               grid={"k": [3], "lam_img": [0.001], "lam_tss": [0.1, 1.0]})
    cands = P.param_grid("M3", cfg)
    assert sum(c.get("img_off", False) for c in cands) == 2
    rows = P.run_cv(df, E, t, d, cfg, models=("M1", "M3"), repeats=1)
    for r in rows:
        if r["img_off_M3"]:
            assert r["IBS_M3"] == r["IBS_M1"] and r["dIBS_M1_minus_M3"] == 0.0
            assert all(r.get(f"dC_C{k}", 0.0) == 0.0 for k in range(1, 5))
    assert "G_tau" in rows[0] and rows[0]["G_tau"] > 0


def test_bprime_signal_is_low_rank_and_orthogonal_to_clinical_and_tss():
    df, E = toy_df(n=200, seed=13)
    comps = SIM.components(df, E, seed=1)
    Xfull, _ = SIM.design(df)
    zbp = comps["Bp"]
    assert abs(zbp.mean()) < 1e-9 and np.isclose(zbp.std(), 1.0)
    assert np.allclose(Xfull.T @ zbp, 0, atol=1e-8)                 # residualised on clinical + TSS
    assert np.array_equal(comps["F"], comps["Bp"])                    # F uses the B' signal
    Z = (E - E.mean(0)) / E.std(0)
    U = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[0]
    proj = np.column_stack([np.ones(len(Z)), U[:, :4], Xfull])
    r = zbp - proj @ np.linalg.lstsq(proj, zbp, rcond=None)[0]
    assert np.allclose(r, 0, atol=1e-8)                               # lies in span(PC1-4, clinical, TSS)


def test_censoring_sampler_uses_events_first_ties():
    t = np.array([1., 2., 2., 3., 4.]); d = np.array([1, 0, 1, 0, 1])
    cs = CensoringSampler(t, d)
    assert np.allclose(cs.G, KMCensoring(t, d).vals)


def test_landmark_shifts_origin():
    df = pd.DataFrame({"x": range(5)})
    t = np.array([50., 90., 91., 400., 1000.]); d = np.array([1, 1, 0, 1, 0])
    df2, t2, d2, keep = landmark(df, t, d, 90)
    assert list(df2["x"]) == [2, 3, 4] and np.allclose(t2, [1., 310., 910.]) and list(d2) == [0, 1, 0]


def test_censoring_sampler_reproduces_distribution():
    rng = np.random.default_rng(0)
    T = rng.exponential(1000, 5000); Cc = rng.uniform(0, 3000, 5000)
    t = np.minimum(T, Cc); d = (T <= Cc).astype(int)
    cs = CensoringSampler(t, d)
    draws = cs.sample(20000, rng)
    for q in [500, 1000, 2000]:
        assert abs((draws > q).mean() - (1 - q / 3000)) < 0.03
