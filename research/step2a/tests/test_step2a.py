"""Unit tests for STEP 2A (oncopredict/step2a.py): masks, exact marginalisation, imputer, K3/K7/K11 logic."""
import inspect
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oncopredict import step2a as S2                      # noqa: E402
from oncopredict.metrics import KMCensoring, brier_ipcw, ibs  # noqa: E402


def toy_cov(n=120, seed=0):
    rng = np.random.default_rng(seed)
    st = rng.choice(S2.STAGES, n, p=[0.5, 0.1, 0.25, 0.15])
    gr = rng.choice(S2.GRADES, n, p=[0.45, 0.4, 0.15])
    return pd.DataFrame({"age": rng.normal(60, 10, n), "sex": rng.choice(["MALE", "FEMALE"], n).astype(object),
                         "stage_group": st.astype(object), "grade_model": gr.astype(object), "grade": gr.astype(object),
                         "tss_code": rng.choice(["A1", "B2", "C3", "D4", "E5"], n, p=[0.4, 0.3, 0.2, 0.06, 0.04]).astype(object)})


def toy_emb(n=120, seed=0):
    return np.random.default_rng(seed + 1).normal(size=(n, 20))


# ---------------------------------------------------------------- masks
def test_n_mask_protocol_values():
    assert [S2.n_mask(p, 163) for p in (0, 0.10, 0.25, 0.50, 1.0)] == [0, 16, 41, 82, 163]


@pytest.mark.parametrize("mech,pat", [("MCAR", "SG"), ("MAR", "S"), ("MAR", "G"), ("MNAR", "SG")])
def test_mask_order_is_deterministic_permutation(mech, pat):
    te, tr = toy_cov(80, 1), toy_cov(160, 2)
    o1 = S2.mask_order(te, tr, pat, mech, 3, 1, 0)
    o2 = S2.mask_order(te, tr, pat, mech, 3, 1, 0)
    assert np.array_equal(o1, o2) and np.array_equal(np.sort(o1), np.arange(80))
    assert not np.array_equal(o1, S2.mask_order(te, tr, pat, mech, 3, 1, 1))     # replicate changes the seed


def test_masks_nested_by_p():
    te, tr = toy_cov(163, 1), toy_cov(326, 2)
    o = S2.mask_order(te, tr, "SG", "MCAR", 0, 0, 0)
    sets = [set(o[:S2.n_mask(p, 163)]) for p in (0.1, 0.25, 0.5, 1.0)]
    assert all(a <= b for a, b in zip(sets, sets[1:]))


def test_mask_generator_never_reads_outcomes():
    assert not {"t", "d", "time", "event"} & set(inspect.signature(S2.mask_order).parameters)
    te, tr = toy_cov(90, 1), toy_cov(180, 2)
    te2, tr2 = te.copy(), tr.copy()
    for x in (te2, tr2):
        x["PFI"] = np.random.default_rng(5).integers(0, 2, len(x)); x["PFI.time"] = np.random.default_rng(6).random(len(x))
    for mech, pat in [("MCAR", "SG"), ("MAR", "SG"), ("MNAR", "S")]:
        assert np.array_equal(S2.mask_order(te, tr, pat, mech, 0, 2, 0), S2.mask_order(te2, tr2, pat, mech, 0, 2, 0))


def test_mnar_and_mar_weighting_direction():
    te, tr = toy_cov(4000, 3), toy_cov(4000, 4)
    o = S2.mask_order(te, tr, "SG", "MNAR", 0, 0, 0)
    first = te.iloc[o[:1000]]["stage_group"].isin(["III", "IV"]).mean()
    assert first > te["stage_group"].isin(["III", "IV"]).mean() + 0.05
    o = S2.mask_order(te, tr, "SG", "MAR", 0, 0, 0)
    assert te.iloc[o[:1000]]["age"].mean() > te["age"].mean() + 1.0
    with pytest.raises(ValueError):
        S2.mask_order(te, tr, "G", "MNAR", 0, 0, 0)


def test_masked_table_sets_only_pattern_columns():
    cov = toy_cov(10)
    m = np.zeros(10, bool); m[[1, 4]] = True
    t = S2.masked_table(cov, "G", m)
    assert pd.isna(t.loc[[1, 4], "grade_model"]).all() and pd.isna(t.loc[[1, 4], "grade"]).all()
    assert t["stage_group"].equals(cov["stage_group"]) and not pd.isna(t.loc[0, "grade_model"])


# ---------------------------------------------------------------- exact marginalisation
def test_mix_matches_hand_computation():
    P12 = np.zeros((1, 12)); P12[0, 0] = 0.25; P12[0, 5] = 0.75
    S12 = np.ones((1, 12, 3)); S12[0, 0] = [0.9, 0.8, 0.5]; S12[0, 5] = [0.6, 0.4, 0.2]
    LP12 = np.zeros((1, 12)); LP12[0, 0] = -1.0; LP12[0, 5] = 2.0
    S, lp = S2.mix(P12, S12, LP12)
    assert np.allclose(S[0], [0.25 * 0.9 + 0.75 * 0.6, 0.25 * 0.8 + 0.75 * 0.4, 0.25 * 0.5 + 0.75 * 0.2], atol=1e-15)
    assert lp[0] == pytest.approx(0.25 * -1.0 + 0.75 * 2.0, abs=1e-15)
    assert S2.check_curves(S)["ok"]


def test_ibs_of_mixture_is_weighted_before_ibs():
    # IBS(mixture curve) differs from the mixture of IBSs: the protocol weights curves first
    t, d = np.array([100., 400., 800., 1200.]), np.array([1, 1, 0, 1])
    grid = np.array([30., 300., 600., 900., 1095.])
    G = KMCensoring(np.array([50., 200., 500., 700., 900., 1300.]), np.array([0, 1, 0, 1, 0, 0]))
    Sa, Sb = np.full((4, 5), 0.9), np.full((4, 5), 0.3)
    mixed = 0.5 * Sa + 0.5 * Sb
    assert ibs(mixed, t, d, grid, G) != pytest.approx(0.5 * ibs(Sa, t, d, grid, G) + 0.5 * ibs(Sb, t, d, grid, G))


def fitted_imputer(kind="titan"):
    cov, emb = toy_cov(200, 7), toy_emb(200, 7)
    return S2.Imputer(kind, k_imp=4, min_tss=10).fit(cov, emb), cov, emb


@pytest.mark.parametrize("pat", ["S", "G", "SG"])
@pytest.mark.parametrize("kind", ["clinical", "titan"])
def test_combo_probs_valid_and_on_right_cells(pat, kind):
    imp, _, _ = fitted_imputer(kind)
    te, et = toy_cov(40, 8), toy_emb(40, 8)
    P12 = S2.combo_probs(imp, S2.masked_table(te, pat), et, pat)
    assert S2.check_probs(P12)["ok"]
    P = P12.reshape(40, 4, 3)
    if pat == "S":
        gi = [S2.GRADES.index(g) for g in te["grade_model"]]
        assert np.allclose(P[np.arange(40), :, gi].sum(1), 1)
    if pat == "G":
        si = [S2.STAGES.index(s) for s in te["stage_group"]]
        assert np.allclose(P[np.arange(40), si, :].sum(1), 1)


def test_sg_factorisation_marginal_equals_I1():
    imp, _, _ = fitted_imputer()
    te, et = toy_cov(30, 9), toy_emb(30, 9)
    P12 = S2.combo_probs(imp, S2.masked_table(te, "SG"), et, "SG")
    Z = imp._base(S2.masked_table(te, "SG"), et)
    assert np.allclose(P12.reshape(30, 4, 3).sum(2), imp.p_stage(Z), atol=1e-14)


def test_K7_true_masked_values_not_used():
    imp, _, _ = fitted_imputer()
    te, et = toy_cov(30, 10), toy_emb(30, 10)
    alt = te.copy(); alt["stage_group"] = "IV"; alt["grade_model"] = "G4"; alt["grade"] = "G4"
    for pat in ("SG",):
        assert np.array_equal(S2.combo_probs(imp, S2.masked_table(te, pat), et, pat),
                              S2.combo_probs(imp, S2.masked_table(alt, pat), et, pat))
    with pytest.raises(ValueError):
        S2.combo_probs(imp, te, et, "SG")          # unmasked table refused


def test_imputer_fit_signature_has_no_outcome():
    assert list(inspect.signature(S2.Imputer.fit).parameters) == ["self", "cov", "emb"]


def test_clinical_imputer_ignores_embeddings():
    imp, _, _ = fitted_imputer("clinical")
    te, et = toy_cov(20, 11), toy_emb(20, 11)
    assert np.array_equal(S2.combo_probs(imp, S2.masked_table(te, "SG"), et, "SG"),
                          S2.combo_probs(imp, S2.masked_table(te, "SG"), et * 0 + 5, "SG"))


def test_fallback_marks_failed_when_last_step_does_not_converge():
    cov, emb = toy_cov(200, 12), toy_emb(200, 12)
    sched = [{"C": 1.0, "max_iter": 1}, {"C": 1.0, "max_iter": 2}, {"C": 0.1, "max_iter": 2}]
    imp = S2.Imputer("titan", k_imp=4, schedule=sched).fit(cov, emb)
    inf = imp.info()["I1"]
    assert inf["failed"] and len(inf["steps"]) == 3
    ok = S2.Imputer("clinical").fit(cov, emb).info()["I1"]
    assert not ok["failed"] and ok["steps"][0]["converged"]


# ---------------------------------------------------------------- K3 / K11 logic
def test_K3_empty_mask_returns_base_exactly():
    base_S, base_lp = np.random.default_rng(0).random((10, 5)), np.random.default_rng(1).normal(size=10)
    mixA = (np.zeros((10, 5)), np.zeros(10)); mixB = (np.ones((10, 5)), np.ones(10))
    m = np.zeros(10, bool)
    SA, lA = S2.assemble(base_S, base_lp, *mixA, m); SB, lB = S2.assemble(base_S, base_lp, *mixB, m)
    assert np.array_equal(SA, base_S) and np.array_equal(SB, base_S) and np.array_equal(lA, lB)


def test_K11_identity_on_toy():
    rng = np.random.default_rng(3)
    n = 60
    t = rng.uniform(20, 1500, n); d = rng.integers(0, 2, n)
    G = KMCensoring(rng.uniform(20, 1500, 120), rng.integers(0, 2, 120))
    grid = np.r_[np.arange(30, 1081, 30), 1095.0]
    base = np.sort(rng.random((n, len(grid))), axis=1)[:, ::-1]
    m = np.zeros(n, bool); m[rng.choice(n, 15, replace=False)] = True
    SA, SB = base.copy(), base.copy()
    SA[m] = np.clip(base[m] * 0.9, 0, 1); SB[m] = np.clip(base[m] * 1.05, 0, 1)
    whole = ibs(SA, t, d, grid, G) - ibs(SB, t, d, grid, G)
    masked = ibs(SA[m], t[m], d[m], grid, G) - ibs(SB[m], t[m], d[m], grid, G)
    assert abs(whole - m.sum() / n * masked) <= 1e-12
