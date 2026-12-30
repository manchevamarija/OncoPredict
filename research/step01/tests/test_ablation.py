"""Tests for the E4 feature-block ablation. Run: python -m pytest -q tests/"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oncopredict import pipeline as P                               # noqa: E402
from oncopredict.ablation import ABLATIONS, make_preprocessor, use_ablation   # noqa: E402
from oncopredict.preprocess import Preprocessor                     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config_step1.json")))


def toy(n=150, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"age": np.round(rng.normal(60, 10, n)), "sex": rng.choice(["MALE", "FEMALE"], n),
                       "stage_group": rng.choice(["I", "II", "III", "IV"], n), "grade_model": rng.choice(["G1-2", "G3", "G4"], n),
                       "grade": "G3", "tss_code": rng.choice(["A1", "B2", "C3"], n, p=[.5, .3, .2])})
    E = rng.normal(size=(n, 20))
    t = rng.exponential(800, n) + 1; d = (rng.uniform(size=n) < 0.4).astype(int)
    return df, E, t, d


def test_full_ablation_is_identical_to_frozen_preprocessor():
    df, E, _, _ = toy()
    a = Preprocessor(["clin", "tss", "img"], k=5).fit(df, E)
    b = make_preprocessor(())(["clin", "tss", "img"], k=5).fit(df, E)
    Xa, la = a.transform(df, E); Xb, lb = b.transform(df, E)
    assert np.array_equal(Xa, Xb) and list(la) == list(lb)


def test_dropped_columns_are_exactly_the_named_block():
    df, E, _, _ = toy()
    full, lab = Preprocessor(["clin", "tss", "img"], k=5).fit(df, E).transform(df, E)
    for name, drop, n_drop, keep in [("no_grade", ("grade",), 2, [0, 1, 2, 3, 4]), ("no_stage", ("stage",), 3, [0, 1, 5, 6]),
                                     ("no_stage_grade", ("stage", "grade"), 5, [0, 1])]:
        assert ABLATIONS[name] == drop
        X, l2 = make_preprocessor(drop)(["clin", "tss", "img"], k=5).fit(df, E).transform(df, E)
        assert X.shape[1] == full.shape[1] - n_drop and (l2 == "clin").sum() == 7 - n_drop
        assert np.array_equal(X[:, :len(keep)], full[:, keep])                       # remaining clinical columns
        assert np.array_equal(X[:, len(keep):], full[:, 7:])                         # TSS and image untouched
        # k-slicing still acts on the image block only
        Xk, lk = make_preprocessor(drop)(["clin", "tss", "img"], k=5).fit(df, E).transform(df, E, k=3)
        assert (lk == "img").sum() == 3 and (lk == "clin").sum() == 7 - n_drop


def test_context_manager_restores_frozen_preprocessor_and_full_reproduces_run_cv():
    df, E, t, d = toy(seed=3)
    cfg = dict(CFG, outer_repeats=1, inner_folds=3, grid={"k": [3], "lam_img": [1.0], "lam_tss": [1.0]})
    ref = P.run_cv(df, E, t, d, cfg, models=("M1", "M3"), repeats=1, seed=7, controls=False)
    with use_ablation("full"):
        assert P.Preprocessor is not Preprocessor
        got = P.run_cv(df, E, t, d, cfg, models=("M1", "M3"), repeats=1, seed=7, controls=False)
    assert P.Preprocessor is Preprocessor
    for a, b in zip(ref, got):
        assert a["IBS_M1"] == b["IBS_M1"] and a["IBS_M3"] == b["IBS_M3"] and a["UnoC_M3"] == b["UnoC_M3"]
    with use_ablation("no_stage_grade"):
        abl = P.run_cv(df, E, t, d, cfg, models=("M1",), repeats=1, seed=7, controls=False)
    assert any(a["IBS_M1"] != b["IBS_M1"] for a, b in zip(ref, abl))


def test_ablation_still_fits_on_training_rows_only():
    df, E, _, _ = toy()
    tr = np.arange(100)
    a = make_preprocessor(("stage",))(["clin", "img"], k=4).fit(df.iloc[tr], E[tr])
    df2 = df.copy(); df2.loc[100:, "age"] += 100; E2 = E.copy(); E2[100:] += 50
    b = make_preprocessor(("stage",))(["clin", "img"], k=4).fit(df2.iloc[tr], E2[tr])
    assert a.age_mu_ == b.age_mu_ and np.allclose(a.pca_.components_, b.pca_.components_)
