"""Tests for the E5 site-held-out module. Run: python -m pytest -q tests/"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oncopredict import pipeline as P               # noqa: E402
from oncopredict import site_heldout as SH          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config_step1.json")))


def toy(n=150, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"age": np.round(rng.normal(60, 10, n)), "sex": rng.choice(["MALE", "FEMALE"], n),
                       "stage_group": rng.choice(["I", "II", "III", "IV"], n), "grade_model": rng.choice(["G1-2", "G3", "G4"], n),
                       "grade": "G3", "tss_code": rng.choice(list("ABCDEFGH"), n)})
    E = rng.normal(size=(n, 20))
    t = rng.exponential(800, n) + 1; d = (rng.uniform(size=n) < 0.4).astype(int)
    return df, E, t, d


def test_site_folds_disjoint_complete_deterministic_balanced():
    df, _, _, d = toy(300)
    f1, tab = SH.site_folds(df["tss_code"].values, d)
    f2, _ = SH.site_folds(df["tss_code"].values[::-1], d[::-1])
    assert np.array_equal(f1, f2[::-1])                         # order of rows does not matter
    for c in set(df.tss_code):
        assert len(set(f1[df.tss_code.values == c])) == 1       # a centre never splits
    assert set(f1) == {0, 1, 2}
    ev = [d[f1 == j].sum() for j in range(3)]
    assert max(ev) - min(ev) <= max(r["events"] for r in tab)   # greedy LPT bound


def test_m0_matches_frozen_pipeline_m0():
    df, E, t, d = toy()
    a_pre, a = SH.fit_model("M0", df, E, t, d, {}, CFG)
    b_pre, b = P.fit_model("M0", df, E, t, d, {}, CFG)
    grid = np.asarray(CFG["time_grid"], float)
    assert np.array_equal(P.predict_surv(a_pre, a, df, E, grid)[0], P.predict_surv(b_pre, b, df, E, grid)[0])


def test_image_off_is_exactly_m0_and_grid():
    df, E, t, d = toy()
    g = SH.param_grid("M0I", CFG)
    assert len(g) == len(CFG["grid"]["k"]) * len(CFG["grid"]["lam_img"]) + 1 and g[-1] == {"img_off": True}
    assert all("lam_tss" not in p for p in g)
    grid = np.asarray(CFG["time_grid"], float)
    p0, m0 = SH.fit_model("M0", df, E, t, d, {}, CFG)
    p1, m1 = SH.fit_model("M0I", df, E, t, d, {"img_off": True}, CFG)
    assert np.array_equal(P.predict_surv(p0, m0, df, E, grid)[0], P.predict_surv(p1, m1, df, E, grid)[0])
    p2, _ = SH.fit_model("M0I", df, E, t, d, {"k": 8, "lam_img": 1.0}, CFG)
    _, lab = p2.transform(df, E)
    assert (lab == "img").sum() == 8 and (lab == "tss").sum() == 0


def test_tune_uses_training_rows_only():
    df, E, t, d = toy(seed=4)
    cfg = dict(CFG, grid={"k": [4], "lam_img": [1.0, 10.0], "lam_tss": [1.0]})
    P.AUDIT = []
    best, info = SH.tune("M0I", df.iloc[:100], E[:100], t[:100], d[:100], cfg, seed=11)
    log, P.AUDIT = P.AUDIT, None
    assert all(max(idx) < 100 for k, idx in log)
    assert len(info["inner_scores"]) == 3 and best in SH.param_grid("M0I", cfg)
