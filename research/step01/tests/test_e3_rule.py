"""E3 rule checks: the exact sampler under the rules without sex (C3, C4). Run: python -m pytest -q tests/"""
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_exact_swaps import brute, exact_probability, random_mixed   # noqa: E402
from oncopredict import controls as C                                  # noqa: E402
from oncopredict.exact_swaps import ExactDerangementSampler           # noqa: E402


def test_counts_and_exact_uniformity_without_sex():
    checked = 0
    for seed in range(40):
        rng = np.random.default_rng(2000 + seed)
        d = random_mixed(2000 + seed, 8)
        d["tss_code"] = "A1"; d["stage_group"] = "I"; d["age"] = np.round(rng.uniform(40, 52, 8))
        for rule in ["C3", "C4"]:
            perms = brute(d, rule)
            if not perms:
                with pytest.raises(ValueError):
                    ExactDerangementSampler(d, rule)
                continue
            smp = ExactDerangementSampler(d, rule)
            assert smp.count == len(perms)
            for p in perms:
                assert exact_probability(smp, np.array(p)) == Fraction(1, len(perms))
            checked += 1
    assert checked > 10


def test_rule_without_sex_admits_cross_sex_pairs_and_keeps_other_conditions():
    d = random_mixed(7, 60)
    A4, A4s = C.compat(d, "C4"), C.compat(d, "C4_sex")
    assert np.all(A4s <= A4)                                   # dropping sex only adds pairs
    col = {c: d[c].to_numpy(object) for c in ["sex", "tss_code", "stage_group", "grade_model"]}
    age = d["age"].to_numpy(float)
    cross = col["sex"][:, None] != col["sex"][None, :]
    assert (A4 & cross).sum() > 0 and not (A4s & cross).any()
    same = (col["tss_code"][:, None] == col["tss_code"][None, :]) & \
           (col["stage_group"][:, None] == col["stage_group"][None, :]) & \
           (col["grade_model"][:, None] == col["grade_model"][None, :]) & \
           (np.abs(age[:, None] - age[None, :]) <= 10)
    assert np.all(A4 <= same)


def test_samples_valid_under_c4_without_sex():
    for seed in range(20):
        d = random_mixed(seed, 60)
        d["age"] = d["age"] + np.random.default_rng(seed).uniform(0, 1, 60)
        S = C.fixed_subset(C.compat(d, "C4"))
        dS = d.iloc[S].reset_index(drop=True)
        smp = ExactDerangementSampler(dS, "C4")
        A = C.compat(dS, "C4")
        for s in smp.sample_many(10, np.random.default_rng(seed)):
            assert C.check_derangement(s, A) and not np.any(s == np.arange(len(s)))


def test_e3_v2_c0_c4_matches_frozen_swap_eval_on_s_and_c0():
    import json
    import e3_run
    from oncopredict import pipeline as P
    from oncopredict.metrics import KMCensoring
    from oncopredict.swaps_exact import swap_eval_exact
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = json.load(open(os.path.join(root, "config_step1.json")))
    cfg = dict(cfg, c4_rule="C4_sex", swap_B=10)
    rng = np.random.default_rng(5); n = 240
    d = random_mixed(55, n); d["tss_code"] = rng.choice(["A1", "B2"], n)
    d["age"] = d["age"] + rng.uniform(0, 1, n)
    E = rng.normal(size=(n, 20)); t = rng.exponential(700, n) + 1; ev = (rng.uniform(size=n) < 0.4).astype(int)
    tr, te = np.arange(160), np.arange(160, n)
    pre, cox = P.fit_model("M3", d.iloc[tr], E[tr], t[tr], ev[tr], {"k": 4, "lam_img": 1.0, "lam_tss": 1.0}, cfg)
    G = KMCensoring(t[tr], ev[tr])
    a = e3_run.swap_eval_c0_c4(pre, cox, d.iloc[te], E[te], t[te], ev[te], G, cfg, np.random.default_rng(1))
    b = swap_eval_exact(pre, cox, d.iloc[te], E[te], t[te], ev[te], G, cfg, np.random.default_rng(1))
    for k in ["S_n", "S_events", "S_events_le_tau", "IBS_C0", "C4_log10_admissible", "C4_components"]:
        assert a[k] == b[k]
    assert a["C4_valid"] and a["C4_cross_sex_pair_share"] == 0.0     # C4_sex never crosses sex
    assert 1 <= a["C4_distinct"] <= 10
