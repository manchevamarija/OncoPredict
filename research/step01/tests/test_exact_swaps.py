"""Tests for the exact uniform C3/C4 sampler (protocol v3.2 correction). Run: python -m pytest -q tests/"""
import itertools
import os
import sys
from collections import Counter
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oncopredict import controls as C                                  # noqa: E402
from oncopredict.exact_swaps import Component, ExactDerangementSampler, randbelow   # noqa: E402


def group(ages, tss=None, sex="MALE", stage="I", grade="G3"):
    n = len(ages)
    return pd.DataFrame({"age": np.asarray(ages, float), "sex": [sex] * n, "stage_group": [stage] * n,
                         "grade_model": [grade] * n, "grade": [grade] * n,
                         "tss_code": tss if tss is not None else ["A1"] * n})


def brute(d, rule):
    A = C.compat(d, rule)
    n = len(d)
    return [p for p in itertools.permutations(range(n)) if all(A[i, p[i]] for i in range(n))]


def exact_probability(smp, s):
    """Probability that the sampler returns s, computed exactly from its DP counts along s's path."""
    prob = Fraction(1)
    for c in smp.components:
        local_target = {}
        inv = {int(g): q for q, g in enumerate(c.idx)}
        for q, g in enumerate(c.idx):
            local_target[q] = inv[int(s[g])]
        # positions in age order
        pos = {int(o): k for k, o in enumerate(c.order)}
        perm = [pos[local_target[int(c.order[k])]] for k in range(c.n)]
        mask = 0
        for i in range(c.n):
            nm = c._next(i, mask, perm[i])
            prob *= Fraction(c._g(i + 1, nm), c._g(i, mask))
            mask = nm
    return prob


def random_mixed(seed, n):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"age": np.round(rng.uniform(40, 80, n)), "sex": rng.choice(["MALE", "FEMALE"], n),
                         "stage_group": rng.choice(["I", "III"], n), "grade_model": rng.choice(["G1-2", "G3"], n),
                         "grade": "G3", "tss_code": rng.choice(["A1", "B2"], n)})


# ------------------------------------------------------------------ exact counting
def test_counts_equal_brute_force_enumeration():
    for seed in range(120):
        d = random_mixed(seed, int(np.random.default_rng(seed).integers(4, 10)))
        for rule in ["C3_sex", "C4_sex"]:
            n_true = len(brute(d, rule))
            if n_true == 0:
                with pytest.raises(ValueError):
                    ExactDerangementSampler(d, rule)
            else:
                assert ExactDerangementSampler(d, rule).count == n_true


def test_three_patient_component_two_cycles_equal_probability():
    d = group([50, 55, 58])                        # all within 10 years: only the two 3-cycles are admissible
    perms = brute(d, "C4_sex")
    assert sorted(perms) == [(1, 2, 0), (2, 0, 1)]
    smp = ExactDerangementSampler(d, "C4_sex")
    assert smp.count == 2
    for p in perms:
        assert exact_probability(smp, np.array(p)) == Fraction(1, 2)
    rng = np.random.default_rng(0)
    cnt = Counter(tuple(smp.sample(rng)) for _ in range(20000))
    assert set(cnt) == set(perms)
    assert stats.chisquare(list(cnt.values())).pvalue > 0.001


def test_two_patient_component_single_swap():
    d = group([60, 64])
    smp = ExactDerangementSampler(d, "C4_sex")
    assert smp.count == 1 and tuple(smp.sample(np.random.default_rng(1))) == (1, 0)


def test_uniformity_exact_and_empirical_on_known_example():
    d = group([50, 52, 55, 58])                    # complete graph K4: 9 derangements
    perms = brute(d, "C4_sex")
    assert len(perms) == 9
    smp = ExactDerangementSampler(d, "C4_sex")
    assert all(exact_probability(smp, np.array(p)) == Fraction(1, 9) for p in perms)
    rng = np.random.default_rng(2)
    cnt = Counter(tuple(smp.sample(rng)) for _ in range(36000))
    assert set(cnt) == set(perms) and stats.chisquare([cnt[p] for p in perms]).pvalue > 0.001


def test_uniformity_on_a_chain_with_boundary_ages_and_ties():
    d = group([40, 45, 50, 50, 55, 60, 70, 71])    # windows of different widths, a tie, the exact 10-year edge
    perms = brute(d, "C4_sex")
    smp = ExactDerangementSampler(d, "C4_sex")
    assert smp.count == len(perms) > 1
    assert all(exact_probability(smp, np.array(p)) == Fraction(1, len(perms)) for p in perms)


def test_global_uniformity_over_several_components():
    # three components (TSS A1 ages 50-58, TSS B2 ages 50-55, TSS A1 ages 75-78) -> 2 x 1 x 1 or more
    d = group([50, 55, 58, 50, 52, 55, 75, 78], tss=["A1", "A1", "A1", "B2", "B2", "B2", "A1", "A1"])
    perms = brute(d, "C4_sex")
    smp = ExactDerangementSampler(d, "C4_sex")
    assert len(smp.components) == 3 and smp.count == len(perms) == 2 * 2 * 1
    for p in perms:
        assert exact_probability(smp, np.array(p)) == Fraction(1, len(perms))
    rng = np.random.default_rng(3)
    cnt = Counter(tuple(smp.sample(rng)) for _ in range(16000))
    assert set(cnt) == set(perms) and stats.chisquare([cnt[p] for p in perms]).pvalue > 0.001


def test_global_uniformity_exact_on_random_mixed_examples():
    for seed in range(40):
        d = random_mixed(1000 + seed, 8)
        for rule in ["C3_sex", "C4_sex"]:
            perms = brute(d, rule)
            if not perms:
                continue
            smp = ExactDerangementSampler(d, rule)
            for p in perms:
                assert exact_probability(smp, np.array(p)) == Fraction(1, len(perms))


# ------------------------------------------------------------------ constraints
def test_samples_satisfy_rule_and_have_no_self_swaps():
    for seed in range(30):
        d = random_mixed(seed, 60)
        d["age"] = d["age"] + np.random.default_rng(seed).uniform(0, 1, 60)
        for rule in ["C3_sex", "C4_sex"]:
            try:
                smp = ExactDerangementSampler(d, rule)
            except ValueError:
                continue
            A = C.compat(d, rule)
            for s in smp.sample_many(10, np.random.default_rng(seed)):
                assert C.check_derangement(s, A) and not np.any(s == np.arange(len(s)))


def test_fixed_subset_always_has_admissible_c3_and_c4_derangements():
    for seed in range(30):
        d = random_mixed(seed, 80)
        S = C.fixed_subset(C.compat(d, "C4_sex"))
        if len(S) == 0:
            continue
        dS = d.iloc[S].reset_index(drop=True)
        assert ExactDerangementSampler(dS, "C4_sex").count >= 1
        assert ExactDerangementSampler(dS, "C3_sex").count >= ExactDerangementSampler(dS, "C4_sex").count


def test_component_without_derangement_raises():
    d = group([50, 75])                            # 25 years apart: no admissible donor at all
    with pytest.raises(ValueError):
        ExactDerangementSampler(d, "C4_sex")


def test_non_interval_structure_is_rejected():
    A = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], bool)   # a 4-cycle in age order
    with pytest.raises(ValueError):
        Component(np.arange(4), A, np.array([1.0, 2.0, 3.0, 4.0]))


# ------------------------------------------------------------------ reproducibility, outcome independence
def test_reproducible_with_fixed_seed():
    d = random_mixed(7, 70)
    S = C.fixed_subset(C.compat(d, "C4_sex"))
    dS = d.iloc[S].reset_index(drop=True)
    a = ExactDerangementSampler(dS, "C4_sex").sample_many(20, np.random.default_rng(42))
    b = ExactDerangementSampler(dS, "C4_sex").sample_many(20, np.random.default_rng(42))
    c = ExactDerangementSampler(dS, "C4_sex").sample_many(20, np.random.default_rng(43))
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and not all(np.array_equal(x, y) for x, y in zip(a, c))


def test_outcomes_are_not_used():
    d = random_mixed(9, 70)
    S = C.fixed_subset(C.compat(d, "C4_sex"))
    dS = d.iloc[S].reset_index(drop=True)
    d2 = dS.assign(PFI=np.random.default_rng(1).integers(0, 2, len(dS)),
                   **{"PFI.time": np.random.default_rng(2).uniform(1, 3000, len(dS))})
    a = ExactDerangementSampler(dS, "C4_sex").sample_many(10, np.random.default_rng(5))
    b = ExactDerangementSampler(d2, "C4_sex").sample_many(10, np.random.default_rng(5))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_randbelow_is_uniform_and_handles_big_integers():
    rng = np.random.default_rng(0)
    draws = [randbelow(rng, 6) for _ in range(30000)]
    assert set(draws) == set(range(6)) and stats.chisquare(np.bincount(draws)).pvalue > 0.001
    big = 10 ** 40 + 7
    assert all(0 <= randbelow(rng, big) < big for _ in range(200))
