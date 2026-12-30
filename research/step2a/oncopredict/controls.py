"""
OncoPredict AI - embedding-swap controls C1-C4 (outcome-independent).

All functions here use covariates only (never outcomes). They define which test patients may
receive which donor embedding, fix the common subset S, and sample one-to-one derangements
(no self-matching) inside S.

Sampling algorithms
  C1 (global)   : exact uniform derangement of S by rejection (uniform permutation, reject if any fixed point).
  C2 (same TSS) : exact uniform derangement inside each TSS block of S by rejection; the product is
                  uniform over all C2-admissible derangements of S.
  C3, C4        : Markov chain Monte Carlo over admissible derangements. Move: pick two recipients i, j
                  and exchange their donors; accept if both new pairs are admissible and neither is a
                  self-match. The proposal is symmetric, so the stationary distribution is uniform over
                  the class of derangements reachable from the start. Reachability of every admissible
                  derangement (irreducibility) is NOT guaranteed; two chains from different starts are
                  compared as a diagnostic.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _eq(v):
    v = np.asarray(v, dtype=object)
    ok = np.array([x is not None and not (isinstance(x, float) and np.isnan(x)) for x in v])
    return (v[:, None] == v[None, :]) & ok[:, None] & ok[None, :]


def compat(d, rule, age_caliper=10.0):
    """Admissibility matrix (recipient i may receive donor j). Diagonal False.
    rule: C1 | C2 | C3 | C4 | C4_sex | C4_grade2 | C4_exactgrade_sex | C4_nograde"""
    n = len(d)
    age = d["age"].to_numpy(float)
    age_ok = (np.abs(age[:, None] - age[None, :]) <= age_caliper) & ~np.isnan(age)[:, None] & ~np.isnan(age)[None, :]
    site = _eq(d["tss_code"])
    stage = _eq(d["stage_group"])
    gm = _eq(d["grade_model"])
    if rule == "C1":
        m = np.ones((n, n), bool)
    elif rule == "C2":
        m = site
    elif rule == "C3":
        m = stage & age_ok & gm
    elif rule == "C3_sex":
        m = stage & age_ok & gm & _eq(d["sex"])
    elif rule == "C4":
        m = site & stage & age_ok & gm
    elif rule == "C4_sex":
        m = site & stage & age_ok & gm & _eq(d["sex"])
    elif rule == "C4_grade2":
        m = site & stage & age_ok & _eq(d["grade_group2"])
    elif rule == "C4_exactgrade_sex":
        m = site & stage & age_ok & _eq(d["grade"]) & _eq(d["sex"])
    elif rule == "C4_nograde":
        m = site & stage & age_ok
    else:
        raise ValueError(rule)
    m = m.copy()
    np.fill_diagonal(m, False)
    return m


def max_cover(m, rng=None):
    """Assignment maximising the number of recipients with an admissible non-self donor.
    Deterministic when rng is None (ties broken by row order); random tie-breaking otherwise.
    Returns (sigma, covered) where sigma[i] = donor of i (sigma[i] == i means not swapped)."""
    n = m.shape[0]
    cost = np.where(m, 0.0, 1e6)
    np.fill_diagonal(cost, 1.0)
    if rng is not None:
        cost = cost + rng.uniform(0, 1e-6, size=cost.shape)
    r, c = linear_sum_assignment(cost)
    sigma = np.empty(n, int)
    sigma[r] = c
    covered = (sigma != np.arange(n)) & m[np.arange(n), sigma]
    return sigma, covered


def fixed_subset(m):
    """Common subset S for C0-C4: patients covered by the deterministic maximum-coverage C4 assignment.
    Covered patients form cycles of length >= 2 among themselves, so S admits a full C4 derangement."""
    _, covered = max_cover(m, rng=None)
    return np.flatnonzero(covered)


def uniform_derangement(n, rng, max_tries=100000):
    if n < 2:
        raise ValueError("block of size < 2")
    for _ in range(max_tries):
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p
    raise RuntimeError("rejection sampling failed")


def sample_C1(n, B, rng):
    return [uniform_derangement(n, rng) for _ in range(B)]


def sample_C2(blocks, n, B, rng):
    """blocks: list of index arrays (positions within S) sharing a TSS; each of size >= 2."""
    out = []
    for _ in range(B):
        s = np.arange(n)
        for b in blocks:
            p = uniform_derangement(len(b), rng)
            s[b] = b[p]
        out.append(s)
    return out


def sample_mcmc(m, B, rng, burn=5000, thin=500, init=None):
    n = m.shape[0]
    if init is None:
        init, cov = max_cover(m, rng)
        if not cov.all():
            raise RuntimeError("no full derangement of S under this rule")
    s = init.copy()
    acc = 0
    out = []
    total = burn + B * thin
    for step in range(total):
        i, j = rng.choice(n, 2, replace=False)
        si, sj = s[i], s[j]
        if sj != i and si != j and m[i, sj] and m[j, si]:
            s[i], s[j] = sj, si
            acc += 1
        if step >= burn and (step - burn) % thin == thin - 1:
            out.append(s.copy())
    return out, acc / total


def check_derangement(s, m):
    n = len(s)
    return (sorted(s) == list(range(n))) and not np.any(s == np.arange(n)) and bool(m[np.arange(n), s].all())


def pair_balance(d, s):
    """Pairwise recipient-donor agreement for one derangement (d indexed like s)."""
    r = d.reset_index(drop=True)
    don = r.iloc[s].reset_index(drop=True)
    out = {"mean_abs_dage": float(np.nanmean(np.abs(r["age"] - don["age"]))),
           "max_abs_dage": float(np.nanmax(np.abs(r["age"] - don["age"])))}
    for col in ["tss_code", "stage_group", "grade_model", "grade", "sex"]:
        out[f"same_{col}_pct"] = float(100 * np.mean(r[col].astype(str).values == don[col].astype(str).values))
    return out
