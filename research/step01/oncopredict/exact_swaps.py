"""
Exact uniform sampling of admissible C3/C4 derangements (protocol v3.2 correction, post-E1).

Replaces the donor-exchange MCMC of controls.sample_mcmc for C3 and C4, which was shown not to be
irreducible (e.g. the two 3-cycles of a 3-patient component are not connected by its move). The original
MCMC code in controls.py and pipeline.py is left unchanged.

Admissible space. Let S = {0..n-1} (the fixed subset of a test fold) and A the n x n admissibility matrix
of a rule (controls.compat): A[i, j] = 1 iff recipient i may receive donor j's embedding; A[i, i] = 0.
The admissible set is D(A) = {sigma in Sym(S) : A[i, sigma(i)] = 1 for all i} (one-to-one, no self-swap,
every pair satisfies the rule). We sample sigma uniformly from D(A), exactly.

Decomposition. Let G be the undirected graph with an edge {i, j} iff A[i, j] or A[j, i], and K_1..K_m its
connected components. Every sigma in D(A) maps each K_c onto itself (an edge leaves no component, and a
bijection that maps K_c into K_c maps it onto K_c), so D(A) = D(A_K1) x ... x D(A_Km) (restrictions to the
blocks). Hence |D(A)| = prod_c |D(A_Kc)|, and drawing sigma_c uniformly and independently on each D(A_Kc)
gives P(sigma) = prod_c 1/|D(A_Kc)| = 1/|D(A)|: the global permutation is exactly uniform.

Interval structure. For C3 and C4 every condition except age is an equality of categories, so a component
has one value of each category, and A[i, j] = 1 iff |age_i - age_j| <= 10 and i != j. With the component's
patients sorted by age, the allowed donors of recipient i together with i itself form a contiguous block
[l_i, r_i], and l_i, r_i are non-decreasing in i. The code verifies this from A itself (no use of the
caliper value) and raises if it fails.

Exact counting (dynamic programming). Assign donors to recipients 0, 1, ..., n-1 in age order. Because
l_i is non-decreasing, a donor column below l_{i+1} can no longer be taken after recipient i, so it must
already be used. State at recipient i: the set of used donors inside [l_i, r_i] (a bit mask; donors below
l_i are all used, donors above r_{i-1} all unused). g(i, mask) = number of ways to complete recipients
i..n-1; g(n, 0) = 1. Then |D(A_K)| = g(0, 0), computed with Python integers (no overflow, no rounding).

Exact sampling. From state (i, mask) choose donor j with probability g(i+1, mask_j) / g(i, mask) (the
counts of its completions); the probability of a full assignment telescopes to 1 / g(0, 0). Integer draws
are exactly uniform: a uniform integer below N is made from rng's 32-bit words by rejection.

Outcomes are never used: the sampler sees only covariates (age and the rule's categories).
"""
import sys

import numpy as np
from scipy.sparse.csgraph import connected_components

from . import controls as C

sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))


def randbelow(rng, n):
    """Exactly uniform integer in [0, n) for any positive Python int n, from numpy Generator rng."""
    if n <= 0:
        raise ValueError("n must be positive")
    k = int(n - 1).bit_length() if n > 1 else 1
    words = (k + 31) // 32
    while True:
        x = 0
        for w in rng.integers(0, 2 ** 32, size=words, dtype=np.uint64):
            x = (x << 32) | int(w)
        x >>= words * 32 - k
        if x < n:
            return x


class Component:
    """One connected component of the admissibility graph, with exact counting and exact sampling."""

    def __init__(self, idx, A_sub, ages_sub):
        self.idx = np.asarray(idx)
        n = len(idx)
        order = np.argsort(np.asarray(ages_sub, float), kind="mergesort")
        A = A_sub[np.ix_(order, order)]
        self.order = order
        self.n = n
        l, r = np.empty(n, int), np.empty(n, int)
        for i in range(n):
            allowed = set(np.flatnonzero(A[i]).tolist())
            if i in allowed:
                raise ValueError("self-swap admissible")
            block = allowed | {i}
            l[i], r[i] = min(block), max(block)
            if block != set(range(l[i], r[i] + 1)):
                raise ValueError("component is not an interval structure in age order")
        if np.any(np.diff(l) < 0) or np.any(np.diff(r) < 0):
            raise ValueError("windows are not monotone in age order")
        self.l, self.r = l, r
        self._memo = {}
        self.states = 0
        self.count = self._g(0, 0)

    def _next(self, i, mask, j):
        """State after giving donor j to recipient i, or None if a donor below l_{i+1} stays unused."""
        li = self.l[i]
        m2 = mask | (1 << (j - li))
        nl = self.l[i + 1] if i + 1 < self.n else self.n
        shift = nl - li
        low = (1 << shift) - 1
        if (m2 & low) != low:
            return None
        return m2 >> shift

    def _g(self, i, mask):
        if i == self.n:
            return 1 if mask == 0 else 0
        key = (i, mask)
        if key in self._memo:
            return self._memo[key]
        tot = 0
        li = self.l[i]
        for j in range(li, self.r[i] + 1):
            if j == i or (mask >> (j - li)) & 1:
                continue
            nm = self._next(i, mask, j)
            if nm is not None:
                tot += self._g(i + 1, nm)
        self._memo[key] = tot
        self.states += 1
        return tot

    def sample_local(self, rng):
        """Exactly uniform admissible derangement of the component, in age-order positions."""
        if self.count == 0:
            raise ValueError("component has no admissible derangement")
        perm = np.empty(self.n, int)
        mask = 0
        for i in range(self.n):
            li = self.l[i]
            cands = []
            for j in range(li, self.r[i] + 1):
                if j == i or (mask >> (j - li)) & 1:
                    continue
                nm = self._next(i, mask, j)
                if nm is not None:
                    c = self._g(i + 1, nm)
                    if c:
                        cands.append((j, nm, c))
            u = randbelow(rng, self._g(i, mask))
            for j, nm, c in cands:
                if u < c:
                    perm[i], mask = j, nm
                    break
                u -= c
        return perm

    def sample(self, rng):
        """Donor (component index, original order) for each recipient of the component."""
        p = self.sample_local(rng)
        out = np.empty(self.n, int)
        out[self.order] = self.order[p]
        return out


class ExactDerangementSampler:
    """Exact uniform sampler over D(A) for A = controls.compat(d, rule)."""

    def __init__(self, d, rule):
        self.A = C.compat(d, rule)
        n = self.A.shape[0]
        ages = d["age"].to_numpy(float)
        ncomp, lab = connected_components(self.A | self.A.T, directed=False)
        self.components = []
        for k in range(ncomp):
            idx = np.flatnonzero(lab == k)
            self.components.append(Component(idx, self.A[np.ix_(idx, idx)], ages[idx]))
        empty = [len(c.idx) for c in self.components if c.count == 0]
        if empty:
            raise ValueError(f"{len(empty)} component(s) without an admissible derangement (sizes {empty})")
        self.n = n
        self.count = 1
        for c in self.components:
            self.count *= c.count

    def sample(self, rng):
        s = np.arange(self.n)
        for c in self.components:
            s[c.idx] = c.idx[c.sample(rng)]
        return s

    def sample_many(self, B, rng):
        return [self.sample(rng) for _ in range(B)]

    def info(self):
        sizes = [len(c.idx) for c in self.components]
        return {"admissible_count": self.count, "n_components": len(sizes), "max_component": max(sizes),
                "max_window": int(max(int((c.r - c.l).max()) + 1 for c in self.components)),
                "dp_states": int(sum(c.states for c in self.components))}
