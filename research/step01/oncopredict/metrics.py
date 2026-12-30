"""
Censoring-aware metrics. The censoring distribution G is ALWAYS estimated on the training fold.

KM-IPCW assumption: censoring independent of the event time and of covariates (random censoring).
Covariate-dependent IPCW (Cox model for censoring) is a pre-specified sensitivity analysis (E7).

Reverse Kaplan-Meier (protocol v3): at a time where events and censorings coincide, the events are
taken to occur BEFORE the censorings (as in scikit-survival's kaplan_meier_estimator(reverse=True)).
So the censoring risk set at u is #(t >= u) - #(events at u).

Brier score at t (Graf et al. 1999):
    BS(t) = 1/n sum_i [ S(t|x_i)^2 * 1(T_i<=t, d_i=1) / G(T_i-)  +  (1-S(t|x_i))^2 * 1(T_i>t) / G(t) ]
IBS on grid g_1..g_K: trapezoidal integral of BS over [g_1, g_K] divided by (g_K - g_1).
Uno C truncated at tau: pairs (i,j) with d_i=1, T_i<T_j, T_i<tau, weight G(T_i)^-2; risk ties count 1/2.

IPCW support (protocol v3): there is no floor on G. If any weight that a metric needs has G <= 0, the
metric raises IPCWSupportError instead of silently capping the weight.
"""
import numpy as np


class IPCWSupportError(ValueError):
    """A needed inverse-probability-of-censoring weight has G <= 0 (no support in the training fold)."""


class KMCensoring:
    """Reverse Kaplan-Meier estimate of the censoring survival G(t) = P(C > t) from training data.
    Ties: events precede censorings at the same time."""

    def __init__(self, t, d):
        t = np.asarray(t, float); d = np.asarray(d, int); c = 1 - d          # censoring indicator
        self.times = np.unique(t[c == 1])
        s, vals, risk = 1.0, [], []
        for u in self.times:
            n_risk = (t >= u).sum() - ((t == u) & (d == 1)).sum()             # events at u leave first
            s *= 1 - ((t == u) & (c == 1)).sum() / n_risk
            vals.append(s); risk.append(n_risk)
        self.vals = np.array(vals)
        self.n_risk = np.array(risk, int)

    def __call__(self, x, left=False):
        """G(x) (right-continuous) or G(x-) if left=True."""
        x = np.asarray(x, float)
        if len(self.times) == 0:                     # no censoring in the training data: G == 1
            return np.ones_like(x)
        side = "left" if left else "right"
        idx = np.searchsorted(self.times, x, side=side) - 1
        return np.where(idx >= 0, self.vals[np.clip(idx, 0, None)], 1.0)


def brier_ipcw(surv, t, d, grid, G):
    """surv: (n, K) predicted S(grid_k | x_i). Returns BS at each grid point."""
    t = np.asarray(t, float); d = np.asarray(d, int); grid = np.asarray(grid, float)
    Gt = G(grid)                                         # (K,)
    GTi = G(t, left=True)                                # (n,)
    died = (t[:, None] <= grid[None, :]) & (d[:, None] == 1)
    alive = t[:, None] > grid[None, :]
    need_ev = died.any(1)
    need_grid = alive.any(0)
    if np.any(GTi[need_ev] <= 0) or np.any(Gt[need_grid] <= 0):
        raise IPCWSupportError(
            f"G <= 0 for {int((GTi[need_ev] <= 0).sum())} event weights and "
            f"{int((Gt[need_grid] <= 0).sum())} grid weights")
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(died, surv ** 2 / GTi[:, None], 0.0) + np.where(alive, (1 - surv) ** 2 / Gt[None, :], 0.0)
    return term.mean(0)


def ibs(surv, t, d, grid, G):
    bs = brier_ipcw(surv, t, d, grid, G)
    grid = np.asarray(grid, float)
    return float(np.trapezoid(bs, grid) / (grid[-1] - grid[0]))


def uno_c(risk, t, d, tau, G):
    risk = np.asarray(risk, float); t = np.asarray(t, float); d = np.asarray(d, int)
    comp = (d[:, None] == 1) & (t[:, None] < t[None, :]) & (t[:, None] < tau)
    Gi = G(t)
    used = comp.any(1)
    if np.any(Gi[used] <= 0):
        raise IPCWSupportError(f"G <= 0 for {int((Gi[used] <= 0).sum())} comparable events (Uno C)")
    with np.errstate(divide="ignore"):
        w = np.where(used, 1.0 / np.where(used, Gi, 1.0) ** 2, 0.0)
    conc = (risk[:, None] > risk[None, :]) + 0.5 * (risk[:, None] == risk[None, :])
    num = (comp * conc * w[:, None]).sum()
    den = (comp * w[:, None]).sum()
    return float(num / den) if den > 0 else np.nan


def ipcw_support(G, t_test, d_test, tau):
    """Diagnostics: G(tau) from the training fold, the smallest weight-relevant G on the test fold, and
    the number at risk in the training censoring KM at the last censoring time <= tau."""
    t = np.asarray(t_test, float); d = np.asarray(d_test, int)
    ev = (d == 1) & (t <= tau)
    g_ev = G(t[ev], left=True)
    g_min = float(min(G(np.array([tau]))[0], g_ev.min() if len(g_ev) else 1.0))
    k = np.searchsorted(G.times, tau, side="right") - 1 if len(G.times) else -1
    return {"G_tau": float(G(np.array([tau]))[0]), "G_min_needed": g_min,
            "cens_risk_at_tau": int(G.n_risk[k]) if k >= 0 else -1}


def harrell_c(risk, t, d):
    """Reference (unweighted) Harrell C for tests."""
    risk = np.asarray(risk, float); t = np.asarray(t, float); d = np.asarray(d, int)
    comp = (d[:, None] == 1) & (t[:, None] < t[None, :])
    conc = (risk[:, None] > risk[None, :]) + 0.5 * (risk[:, None] == risk[None, :])
    return float((comp * conc).sum() / comp.sum())
