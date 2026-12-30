"""
Ridge Cox proportional-hazards model with block-specific penalties (Breslow ties).

Objective (minimised):
    L(beta) = -(1/n) * l(beta) + 0.5 * sum_j lam_j * beta_j^2
where l(beta) is the Breslow partial log-likelihood
    l(beta) = sum_{i: d_i=1} [ eta_i - log( sum_{j: t_j >= t_i} exp(eta_j) ) ],   eta = X beta.
lam_j is set per column from a block penalty vector (e.g. clinical / TSS / image blocks).
Optimiser: scipy L-BFGS-B with the analytic gradient. Convergence is checked and recorded.
Baseline cumulative hazard: Breslow estimator at the fitted beta.
"""
import numpy as np
from scipy.optimize import minimize


def _risk_sums(t, eta):
    """Per-subject S0 = sum_{j: t_j >= t_i} exp(eta_j) and S1 (weighted X sums are done by caller)."""
    order = np.argsort(-t, kind="mergesort")          # descending time
    ts = t[order]
    w = np.exp(eta[order])
    cs = np.cumsum(w)
    # for ties, risk set includes everyone with the same time: take cumsum at last index of each tie group
    last = np.searchsorted(-ts, -ts, side="right") - 1
    s0_sorted = cs[last]
    s0 = np.empty_like(s0_sorted)
    s0[order] = s0_sorted
    return s0, order, last


def neg_loglik_grad(beta, X, t, d):
    eta = X @ beta
    m = eta.max()
    eta_c = eta - m                                     # numerical stability
    order = np.argsort(-t, kind="mergesort")
    ts = t[order]
    w = np.exp(eta_c[order])
    Xw = X[order] * w[:, None]
    cs0 = np.cumsum(w)
    cs1 = np.cumsum(Xw, axis=0)
    last = np.searchsorted(-ts, -ts, side="right") - 1
    S0 = cs0[last]
    S1 = cs1[last]
    ds = d[order].astype(bool)
    ll = np.sum(eta_c[order][ds] - np.log(S0[ds]))
    grad = -(X[order][ds] - S1[ds] / S0[ds][:, None]).sum(0)
    return -ll, grad


class RidgeCox:
    def __init__(self, penalty, tol=1e-7, max_iter=5000):
        self.penalty = np.asarray(penalty, float)
        self.tol = tol
        self.max_iter = max_iter

    def _obj(self, b, X, t, d, n):
        nll, g = neg_loglik_grad(b, X, t, d)
        f = nll / n + 0.5 * np.sum(self.penalty * b * b)
        return f, g / n + self.penalty * b

    def fit(self, X, t, d, beta0=None):
        X = np.asarray(X, float); t = np.asarray(t, float); d = np.asarray(d, int)
        n, p = X.shape
        if self.penalty.shape != (p,):
            raise ValueError("penalty length must equal number of columns")
        b0 = np.zeros(p) if beta0 is None else np.asarray(beta0, float)
        res = minimize(self._obj, b0, args=(X, t, d, n), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-13})
        self.coef_ = res.x
        self.grad_norm_ = float(np.max(np.abs(res.jac)))
        self.converged_ = bool(res.success) or self.grad_norm_ < 1e-5
        self.n_iter_ = int(res.nit)
        self.message_ = str(res.message)
        # Breslow baseline cumulative hazard at distinct event times
        eta = X @ self.coef_
        ev_times, n_ev = np.unique(t[d == 1], return_counts=True)
        order = np.argsort(-t, kind="mergesort")
        cs = np.cumsum(np.exp(eta[order]))                       # sum over t_j >= sorted t
        ts = t[order]
        pos = np.searchsorted(-ts, -ev_times, side="right") - 1  # last index with t_j >= u
        self.event_times_ = ev_times
        self.cumhaz_ = np.cumsum(n_ev / cs[pos])
        return self

    def predict_risk(self, X):
        return np.asarray(X, float) @ self.coef_

    def baseline_cumhaz(self, times):
        idx = np.searchsorted(self.event_times_, times, side="right") - 1
        out = np.where(idx >= 0, self.cumhaz_[np.clip(idx, 0, None)], 0.0)
        return out

    def predict_survival(self, X, times):
        H0 = self.baseline_cumhaz(np.asarray(times, float))
        return np.exp(-np.exp(self.predict_risk(X))[:, None] * H0[None, :])
