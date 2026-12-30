"""
Cox-IPCW (pre-specified E7 sensitivity analysis; protocol v2 A5/B5: "IPCW from a Cox model for censoring
(year of diagnosis, stage), fit on the training fold"). KM-IPCW remains the primary analysis.

Censoring model. Cox proportional hazards for the censoring time C, fitted on the training fold only:
    lambda_C(t | x) = lambda_C0(t) exp(gamma' z),
    z = [ (dx_year - mean_train) / sd_train,  stage II, stage III, stage IV ]   (reference stage I).
Fitting uses the same ridge Cox code as the prognostic models (oncopredict.coxridge.RidgeCox, Breslow ties)
with a tiny penalty (1e-4 per coefficient, the value of lambda_clin) only for numerical stability.
Censoring indicator = 1 - PFI. Ties: as for the reverse KM (protocol v3), PFI events precede censorings at
the same time; this is implemented by shifting censored times by +eps (1e-6 day) before fitting.
    G(t | x) = exp(-H_C0(t) * exp(gamma' z)),   H_C0 = Breslow cumulative baseline hazard.
Right-continuous G(t) counts censorings at times <= t; the left limit G(t-) counts censorings < t.

Weighted Brier (Graf et al. 1999 with covariate-dependent weights):
    BS(t) = 1/n sum_i [ S(t|x_i)^2 1(T_i<=t, d_i=1) / G(T_i- | x_i) + (1-S(t|x_i))^2 1(T_i>t) / G(t | x_i) ]
IBS: trapezoidal integral over the common grid divided by its span (as metrics.ibs). No floor on G: a needed
weight with G <= 0 raises metrics.IPCWSupportError. Test outcomes are never used to fit the censoring model.
"""
import numpy as np

from .coxridge import RidgeCox
from .metrics import IPCWSupportError

STAGES = ["II", "III", "IV"]


class CoxCensoring:
    def __init__(self, df_train, t, d, penalty=1e-4, eps=1e-6):
        t = np.asarray(t, float); d = np.asarray(d, int)
        y = df_train["dx_year"].to_numpy(float)
        self.year_mu_ = float(y.mean())
        sd = float(y.std(ddof=0))
        self.year_sd_ = sd if sd > 0 else 1.0
        self.eps = eps
        Z = self.design(df_train)
        tc = np.where(d == 0, t + eps, t)                      # censorings just after events at tied times
        self.model = RidgeCox(np.full(Z.shape[1], penalty)).fit(Z, tc, 1 - d)
        self.coef_ = self.model.coef_
        self.converged_ = self.model.converged_
        self.times_ = self.model.event_times_                   # (shifted) censoring times
        self.cumhaz_ = self.model.cumhaz_

    def design(self, df):
        yr = (df["dx_year"].to_numpy(float) - self.year_mu_) / self.year_sd_
        st = np.column_stack([(df["stage_group"].to_numpy() == s).astype(float) for s in STAGES])
        return np.column_stack([yr, st])

    def _H0(self, x, left=False):
        """Baseline cumulative hazard at x (right-continuous) or at x- (left limit), original time scale."""
        x = np.asarray(x, float)
        q = x if left else x + self.eps
        idx = np.searchsorted(self.times_, q, side="right") - 1
        return np.where(idx >= 0, self.cumhaz_[np.clip(idx, 0, None)], 0.0)

    def G_at(self, df, x, left=False):
        """G(x_i | z_i) for each subject i at its own time x_i."""
        lp = np.exp(self.design(df) @ self.coef_)
        return np.exp(-self._H0(x, left=left) * lp)

    def G_grid(self, df, grid):
        """n x K matrix G(grid_k | z_i)."""
        lp = np.exp(self.design(df) @ self.coef_)
        return np.exp(-np.outer(lp, self._H0(np.asarray(grid, float))))


def brier_weighted(surv, t, d, grid, G_grid, G_Ti_left):
    t = np.asarray(t, float); d = np.asarray(d, int); grid = np.asarray(grid, float)
    died = (t[:, None] <= grid[None, :]) & (d[:, None] == 1)
    alive = t[:, None] > grid[None, :]
    if np.any(G_Ti_left[died.any(1)] <= 0) or np.any(G_grid[alive] <= 0):
        raise IPCWSupportError("Cox-IPCW: a needed weight has G <= 0")
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(died, surv ** 2 / G_Ti_left[:, None], 0.0) + np.where(alive, (1 - surv) ** 2 / G_grid, 0.0)
    return term.mean(0)


def ibs_cox(surv, df_test, t, d, grid, cens):
    grid = np.asarray(grid, float)
    bs = brier_weighted(surv, t, d, grid, cens.G_grid(df_test, grid), cens.G_at(df_test, t, left=True))
    return float(np.trapezoid(bs, grid) / (grid[-1] - grid[0]))


def weight_diagnostics(df_test, t, d, grid, cens, tau):
    """Distribution of the inverse weights actually used on a test fold."""
    t = np.asarray(t, float); d = np.asarray(d, int); grid = np.asarray(grid, float)
    Gg = cens.G_grid(df_test, grid)
    Gl = cens.G_at(df_test, t, left=True)
    died = (t[:, None] <= grid[None, :]) & (d[:, None] == 1)
    alive = t[:, None] > grid[None, :]
    w = np.concatenate([1 / Gl[died.any(1)], (1 / Gg)[alive]])
    Gtau = cens.G_grid(df_test, [tau])[:, 0]
    return {"G_tau_min": float(Gtau.min()), "G_tau_median": float(np.median(Gtau)), "G_tau_max": float(Gtau.max()),
            "w_median": float(np.median(w)), "w_p95": float(np.quantile(w, 0.95)), "w_p99": float(np.quantile(w, 0.99)),
            "w_max": float(w.max()), "w_gt_5": int((w > 5).sum()), "w_gt_10": int((w > 10).sum()), "n_weights": int(len(w))}
