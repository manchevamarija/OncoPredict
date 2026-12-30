"""
STEP 2A (protocol STEP2_PROTOCOL_v1_1.md): stage and/or grade unknown at prediction time.

Pieces (none of them reads an outcome):
  mask_order     ordered list of test patients for one (repeat, fold, pattern, mechanism, replicate);
                 the mask for proportion p is the first n_mask(p) entries (nested by construction).
  Imputer        fold-local multinomial logistic models I1 P(stage|X), I2 P(grade|X,stage), I3 P(stage|X,grade);
                 X = age z, sex, TSS dummies (+ 8 TITAN PCs for the TITAN imputer).
  combo_probs    exact probabilities over the finite category space for one pattern (S: 4, G: 3, SG: 12 cells),
                 read from a table in which the masked columns are NaN.
  combo_predict  the frozen prognostic model's S(t|X,s,g) and linear predictor for all 12 (s, g) cells.
  mix            S_hat(t|X) = sum_c P_c S_c(t); expected linear predictor sum_c P_c eta_c.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import pipeline as P
from .preprocess import Preprocessor

STAGES = ["I", "II", "III", "IV"]
GRADES = ["G1-2", "G3", "G4"]
COMBOS = [(s, g) for s in STAGES for g in GRADES]          # cell index c = 3 * stage_index + grade_index
MASK_COLS = {"S": ["stage_group"], "G": ["grade_model", "grade"], "SG": ["stage_group", "grade_model", "grade"]}
PATTERN_CODE = {"S": 1, "G": 2, "SG": 3}
MECH_CODE = {"MCAR": 1, "MAR": 2, "MNAR": 3}
MASK_INPUT_COLS = ["age", "tss_code", "stage_group"]        # the only columns a mask generator may read
FALLBACK = [{"C": 1.0, "max_iter": 1000}, {"C": 1.0, "max_iter": 5000}, {"C": 0.1, "max_iter": 5000}]


def n_mask(p, n_test):
    return int(round(p * n_test))


# ---------------------------------------------------------------- masks
def mask_order(test_cov, train_cov, pattern, mechanism, repeat, fold, replicate, seed=2026, mar=None, mnar=None):
    """Ordered positions 0..n_test-1 of the test fold. Reads only MASK_INPUT_COLS of the covariate tables."""
    te = test_cov[MASK_INPUT_COLS]
    tr = train_cov[["age", "tss_code"]]
    n = len(te)
    rng = np.random.default_rng([seed, repeat, fold, PATTERN_CODE[pattern], MECH_CODE[mechanism], replicate])
    if mechanism == "MCAR":
        return rng.permutation(n)
    if mechanism == "MAR":
        mar = mar or {"log_weight_age_per_train_sd": np.log(2), "log_weight_small_tss": np.log(2),
                      "small_tss_train_count_below": 10}
        age_tr = tr["age"].to_numpy(float)
        z = (te["age"].to_numpy(float) - age_tr.mean()) / (age_tr.std(ddof=0) or 1.0)
        counts = pd.Series(tr["tss_code"].to_numpy(object)).value_counts()
        cnt = np.array([counts.get(c, 0) for c in te["tss_code"].to_numpy(object)])
        small = (cnt < mar["small_tss_train_count_below"]).astype(float)
        logw = mar["log_weight_age_per_train_sd"] * z + mar["log_weight_small_tss"] * small
    elif mechanism == "MNAR":
        if pattern == "G":
            raise ValueError("MNAR is specified for patterns S and SG only")
        mnar = mnar or {"weight_stage_III_IV": 2.0, "weight_stage_I_II": 1.0}
        st = te["stage_group"].to_numpy(object)
        logw = np.log(np.where(np.isin(st, ["III", "IV"]), mnar["weight_stage_III_IV"], mnar["weight_stage_I_II"]))
    else:
        raise ValueError(mechanism)
    u = rng.random(n)
    key = np.log(u) / np.exp(logw)            # log of the Efraimidis-Spirakis key u^(1/w); same order
    return np.argsort(-key, kind="stable")


def masked_table(cov, pattern, mask=None):
    """Copy of cov with the pattern's columns set to NaN for mask rows (all rows if mask is None)."""
    out = cov.copy()
    rows = np.ones(len(out), bool) if mask is None else np.asarray(mask, bool)
    for c in MASK_COLS[pattern]:
        col = out[c].to_numpy(object).copy()
        col[rows] = np.nan
        out[c] = col
    return out


# ---------------------------------------------------------------- imputer
def _dummies(values, levels):
    v = np.asarray(values, dtype=object)
    if any(x not in levels for x in v):
        raise ValueError("unknown or missing category passed to an imputer feature")
    return np.column_stack([(v == lv).astype(float) for lv in levels[1:]])


def fit_logreg(Z, y, levels, schedule=FALLBACK, tol=1e-6):
    """Multinomial L2 logistic regression with the pre-specified non-convergence procedure.
    Returns (scaler, model, info). info['failed'] is True if no step converged (the last fit is kept, flagged)."""
    sc = StandardScaler().fit(Z)
    Zs = sc.transform(Z)
    steps = []
    for k, s in enumerate(schedule):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = LogisticRegression(C=s["C"], solver="lbfgs", max_iter=s["max_iter"], tol=tol).fit(Zs, y)
        conv = not any(issubclass(x.category, ConvergenceWarning) for x in w) and int(np.max(m.n_iter_)) < s["max_iter"]
        steps.append({"step": k, "C": s["C"], "max_iter": s["max_iter"], "n_iter": int(np.max(m.n_iter_)), "converged": conv})
        if conv:
            break
    absent = [lv for lv in levels if lv not in set(m.classes_)]
    p = _expand(m, Zs, levels)
    y = np.asarray(y, object)
    ll = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), [levels.index(v) for v in y]], 1e-300, None))))
    return sc, m, {"steps": steps, "failed": not steps[-1]["converged"], "final_C": steps[-1]["C"],
                   "absent_classes": absent, "train_logloss": ll}


def _expand(m, Zs, levels):
    p = np.zeros((Zs.shape[0], len(levels)))
    pr = m.predict_proba(Zs)
    for j, c in enumerate(m.classes_):
        p[:, levels.index(c)] = pr[:, j]
    return p


class Imputer:
    """kind: 'clinical' (age z, sex, TSS) or 'titan' (+ k_imp TITAN PCs). Fit on training rows only; no outcome."""

    def __init__(self, kind, k_imp=8, min_tss=10, schedule=FALLBACK, tol=1e-6):
        assert kind in ("clinical", "titan")
        self.kind, self.k_imp, self.min_tss, self.schedule, self.tol = kind, k_imp, min_tss, schedule, tol

    def _base(self, cov, emb):
        age = ((cov["age"].to_numpy(float) - self.age_mu_) / self.age_sd_)[:, None]
        sex = (cov["sex"].to_numpy(object) == "MALE").astype(float)[:, None]
        tss, _ = self.tss_.transform(cov, emb)
        parts = [age, sex, tss]
        if self.kind == "titan":
            pcs, _ = self.img_.transform(cov, emb)
            parts.append(pcs)
        return np.hstack(parts)

    def fit(self, cov, emb):
        self.age_mu_ = float(cov["age"].mean())
        self.age_sd_ = float(cov["age"].std(ddof=0)) or 1.0
        self.tss_ = Preprocessor(["tss"], min_tss=self.min_tss).fit(cov, emb)
        if self.kind == "titan":
            self.img_ = Preprocessor(["img"], k=self.k_imp).fit(cov, emb)
        Z = self._base(cov, emb)
        s = cov["stage_group"].to_numpy(object)
        g = cov["grade_model"].to_numpy(object)
        kw = {"schedule": self.schedule, "tol": self.tol}
        self.I1 = fit_logreg(Z, s, STAGES, **kw)
        self.I2 = fit_logreg(np.hstack([Z, _dummies(s, STAGES)]), g, GRADES, **kw)
        self.I3 = fit_logreg(np.hstack([Z, _dummies(g, GRADES)]), s, STAGES, **kw)
        return self

    def info(self):
        return {k: getattr(self, k)[2] for k in ("I1", "I2", "I3")}

    @staticmethod
    def _proba(sub, Z, levels):
        sc, m, _ = sub
        return _expand(m, sc.transform(Z), levels)

    def p_stage(self, Z):                       # (n, 4)
        return self._proba(self.I1, Z, STAGES)

    def p_grade_given_stage(self, Z, stage):    # (n, 3); stage: one level or an array of levels
        st = np.broadcast_to(np.asarray(stage, object), (Z.shape[0],))
        return self._proba(self.I2, np.hstack([Z, _dummies(st, STAGES)]), GRADES)

    def p_stage_given_grade(self, Z, grade):    # (n, 4)
        return self._proba(self.I3, np.hstack([Z, _dummies(grade, GRADES)]), STAGES)


def combo_probs(imp, cov_masked, emb, pattern):
    """P over the 12 (stage, grade) cells for every row of cov_masked, for rows whose pattern columns are masked.
    Reads the observed (non-masked) variable from cov_masked; the masked one must be NaN there."""
    for c in MASK_COLS[pattern]:
        if not pd.isna(cov_masked[c].to_numpy(object)).all():
            raise ValueError(f"combo_probs needs {c} masked (NaN) in every row passed")
    Z = imp._base(cov_masked, emb)
    n = len(cov_masked)
    P12 = np.zeros((n, len(STAGES), len(GRADES)))
    if pattern == "SG":
        ps = imp.p_stage(Z)
        for i, s in enumerate(STAGES):
            P12[:, i, :] = ps[:, [i]] * imp.p_grade_given_stage(Z, s)
    elif pattern == "S":
        g = cov_masked["grade_model"].to_numpy(object)
        pg = imp.p_stage_given_grade(Z, g)
        gi = np.array([GRADES.index(v) for v in g])
        P12[np.arange(n), :, gi] = pg
    elif pattern == "G":
        s = cov_masked["stage_group"].to_numpy(object)
        ps = imp.p_grade_given_stage(Z, s)
        si = np.array([STAGES.index(v) for v in s])
        P12[np.arange(n), si, :] = ps
    else:
        raise ValueError(pattern)
    return P12.reshape(n, len(COMBOS))


def check_probs(P12, tol=1e-12):
    return {"min_prob": float(P12.min()), "max_abs_sum_minus_1": float(np.max(np.abs(P12.sum(1) - 1.0))),
            "ok": bool(P12.min() >= 0 and np.max(np.abs(P12.sum(1) - 1.0)) <= tol)}


# ---------------------------------------------------------------- prognostic model over the 12 cells
def combo_predict(pre, cox, cov, emb, grid):
    """S(t|X,s,g) (n, 12, K) and linear predictor (n, 12) from the frozen fitted model, for every (s, g) cell.
    The stage/grade columns of cov are overwritten, so a NaN table may be passed."""
    n = len(cov)
    rep = cov.iloc[np.repeat(np.arange(n), len(COMBOS))].reset_index(drop=True).copy()
    rep["stage_group"] = np.array([s for s, _ in COMBOS] * n, dtype=object)
    rep["grade_model"] = np.array([g for _, g in COMBOS] * n, dtype=object)
    s, lp = P.predict_surv(pre, cox, rep, np.repeat(np.asarray(emb), len(COMBOS), axis=0), grid)
    return s.reshape(n, len(COMBOS), -1), lp.reshape(n, len(COMBOS))


def mix(P12, S12, LP12):
    """Exact marginalisation: survival curves weighted first, then (by the caller) IBS."""
    return np.einsum("nc,nck->nk", P12, S12), np.einsum("nc,nc->n", P12, LP12)


def check_curves(S, tol=1e-12):
    return {"min": float(S.min()), "max": float(S.max()), "max_increase": float(np.max(np.diff(S, axis=1), initial=0.0)),
            "ok": bool(S.min() >= -tol and S.max() <= 1 + tol and np.max(np.diff(S, axis=1), initial=0.0) <= tol)}


def assemble(base_S, base_lp, mix_S, mix_lp, mask):
    """Predictions for one configuration: unmasked rows keep the full-fold prediction, masked rows the mixture."""
    S, lp = base_S.copy(), base_lp.copy()
    m = np.asarray(mask, bool)
    S[m], lp[m] = mix_S[m], mix_lp[m]
    return S, lp


def logloss_marginals(P12, cov_true):
    """Descriptive out-of-fold log-loss of the stage and grade marginals implied by P12 against true values."""
    P = P12.reshape(len(P12), len(STAGES), len(GRADES))
    ps, pg = P.sum(2), P.sum(1)
    si = [STAGES.index(v) for v in cov_true["stage_group"].to_numpy(object)]
    gi = [GRADES.index(v) for v in cov_true["grade_model"].to_numpy(object)]
    r = np.arange(len(P))
    f = lambda q: float(-np.mean(np.log(np.clip(q, 1e-300, None))))
    return {"stage_logloss": f(ps[r, si]), "grade_logloss": f(pg[r, gi]), "joint_logloss": f(P[r, si, gi])}
