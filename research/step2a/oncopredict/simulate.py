"""
Semi-synthetic outcomes for E0. Real covariates, TSS and TITAN embeddings of the frozen KIRC cohort;
synthetic event times. Real PFI is used only to estimate the censoring distribution (no model is fit on it).

True linear predictor
    eta = clinical part + gamma * z_scenario      (gamma = log HR per SD of z)
clinical part: stage II 0.5, III 1.0, IV 2.3; grade G3 0.6, G4 1.2; age 0.015/year; sex 0.
Event times: Weibull PH, T = (-log U / (lam0 * exp(eta)))^(1/rho).
Censoring: inverse-transform sampling from the real censoring KM (administrative cap at the last
observed time). Scenario F: censoring time multiplied by exp(-0.8 * standardised stage), i.e. censoring
depends on a covariate that also drives the event hazard.

Scenarios
  A  no image effect
  B  patient-specific: projection of standardised embedding on a random direction, residualised on
     clinical dummies and TSS dummies (OLS on the cohort), standardised
  C  site-only: TSS mean of that projection (constant within site), standardised
  D  clinical-only: stage x grade cell mean of that projection, standardised (lives in the clinical span)
  E  imperfect matching: outcome depends on a non-linear age term h = std((age-mean)^2) that the model's
     linear age cannot represent; h is also injected into the embedding along principal axis 5 with the
     variance of that axis, so the image becomes a proxy for an unmatched clinical non-linearity
  B' (Bp)  patient-specific, pre-specified low-rank signal: the sum of the standardised scores of the
     first four principal components of the cohort's standardised embeddings, residualised on clinical
     dummies and TSS dummies (OLS on the cohort), standardised. The cohort-level PCA is used ONLY to
     generate the synthetic outcome; models never see it (their PCA is fitted on training folds).
  F  as B' (same signal mechanism) with covariate-dependent censoring (protocol v3; the pilot used B)

Censoring KM (protocol v3): events precede censorings at tied times (reverse KM, as in metrics.py).
"""
import numpy as np

CLIN_TRUE = {"stage": {"I": 0.0, "II": 0.5, "III": 1.0, "IV": 2.3},
             "grade": {"G1-2": 0.0, "G3": 0.6, "G4": 1.2}, "age_per_year": 0.015}


def _std(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def design(df):
    st = np.column_stack([(df["stage_group"].values == s).astype(float) for s in ["II", "III", "IV"]])
    gr = np.column_stack([(df["grade_model"].values == g).astype(float) for g in ["G3", "G4"]])
    sex = (df["sex"].values == "MALE").astype(float)[:, None]
    age = df["age"].values.astype(float)[:, None]
    tss = np.column_stack([(df["tss_code"].values == v).astype(float) for v in sorted(df["tss_code"].unique())[1:]])
    return np.hstack([np.ones((len(df), 1)), age, sex, st, gr, tss]), np.hstack([np.ones((len(df), 1)), st, gr])


def components(df, emb, seed):
    rng = np.random.default_rng(seed)
    Z = (emb - emb.mean(0)) / np.where(emb.std(0) > 0, emb.std(0), 1)
    w = rng.normal(size=Z.shape[1]); w /= np.linalg.norm(w)
    proj = Z @ w
    Xfull, Xsg = design(df)
    resid = proj - Xfull @ np.linalg.lstsq(Xfull, proj, rcond=None)[0]
    zB = _std(resid)
    tss = df["tss_code"].values
    site_mean = np.array([proj[tss == v].mean() for v in tss])
    zC = _std(site_mean)
    zD = _std(Xsg @ np.linalg.lstsq(Xsg, proj, rcond=None)[0])
    age = df["age"].values.astype(float)
    h = _std((age - age.mean()) ** 2)
    # principal axis 5 of the standardised embeddings (cohort-level; this is the simulation truth)
    U, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    ax = Vt[4]
    sd_ax = s[4] / np.sqrt(len(Z))
    emb_E = emb + (sd_ax * h)[:, None] * ax[None, :] * np.where(emb.std(0) > 0, emb.std(0), 1)[None, :]
    # B': first four cohort-level principal components (unit-variance scores, equal weights)
    pc_scores = U[:, :4] * np.sqrt(len(Z))
    raw_bp = pc_scores.sum(1)
    zBp = _std(raw_bp - Xfull @ np.linalg.lstsq(Xfull, raw_bp, rcond=None)[0])
    return {"B": zB, "Bp": zBp, "C": zC, "D": zD, "E": h, "F": zBp, "emb_E": emb_E,
            "corr_zB_proj": float(np.corrcoef(zB, proj)[0, 1]),
            "corr_zBp_rawPC": float(np.corrcoef(zBp, raw_bp)[0, 1])}


def clinical_eta(df):
    st = df["stage_group"].map(CLIN_TRUE["stage"]).values
    gr = df["grade_model"].map(CLIN_TRUE["grade"]).values
    return st + gr + CLIN_TRUE["age_per_year"] * (df["age"].values - 60)


class CensoringSampler:
    def __init__(self, real_t, real_d):
        t = np.asarray(real_t, float); c = 1 - np.asarray(real_d, int)
        self.times = np.unique(t[c == 1]); s, v = 1.0, []
        for u in self.times:                       # events at u leave the risk set before censorings at u
            s *= 1 - ((t == u) & (c == 1)).sum() / ((t >= u).sum() - ((t == u) & (c == 0)).sum()); v.append(s)
        self.G = np.array(v); self.cap = float(t.max())

    def sample(self, n, rng):
        u = rng.uniform(size=n)
        idx = np.searchsorted(-self.G, -u, side="left")     # first time with G <= u
        return np.where(idx < len(self.times), self.times[np.clip(idx, 0, len(self.times) - 1)], self.cap)


def simulate(scenario, hr, df, emb, comps, cens, lam0, rho, rng):
    eta = clinical_eta(df)
    e = emb
    if scenario in ("B", "Bp", "C", "D", "E", "F"):
        eta = eta + np.log(hr) * comps[scenario]
    if scenario == "E":
        e = comps["emb_E"]
    u = rng.uniform(size=len(df))
    T = (-np.log(u) / (lam0 * np.exp(eta))) ** (1 / rho)
    Cn = cens.sample(len(df), rng)
    if scenario == "F":
        stage_num = df["stage_group"].map({"I": 1, "II": 2, "III": 3, "IV": 4}).values.astype(float)
        Cn = Cn * np.exp(-0.8 * _std(stage_num))
    t = np.maximum(np.minimum(T, Cn), 1.0)
    d = (T <= Cn).astype(int)
    return t, d, e
