"""
Nested cross-validation, model fitting and the C0-C4 swap evaluation.

Outer: stratified k-fold (by event) x repeats. Inner: stratified k-fold on the outer training rows only.
Tuning criterion: mean inner IBS (G from each inner training part).
Swap evaluation (M3 only, model never refitted): on the fixed subset S of each outer test fold,
recipients keep their clinical and TSS covariates and receive the raw embedding of a donor from S.

Exact image-block-off (protocol v3): M3's inner-CV candidates include {"img_off": True, "lam_tss": a}.
When chosen, M3 is fitted with the clinical and TSS blocks only, so it is identical to M1 with the same
lam_tss; its predictions ignore the embedding and every swap gives dC_k = 0 exactly.

Sign conventions
  dIBS  = IBS(M1) - IBS(M3)          > 0: multimodal model better
  dC_k  = IBS(C_k) - IBS(C0) on S     > 0: swapping degrades the model
"""
import itertools
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import controls as C
from .coxridge import RidgeCox
from .metrics import KMCensoring, ibs, ipcw_support, uno_c
from .preprocess import Preprocessor

MODELS = {"M0": ["clin"], "M1": ["clin", "tss"], "M2": ["img"], "M3": ["clin", "tss", "img"]}
AUDIT = None   # leak audit hook: when a list, every fit appends ("fit", row labels) and each outer fold ("fold", test labels)


def _penalty(labels, lam):
    return np.array([lam[b] for b in labels], float)


def _blocks(model, params):
    if model == "M3" and params.get("img_off"):
        return MODELS["M1"]
    return MODELS[model]


def fit_model(model, df, emb, t, d, params, cfg):
    blocks = _blocks(model, params)
    if AUDIT is not None:
        AUDIT.append(("fit", np.asarray(df.index)))
    pre = Preprocessor(blocks, k=params.get("k") if "img" in blocks else None, min_tss=cfg["tss_min_train"]).fit(df, emb)
    X, labels = pre.transform(df, emb)
    lam = {"clin": cfg["lambda_clin"], "tss": params.get("lam_tss", 0.0), "img": params.get("lam_img", 0.0)}
    cox = RidgeCox(_penalty(labels, lam)).fit(X, t, d)
    return pre, cox


def predict_surv(pre, cox, df, emb, grid):
    X, _ = pre.transform(df, emb)
    return cox.predict_survival(X, grid), cox.predict_risk(X)


def param_grid(model, cfg):
    g = cfg["grid"]
    if model == "M0":
        return [{}]
    if model == "M1":
        return [{"lam_tss": a} for a in g["lam_tss"]]
    if model == "M2":
        return [{"k": k, "lam_img": b} for k, b in itertools.product(g["k"], g["lam_img"])]
    cands = [{"k": k, "lam_img": b, "lam_tss": a} for k, b, a in itertools.product(g["k"], g["lam_img"], g["lam_tss"])]
    if cfg.get("img_off_candidate", False):
        cands += [{"img_off": True, "lam_tss": a} for a in g["lam_tss"]]
    return cands


def tune(model, df, emb, t, d, cfg, seed):
    grid = np.asarray(cfg["time_grid"], float)
    cands = param_grid(model, cfg)
    if len(cands) == 1:
        return cands[0], {}
    skf = StratifiedKFold(cfg["inner_folds"], shuffle=True, random_state=seed)
    scores = np.zeros(len(cands))
    nonconv = 0
    blocks = MODELS[model]
    ks = [c["k"] for c in cands if "k" in c]
    kmax = max(ks) if ("img" in blocks and ks) else None
    # visit candidates per k from strong to weak penalty so each fit warm-starts from the previous one
    visit = sorted(range(len(cands)), key=lambda i: (cands[i].get("k", 0), -cands[i].get("lam_img", 0),
                                                     -cands[i].get("lam_tss", 0)))
    has_off = any(c.get("img_off") for c in cands)
    for itr, iva in skf.split(df, d):
        G = KMCensoring(t[itr], d[itr])
        if AUDIT is not None:
            AUDIT.append(("fit", np.asarray(df.index[itr])))
        pre = Preprocessor(blocks, k=kmax, min_tss=cfg["tss_min_train"]).fit(df.iloc[itr], emb[itr])
        pre_off = (Preprocessor(MODELS["M1"], min_tss=cfg["tss_min_train"]).fit(df.iloc[itr], emb[itr])
                   if has_off else None)
        warm = {}
        for ci in visit:
            p = cands[ci]
            pp, key = (pre_off, "off") if p.get("img_off") else (pre, p.get("k"))
            Xtr, lab = pp.transform(df.iloc[itr], emb[itr], k=None if p.get("img_off") else p.get("k"))
            Xva, _ = pp.transform(df.iloc[iva], emb[iva], k=None if p.get("img_off") else p.get("k"))
            lam = {"clin": cfg["lambda_clin"], "tss": p.get("lam_tss", 0.0), "img": p.get("lam_img", 0.0)}
            cox = RidgeCox(_penalty(lab, lam)).fit(Xtr, t[itr], d[itr], beta0=warm.get(key))
            warm[key] = cox.coef_
            nonconv += int(not cox.converged_)
            scores[ci] += ibs(cox.predict_survival(Xva, grid), t[iva], d[iva], grid, G)
    best = cands[int(np.argmin(scores))]
    return best, {"inner_nonconverged": nonconv}


def swap_eval(pre, cox, df_te, emb_te, t_te, d_te, G, cfg, rng):
    """Returns IBS on S for C0 and the mean over B derangements for each control."""
    grid = np.asarray(cfg["time_grid"], float)
    d_te_df = df_te.reset_index(drop=True)
    M4 = C.compat(d_te_df, cfg["c4_rule"])
    S = C.fixed_subset(M4)
    out = {"S_n": len(S), "S_events": int(d_te[S].sum()),
           "S_events_le_tau": int(((d_te[S] == 1) & (t_te[S] <= cfg["tau"])).sum())}
    if len(S) < 4:
        return out
    dS = d_te_df.iloc[S].reset_index(drop=True)
    eS, tS, dSv = emb_te[S], t_te[S], d_te[S]
    s0, _ = predict_surv(pre, cox, dS, eS, grid)
    out["IBS_C0"] = ibs(s0, tS, dSv, grid, G)
    B = cfg["swap_B"]
    blocks = [np.flatnonzero(dS["tss_code"].values == v) for v in dS["tss_code"].unique()]
    c3 = "C3_sex" if cfg["c4_rule"] == "C4_sex" else "C3"
    perms = {"C1": C.sample_C1(len(S), B, rng), "C2": C.sample_C2(blocks, len(S), B, rng)}
    for k, rule in [("C3", c3), ("C4", cfg["c4_rule"])]:
        perms[k], acc = C.sample_mcmc(C.compat(dS, rule), B, rng, burn=cfg["mcmc_burn"], thin=cfg["mcmc_thin"])
        out[f"{k}_acceptance"] = acc
    for k, P in perms.items():
        vals = []
        for p in P:
            sp, _ = predict_surv(pre, cox, dS, eS[p], grid)       # recipient covariates, donor embedding
            vals.append(ibs(sp, tS, dSv, grid, G))
        out[f"IBS_{k}"] = float(np.mean(vals))
        # v3.1: mean of per-derangement differences, so identical predictions (image-off) give exactly 0
        out[f"dC_{k}"] = float(np.mean(np.asarray(vals) - out["IBS_C0"]))
        out[f"{k}_distinct"] = len({tuple(p) for p in P})
    return out


def run_cv(df, emb, t, d, cfg, models=("M1", "M3"), repeats=None, seed=None, controls=True):
    """Full nested CV. df: covariates (age, sex, stage_group, grade_model, grade, tss_code); emb: (n, 768)."""
    repeats = repeats or cfg["outer_repeats"]
    seed = cfg["seed"] if seed is None else seed
    grid = np.asarray(cfg["time_grid"], float)
    df = df.reset_index(drop=True)
    rows = []
    for r in range(repeats):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=seed + r)
        for f, (tr, te) in enumerate(skf.split(df, d)):
            if AUDIT is not None:
                AUDIT.append(("fold", np.asarray(df.index[te])))
            row = {"repeat": r, "fold": f, "n_train": len(tr), "n_test": len(te),
                   "events_train": int(d[tr].sum()), "events_test": int(d[te].sum())}
            G = KMCensoring(t[tr], d[tr])
            row.update(ipcw_support(G, t[te], d[te], cfg["tau"]))
            fitted = {}
            for mname in models:
                t0 = time.time()
                p, info = tune(mname, df.iloc[tr], emb[tr], t[tr], d[tr], cfg, seed=seed * 1000 + r * 10 + f)
                pre, cox = fit_model(mname, df.iloc[tr], emb[tr], t[tr], d[tr], p, cfg)
                s, risk = predict_surv(pre, cox, df.iloc[te], emb[te], grid)
                row[f"IBS_{mname}"] = ibs(s, t[te], d[te], grid, G)
                row[f"UnoC_{mname}"] = uno_c(risk, t[te], d[te], cfg["tau"], G)
                row[f"params_{mname}"] = str(p)
                row[f"converged_{mname}"] = cox.converged_
                if mname == "M3":
                    row["img_off_M3"] = bool(p.get("img_off", False))
                row[f"sec_{mname}"] = round(time.time() - t0, 2)
                row.update({f"{k}_{mname}": v for k, v in info.items()})
                fitted[mname] = (pre, cox)
            if "M1" in fitted and "M3" in fitted:
                row["dIBS_M1_minus_M3"] = row["IBS_M1"] - row["IBS_M3"]
            if controls and "M3" in fitted:
                t0 = time.time()
                rng = np.random.default_rng([seed, r, f])
                sw = swap_eval(*fitted["M3"], df.iloc[te], emb[te], t[te], d[te], G, cfg, rng)
                row.update(sw)
                row["sec_swaps"] = round(time.time() - t0, 2)
            rows.append(row)
    return rows


def nadeau_bengio(x, n_train, n_test, alpha=0.05):
    """Corrected resampled t interval (Nadeau & Bengio 2003). x: per-fold differences over repeats*folds.
    Approximation: assumes the training/test ratio correction; folds are NOT independent."""
    from scipy import stats
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + n_test / n_train) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - q * se, m + q * se
