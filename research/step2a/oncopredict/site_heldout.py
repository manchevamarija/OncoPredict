"""
E5 site-held-out (protocol v2 B4 / B10 E5; draft section 5): TSS groups in 3 outer folds, balanced by the
number of PFI events. The TSS covariate is excluded (unseen levels have no coefficient), so the comparison is
M0 (clinical) vs M0 + TITAN (clinical + image block).

Fold rule (fixed before any model was fitted and before per-fold numbers were seen):
  whole TSS are the units; sort them by (PFI events desc, patients desc, TSS code asc) and assign each, in that
  order, to the fold with the fewest events so far (ties: fewest patients, then lowest fold index).
  Deterministic; one partition; no merging of centres is needed because TSS are never covariates here.

M0 + TITAN ("M0I"): blocks clin + img, the R1 grid k x lam_img and, as in v3, an exact image-off candidate
(blocks clin only = M0 exactly). lam_clin fixed as everywhere. Inner CV: the frozen pipeline's scheme
(stratified inner_folds-fold on the outer training rows, seed = seed*1000 + r*10 + f, candidates scored by mean
inner IBS with G from each inner training part). The protocol does not ask for site-grouped inner folds.
This module reuses the frozen Preprocessor, RidgeCox and metrics; it does not change pipeline.py.

Sign convention: dIBS = IBS(M0) - IBS(M0I) > 0: image helps.
"""
import itertools

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import pipeline as P
from .coxridge import RidgeCox
from .metrics import KMCensoring, ibs
from .preprocess import Preprocessor

BLOCKS = {"M0": ["clin"], "M0I": ["clin", "img"]}


def site_folds(tss, d, n_folds=3):
    """Return (fold index per patient, assignment table). tss: array of TSS codes; d: event indicator."""
    tss = np.asarray(tss).astype(str); d = np.asarray(d, int)
    codes = sorted(set(tss))
    stats = [(c, int(d[tss == c].sum()), int((tss == c).sum())) for c in codes]
    stats.sort(key=lambda s: (-s[1], -s[2], s[0]))
    ev = [0] * n_folds; n = [0] * n_folds; assign = {}
    for c, e, m in stats:
        f = min(range(n_folds), key=lambda j: (ev[j], n[j], j))
        assign[c] = f; ev[f] += e; n[f] += m
    fold = np.array([assign[c] for c in tss])
    table = [{"tss": c, "events": e, "n": m, "fold": assign[c]} for c, e, m in stats]
    return fold, table


def param_grid(model, cfg):
    if model == "M0":
        return [{}]
    g = cfg["grid"]
    cands = [{"k": k, "lam_img": b} for k, b in itertools.product(g["k"], g["lam_img"])]
    if cfg.get("img_off_candidate", False):
        cands.append({"img_off": True})
    return cands


def _blocks(model, params):
    return BLOCKS["M0"] if params.get("img_off") else BLOCKS[model]


def fit_model(model, df, emb, t, d, params, cfg):
    blocks = _blocks(model, params)
    if P.AUDIT is not None:
        P.AUDIT.append(("fit", np.asarray(df.index)))
    pre = Preprocessor(blocks, k=params.get("k") if "img" in blocks else None, min_tss=cfg["tss_min_train"]).fit(df, emb)
    X, labels = pre.transform(df, emb)
    lam = {"clin": cfg["lambda_clin"], "img": params.get("lam_img", 0.0)}
    return pre, RidgeCox(np.array([lam[b] for b in labels], float)).fit(X, t, d)


def tune(model, df, emb, t, d, cfg, seed):
    """Mirror of pipeline.tune for the clin(+img) models: same inner split, warm starts and criterion."""
    grid = np.asarray(cfg["time_grid"], float)
    cands = param_grid(model, cfg)
    if len(cands) == 1:
        return cands[0], {}
    skf = StratifiedKFold(cfg["inner_folds"], shuffle=True, random_state=seed)
    scores = np.zeros(len(cands)); nonconv = 0
    kmax = max(c["k"] for c in cands if "k" in c)
    visit = sorted(range(len(cands)), key=lambda i: (cands[i].get("k", 0), -cands[i].get("lam_img", 0)))
    for itr, iva in skf.split(df, d):
        G = KMCensoring(t[itr], d[itr])
        if P.AUDIT is not None:
            P.AUDIT.append(("fit", np.asarray(df.index[itr])))
        pre = Preprocessor(BLOCKS[model], k=kmax, min_tss=cfg["tss_min_train"]).fit(df.iloc[itr], emb[itr])
        pre_off = Preprocessor(BLOCKS["M0"], min_tss=cfg["tss_min_train"]).fit(df.iloc[itr], emb[itr])
        warm = {}
        for ci in visit:
            p = cands[ci]
            pp, key, kk = (pre_off, "off", None) if p.get("img_off") else (pre, p["k"], p["k"])
            Xtr, lab = pp.transform(df.iloc[itr], emb[itr], k=kk)
            Xva, _ = pp.transform(df.iloc[iva], emb[iva], k=kk)
            lam = {"clin": cfg["lambda_clin"], "img": p.get("lam_img", 0.0)}
            cox = RidgeCox(np.array([lam[b] for b in lab], float)).fit(Xtr, t[itr], d[itr], beta0=warm.get(key))
            warm[key] = cox.coef_
            nonconv += int(not cox.converged_)
            scores[ci] += ibs(cox.predict_survival(Xva, grid), t[iva], d[iva], grid, G)
    return cands[int(np.argmin(scores))], {"inner_nonconverged": nonconv, "inner_scores": scores.tolist()}
