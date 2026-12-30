#!/usr/bin/env python3
"""
E5: site-held-out (H4). TCGA-KIRC 489 / 144 PFI, 17 TSS. Outer folds = whole TSS groups from
site_heldout.site_folds (event-balanced, deterministic; one partition). M0 (clinical) vs M0 + TITAN ("M0I",
clinical + image block, R1 grid k x lam_img + exact image-off). TSS covariate excluded. Fold-local
preprocessing and inner tuning (stratified inner 3-fold on the training sites only, seed 2026*1000 + 0*10 + f).
KM-IPCW IBS (tau = 1095, censoring KM from the training sites), Uno C. Out-of-fold survival curves and risks
are saved per patient for the per-centre table and the protocol's bootstrap of fixed OOF predictions.
Checkpoint per outer fold.

Usage: python e5_run.py --config config_step1.json --trace <parquet> --out step1_outputs/e5 --freeze SHA256SUMS_E5_FREEZE.txt
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import pipeline as P                  # noqa: E402
from oncopredict import site_heldout as SH             # noqa: E402
from oncopredict.cohort import load_cohort             # noqa: E402
from oncopredict.metrics import KMCensoring, ibs, ipcw_support, uno_c   # noqa: E402

COLS = ["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_freeze(freeze_file, root):
    bad = [n for h, n in (l.split() for l in open(freeze_file)) if sha256(os.path.join(root, n)) != h]
    if bad:
        sys.exit(f"refusing to run: files differ from the freeze: {bad}")


def dump(rec, path):
    tmp = path + ".tmp"
    json.dump(rec, open(tmp, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    for k in ["config", "trace", "out", "freeze"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    cfg = json.load(open(a.config)); cfg_hash = sha256(a.config)
    ck = os.path.join(a.out, "checkpoints"); os.makedirs(ck, exist_ok=True)
    df, emb = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    assert len(df) == 489 and d.sum() == 144
    X = df[COLS].reset_index(drop=True)
    grid = np.asarray(cfg["time_grid"], float)
    fold, table = SH.site_folds(df["tss_code"].values, d)
    pd.DataFrame({"patient": df.index, "tss": df["tss_code"].values, "fold": fold}).to_csv(os.path.join(a.out, "e5_fold_assignments.csv"), index=False)
    json.dump(table, open(os.path.join(a.out, "e5_site_folds.json"), "w"), indent=1)
    import scipy, sklearn
    meta = {"config_sha256": cfg_hash, "freeze_sha256": sha256(a.freeze), "fold_rule": SH.site_folds.__doc__,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(os.path.join(a.out, "e5_meta.json"), "w"), indent=1)
    t_all = time.time()
    for f in range(3):
        path = os.path.join(ck, f"fold{f}.json")
        if os.path.exists(path):
            print(f"fold {f}: checkpoint exists", flush=True); continue
        tr = np.flatnonzero(fold != f); te = np.flatnonzero(fold == f)
        tss_tr, tss_te = set(df["tss_code"].values[tr]), set(df["tss_code"].values[te])
        rec = {"fold": f, "n_train": len(tr), "n_test": len(te), "events_train": int(d[tr].sum()), "events_test": int(d[te].sum()),
               "tss_test": sorted(tss_te), "tss_overlap": sorted(tss_tr & tss_te), "config_sha256": cfg_hash}
        assert not rec["tss_overlap"]
        t0 = time.time()
        P.AUDIT = []
        try:
            G = KMCensoring(t[tr], d[tr])
            rec.update(ipcw_support(G, t[te], d[te], cfg["tau"]))
            seed = cfg["seed"] * 1000 + 0 * 10 + f
            oof = {"patient": list(df.index[te]), "tss": list(df["tss_code"].values[te]), "t": t[te].tolist(), "d": d[te].tolist()}
            for m in ["M0", "M0I"]:
                p, info = SH.tune(m, X.iloc[tr], emb[tr], t[tr], d[tr], cfg, seed=seed)
                pre, cox = SH.fit_model(m, X.iloc[tr], emb[tr], t[tr], d[tr], p, cfg)
                s, risk = P.predict_surv(pre, cox, X.iloc[te], emb[te], grid)
                rec[f"IBS_{m}"] = ibs(s, t[te], d[te], grid, G)
                rec[f"UnoC_{m}"] = uno_c(risk, t[te], d[te], cfg["tau"], G)
                rec[f"params_{m}"] = str(p); rec[f"converged_{m}"] = bool(cox.converged_)
                rec[f"inner_nonconverged_{m}"] = info.get("inner_nonconverged", 0)
                if "inner_scores" in info:
                    rec[f"inner_scores_{m}"] = info["inner_scores"]
                oof[f"surv_{m}"] = s.tolist(); oof[f"risk_{m}"] = np.asarray(risk).tolist()
            rec["img_off_M0I"] = bool(ast_get(rec["params_M0I"], "img_off"))
            rec["dIBS_M0_minus_M0I"] = rec["IBS_M0"] - rec["IBS_M0I"]
            rec["dUnoC_M0I_minus_M0"] = rec["UnoC_M0I"] - rec["UnoC_M0"]
            rec["oof"] = oof
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
        log, P.AUDIT = P.AUDIT, None
        te_set = set(int(i) for i in te)
        rec["audit"] = {"fits": sum(k == "fit" for k, _ in log),
                        "fits_with_test_rows": sum(bool(set(int(i) for i in idx) & te_set) for k, idx in log if k == "fit")}
        rec["sec"] = round(time.time() - t0, 1)
        dump(rec, path)
        print(f"fold {f}: {rec['sec']} s, audit {rec['audit']}, error {rec.get('error')}", flush=True)
    meta.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_sec": round(time.time() - t_all, 1)})
    json.dump(meta, open(os.path.join(a.out, "e5_meta.json"), "w"), indent=1)


def ast_get(s, key):
    import ast
    return ast.literal_eval(s).get(key, False)


if __name__ == "__main__":
    main()
