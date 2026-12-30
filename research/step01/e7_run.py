#!/usr/bin/env python3
"""
E7 (partial): pre-specified robustness analyses for the primary E1 result (real PFI, TCGA-KIRC 489/144).

Part "cox": Cox-IPCW sensitivity. On each of the 15 E1 outer folds, M1 and M3 are refitted with the
hyperparameters E1 chose for that fold (no tuning; the reconstruction must reproduce E1's KM-IPCW IBS
exactly), and their test predictions are scored with IBS whose weights come from a Cox model for censoring
(dx_year, stage) fitted on the training fold only (oncopredict.cox_ipcw). KM-IPCW IBS is reported beside it.
Part "rep20": the pre-specified 3-fold x 20 sensitivity design (seeds cfg.seed .. cfg.seed+19; same inner
seed rule; full fold-local tuning, as in E1) for M0-M3 with KM-IPCW IBS and Uno C. Repeats 0-4 use the same
seeds as E1 and must reproduce E1 exactly. One checkpoint per fold (cox) or per model (rep20).

Usage: python e7_run.py --part cox|rep20 --config config_step1.json --trace <parquet> --e1 step1_outputs/e1
       --out step1_outputs/e7 --freeze SHA256SUMS_E7_FREEZE.txt
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import pipeline as P                                  # noqa: E402
from oncopredict.cohort import load_cohort                             # noqa: E402
from oncopredict.cox_ipcw import CoxCensoring, ibs_cox, weight_diagnostics   # noqa: E402
from oncopredict.metrics import KMCensoring, ibs, ipcw_support         # noqa: E402

COLS = ["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_freeze(freeze_file, root):
    bad = [n for h, n in (l.split() for l in open(freeze_file)) if sha256(os.path.join(root, n)) != h]
    if bad:
        sys.exit(f"refusing to run: files differ from the freeze: {bad}")


def versions():
    import scipy, sklearn, pyarrow
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pyarrow": pyarrow.__version__}


def dump(rec, path):
    tmp = path + ".tmp"
    json.dump(rec, open(tmp, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
    os.replace(tmp, path)


def part_cox(cfg, df, emb, t, d, a, out):
    ck = os.path.join(out, "cox_checkpoints"); os.makedirs(ck, exist_ok=True)
    X = df[COLS].reset_index(drop=True)
    Z = df[["dx_year", "stage_group"]].reset_index(drop=True)
    grid = np.asarray(cfg["time_grid"], float)
    e1 = {m: {(o["repeat"], o["fold"]): o for o in json.load(open(os.path.join(a.e1, "e1_checkpoints", f"{m}.json")))["rows"]}
          for m in ["M1", "M3"]}
    for r in range(cfg["outer_repeats"]):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
        for f, (tr, te) in enumerate(skf.split(X, d)):
            path = os.path.join(ck, f"r{r}_f{f}.json")
            if os.path.exists(path):
                continue
            rec = {"repeat": r, "fold": f, "n_train": len(tr), "n_test": len(te), "events_test": int(d[te].sum())}
            t0 = time.time()
            try:
                Gkm = KMCensoring(t[tr], d[tr])
                cens = CoxCensoring(Z.iloc[tr], t[tr], d[tr])
                rec.update({"cens_coef_year_per_sd": cens.coef_[0], "cens_coef_stageII": cens.coef_[1],
                            "cens_coef_stageIII": cens.coef_[2], "cens_coef_stageIV": cens.coef_[3],
                            "cens_converged": bool(cens.converged_), "cens_grad_norm": float(cens.model.grad_norm_),
                            "year_sd_train": cens.year_sd_, **{f"km_{k}": v for k, v in ipcw_support(Gkm, t[te], d[te], cfg["tau"]).items()},
                            **{f"cox_{k}": v for k, v in weight_diagnostics(Z.iloc[te], t[te], d[te], grid, cens, cfg["tau"]).items()}})
                for m in ["M1", "M3"]:
                    o = e1[m][(r, f)]
                    params = ast.literal_eval(o["params_" + m])
                    pre, cox = P.fit_model(m, X.iloc[tr], emb[tr], t[tr], d[tr], params, cfg)
                    s, _ = P.predict_surv(pre, cox, X.iloc[te], emb[te], grid)
                    rec[f"IBS_KM_{m}"] = ibs(s, t[te], d[te], grid, Gkm)
                    rec[f"reconstruction_exact_{m}"] = bool(rec[f"IBS_KM_{m}"] == o["IBS_" + m])
                    rec[f"IBS_COX_{m}"] = ibs_cox(s, Z.iloc[te], t[te], d[te], grid, cens)
                    rec[f"params_{m}"] = o["params_" + m]
                rec["dIBS_KM"] = rec["IBS_KM_M1"] - rec["IBS_KM_M3"]
                rec["dIBS_COX"] = rec["IBS_COX_M1"] - rec["IBS_COX_M3"]
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
            rec["sec"] = round(time.time() - t0, 2)
            dump(rec, path)
            print(f"cox r{r} f{f}: {rec['sec']} s, error {rec.get('error')}", flush=True)


def part_rep20(cfg, df, emb, t, d, a, out):
    R = cfg["sensitivity_outer_repeats"]
    ck = os.path.join(out, "rep20_checkpoints"); os.makedirs(ck, exist_ok=True)
    X = df[COLS].reset_index(drop=True)
    fa, test_sets = [], {}
    for r in range(R):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
        for f, (_, te) in enumerate(skf.split(X, d)):
            fa += [{"patient": df.index[i], "repeat": r, "fold": f} for i in te]
            test_sets[(r, f)] = set(int(i) for i in te)
    pd.DataFrame(fa).to_csv(os.path.join(out, "rep20_fold_assignments.csv"), index=False)
    e1fa = pd.read_csv(os.path.join(a.e1, "e1_fold_assignments.csv"))
    same5 = pd.DataFrame(fa).query("repeat < 5").reset_index(drop=True).equals(e1fa.reset_index(drop=True))
    json.dump({"first5_assignments_equal_E1": bool(same5)}, open(os.path.join(out, "rep20_assignment_check.json"), "w"))
    order = [(r, f) for r in range(R) for f in range(cfg["outer_folds"])]
    for m in ["M0", "M1", "M2", "M3"]:
        path = os.path.join(ck, f"{m}.json")
        if os.path.exists(path):
            continue
        rec = {"model": m, "repeats": R}
        t0 = time.time()
        P.AUDIT = []
        try:
            rec["rows"] = P.run_cv(X, emb, t, d, cfg, models=(m,), repeats=R, seed=cfg["seed"], controls=False)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
        log, P.AUDIT = P.AUDIT, None
        k, leaks, fits, fold_ok, cur = -1, 0, 0, True, None
        for kind, idx in log:
            if kind == "fold":
                k += 1; cur = set(int(i) for i in idx); fold_ok &= (cur == test_sets[order[k]])
            else:
                fits += 1; leaks += int(bool(set(int(i) for i in idx) & cur))
        rec["audit"] = {"outer_folds_seen": k + 1, "fits": fits, "fits_with_test_rows": leaks,
                        "folds_equal_saved_assignment": bool(fold_ok)}
        rec["sec_total"] = round(time.time() - t0, 1)
        dump(rec, path)
        print(f"rep20 {m}: {rec['sec_total']} s, audit {rec['audit']}, error {rec.get('error')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["cox", "rep20"])
    ap.add_argument("--config", required=True); ap.add_argument("--trace", required=True)
    ap.add_argument("--e1", required=True); ap.add_argument("--out", required=True); ap.add_argument("--freeze", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    cfg = json.load(open(a.config)); cfg_hash = sha256(a.config)
    assert json.load(open(os.path.join(a.e1, "e1_meta.json")))["config_sha256"] == cfg_hash
    os.makedirs(a.out, exist_ok=True)
    df, emb = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    assert len(df) == 489 and d.sum() == 144 and df["dx_year"].notna().all()
    meta_path = os.path.join(a.out, f"e7_{a.part}_meta.json")
    meta = {"part": a.part, "config_sha256": cfg_hash, "freeze_sha256": sha256(a.freeze), "versions": versions(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(meta_path, "w"), indent=1)
    t0 = time.time()
    (part_cox if a.part == "cox" else part_rep20)(cfg, df, emb, t, d, a, a.out)
    meta.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_sec": round(time.time() - t0, 1)})
    json.dump(meta, open(meta_path, "w"), indent=1)


if __name__ == "__main__":
    main()
