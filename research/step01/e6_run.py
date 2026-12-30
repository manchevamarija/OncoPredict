#!/usr/bin/env python3
"""
E6: 5-fold x 10, M1 vs M3, descriptive (protocol v2 B4, B10 E6; v3 section 4: "E6: 5-fold описувачки").
Only the outer fold count and the number of repeats differ from E1: outer stratified 5-fold (by PFI status),
repeats r = 0..9 with random_state = seed + r (seed 2026, as everywhere); full nested tuning in every fold with
the unchanged R1 grid + exact image-off, inner stratified 3-fold (v3), KM-IPCW IBS (tau = 1095), Uno C.
No swap controls. Config copy in memory: outer_folds = 5 (config_step1.json unchanged).
Then: summary with the unchanged approximate Nadeau-Bengio rule (n_test/n_train of the 5-fold design) and
comparison with E1 (3-fold x 5) and E7 (3-fold x 20) from their JSON checkpoints.

Usage: python e6_run.py --config config_step1.json --trace <parquet> --e1 step1_outputs/e1 --e7 step1_outputs/e7
       --out step1_outputs/e6 --freeze SHA256SUMS_E6_FREEZE.txt
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import pipeline as P                  # noqa: E402
from oncopredict.cohort import load_cohort             # noqa: E402

COLS = ["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]
OUTER_FOLDS, REPEATS = 5, 10


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_freeze(freeze_file, root):
    bad = [n for h, n in (l.split() for l in open(freeze_file)) if sha256(os.path.join(root, n)) != h]
    if bad:
        sys.exit(f"refusing to run: files differ from the freeze: {bad}")


def nb(x, ntr, nte, alpha=0.05):
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + nte / ntr) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    sd = x.std(ddof=1)
    return {"mean": m, "nb_lo": m - q * se, "nb_hi": m + q * se, "d": m / sd if sd > 0 else np.nan, "folds_pos": int((x > 0).sum()), "folds": J}


def summarise(g, label):
    ntr, nte = g["n_train"].mean(), g["n_test"].mean()
    out = []
    for q, x in [("IBS_M1", g["IBS_M1"]), ("IBS_M3", g["IBS_M3"]), ("dIBS_M1_minus_M3", g["IBS_M1"] - g["IBS_M3"]),
                 ("UnoC_M1", g["UnoC_M1"]), ("UnoC_M3", g["UnoC_M3"]), ("dUnoC_M3_minus_M1", g["UnoC_M3"] - g["UnoC_M1"])]:
        out.append({"design": label, "quantity": q, "n_train_mean": ntr, "n_test_mean": nte, **nb(x, ntr, nte)})
    return out


def rows_of(path):
    return pd.DataFrame(json.load(open(path))["rows"]).set_index(["repeat", "fold"]).sort_index()


def main():
    ap = argparse.ArgumentParser()
    for k in ["config", "trace", "e1", "e7", "out", "freeze"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    cfg0 = json.load(open(a.config)); cfg_hash = sha256(a.config)
    cfg = copy.deepcopy(cfg0); cfg["outer_folds"] = OUTER_FOLDS
    os.makedirs(a.out, exist_ok=True)
    df, emb = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    assert len(df) == 489 and d.sum() == 144
    X = df[COLS].reset_index(drop=True)
    import scipy, sklearn
    meta = {"config_sha256": cfg_hash, "freeze_sha256": sha256(a.freeze), "outer_folds": OUTER_FOLDS, "repeats": REPEATS,
            "seeds": [cfg["seed"] + r for r in range(REPEATS)],
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    test_sets, order, fa = {}, [], []
    for r in range(REPEATS):
        skf = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=cfg["seed"] + r)
        for f, (_, te) in enumerate(skf.split(X, d)):
            test_sets[(r, f)] = set(int(i) for i in te); order.append((r, f))
            fa += [{"patient": df.index[i], "repeat": r, "fold": f} for i in te]
    pd.DataFrame(fa).to_csv(os.path.join(a.out, "e6_fold_assignments.csv"), index=False)
    ck = os.path.join(a.out, "e6_checkpoint.json")
    if not os.path.exists(ck):
        rec = {"config_sha256": cfg_hash, "outer_folds": OUTER_FOLDS, "repeats": REPEATS}
        t0 = time.time(); P.AUDIT = []
        try:
            rec["rows"] = P.run_cv(X, emb, t, d, cfg, models=("M1", "M3"), repeats=REPEATS, seed=cfg["seed"], controls=False)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
        log, P.AUDIT = P.AUDIT, None
        k, leaks, fits, ok, cur = -1, 0, 0, True, None
        for kind, idx in log:
            if kind == "fold":
                k += 1; cur = set(int(i) for i in idx); ok &= (cur == test_sets[order[k]])
            else:
                fits += 1; leaks += int(bool(set(int(i) for i in idx) & cur))
        rec["audit"] = {"outer_folds_seen": k + 1, "fits": fits, "fits_with_test_rows": leaks, "folds_equal_assignment": bool(ok)}
        rec["sec_total"] = round(time.time() - t0, 1)
        json.dump(rec, open(ck + ".tmp", "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v)); os.replace(ck + ".tmp", ck)
    rec = json.load(open(ck))
    print("audit", rec["audit"], "error", rec.get("error"), "sec", rec["sec_total"], flush=True)
    g = pd.DataFrame(rec["rows"]).set_index(["repeat", "fold"]).sort_index()
    g.reset_index().to_csv(os.path.join(a.out, "e6_per_fold.csv"), index=False)
    e1 = rows_of(os.path.join(a.e1, "e1_checkpoints", "M1.json"))[["IBS_M1", "UnoC_M1", "n_train", "n_test"]].join(
        rows_of(os.path.join(a.e1, "e1_checkpoints", "M3.json"))[["IBS_M3", "UnoC_M3"]])
    e7 = rows_of(os.path.join(a.e7, "rep20_checkpoints", "M1.json"))[["IBS_M1", "UnoC_M1", "n_train", "n_test"]].join(
        rows_of(os.path.join(a.e7, "rep20_checkpoints", "M3.json"))[["IBS_M3", "UnoC_M3"]])
    tab = pd.DataFrame(summarise(g, "E6 5-fold x 10") + summarise(e1, "E1 3-fold x 5") + summarise(e7, "E7 3-fold x 20"))
    tab.to_csv(os.path.join(a.out, "e6_summary.csv"), index=False)
    diag = {"img_off_M3": int(g["img_off_M3"].sum()), "folds": len(g),
            "params_M3": g["params_M3"].value_counts().to_dict(), "params_M1": g["params_M1"].value_counts().to_dict(),
            "converged": int(g["converged_M1"].sum() + g["converged_M3"].sum()),
            "inner_nonconverged": int(g["inner_nonconverged_M1"].sum() + g["inner_nonconverged_M3"].sum()),
            "G_tau_range": [float(g["G_tau"].min()), float(g["G_tau"].max())], "G_min_needed_min": float(g["G_min_needed"].min()),
            "events_test_range": [int(g["events_test"].min()), int(g["events_test"].max())], "audit": rec["audit"], "error": rec.get("error")}
    json.dump(diag, open(os.path.join(a.out, "e6_diagnostics.json"), "w"), indent=1, default=str)
    meta.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    json.dump(meta, open(os.path.join(a.out, "e6_meta.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(tab.round(5).to_string(index=False))
    print(json.dumps(diag, indent=1, default=str))


if __name__ == "__main__":
    main()
