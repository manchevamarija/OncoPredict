#!/usr/bin/env python3
"""
E1: real PFI outcomes, TCGA-KIRC final cohort (489 patients, 144 PFI events), frozen protocol v3 / code v3.1.

Models M0-M3, outer stratified 3-fold x cfg["outer_repeats"] (seeds cfg["seed"] + r), inner 3-fold,
R1 grid + exact image-off (M3), tau = 1095, KM-IPCW IBS (primary) and Uno C (secondary). No swap controls
(E2 is not started). Every model is run through the same pipeline.run_cv call pattern as E0, one model per
checkpoint; the fold splits depend only on (seed, repeat, PFI status), so all four models share them.
The leak audit hook records every fit; the runner checks that no fit contains a test row of its fold and
that the folds equal the saved fold assignments.

Usage: python e1_run.py --config config_step1.json --trace <parquet> --out step1_outputs/e1 --freeze SHA256SUMS_E1_FREEZE.txt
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
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import pipeline as P          # noqa: E402
from oncopredict.cohort import load_cohort     # noqa: E402

MODELS = ["M0", "M1", "M2", "M3"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_freeze(freeze_file, root):
    bad = []
    for line in open(freeze_file):
        h, name = line.split()
        if sha256(os.path.join(root, name)) != h:
            bad.append(name)
    if bad:
        sys.exit(f"refusing to run: files differ from the freeze: {bad}")


def versions():
    import scipy, sklearn, pyarrow
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pyarrow": pyarrow.__version__,
            "platform": platform.platform()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--freeze", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    cfg = json.load(open(a.config))
    cfg_hash = sha256(a.config)
    ck = os.path.join(a.out, "e1_checkpoints"); os.makedirs(ck, exist_ok=True)
    df, emb = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    assert len(df) == cfg["cohort"]["n"] == 489 and d.sum() == cfg["cohort"]["pfi_events"] == 144
    X = df[["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]].reset_index(drop=True)
    meta_path = os.path.join(a.out, "e1_meta.json")
    if os.path.exists(meta_path) and json.load(open(meta_path))["config_sha256"] != cfg_hash:
        sys.exit("refusing to resume: checkpoints were made with another configuration")
    # fold assignments (saved before any fit)
    fa, test_sets = [], {}
    for r in range(cfg["outer_repeats"]):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
        for f, (_, te) in enumerate(skf.split(X, d)):
            fa += [{"patient": df.index[i], "repeat": r, "fold": f} for i in te]
            test_sets[(r, f)] = set(int(i) for i in te)
    fa = pd.DataFrame(fa)
    fa.to_csv(os.path.join(a.out, "e1_fold_assignments.csv"), index=False)
    meta = {"config_sha256": cfg_hash, "config_version": cfg["version"], "freeze_file": a.freeze,
            "freeze_sha256": sha256(a.freeze), "n": len(df), "pfi_events": int(d.sum()),
            "outer": f"{cfg['outer_folds']}-fold x {cfg['outer_repeats']}", "inner_folds": cfg["inner_folds"],
            "seeds_outer": [cfg["seed"] + r for r in range(cfg["outer_repeats"])],
            "inner_seed_rule": "seed*1000 + repeat*10 + fold (pipeline.run_cv)", "tau": cfg["tau"],
            "grid": cfg["grid"], "img_off_candidate": cfg["img_off_candidate"], "versions": versions(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(meta_path, "w"), indent=1)
    for m in MODELS:
        path = os.path.join(ck, f"{m}.json")
        if os.path.exists(path):
            print(f"{m}: checkpoint exists, skipped", flush=True); continue
        rec = {"model": m, "config_sha256": cfg_hash}
        t0 = time.time()
        P.AUDIT = []
        try:
            rows = P.run_cv(X, emb, t, d, cfg, models=(m,), repeats=cfg["outer_repeats"], seed=cfg["seed"],
                            controls=False)
            rec["rows"] = rows
        except Exception as exc:                                  # recorded, never hidden
            rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
        log, P.AUDIT = P.AUDIT, None
        # leak audit + fold identity against the saved assignment
        k, leaks, fits, fold_ok = -1, 0, 0, True
        order = [(r, f) for r in range(cfg["outer_repeats"]) for f in range(cfg["outer_folds"])]
        cur = None
        for kind, idx in log:
            if kind == "fold":
                k += 1; cur = set(int(i) for i in idx)
                fold_ok &= (cur == test_sets[order[k]])
            else:
                fits += 1; leaks += int(bool(set(int(i) for i in idx) & cur))
        rec["audit"] = {"outer_folds_seen": k + 1, "fits": fits, "fits_with_test_rows": leaks,
                        "folds_equal_saved_assignment": bool(fold_ok)}
        rec["sec_total"] = round(time.time() - t0, 1)
        tmp = path + ".tmp"
        json.dump(rec, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
        os.replace(tmp, path)
        print(f"{m}: {rec['sec_total']} s, audit {rec['audit']}, error {rec.get('error')}", flush=True)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(meta, open(meta_path, "w"), indent=1)


if __name__ == "__main__":
    main()
