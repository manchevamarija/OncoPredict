#!/usr/bin/env python3
"""
E4: feature-block ablation (protocol v2 H3 / B10 E4; v3 section 4). Real PFI, TCGA-KIRC 489/144.

Ablations of the clinical block (in M1' and M3' alike): without grade, without stage, without both.
"full" (no ablation) is run as a reproduction check only: it must reproduce E1 (primary) and E7 x20.
Everything else is the frozen protocol: same 3-fold outer splits (seeds cfg.seed + r), full fold-local
nested tuning with the R1 grid + exact image-off, KM-IPCW IBS (primary), Uno C (secondary), tau = 1095.
Part "primary": 3-fold x 5 (= E1 folds) with the pre-specified controls C0 and C4 for M3' (M3' refitted per
fold with its own tuned hyperparameters, exact C3/C4 sampler swaps_exact.swap_eval_exact, rng
default_rng([seed, repeat, fold]) as in E2; C1-C3 are computed by the same call and stored but are not part
of the E4 specification). Part "rep20": 3-fold x 20 sensitivity without controls.
One checkpoint per (part, ablation).

Usage: python e4_run.py --part primary|rep20 --config config_step1.json --trace <parquet> --e1 step1_outputs/e1
       --out step1_outputs/e4 --freeze SHA256SUMS_E4_FREEZE.txt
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
from oncopredict import pipeline as P                  # noqa: E402
from oncopredict.ablation import use_ablation          # noqa: E402
from oncopredict.cohort import load_cohort             # noqa: E402
from oncopredict.metrics import KMCensoring, ibs       # noqa: E402
from oncopredict.swaps_exact import swap_eval_exact    # noqa: E402

COLS = ["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]
NAMES = ["full", "no_grade", "no_stage", "no_stage_grade"]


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
    ap.add_argument("--part", required=True, choices=["primary", "rep20"])
    ap.add_argument("--config", required=True); ap.add_argument("--trace", required=True)
    ap.add_argument("--e1", required=True); ap.add_argument("--out", required=True); ap.add_argument("--freeze", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    cfg = json.load(open(a.config)); cfg_hash = sha256(a.config)
    assert json.load(open(os.path.join(a.e1, "e1_meta.json")))["config_sha256"] == cfg_hash
    R = cfg["outer_repeats"] if a.part == "primary" else cfg["sensitivity_outer_repeats"]
    ck = os.path.join(a.out, f"{a.part}_checkpoints"); os.makedirs(ck, exist_ok=True)
    df, emb = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    assert len(df) == 489 and d.sum() == 144
    X = df[COLS].reset_index(drop=True)
    grid = np.asarray(cfg["time_grid"], float)
    test_sets, fa = {}, []
    for r in range(R):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
        for f, (_, te) in enumerate(skf.split(X, d)):
            test_sets[(r, f)] = set(int(i) for i in te)
            fa += [{"patient": df.index[i], "repeat": r, "fold": f} for i in te]
    fa = pd.DataFrame(fa); fa.to_csv(os.path.join(a.out, f"{a.part}_fold_assignments.csv"), index=False)
    ref_fa = pd.read_csv(os.path.join(a.e1, "e1_fold_assignments.csv"))
    first5 = bool(fa.query("repeat < 5").reset_index(drop=True).equals(ref_fa.reset_index(drop=True)))
    import scipy, sklearn
    meta = {"part": a.part, "repeats": R, "config_sha256": cfg_hash, "freeze_sha256": sha256(a.freeze),
            "first5_fold_assignments_equal_E1": first5,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(os.path.join(a.out, f"e4_{a.part}_meta.json"), "w"), indent=1)
    order = [(r, f) for r in range(R) for f in range(cfg["outer_folds"])]
    t_all = time.time()
    for name in NAMES:
        path = os.path.join(ck, f"{name}.json")
        if os.path.exists(path):
            print(f"{name}: checkpoint exists", flush=True); continue
        rec = {"ablation": name, "part": a.part, "repeats": R, "config_sha256": cfg_hash}
        t0 = time.time()
        with use_ablation(name):
            P.AUDIT = []
            try:
                rows = P.run_cv(X, emb, t, d, cfg, models=("M1", "M3"), repeats=R, seed=cfg["seed"], controls=False)
                rec["rows"] = rows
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
            if a.part == "primary" and "rows" in rec:
                swaps = []
                for row in rows:
                    r, f = row["repeat"], row["fold"]
                    skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
                    tr, te = list(skf.split(X, d))[f]
                    s = {"repeat": r, "fold": f}
                    try:
                        params = ast.literal_eval(row["params_M3"])
                        pre, cox = P.fit_model("M3", X.iloc[tr], emb[tr], t[tr], d[tr], params, cfg)
                        G = KMCensoring(t[tr], d[tr])
                        sm, _ = P.predict_surv(pre, cox, X.iloc[te], emb[te], grid)
                        s["reconstruction_exact"] = bool(ibs(sm, t[te], d[te], grid, G) == row["IBS_M3"])
                        s.update(swap_eval_exact(pre, cox, X.iloc[te], emb[te], t[te], d[te], G, cfg,
                                                 np.random.default_rng([cfg["seed"], r, f])))
                    except Exception as exc:
                        s["error"] = f"{type(exc).__name__}: {exc}"
                    swaps.append(s)
                rec["swaps"] = swaps
        rec["sec_total"] = round(time.time() - t0, 1)
        dump(rec, path)
        print(f"{a.part} {name}: {rec['sec_total']} s, audit {rec['audit']}, error {rec.get('error')}", flush=True)
    meta.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_sec": round(time.time() - t_all, 1)})
    json.dump(meta, open(os.path.join(a.out, f"e4_{a.part}_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
