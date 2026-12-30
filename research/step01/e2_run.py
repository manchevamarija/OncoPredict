#!/usr/bin/env python3
"""
E2: real-PFI patient-image matching stress test (protocol v3, corrected sampler v3.2).

TCGA-KIRC final cohort (489 patients, 144 PFI events). Uses the 15 outer folds of E1 (seeds cfg.seed + r,
checked against e1_fold_assignments.csv) and, in every fold, refits M3 with the hyperparameters that E1
chose for that fold (stored in the E1 checkpoint; no tuning is repeated). The reconstruction is accepted
only if IBS_M3 equals the stored E1 value exactly. Swap controls C0-C4 on the fixed subset S use
swaps_exact.swap_eval_exact (C1/C2 exact by rejection, C3/C4 exact uniform), B = cfg["swap_B"], random
stream default_rng([cfg.seed, repeat, fold]) as in pipeline.run_cv. Per-fold checkpoint and resume.

Usage: python e2_run.py --config config_step1.json --trace <parquet> --e1 step1_outputs/e1 --out step1_outputs/e2
       --freeze SHA256SUMS_E2_FREEZE.txt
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
from oncopredict.cohort import load_cohort             # noqa: E402
from oncopredict.metrics import KMCensoring, ibs, ipcw_support   # noqa: E402
from oncopredict.swaps_exact import swap_eval_exact    # noqa: E402


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_freeze(freeze_file, root):
    bad = [name for h, name in (l.split() for l in open(freeze_file)) if sha256(os.path.join(root, name)) != h]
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
    ap.add_argument("--e1", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freeze", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    cfg = json.load(open(a.config)); cfg_hash = sha256(a.config)
    e1_meta = json.load(open(os.path.join(a.e1, "e1_meta.json")))
    assert e1_meta["config_sha256"] == cfg_hash
    ck = os.path.join(a.out, "e2_checkpoints"); os.makedirs(ck, exist_ok=True)
    df, emb = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    assert len(df) == 489 and d.sum() == 144
    X = df[["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]].reset_index(drop=True)
    e1m3 = {(o["repeat"], o["fold"]): o for o in json.load(open(os.path.join(a.e1, "e1_checkpoints", "M3.json")))["rows"]}
    e1m1 = {(o["repeat"], o["fold"]): o for o in json.load(open(os.path.join(a.e1, "e1_checkpoints", "M1.json")))["rows"]}
    fa = pd.read_csv(os.path.join(a.e1, "e1_fold_assignments.csv"))
    grid = np.asarray(cfg["time_grid"], float)
    meta = {"config_sha256": cfg_hash, "freeze_file": a.freeze, "freeze_sha256": sha256(a.freeze),
            "e1_freeze_sha256": e1_meta["freeze_sha256"], "n": len(df), "pfi_events": int(d.sum()),
            "seed": cfg["seed"], "outer": f"{cfg['outer_folds']}-fold x {cfg['outer_repeats']}",
            "swap_rng": "default_rng([seed, repeat, fold])", "swap_B": cfg["swap_B"], "c4_rule": cfg["c4_rule"],
            "sampler": "oncopredict.swaps_exact.swap_eval_exact (C3/C4 exact uniform)", "tau": cfg["tau"],
            "versions": versions(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(os.path.join(a.out, "e2_meta.json"), "w"), indent=1)
    t_all = time.time()
    for r in range(cfg["outer_repeats"]):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
        for f, (tr, te) in enumerate(skf.split(X, d)):
            path = os.path.join(ck, f"r{r}_f{f}.json")
            if os.path.exists(path):
                print(f"r{r} f{f}: checkpoint exists", flush=True); continue
            saved = set(fa[(fa.repeat == r) & (fa.fold == f)]["patient"])
            rec = {"repeat": r, "fold": f, "config_sha256": cfg_hash,
                   "fold_equal_E1_assignment": bool(set(df.index[te]) == saved)}
            t0 = time.time()
            try:
                o = e1m3[(r, f)]
                params = ast.literal_eval(o["params_M3"])
                pre, cox = P.fit_model("M3", X.iloc[tr], emb[tr], t[tr], d[tr], params, cfg)
                G = KMCensoring(t[tr], d[tr])
                sm, _ = P.predict_surv(pre, cox, X.iloc[te], emb[te], grid)
                rec.update({"params_M3": o["params_M3"], "img_off_M3": bool(params.get("img_off", False)),
                            "IBS_M3": ibs(sm, t[te], d[te], grid, G), "IBS_M3_E1": o["IBS_M3"],
                            "IBS_M1_E1": e1m1[(r, f)]["IBS_M1"], "dIBS_M1_minus_M3_E1": e1m1[(r, f)]["IBS_M1"] - o["IBS_M3"],
                            "n_train": len(tr), "n_test": len(te), "events_test": int(d[te].sum()),
                            **ipcw_support(G, t[te], d[te], cfg["tau"])})
                rec["reconstruction_exact"] = bool(rec["IBS_M3"] == o["IBS_M3"])
                rec.update(swap_eval_exact(pre, cox, X.iloc[te], emb[te], t[te], d[te], G, cfg,
                                           np.random.default_rng([cfg["seed"], r, f])))
            except Exception as exc:                       # recorded, never hidden
                rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
            rec["sec"] = round(time.time() - t0, 2)
            tmp = path + ".tmp"
            json.dump(rec, open(tmp, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
            os.replace(tmp, path)
            print(f"r{r} f{f}: {rec['sec']} s, recon {rec.get('reconstruction_exact')}, error {rec.get('error')}", flush=True)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["wall_sec"] = round(time.time() - t_all, 1)
    json.dump(meta, open(os.path.join(a.out, "e2_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
