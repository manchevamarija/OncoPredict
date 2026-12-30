#!/usr/bin/env python3
"""
Corrected E0 (protocol v3.2, post-E1 implementation correction): recomputes only the swap part of E0
(dC1-dC4) with exact uniform C3/C4 sampling. Synthetic outcomes only.

For each of the 400 E0 datasets, the same seeds regenerate the same synthetic data and the same outer
folds; M3 is refitted on each outer training fold with the hyperparameters stored in the original E0
checkpoint (no tuning is repeated). The reconstruction is accepted only if IBS_M3, S, IBS_C0, IBS_C1 and
IBS_C2 equal the stored values exactly (C1 and C2 draw the same random numbers as before because the
random stream is used in the same order); otherwise the fold is flagged and reported, never silently
replaced. The original E0 files are read only and never written.

Usage: python e0_corrected_run.py --config config_step1.json --trace <parquet> --e0 step1_outputs/e0
       --out step1_outputs/e0_corrected [--jobs 2]
"""
import argparse
import ast
import json
import os
import sys
import time
import traceback

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0_run                                          # noqa: E402
from oncopredict import pipeline as P                  # noqa: E402
from oncopredict import simulate as SIM                # noqa: E402
from oncopredict.metrics import KMCensoring, ibs       # noqa: E402
from oncopredict.swaps_exact import swap_eval_exact    # noqa: E402

CHECK = ["S_n", "IBS_C0", "IBS_C1", "IBS_C2"]


def one(ci, scen, hr, s, sim_df, emb, comps, cens, lam0, cfg, seed_base, e0_dir, ckdir, cfg_hash):
    name = f"cell{ci:02d}_{scen}_hr{hr:g}_sim{s:02d}.json"
    path = os.path.join(ckdir, name)
    if os.path.exists(path):
        return path
    old = json.load(open(os.path.join(e0_dir, "e0_checkpoints", name)))
    rec = {"cell": ci, "scenario": scen, "hr": hr, "sim": s, "config_sha256": cfg_hash, "rows": [], "flags": []}
    t0 = time.time()
    try:
        assert old["config_sha256"] == cfg_hash
        rng = np.random.default_rng([seed_base, ci, s])
        t, d, e = SIM.simulate(scen, hr, sim_df, emb, comps, cens, lam0, cfg["e0"]["weibull_rho"], rng)
        seed = seed_base * 100 + ci * 100 + s
        grid = np.asarray(cfg["time_grid"], float)
        by = {(o["repeat"], o["fold"]): o for o in old["rows"]}
        for r in range(cfg["outer_repeats"]):
            skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=seed + r)
            for f, (tr, te) in enumerate(skf.split(sim_df, d)):
                o = by[(r, f)]
                params = ast.literal_eval(o["params_M3"])
                pre, cox = P.fit_model("M3", sim_df.iloc[tr], e[tr], t[tr], d[tr], params, cfg)
                G = KMCensoring(t[tr], d[tr])
                sm, _ = P.predict_surv(pre, cox, sim_df.iloc[te], e[te], grid)
                row = {"repeat": r, "fold": f, "img_off_M3": bool(params.get("img_off", False)),
                       "IBS_M3": ibs(sm, t[te], d[te], grid, G), "n_train": len(tr), "n_test": len(te),
                       "dIBS_M1_minus_M3": o["dIBS_M1_minus_M3"]}
                sw = swap_eval_exact(pre, cox, sim_df.iloc[te], e[te], t[te], d[te], G, cfg,
                                     np.random.default_rng([seed, r, f]))
                row.update(sw)
                ok = row["IBS_M3"] == o["IBS_M3"] and all(row.get(k) == o.get(k) for k in CHECK)
                row["reconstruction_exact"] = bool(ok)
                for k in ["dC_C1", "dC_C2", "dC_C3", "dC_C4", "C3_distinct", "C4_distinct"]:
                    row[f"old_{k}"] = o.get(k)
                if not ok:
                    rec["flags"].append({"repeat": r, "fold": f, **{k: (row.get(k), o.get(k)) for k in ["IBS_M3"] + CHECK}})
                rec["rows"].append(row)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
    rec["sec_total"] = round(time.time() - t0, 1)
    tmp = path + ".tmp"
    json.dump(rec, open(tmp, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--trace", required=True)
    ap.add_argument("--e0", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); a.smoke = False
    cfg, cfg_hash, sim_df, emb, comps, cens, lam0, seed_base, meta = e0_run.setup(a)
    old_meta = json.load(open(os.path.join(a.e0, "e0_meta.json")))
    assert old_meta["config_sha256"] == cfg_hash and old_meta["lam0"] == lam0 and old_meta["seed_base"] == seed_base, \
        "synthetic data cannot be regenerated identically"
    ckdir = os.path.join(a.out, "checkpoints"); os.makedirs(ckdir, exist_ok=True)
    json.dump({**meta, "note": "post-E1 implementation correction: exact uniform C3/C4 sampling"},
              open(os.path.join(a.out, "e0_corrected_meta.json"), "w"), indent=1)
    cells = cfg["e0"]["cells"]
    jobs = [(ci, sc, float(h), k) for k in range(cfg["e0"]["sims_per_cell"]) for ci, (sc, h) in enumerate(cells)]
    todo = [j for j in jobs if not os.path.exists(os.path.join(ckdir, f"cell{j[0]:02d}_{j[1]}_hr{j[2]:g}_sim{j[3]:02d}.json"))]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    Parallel(n_jobs=a.jobs, verbose=5, batch_size=1)(
        delayed(one)(ci, s, h, k, sim_df, emb, comps, cens, lam0, cfg, seed_base, a.e0, ckdir, cfg_hash)
        for ci, s, h, k in todo)
    print(f"wall {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
