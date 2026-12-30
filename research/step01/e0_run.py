#!/usr/bin/env python3
"""
E0: final semi-synthetic validation (protocol v3). Synthetic outcomes only; no model is fitted on real PFI.
Real PFI is used only for the censoring distribution and the target event fraction (lambda0 calibration).

Design (frozen in config_step1.json, version step1-v3): the cells in cfg["e0"]["cells"], sims_per_cell each,
outer 3-fold x cfg["outer_repeats"], inner cfg["inner_folds"]-fold, R1 grid + exact image-block-off,
swaps C1-C4 with B = cfg["swap_B"]. Seeds: cfg["e0"]["final_seed_base"] (9000), separate from the pilot (5000).

Checkpoint and resume: every dataset writes <out>/e0_checkpoints/<cell>_<sim>.json (atomic rename) with its
per-fold rows and summary, plus the config SHA-256. A restart skips finished datasets and refuses to mix
checkpoints made under another configuration.

Usage: python e0_run.py --config config_step1.json --trace <TCGA-KIRC titan parquet> --out step1_outputs/e0
       [--jobs 2] [--limit N]   (--limit: run at most N more datasets, then stop)
       python e0_run.py ... --smoke  (two datasets with seeds 6000+, written to <out>/smoke; not part of E0)
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import pipeline as P          # noqa: E402
from oncopredict import simulate as SIM        # noqa: E402
from oncopredict.cohort import load_cohort     # noqa: E402

METRICS = ["dIBS_M1_minus_M3", "dC_C1", "dC_C2", "dC_C3", "dC_C4"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def calibrate_lam0(df, cens, rho, target, seed, reps=40):
    """Bisection on lam0 so that scenario A reproduces the real event fraction (censoring from real KM)."""
    eta = SIM.clinical_eta(df)
    lo, hi = -15.0, 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        rng = np.random.default_rng(seed)
        fr = []
        for _ in range(reps):
            T = (-np.log(rng.uniform(size=len(df))) / (np.exp(mid) * np.exp(eta))) ** (1 / rho)
            fr.append((T <= cens.sample(len(df), rng)).mean())
        if np.mean(fr) < target:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


def summarise(rows):
    r = pd.DataFrame(rows)
    ntr, nte = r["n_train"].mean(), r["n_test"].mean()
    out = {"folds": len(r), "event_frac_test": float(r["events_test"].sum() / r["n_test"].sum()),
           "S_n_mean": float(r["S_n"].mean()), "S_events_le_tau_mean": float(r["S_events_le_tau"].mean()),
           "nonconverged": int((~r["converged_M1"]).sum() + (~r["converged_M3"]).sum()),
           "inner_nonconverged": int(r["inner_nonconverged_M1"].sum() + r["inner_nonconverged_M3"].sum()),
           "img_off_share": float(r["img_off_M3"].mean()),
           "C4_distinct_min": int(r["C4_distinct"].min()) if "C4_distinct" in r else -1,
           "G_tau_min": float(r["G_tau"].min()), "G_min_needed_min": float(r["G_min_needed"].min()),
           "sec_per_outer_fold": float((r["sec_M1"] + r["sec_M3"] + r["sec_swaps"]).mean())}
    for col in METRICS:
        x = r[col].values
        m, lo, hi = P.nadeau_bengio(x, ntr, nte)
        sd = float(np.std(x, ddof=1))
        out[f"{col}_mean"], out[f"{col}_lo"], out[f"{col}_hi"] = float(m), float(lo), float(hi)
        out[f"{col}_sd"] = sd
        out[f"{col}_d"] = float(m / sd) if sd > 0 else 0.0
        out[f"{col}_detect"] = bool(lo > 0)
    out["UnoC_M1_mean"] = float(r["UnoC_M1"].mean()); out["UnoC_M3_mean"] = float(r["UnoC_M3"].mean())
    out["IBS_M1_mean"] = float(r["IBS_M1"].mean()); out["IBS_M3_mean"] = float(r["IBS_M3"].mean())
    return out


def one(cell_idx, scen, hr, sim, df, emb, comps, cens, lam0, cfg, seed_base, ckdir, cfg_hash):
    path = os.path.join(ckdir, f"cell{cell_idx:02d}_{scen}_hr{hr:g}_sim{sim:02d}.json")
    if os.path.exists(path):
        return path
    rec = {"cell": cell_idx, "scenario": scen, "hr": hr, "sim": sim, "config_sha256": cfg_hash,
           "seed": [seed_base, cell_idx, sim]}
    t0 = time.time()
    try:
        rng = np.random.default_rng([seed_base, cell_idx, sim])
        t, d, e = SIM.simulate(scen, hr, df, emb, comps, cens, lam0, cfg["e0"]["weibull_rho"], rng)
        rows = P.run_cv(df, e, t, d, cfg, models=("M1", "M3"), repeats=cfg["outer_repeats"],
                        seed=seed_base * 100 + cell_idx * 100 + sim)
        rec["summary"] = summarise(rows)
        rec["summary"]["event_frac"] = float(d.mean())
        rec["rows"] = rows
    except Exception as exc:                      # recorded, never hidden: reported as a failed dataset
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["sec_total"] = round(time.time() - t0, 1)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rec, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)
    return path


def setup(a):
    cfg = json.load(open(a.config))
    cfg_hash = sha256(a.config)
    df, emb = load_cohort(os.path.join(os.path.dirname(os.path.abspath(a.config)), cfg["cohort"]["manifest"]), a.trace)
    real_t, real_d = df["PFI.time"].values, df["PFI"].astype(int).values
    cens = SIM.CensoringSampler(real_t, real_d)              # real PFI used ONLY for the censoring law
    seed_base = 6000 if a.smoke else cfg["e0"]["final_seed_base"]
    lam0 = calibrate_lam0(df, cens, cfg["e0"]["weibull_rho"], float(real_d.mean()), seed=seed_base)
    sim_df = df[["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]].reset_index(drop=True)
    comps = SIM.components(sim_df, emb, seed=seed_base)
    # B / B' diagnostics: share of each signal inside the top-k cohort PCs (no outcomes involved)
    Z = (emb - emb.mean(0)) / np.where(emb.std(0) > 0, emb.std(0), 1)
    U = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[0]
    r2 = {}
    for key in ["B", "Bp"]:
        r2[key] = {}
        for k in [4, 8, 16, 32, 64]:
            Xk = np.column_stack([np.ones(len(Z)), U[:, :k]])
            res = comps[key] - Xk @ np.linalg.lstsq(Xk, comps[key], rcond=None)[0]
            r2[key][k] = float(1 - res.var() / comps[key].var())
    meta = {"n": len(df), "events_real": int(real_d.sum()), "target_event_frac": float(real_d.mean()),
            "lam0": lam0, "rho": cfg["e0"]["weibull_rho"], "seed_base": seed_base, "config_sha256": cfg_hash,
            "config_version": cfg["version"], "corr_zB_projection": comps["corr_zB_proj"],
            "corr_zBp_rawPC": comps["corr_zBp_rawPC"], "R2_signal_on_topk_cohort_PCs": r2,
            "corr_B_Bp": float(np.corrcoef(comps["B"], comps["Bp"])[0, 1])}
    return cfg, cfg_hash, sim_df, emb, comps, cens, lam0, seed_base, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg, cfg_hash, sim_df, emb, comps, cens, lam0, seed_base, meta = setup(a)
    out = os.path.join(a.out, "smoke") if a.smoke else a.out
    ckdir = os.path.join(out, "e0_checkpoints")
    os.makedirs(ckdir, exist_ok=True)
    mpath = os.path.join(out, "e0_meta.json")
    if os.path.exists(mpath):
        old = json.load(open(mpath))
        if old["config_sha256"] != cfg_hash:
            sys.exit(f"refusing to resume: checkpoints in {out} were made with config {old['config_sha256']}")
    json.dump(meta, open(mpath, "w"), indent=1)
    cells = cfg["e0"]["cells"]
    if a.smoke:
        jobs = [(5, "Bp", 3.0, 0), (0, "A", 1.0, 0)]
    else:
        n = cfg["e0"]["sims_per_cell"]
        jobs = [(ci, s, float(h), k) for k in range(n) for ci, (s, h) in enumerate(cells)]   # sim-major order
    todo = [j for j in jobs if not os.path.exists(
        os.path.join(ckdir, f"cell{j[0]:02d}_{j[1]}_hr{j[2]:g}_sim{j[3]:02d}.json"))]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    Parallel(n_jobs=a.jobs, verbose=5, batch_size=1)(
        delayed(one)(ci, s, h, k, sim_df, emb, comps, cens, lam0, cfg, seed_base, ckdir, cfg_hash)
        for ci, s, h, k in todo)
    print(f"wall {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
