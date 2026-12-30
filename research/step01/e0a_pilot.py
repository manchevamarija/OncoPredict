#!/usr/bin/env python3
"""
E0a pilot: semi-synthetic outcomes only (no real PFI outcome is modelled). Purpose: check the code end to
end, measure run time, and estimate the resources for the full E0. Pilot results are NOT used to change
the scenarios, expectations or thresholds.

Usage: python e0a_pilot.py --config config_step1.json --trace <TCGA-KIRC titan parquet> --out step1_outputs
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import pipeline as P          # noqa: E402
from oncopredict import simulate as SIM        # noqa: E402
from oncopredict.cohort import load_cohort     # noqa: E402

PILOT = {"outer_repeats": 2, "inner_folds": 3, "swap_B": 10, "mcmc_burn": 2000, "mcmc_thin": 200,
         "grid": {"k": [8, 32], "lam_img": [0.1, 1.0, 10.0, 100.0], "lam_tss": [0.1, 1.0, 10.0]}}
PILOT_CELLS = [("A", 1.0), ("B", 1.5), ("C", 1.5), ("D", 1.5), ("E", 1.5), ("F", 1.5)]
PILOT_SEED_BASE = 5000          # pilot seeds; the final E0 uses config e0.final_seed_base (9000+)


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


def summarise(rows, cfg):
    r = pd.DataFrame(rows)
    ntr, nte = r["n_train"].mean(), r["n_test"].mean()
    out = {"folds": len(r), "event_frac_test": float(r["events_test"].sum() / r["n_test"].sum()),
           "S_n_mean": float(r["S_n"].mean()), "S_events_le_tau_mean": float(r["S_events_le_tau"].mean()),
           "nonconverged": int((~r["converged_M1"]).sum() + (~r["converged_M3"]).sum()),
           "C4_distinct_min": int(r["C4_distinct"].min()),
           "sec_per_outer_fold": float((r["sec_M1"] + r["sec_M3"] + r["sec_swaps"]).mean()),
           "sec_M3_per_outer_fold": float(r["sec_M3"].mean()), "sec_swaps_per_outer_fold": float(r["sec_swaps"].mean())}
    for col in ["dIBS_M1_minus_M3", "dC_C1", "dC_C2", "dC_C3", "dC_C4"]:
        m, lo, hi = P.nadeau_bengio(r[col].values, ntr, nte)
        out[f"{col}_mean"], out[f"{col}_lo"], out[f"{col}_hi"] = float(m), float(lo), float(hi)
        out[f"{col}_detect"] = bool(lo > 0)
    return out


def one(cell_idx, scen, hr, sim, df, emb, comps, cens, lam0, cfg, seed_base):
    rng = np.random.default_rng([seed_base, cell_idx, sim])
    t, d, e = SIM.simulate(scen, hr, df, emb, comps, cens, lam0, cfg["e0"]["weibull_rho"], rng)
    t0 = time.time()
    rows = P.run_cv(df, e, t, d, cfg, models=("M1", "M3"), repeats=cfg["outer_repeats"],
                    seed=seed_base * 100 + cell_idx * 10 + sim)
    res = summarise(rows, cfg)
    res.update({"scenario": scen, "hr": hr, "sim": sim, "event_frac": float(d.mean()),
                "sec_total": round(time.time() - t0, 1)})
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sims", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    base = json.load(open(a.config))
    cfg = dict(base, **PILOT)
    os.makedirs(a.out, exist_ok=True)
    df, emb = load_cohort(os.path.join(os.path.dirname(a.config), base["cohort"]["manifest"]), a.trace)
    real_t, real_d = df["PFI.time"].values, df["PFI"].astype(int).values
    cens = SIM.CensoringSampler(real_t, real_d)              # real PFI used ONLY for the censoring law
    target = float(real_d.mean())
    lam0 = calibrate_lam0(df, cens, cfg["e0"]["weibull_rho"], target, seed=PILOT_SEED_BASE)
    comps = SIM.components(df.reset_index(drop=True), emb, seed=PILOT_SEED_BASE)
    sim_df = df[["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]].reset_index(drop=True)
    meta = {"n": len(df), "target_event_frac": target, "lam0": lam0, "rho": cfg["e0"]["weibull_rho"],
            "corr_zB_projection": comps["corr_zB_proj"], "pilot_settings": PILOT, "cells": PILOT_CELLS,
            "sims_per_cell": a.sims, "seed_base": PILOT_SEED_BASE}
    t0 = time.time()
    jobs = [(i, s, h, k) for i, (s, h) in enumerate(PILOT_CELLS) for k in range(a.sims)]
    out = Parallel(n_jobs=a.jobs, verbose=0)(
        delayed(one)(i, s, h, k, sim_df, emb, comps, cens, lam0, cfg, PILOT_SEED_BASE) for i, s, h, k in jobs)
    meta["wall_seconds"] = round(time.time() - t0, 1)
    summ = pd.DataFrame([o[0] for o in out])
    folds = pd.concat([pd.DataFrame(o[1]).assign(scenario=o[0]["scenario"], sim=o[0]["sim"]) for o in out])
    summ.to_csv(f"{a.out}/e0a_per_dataset.csv", index=False)
    folds.to_csv(f"{a.out}/e0a_per_fold.csv", index=False)
    json.dump(meta, open(f"{a.out}/e0a_meta.json", "w"), indent=1)
    return summ, meta


if __name__ == "__main__":
    s, m = main()
    print(json.dumps(m, indent=1)); print(s.to_string())
