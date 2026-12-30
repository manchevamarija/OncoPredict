#!/usr/bin/env python3
"""
Summarise E5 (site-held-out).
- Per outer fold (= TSS group): n, events, centres, IBS and Uno C of M0 and M0 + TITAN, dIBS, chosen parameters.
- Point estimate: mean over the 3 outer folds (protocol B7).
- Uncertainty: the protocol's bootstrap of fixed out-of-fold predictions (B7): patients resampled with
  replacement within each held-out fold, each fold scored with its own training-site censoring KM, mean over
  folds; B = 2000, seed 2026, percentile 95% interval. Labelled too narrow: it ignores training variability and
  treats patients, not sites, as the sampling unit. Nadeau-Bengio is not used: it assumes a random train/test
  resampling and would rest on J = 3 grouped folds.
- Per centre (descriptive): IBS of both models on that centre's patients (its fold's model and censoring KM);
  Uno C where it can be computed.
Usage: python e5_summarise.py --config config_step1.json --trace <parquet> --e5 step1_outputs/e5
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict.cohort import load_cohort             # noqa: E402
from oncopredict.metrics import KMCensoring, ibs, uno_c   # noqa: E402

B, SEED = 2000, 2026


def safe_uno(risk, t, d, tau, G):
    try:
        v = uno_c(risk, t, d, tau, G)
        return float(v) if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    for k in ["config", "trace", "e5"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    cfg = json.load(open(a.config)); tau = cfg["tau"]; grid = np.asarray(cfg["time_grid"], float)
    df, _ = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    fa = pd.read_csv(os.path.join(a.e5, "e5_fold_assignments.csv"), dtype={"tss": str})
    assert list(fa.patient) == list(df.index)
    fold = fa["fold"].to_numpy()
    recs = [json.load(open(os.path.join(a.e5, "checkpoints", f"fold{f}.json"))) for f in range(3)]
    errors = [r.get("error") for r in recs]
    rows, centres, folds = [], [], []
    for r in recs:
        f = r["fold"]; tr = fold != f
        G = KMCensoring(t[tr], d[tr])
        o = r["oof"]; tt = np.asarray(o["t"]); dd = np.asarray(o["d"], int); tss = np.asarray(o["tss"])
        S = {m: np.asarray(o[f"surv_{m}"]) for m in ["M0", "M0I"]}; R = {m: np.asarray(o[f"risk_{m}"]) for m in ["M0", "M0I"]}
        # reconstruction of the stored fold metrics from the saved OOF predictions
        rec_ok = all(ibs(S[m], tt, dd, grid, G) == r[f"IBS_{m}"] for m in S)
        rows.append({"fold": f, "n_centres": len(r["tss_test"]), "centres": " ".join(r["tss_test"]), "n_test": r["n_test"],
                     "events_test": r["events_test"], "events_test_le_tau": int(((dd == 1) & (tt <= tau)).sum()),
                     "n_train": r["n_train"], "events_train": r["events_train"], "G_tau": r["G_tau"], "G_min_needed": r["G_min_needed"],
                     "IBS_M0": r["IBS_M0"], "IBS_M0I": r["IBS_M0I"], "dIBS_M0_minus_M0I": r["dIBS_M0_minus_M0I"],
                     "UnoC_M0": r["UnoC_M0"], "UnoC_M0I": r["UnoC_M0I"], "dUnoC_M0I_minus_M0": r["dUnoC_M0I_minus_M0"],
                     "params_M0I": r["params_M0I"], "img_off_M0I": r["img_off_M0I"], "converged": r["converged_M0"] and r["converged_M0I"],
                     "inner_nonconverged": r["inner_nonconverged_M0I"], "audit_fits": r["audit"]["fits"],
                     "audit_fits_with_test_rows": r["audit"]["fits_with_test_rows"], "reconstruction_exact": rec_ok, "sec": r["sec"]})
        for c in sorted(set(tss)):
            k = tss == c
            row = {"tss": c, "fold": f, "n": int(k.sum()), "events": int(dd[k].sum()), "events_le_tau": int(((dd[k] == 1) & (tt[k] <= tau)).sum())}
            for m in ["M0", "M0I"]:
                row[f"IBS_{m}"] = ibs(S[m][k], tt[k], dd[k], grid, G)
                row[f"UnoC_{m}"] = safe_uno(R[m][k], tt[k], dd[k], tau, G)
            row["dIBS_M0_minus_M0I"] = row["IBS_M0"] - row["IBS_M0I"]
            centres.append(row)
        folds.append((tt, dd, S, R, G))
    per_fold = pd.DataFrame(rows)
    per_centre = pd.DataFrame(centres).sort_values(["fold", "n"], ascending=[True, False])
    # point estimates: mean over the 3 folds
    point = {q: float(per_fold[q].mean()) for q in ["IBS_M0", "IBS_M0I", "dIBS_M0_minus_M0I", "UnoC_M0", "UnoC_M0I", "dUnoC_M0I_minus_M0"]}
    # protocol bootstrap of fixed OOF predictions (within-fold patient resampling)
    rng = np.random.default_rng(SEED)
    boot = {q: [] for q in point}
    for _ in range(B):
        vals = {q: [] for q in point}
        for tt, dd, S, R, G in folds:
            i = rng.integers(0, len(tt), len(tt))
            ib = {m: ibs(S[m][i], tt[i], dd[i], grid, G) for m in S}
            uc = {m: safe_uno(R[m][i], tt[i], dd[i], tau, G) for m in R}
            vals["IBS_M0"].append(ib["M0"]); vals["IBS_M0I"].append(ib["M0I"]); vals["dIBS_M0_minus_M0I"].append(ib["M0"] - ib["M0I"])
            vals["UnoC_M0"].append(uc["M0"]); vals["UnoC_M0I"].append(uc["M0I"]); vals["dUnoC_M0I_minus_M0"].append(uc["M0I"] - uc["M0"])
        for q in point:
            boot[q].append(float(np.mean(vals[q])))
    summ = []
    for q, v in point.items():
        b = np.asarray(boot[q])
        summ.append({"quantity": q, "mean_over_folds": v, "boot_lo": float(np.nanpercentile(b, 2.5)), "boot_hi": float(np.nanpercentile(b, 97.5)),
                     "boot_share_gt0": float(np.mean(b > 0)) if q.startswith("d") else np.nan,
                     "fold_values": " ".join(f"{x:.5f}" for x in per_fold[q]), "folds_gt0": int((per_fold[q] > 0).sum()) if q.startswith("d") else np.nan})
    summ = pd.DataFrame(summ)
    per_fold.to_csv(os.path.join(a.e5, "e5_per_fold.csv"), index=False)
    per_centre.to_csv(os.path.join(a.e5, "e5_per_centre.csv"), index=False)
    summ.to_csv(os.path.join(a.e5, "e5_summary.csv"), index=False)
    pd.DataFrame(boot).to_csv(os.path.join(a.e5, "e5_bootstrap_draws.csv"), index=False)
    json.dump({"errors": errors, "B": B, "seed": SEED, "bootstrap": "within-fold patient resampling of fixed OOF predictions; too narrow (protocol B7)"},
              open(os.path.join(a.e5, "e5_checks.json"), "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(per_fold.drop(columns=["centres"]).round(5).to_string(index=False))
    print(summ.round(5).to_string(index=False))
    print(per_centre.round(4).to_string(index=False))
    print("errors:", errors)


if __name__ == "__main__":
    main()
