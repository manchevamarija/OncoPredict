#!/usr/bin/env python3
"""Summarise the corrected E0 (exact C3/C4 sampling) and compare with the original E0 (MCMC).
Usage: python e0_corrected_summarise.py --e0 step1_outputs/e0 --corr step1_outputs/e0_corrected"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

M_C = ["dC_C1", "dC_C2", "dC_C3", "dC_C4"]
LABEL = {"A": "A", "B": "B", "Bp": "B′", "C": "C", "D": "D", "E": "E", "F": "F"}


def nb(x, ntr, nte, alpha=0.05):
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + nte / ntr) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - q * se, m + q * se


def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e0", required=True); ap.add_argument("--corr", required=True)
    a = ap.parse_args()
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.corr, "checkpoints", "*.json")))]
    errors = [(r["cell"], r["sim"], r["error"]) for r in recs if "error" in r]
    flags = [(r["cell"], r["sim"], fl) for r in recs for fl in r["flags"]]
    old = pd.read_csv(os.path.join(a.e0, "e0_per_dataset.csv"))
    ds_rows, fold_rows = [], []
    for r in recs:
        if "error" in r:
            continue
        fr = pd.DataFrame(r["rows"])
        fr["cell"], fr["scenario"], fr["hr"], fr["sim"] = r["cell"], r["scenario"], r["hr"], r["sim"]
        fold_rows.append(fr)
        ntr, nte = fr["n_train"].mean(), fr["n_test"].mean()
        row = {"cell": r["cell"], "scenario": r["scenario"], "hr": r["hr"], "sim": r["sim"],
               "reconstruction_exact_folds": int(fr["reconstruction_exact"].sum()), "folds": len(fr),
               "C3_distinct_min": int(fr["C3_distinct"].min()), "C4_distinct_min": int(fr["C4_distinct"].min()),
               "C3_valid": bool(fr["C3_valid"].all()), "C4_valid": bool(fr["C4_valid"].all()),
               "C3_log10_admissible_min": float(fr["C3_log10_admissible"].min()),
               "C4_log10_admissible_min": float(fr["C4_log10_admissible"].min()),
               "img_off_folds": int(fr["img_off_M3"].sum())}
        for m in M_C:
            mu, lo, hi = nb(fr[m].values, ntr, nte)
            sd = fr[m].std(ddof=1)
            row.update({f"{m}_mean": mu, f"{m}_lo": lo, f"{m}_hi": hi, f"{m}_d": mu / sd if sd > 0 else 0.0,
                        f"{m}_detect": bool(lo > 0), f"{m}_neg_detect": bool(hi < 0)})
        ds_rows.append(row)
    ds = pd.DataFrame(ds_rows).merge(
        old[["cell", "sim", "dIBS_M1_minus_M3_detect", "dIBS_M1_minus_M3_mean"] + [f"{m}_detect" for m in M_C] +
            [f"{m}_mean" for m in M_C]].rename(columns={f"{m}_{s}": f"old_{m}_{s}" for m in M_C for s in ["detect", "mean"]}),
        on=["cell", "sim"], how="left")
    folds = pd.concat(fold_rows, ignore_index=True)
    rows = []
    for (cell, sc, hr), g in ds.groupby(["cell", "scenario", "hr"]):
        n = len(g)
        row = {"cell": cell, "scenario": LABEL[sc], "hr": hr, "n_sims": n,
               "dIBS_detected": int(g["dIBS_M1_minus_M3_detect"].sum())}
        row["dIBS_wilson_lo"], row["dIBS_wilson_hi"] = wilson(row["dIBS_detected"], n)
        for m in M_C:
            k = int(g[f"{m}_detect"].sum()); ko = int(g[f"old_{m}_detect"].sum())
            lo, hi = wilson(k, n); olo, ohi = wilson(ko, n)
            row.update({f"{m}_detected": k, f"{m}_wilson_lo": lo, f"{m}_wilson_hi": hi,
                        f"{m}_old_detected": ko, f"{m}_old_wilson_lo": olo, f"{m}_old_wilson_hi": ohi,
                        f"{m}_mean": g[f"{m}_mean"].mean(), f"{m}_mcse": g[f"{m}_mean"].std(ddof=1) / np.sqrt(n),
                        f"{m}_old_mean": g[f"old_{m}_mean"].mean(), f"{m}_median_d": g[f"{m}_d"].median(),
                        f"{m}_neg_detect": int(g[f"{m}_neg_detect"].sum()),
                        f"{m}_decisions_changed": int((g[f"{m}_detect"] != g[f"old_{m}_detect"]).sum())})
        rows.append(row)
    cells = pd.DataFrame(rows).sort_values("cell")
    # fold-level old vs new for C1/C2 (must be identical up to the v3.1 rounding) and C3/C4 (changed)
    fold_cmp = {m: {"max_abs_diff": float(np.nanmax(np.abs(folds[m] - folds[f"old_{m}"]))),
                    "mean_diff": float(np.nanmean(folds[m] - folds[f"old_{m}"])),
                    "corr": float(np.corrcoef(folds[m].fillna(0), folds[f"old_{m}"].fillna(0))[0, 1])} for m in M_C}
    checks = {"datasets": len(recs), "datasets_ok": len(ds_rows), "errors": errors, "reconstruction_flags": flags,
              "folds": int(len(folds)), "folds_reconstruction_exact": int(folds["reconstruction_exact"].sum()),
              "C3_all_valid": bool(folds["C3_valid"].all()), "C4_all_valid": bool(folds["C4_valid"].all()),
              "C3_distinct_min": int(folds["C3_distinct"].min()), "C4_distinct_min": int(folds["C4_distinct"].min()),
              "C4_folds_lt_50_distinct": int((folds["C4_distinct"] < 50).sum()),
              "C4_log10_admissible_min": float(folds["C4_log10_admissible"].min()),
              "C3_log10_admissible_min": float(folds["C3_log10_admissible"].min()),
              "C3_dp_states_max": int(folds["C3_dp_states"].max()), "C4_dp_states_max": int(folds["C4_dp_states"].max()),
              "img_off_folds_all_dC_exact_zero": bool((folds.loc[folds.img_off_M3, M_C].fillna(0) == 0).all().all()),
              "fold_level_old_vs_new": fold_cmp, "sec_total": float(sum(r["sec_total"] for r in recs))}
    cells.to_csv(os.path.join(a.corr, "e0_corrected_cells_summary.csv"), index=False)
    ds.to_csv(os.path.join(a.corr, "e0_corrected_per_dataset.csv"), index=False)
    folds.to_csv(os.path.join(a.corr, "e0_corrected_per_fold.csv"), index=False)
    json.dump(checks, open(os.path.join(a.corr, "e0_corrected_checks.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    show = ["scenario", "hr", "n_sims", "dIBS_detected"] + [c for m in M_C for c in (f"{m}_detected", f"{m}_old_detected")]
    print(cells[show].to_string(index=False))
    for m in ["dC_C3", "dC_C4"]:
        print(cells[["scenario", "hr", f"{m}_detected", f"{m}_wilson_lo", f"{m}_wilson_hi", f"{m}_mean", f"{m}_mcse",
                     f"{m}_old_mean", f"{m}_median_d", f"{m}_neg_detect", f"{m}_decisions_changed"]].round(4).to_string(index=False))
    print(json.dumps(checks, indent=1, default=str))


if __name__ == "__main__":
    main()
