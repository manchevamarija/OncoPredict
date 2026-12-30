#!/usr/bin/env python3
"""Summarise E2: per-control mean dC, approximate Nadeau-Bengio 95% interval (protocol rule, unchanged),
standardised effect, folds with dC > 0, distinct derangements, exact-sampling diagnostics, comparison with C0,
relation to E1, and placement next to the corrected E0 cells (descriptive).
Usage: python e2_summarise.py --e2 step1_outputs/e2 --e0c step1_outputs/e0_corrected"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

K = ["C1", "C2", "C3", "C4"]


def nb(x, ntr, nte, alpha=0.05):
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + nte / ntr) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - q * se, m + q * se


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e2", required=True); ap.add_argument("--e0c", required=True)
    a = ap.parse_args()
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.e2, "e2_checkpoints", "r*_f*.json")))]
    errors = [(r["repeat"], r["fold"], r["error"]) for r in recs if "error" in r]
    fr = pd.DataFrame([r for r in recs if "error" not in r]).sort_values(["repeat", "fold"]).reset_index(drop=True)
    keep = [c for c in fr.columns if c != "traceback"]
    fr[keep].to_csv(os.path.join(a.e2, "e2_per_fold.csv"), index=False)
    ntr, nte = fr["n_train"].mean(), fr["n_test"].mean()
    rows = []
    for k in K:
        x = fr[f"dC_{k}"].values
        m, lo, hi = nb(x, ntr, nte)
        sd = x.std(ddof=1)
        row = {"control": k, "mean_dC": m, "nb_lo": lo, "nb_hi": hi, "sd": sd, "d_mean_over_sd": m / sd if sd > 0 else 0.0,
               "folds_dC_pos": int((x > 0).sum()), "folds_dC_zero": int((x == 0).sum()), "folds": len(x),
               "nb_lower_gt_0": bool(lo > 0), "nb_upper_lt_0": bool(hi < 0),
               "mean_IBS_Ck": fr[f"IBS_{k}"].mean(), "mean_IBS_C0": fr["IBS_C0"].mean(),
               "mean_dC_pct_of_IBS_C0": 100 * m / fr["IBS_C0"].mean(),
               "distinct_min": int(fr[f"{k}_distinct"].min()), "distinct_median": float(fr[f"{k}_distinct"].median())}
        if k in ("C3", "C4"):
            row.update({"log10_admissible_min": fr[f"{k}_log10_admissible"].min(),
                        "log10_admissible_max": fr[f"{k}_log10_admissible"].max(),
                        "components_min": int(fr[f"{k}_components"].min()), "components_max": int(fr[f"{k}_components"].max()),
                        "dp_states_max": int(fr[f"{k}_dp_states"].max()), "all_valid": bool(fr[f"{k}_valid"].all())})
        rows.append(row)
    ctab = pd.DataFrame(rows)
    ctab.to_csv(os.path.join(a.e2, "e2_controls.csv"), index=False)
    rho, p = stats.spearmanr(fr["dC_C4"], fr["dIBS_M1_minus_M3_E1"])
    e0 = pd.read_csv(os.path.join(a.e0c, "e0_corrected_cells_summary.csv"))
    ref = e0[["scenario", "hr", "dC_C4_mean", "dC_C4_median_d", "dC_C4_detected", "n_sims"]].copy()
    diag = {"folds": len(recs), "errors": errors,
            "reconstruction_exact": int(fr["reconstruction_exact"].sum()),
            "folds_equal_E1_assignment": int(fr["fold_equal_E1_assignment"].sum()),
            "img_off_folds": fr.loc[fr.img_off_M3, ["repeat", "fold"]].values.tolist(),
            "img_off_all_dC_zero": bool((fr.loc[fr.img_off_M3, [f"dC_{k}" for k in K]] == 0).all().all()),
            "S": {"n_min": int(fr.S_n.min()), "n_median": float(fr.S_n.median()), "n_max": int(fr.S_n.max()),
                  "events_le_tau_min": int(fr.S_events_le_tau.min()), "events_le_tau_median": float(fr.S_events_le_tau.median()),
                  "events_le_tau_max": int(fr.S_events_le_tau.max())},
            "ipcw": {"G_tau_min": float(fr.G_tau.min()), "G_tau_median": float(fr.G_tau.median())},
            "relation_to_E1": {"spearman_dC4_vs_dIBS_M1_minus_M3": float(rho), "p": float(p),
                               "mean_dIBS_M1_minus_M3_E1": float(fr["dIBS_M1_minus_M3_E1"].mean())},
            "sec_total": float(fr["sec"].sum())}
    json.dump(diag, open(os.path.join(a.e2, "e2_diagnostics.json"), "w"), indent=1, default=str)
    ref.to_csv(os.path.join(a.e2, "e2_corrected_e0_reference_C4.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(ctab.round(6).to_string(index=False))
    print(fr[["repeat", "fold", "S_n", "S_events_le_tau", "img_off_M3", "IBS_C0", "dC_C1", "dC_C2", "dC_C3", "dC_C4",
              "C3_distinct", "C4_distinct", "C4_log10_admissible", "dIBS_M1_minus_M3_E1"]].round(5).to_string(index=False))
    print(json.dumps(diag, indent=1, default=str))
    print(ref.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
