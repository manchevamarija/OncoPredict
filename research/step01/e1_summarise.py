#!/usr/bin/env python3
"""Summarise E1 checkpoints: per-model IBS and Uno C, paired differences with the approximate Nadeau-Bengio
95% interval (protocol rule, unchanged), effect sizes, chosen hyperparameters, image-off share, test-fold
events, IPCW support, convergence and failure/leak audit.
Usage: python e1_summarise.py --e1 step1_outputs/e1"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ["M0", "M1", "M2", "M3"]


def nb(x, n_train, n_test, alpha=0.05):
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + n_test / n_train) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - q * se, m + q * se


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e1", required=True); a = ap.parse_args()
    recs = {m: json.load(open(os.path.join(a.e1, "e1_checkpoints", f"{m}.json"))) for m in MODELS}
    failures = {m: r["error"] for m, r in recs.items() if "error" in r}
    audit = {m: r["audit"] for m, r in recs.items()}
    fr = {m: pd.DataFrame(r["rows"]).set_index(["repeat", "fold"]) for m, r in recs.items() if "rows" in r}
    base = fr["M1"]
    ntr, nte = base["n_train"].mean(), base["n_test"].mean()
    per_fold = pd.DataFrame(index=base.index)
    for c in ["n_train", "n_test", "events_train", "events_test", "G_tau", "G_min_needed", "cens_risk_at_tau"]:
        per_fold[c] = base[c]
    for m, f in fr.items():
        assert (f["events_test"] == base["events_test"]).all() and (f["G_tau"] == base["G_tau"]).all()
        for c in ["IBS", "UnoC", "params", "converged", "sec", "inner_nonconverged"]:
            col = f"{c}_{m}"
            if col in f:
                per_fold[col] = f[col]
        if "img_off_M3" in f:
            per_fold["img_off_M3"] = f["img_off_M3"]
    per_fold = per_fold.reset_index()
    per_fold.to_csv(os.path.join(a.e1, "e1_per_fold.csv"), index=False)

    model_rows = []
    for m in fr:
        row = {"model": m}
        for met in ["IBS", "UnoC"]:
            x = per_fold[f"{met}_{m}"].values
            mu, lo, hi = nb(x, ntr, nte)
            row.update({f"{met}_mean": mu, f"{met}_sd": x.std(ddof=1), f"{met}_nb_lo": lo, f"{met}_nb_hi": hi,
                        f"{met}_min": x.min(), f"{met}_max": x.max()})
        row["outer_fits_converged"] = int(per_fold[f"converged_{m}"].sum())
        row["inner_nonconverged"] = int(per_fold.get(f"inner_nonconverged_{m}", pd.Series([0])).sum())
        row["sec_total"] = recs[m]["sec_total"]
        model_rows.append(row)
    models = pd.DataFrame(model_rows)
    models.to_csv(os.path.join(a.e1, "e1_models.csv"), index=False)

    comps = [("dIBS_M1_minus_M3", "IBS_M1", "IBS_M3", "primary H1: >0 means M3 better"),
             ("dIBS_M0_minus_M1", "IBS_M0", "IBS_M1", "descriptive: TSS added to clinical"),
             ("dIBS_M0_minus_M3", "IBS_M0", "IBS_M3", "descriptive: TSS + TITAN added to clinical"),
             ("dIBS_M2_minus_M3", "IBS_M2", "IBS_M3", "descriptive: clinical + TSS added to TITAN"),
             ("dUnoC_M3_minus_M1", "UnoC_M3", "UnoC_M1", "secondary: >0 means M3 better"),
             ("dUnoC_M1_minus_M0", "UnoC_M1", "UnoC_M0", "descriptive")]
    crow = []
    for name, a_, b_, note in comps:
        x = per_fold[a_].values - per_fold[b_].values
        mu, lo, hi = nb(x, ntr, nte)
        ref = per_fold[a_].mean() if name.startswith("dIBS") else np.nan
        crow.append({"comparison": name, "note": note, "mean": mu, "nb_lo": lo, "nb_hi": hi, "sd": x.std(ddof=1),
                     "d_mean_over_sd": mu / x.std(ddof=1) if x.std(ddof=1) > 0 else np.nan,
                     "relative_pct_of_reference_IBS": 100 * mu / ref if name.startswith("dIBS") else np.nan,
                     "folds_favouring": int((x > 0).sum()), "folds_exact_zero": int((x == 0).sum()),
                     "folds": len(x), "nb_interval_excludes_0": bool(lo > 0 or hi < 0)})
    comparisons = pd.DataFrame(crow)
    comparisons.to_csv(os.path.join(a.e1, "e1_comparisons.csv"), index=False)

    params = {m: per_fold[f"params_{m}"].value_counts().to_dict() for m in fr}
    diag = {"failures": failures, "leak_audit": audit,
            "img_off_share_M3": float(per_fold["img_off_M3"].mean()), "img_off_folds_M3": int(per_fold["img_off_M3"].sum()),
            "events_test": {"min": int(per_fold.events_test.min()), "mean": float(per_fold.events_test.mean()),
                            "max": int(per_fold.events_test.max())},
            "ipcw_support": {"G_tau_min": float(per_fold.G_tau.min()), "G_tau_median": float(per_fold.G_tau.median()),
                             "G_tau_max": float(per_fold.G_tau.max()), "G_min_needed_min": float(per_fold.G_min_needed.min()),
                             "cens_risk_at_tau_min": int(per_fold.cens_risk_at_tau.min())},
            "chosen_params": params,
            "M3_equals_M1_when_off": bool((per_fold.loc[per_fold.img_off_M3 == True, "IBS_M3"] ==        # noqa: E712
                                           per_fold.loc[per_fold.img_off_M3 == True, "IBS_M1"]).all()) if per_fold.img_off_M3.any() else None}
    json.dump(diag, open(os.path.join(a.e1, "e1_diagnostics.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(models.round(4).to_string(index=False)); print(comparisons.round(4).to_string(index=False))
    print(json.dumps(diag, indent=1, default=str))


if __name__ == "__main__":
    main()
