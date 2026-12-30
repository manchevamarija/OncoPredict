#!/usr/bin/env python3
"""Summarise E7 partial (Cox-IPCW, 3-fold x 20). Same approximate Nadeau-Bengio rule as E1.
Usage: python e7_summarise.py --e7 step1_outputs/e7 --e1 step1_outputs/e1"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats


def nb(x, ntr, nte, alpha=0.05):
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + nte / ntr) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - q * se, m + q * se


def summ(x, ntr, nte, label, extra=None):
    x = np.asarray(x, float)
    m, lo, hi = nb(x, ntr, nte)
    sd = x.std(ddof=1)
    out = {"quantity": label, "J_folds": len(x), "mean": m, "nb_lo": lo, "nb_hi": hi, "nb_width": hi - lo, "sd": sd,
           "d": m / sd if sd > 0 else np.nan, "folds_pos": int((x > 0).sum()), "folds_zero": int((x == 0).sum()),
           "interval_excludes_0": bool(lo > 0 or hi < 0)}
    out.update(extra or {})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e7", required=True); ap.add_argument("--e1", required=True)
    a = ap.parse_args()
    res = {}
    # ---------------- Cox-IPCW
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.e7, "cox_checkpoints", "r*_f*.json")))]
    cx = pd.DataFrame([r for r in recs if "error" not in r]).sort_values(["repeat", "fold"])
    cx.drop(columns=[c for c in cx.columns if c == "traceback"]).to_csv(os.path.join(a.e7, "e7_cox_per_fold.csv"), index=False)
    ntr, nte = cx.n_train.mean(), cx.n_test.mean()
    rows = [summ(cx.IBS_KM_M1, ntr, nte, "IBS M1 (KM-IPCW)"), summ(cx.IBS_KM_M3, ntr, nte, "IBS M3 (KM-IPCW)"),
            summ(cx.IBS_COX_M1, ntr, nte, "IBS M1 (Cox-IPCW)"), summ(cx.IBS_COX_M3, ntr, nte, "IBS M3 (Cox-IPCW)"),
            summ(cx.dIBS_KM, ntr, nte, "dIBS M1-M3 (KM-IPCW, = E1)"), summ(cx.dIBS_COX, ntr, nte, "dIBS M1-M3 (Cox-IPCW)"),
            summ(cx.dIBS_COX - cx.dIBS_KM, ntr, nte, "dIBS(Cox) - dIBS(KM)")]
    cox_tab = pd.DataFrame(rows); cox_tab.to_csv(os.path.join(a.e7, "e7_cox_summary.csv"), index=False)
    coefs = {c: {"mean": float(cx[c].mean()), "min": float(cx[c].min()), "max": float(cx[c].max()),
                 "HR_mean": float(np.exp(cx[c]).mean())}
             for c in ["cens_coef_year_per_sd", "cens_coef_stageII", "cens_coef_stageIII", "cens_coef_stageIV"]}
    res["cox"] = {"folds": len(recs), "errors": [(r["repeat"], r["fold"], r["error"]) for r in recs if "error" in r],
                  "reconstruction_exact_M1": int(cx.reconstruction_exact_M1.sum()), "reconstruction_exact_M3": int(cx.reconstruction_exact_M3.sum()),
                  "censoring_model_converged": int(cx.cens_converged.sum()), "year_sd_train_mean": float(cx.year_sd_train.mean()),
                  "censoring_coefficients": coefs,
                  "weights": {"G_tau_cox_min": float(cx.cox_G_tau_min.min()), "G_tau_cox_median_of_medians": float(cx.cox_G_tau_median.median()),
                              "G_tau_cox_max": float(cx.cox_G_tau_max.max()), "G_tau_km_min": float(cx.km_G_tau.min()),
                              "w_median_median": float(cx.cox_w_median.median()), "w_p99_max": float(cx.cox_w_p99.max()),
                              "w_max": float(cx.cox_w_max.max()), "w_gt_5_total": int(cx.cox_w_gt_5.sum()),
                              "w_gt_10_total": int(cx.cox_w_gt_10.sum()), "n_weights_total": int(cx.cox_n_weights.sum())},
                  "spearman_dIBS_cox_vs_km": float(stats.spearmanr(cx.dIBS_COX, cx.dIBS_KM)[0])}
    # ---------------- 3-fold x 20
    rr = {}
    for m in ["M0", "M1", "M2", "M3"]:
        rec = json.load(open(os.path.join(a.e7, "rep20_checkpoints", f"{m}.json")))
        res.setdefault("rep20_audit", {})[m] = rec.get("audit"); res.setdefault("rep20_errors", {})[m] = rec.get("error")
        rr[m] = pd.DataFrame(rec["rows"]).set_index(["repeat", "fold"])
    pf = pd.DataFrame(index=rr["M1"].index)
    for m, f in rr.items():
        for c in ["IBS", "UnoC", "params", "converged", "inner_nonconverged"]:
            if f"{c}_{m}" in f:
                pf[f"{c}_{m}"] = f[f"{c}_{m}"]
    for c in ["n_train", "n_test", "events_test", "G_tau", "G_min_needed"]:
        pf[c] = rr["M1"][c]
    pf["img_off_M3"] = rr["M3"]["img_off_M3"]
    pf = pf.reset_index(); pf.to_csv(os.path.join(a.e7, "e7_rep20_per_fold.csv"), index=False)
    e1 = {m: pd.DataFrame(json.load(open(os.path.join(a.e1, "e1_checkpoints", f"{m}.json")))["rows"]) for m in ["M0", "M1", "M2", "M3"]}
    same = {m: bool(np.array_equal(pf.query("repeat < 5")[f"IBS_{m}"].values, e1[m][f"IBS_{m}"].values) and
                    np.array_equal(pf.query("repeat < 5")[f"UnoC_{m}"].values, e1[m][f"UnoC_{m}"].values)) for m in e1}
    ntr, nte = pf.n_train.mean(), pf.n_test.mean()
    sets = {"E1 (repeats 0-4)": pf.query("repeat < 5"), "new repeats 5-19": pf.query("repeat >= 5"), "all 20 repeats": pf}
    rows = []
    for name, g in sets.items():
        for m in ["M0", "M1", "M2", "M3"]:
            rows.append(summ(g[f"IBS_{m}"], ntr, nte, f"IBS {m}", {"set": name}))
            rows.append(summ(g[f"UnoC_{m}"], ntr, nte, f"UnoC {m}", {"set": name}))
        rows.append(summ(g.IBS_M1 - g.IBS_M3, ntr, nte, "dIBS M1-M3 (primary H1)", {"set": name,
                         "relative_pct": 100 * (g.IBS_M1 - g.IBS_M3).mean() / g.IBS_M1.mean()}))
        rows.append(summ(g.UnoC_M3 - g.UnoC_M1, ntr, nte, "dUnoC M3-M1 (secondary)", {"set": name}))
        rows.append(summ(g.IBS_M0 - g.IBS_M1, ntr, nte, "dIBS M0-M1 (TSS, descriptive)", {"set": name}))
        rows.append(summ(g.IBS_M2 - g.IBS_M3, ntr, nte, "dIBS M2-M3 (descriptive)", {"set": name}))
    rep = pd.DataFrame(rows); rep.to_csv(os.path.join(a.e7, "e7_rep20_summary.csv"), index=False)
    res["rep20"] = {"first5_identical_to_E1": same, "img_off_folds_M3": int(pf.img_off_M3.sum()), "folds": len(pf),
                    "converged_all": {m: int(pf[f"converged_{m}"].sum()) for m in rr},
                    "inner_nonconverged": {m: int(pf.get(f"inner_nonconverged_{m}", pd.Series([0])).sum()) for m in rr},
                    "events_test": [int(pf.events_test.min()), int(pf.events_test.max())],
                    "G_tau": [float(pf.G_tau.min()), float(pf.G_tau.max())],
                    "params_M3": pf.params_M3.value_counts().to_dict(), "params_M1": pf.params_M1.value_counts().to_dict(),
                    "params_M2": pf.params_M2.value_counts().to_dict()}
    json.dump(res, open(os.path.join(a.e7, "e7_diagnostics.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(cox_tab.round(5).to_string(index=False))
    print(cx[["repeat", "fold", "IBS_KM_M1", "IBS_KM_M3", "IBS_COX_M1", "IBS_COX_M3", "dIBS_KM", "dIBS_COX",
              "cens_coef_year_per_sd", "cens_coef_stageIV", "cox_G_tau_min", "cox_w_max"]].round(5).to_string(index=False))
    print(rep[rep.quantity.str.startswith("d")].round(5).to_string(index=False))
    print(rep[~rep.quantity.str.startswith("d")].query("set == 'all 20 repeats'").round(4).to_string(index=False))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
