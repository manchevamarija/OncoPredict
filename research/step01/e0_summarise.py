#!/usr/bin/env python3
"""Summarise E0 checkpoints: detection rates (Wilson 95% Monte Carlo intervals), mean effects with Monte Carlo
SE, standardised effects, image-off share, convergence, IPCW support and failures.
Usage: python e0_summarise.py --e0 step1_outputs/e0"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

METRICS = ["dIBS_M1_minus_M3", "dC_C1", "dC_C2", "dC_C3", "dC_C4"]
LABEL = {"A": "A", "B": "B", "Bp": "B′", "C": "C", "D": "D", "E": "E", "F": "F"}


def P_nb(x, n_train, n_test, alpha=0.05):
    from scipy import stats
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + n_test / n_train) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - q * se, m + q * se


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e0", required=True); a = ap.parse_args()
    meta = json.load(open(os.path.join(a.e0, "e0_meta.json")))
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.e0, "e0_checkpoints", "*.json")))]
    bad = [r for r in recs if r["config_sha256"] != meta["config_sha256"]]
    assert not bad, f"{len(bad)} checkpoints from another configuration"
    errors = [{"cell": r["cell"], "scenario": r["scenario"], "hr": r["hr"], "sim": r["sim"], "error": r["error"]}
              for r in recs if "error" in r]
    ok = [r for r in recs if "summary" in r]
    ds = pd.DataFrame([dict(cell=r["cell"], scenario=r["scenario"], hr=r["hr"], sim=r["sim"], sec_total=r["sec_total"],
                            **r["summary"]) for r in ok])
    folds = pd.concat([pd.DataFrame(r["rows"]).assign(cell=r["cell"], scenario=r["scenario"], hr=r["hr"], sim=r["sim"])
                       for r in ok], ignore_index=True)
    rows = []
    for (cell, sc, hr), g in ds.groupby(["cell", "scenario", "hr"]):
        n = len(g)
        row = {"cell": cell, "scenario": LABEL[sc], "hr": hr, "n_sims": n,
               "img_off_share": g["img_off_share"].mean(), "nonconverged": int(g["nonconverged"].sum()),
               "inner_nonconverged": int(g["inner_nonconverged"].sum()), "G_tau_min": g["G_tau_min"].min(),
               "S_n_mean": g["S_n_mean"].mean(), "S_events_le_tau_mean": g["S_events_le_tau_mean"].mean(),
               "C4_distinct_min": int(g["C4_distinct_min"].min()), "event_frac": g["event_frac"].mean(),
               "UnoC_M1": g["UnoC_M1_mean"].mean(), "UnoC_M3": g["UnoC_M3_mean"].mean()}
        for m in METRICS:
            k = int(g[f"{m}_detect"].sum()); lo, hi = wilson(k, n)
            row[f"{m}_detected"] = k; row[f"{m}_rate"] = k / n
            row[f"{m}_wilson_lo"] = lo; row[f"{m}_wilson_hi"] = hi
            row[f"{m}_mean"] = g[f"{m}_mean"].mean()
            row[f"{m}_mcse"] = g[f"{m}_mean"].std(ddof=1) / np.sqrt(n)
            row[f"{m}_median_d"] = g[f"{m}_d"].median()
            row[f"{m}_neg_detect"] = int((g[f"{m}_hi"] < 0).sum())       # upper bound < 0 (reverse direction)
        rows.append(row)
    cells = pd.DataFrame(rows).sort_values("cell")
    # image-off identity check on fold level: when chosen, M3 == M1 exactly and every dC == 0
    off = folds[folds["img_off_M3"] == True]                                   # noqa: E712
    same_lam = off["params_M1"].str.extract(r"'lam_tss': ([0-9.]+)")[0].values == \
        off["params_M3"].str.extract(r"'lam_tss': ([0-9.]+)")[0].values
    ident = {"folds_img_off": int(len(off)),
             "off_folds_same_lam_tss_as_M1": int(same_lam.sum()),
             "off_same_lam_IBS_equal": int((off.loc[same_lam, "IBS_M3"] == off.loc[same_lam, "IBS_M1"]).sum()),
             "off_dC_all_exact_zero": int((off[[f"dC_C{i}" for i in range(1, 5)]].fillna(0) == 0).all(axis=1).sum()),
             "off_dC_max_abs": float(np.nanmax(np.abs(off[[f"dC_C{i}" for i in range(1, 5)]].values))) if len(off) else 0.0}
    # do the detection decisions change if dC on image-off folds is set to exactly 0? (averaging 50 identical
    # IBS values leaves rounding of order 1e-17)
    changed = 0
    for r in ok:
        fr = pd.DataFrame(r["rows"])
        for m in METRICS[1:]:
            x = fr[m].where(fr["img_off_M3"] != True, 0.0).values                   # noqa: E712
            changed += int((P_nb(x, fr["n_train"].mean(), fr["n_test"].mean())[1] > 0) != r["summary"][f"{m}_detect"])
    ident["detections_changed_if_off_folds_set_to_exact_zero"] = changed
    out = a.e0
    cells.to_csv(os.path.join(out, "e0_cells_summary.csv"), index=False)
    ds.to_csv(os.path.join(out, "e0_per_dataset.csv"), index=False)
    folds.drop(columns=[c for c in folds.columns if c.startswith("params_")]).to_csv(
        os.path.join(out, "e0_per_fold.csv"), index=False)
    folds[["cell", "sim", "repeat", "fold", "params_M1", "params_M3"]].to_csv(os.path.join(out, "e0_params.csv"), index=False)
    json.dump({"n_checkpoints": len(recs), "n_ok": len(ok), "errors": errors, "image_off_identity": ident,
               "sec_total_sum": float(ds["sec_total"].sum())}, open(os.path.join(out, "e0_checks.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    show = ["scenario", "hr", "n_sims"] + [f"{m}_detected" for m in METRICS]
    print(cells[show].to_string(index=False))
    print(json.dumps({"errors": len(errors), "image_off_identity": ident}, indent=1))


if __name__ == "__main__":
    main()
