#!/usr/bin/env python3
"""Summarise E7 final (approximate Nadeau-Bengio rule unchanged; reference rows from E1 and E7 x20 JSON checkpoints).
Usage: python e7f_summarise.py --e7f step1_outputs/e7_final --e1 step1_outputs/e1 --e2 step1_outputs/e2 --e7 step1_outputs/e7"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import e7_sensitivity as S7           # noqa: E402


def nb(x, ntr, nte, alpha=0.05):
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + nte / ntr) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - q * se, m + q * se


def summ(x, ntr, nte):
    x = np.asarray(x, float); m, lo, hi = nb(x, ntr, nte); sd = x.std(ddof=1)
    return {"mean": m, "nb_lo": lo, "nb_hi": hi, "d": m / sd if sd > 0 else np.nan, "folds_pos": int((x > 0).sum()), "folds": len(x)}


def block(g, label, part, sw=None):
    ntr, nte = g["n_train"].mean(), g["n_test"].mean()
    out = []
    for q, x in [("IBS_M1", g["IBS_M1"]), ("IBS_M3", g["IBS_M3"]), ("dIBS_M1_minus_M3", g["IBS_M1"] - g["IBS_M3"]),
                 ("UnoC_M1", g["UnoC_M1"]), ("UnoC_M3", g["UnoC_M3"]), ("dUnoC_M3_minus_M1", g["UnoC_M3"] - g["UnoC_M1"])]:
        out.append({"analysis": label, "part": part, "quantity": q, **summ(x, ntr, nte)})
    if sw is not None:
        out.append({"analysis": label, "part": part, "quantity": "dC4", **summ(sw["dC_C4"], ntr, nte)})
    return out


def rows_of(path):
    return pd.DataFrame(json.load(open(path))["rows"]).set_index(["repeat", "fold"]).sort_index()


def main():
    ap = argparse.ArgumentParser()
    for k in ["e7f", "e1", "e2", "e7"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    audit = json.load(open(os.path.join(a.e7f, "e7f_feasibility_audit.json")))
    table, diag = [], {}
    # references: primary E1 (x5, with E2 C4) and E7 x20
    e1 = rows_of(os.path.join(a.e1, "e1_checkpoints", "M1.json"))[["IBS_M1", "UnoC_M1", "n_train", "n_test"]].join(
        rows_of(os.path.join(a.e1, "e1_checkpoints", "M3.json"))[["IBS_M3", "UnoC_M3"]])
    e2 = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(a.e2, "e2_checkpoints", "*.json"))]).set_index(["repeat", "fold"]).sort_index()
    table += block(e1, "primary (E1/E2)", "primary", e2)
    e7 = rows_of(os.path.join(a.e7, "rep20_checkpoints", "M1.json"))[["IBS_M1", "UnoC_M1", "n_train", "n_test"]].join(
        rows_of(os.path.join(a.e7, "rep20_checkpoints", "M3.json"))[["IBS_M3", "UnoC_M3"]])
    table += block(e7, "primary (E7 x20)", "rep20")
    for name, key, outcome, L, tau in S7.ANALYSES:
        diag[name] = {"cohort": key, "outcome": outcome, "landmark_L": L, "tau": tau,
                      "audit": {k: audit[name][k] for k in ["n", "events", "events_le_tau", "outer_G_min", "inner_G_min", "feasible", "matches_step0_counts"]}}
        for part in ["primary", "rep20"]:
            rec = json.load(open(os.path.join(a.e7f, f"{part}_checkpoints", f"{name}.json")))
            if "rows" not in rec:
                diag[name][part] = {"infeasible": rec.get("infeasible"), "error": rec.get("error")}
                continue
            g = pd.DataFrame(rec["rows"]).set_index(["repeat", "fold"]).sort_index()
            sw = pd.DataFrame(rec["swaps"]).set_index(["repeat", "fold"]).sort_index() if part == "primary" else None
            table += block(g, name, part, sw)
            d = {"error": rec.get("error"), "audit": rec["audit"], "sec": rec["sec_total"],
                 "img_off_M3": int(g["img_off_M3"].sum()), "lam_img": g["params_M3"].map(lambda s: eval(s).get("lam_img", "off")).astype(str).value_counts().to_dict(),
                 "converged": int(g["converged_M1"].sum() + g["converged_M3"].sum()), "fits_total": 2 * len(g),
                 "inner_nonconverged": int(g["inner_nonconverged_M1"].sum() + g["inner_nonconverged_M3"].sum()),
                 "G_min_needed_min": float(g["G_min_needed"].min()), "n_train_mean": float(g["n_train"].mean()), "n_test_mean": float(g["n_test"].mean())}
            if sw is not None:
                d.update({"swap_errors": int(sw["error"].notna().sum()) if "error" in sw else 0,
                          "reconstruction_exact": int(sw["reconstruction_exact"].sum()), "C4_valid": bool(sw["C4_valid"].all()),
                          "S_n": [int(sw["S_n"].min()), int(sw["S_n"].median()), int(sw["S_n"].max())],
                          "S_events_le_tau": [int(sw["S_events_le_tau"].min()), int(sw["S_events_le_tau"].median()), int(sw["S_events_le_tau"].max())],
                          "C4_distinct_min": int(sw["C4_distinct"].min())})
                sw.reset_index().to_csv(os.path.join(a.e7f, f"e7f_primary_swaps_{name}.csv"), index=False)
            diag[name][part] = d
            g.reset_index().to_csv(os.path.join(a.e7f, f"e7f_{part}_per_fold_{name}.csv"), index=False)
    tab = pd.DataFrame(table)
    tab.to_csv(os.path.join(a.e7f, "e7f_summary.csv"), index=False)
    json.dump(diag, open(os.path.join(a.e7f, "e7f_diagnostics.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    piv = tab[tab.quantity.isin(["dIBS_M1_minus_M3", "dUnoC_M3_minus_M1", "dC4", "IBS_M1", "IBS_M3"])]
    print(piv.round(5).to_string(index=False))
    print(json.dumps(diag, indent=1, default=str))


if __name__ == "__main__":
    main()
