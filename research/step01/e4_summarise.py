#!/usr/bin/env python3
"""Summarise E4 (feature-block ablation) with the unchanged approximate Nadeau-Bengio rule.
Usage: python e4_summarise.py --e4 step1_outputs/e4 --e1 step1_outputs/e1 --e2 step1_outputs/e2 --e7 step1_outputs/e7"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ABL = ["no_grade", "no_stage", "no_stage_grade"]


def nb(x, ntr, nte, alpha=0.05):
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + nte / ntr) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - q * se, m + q * se


def summ(x, ntr, nte, **kw):
    x = np.asarray(x, float); m, lo, hi = nb(x, ntr, nte); sd = x.std(ddof=1)
    return {**kw, "mean": m, "nb_lo": lo, "nb_hi": hi, "sd": sd, "d": m / sd if sd > 0 else np.nan,
            "folds_pos": int((x > 0).sum()), "folds_zero": int((x == 0).sum()), "folds": len(x),
            "interval_excludes_0": bool(lo > 0 or hi < 0)}


def load(path):
    rec = json.load(open(path))
    return rec, pd.DataFrame(rec.get("rows", [])).set_index(["repeat", "fold"]).sort_index()


def main():
    ap = argparse.ArgumentParser()
    for k in ["e4", "e1", "e2", "e7"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    out, checks = [], {}
    for part in ["primary", "rep20"]:
        recs = {n: load(os.path.join(a.e4, f"{part}_checkpoints", f"{n}.json")) for n in ["full"] + ABL}
        checks[part] = {n: {"error": r.get("error"), "audit": r.get("audit"), "sec": r.get("sec_total")} for n, (r, _) in recs.items()}
        full = recs["full"][1]
        # reproduction check of "full" against E1 (primary) or E7 x20
        if part == "primary":
            e1 = {m: pd.DataFrame(json.load(open(os.path.join(a.e1, "e1_checkpoints", f"{m}.json")))["rows"]).set_index(["repeat", "fold"]).sort_index() for m in ["M1", "M3"]}
            same = all(np.array_equal(full[f"{c}_{m}"].values, e1[m][f"{c}_{m}"].values) for m in ["M1", "M3"] for c in ["IBS", "UnoC"])
            e2 = pd.read_csv(os.path.join(a.e2, "e2_per_fold.csv")).set_index(["repeat", "fold"]).sort_index()
            fs = pd.DataFrame(recs["full"][0]["swaps"]).set_index(["repeat", "fold"]).sort_index()
            checks["full_reproduces_E1"] = bool(same)
            checks["full_reproduces_E2_dC4"] = bool(np.array_equal(fs["dC_C4"].values, e2["dC_C4"].values))
        else:
            e7 = pd.read_csv(os.path.join(a.e7, "e7_rep20_per_fold.csv")).set_index(["repeat", "fold"]).sort_index()
            checks["full_reproduces_E7_rep20"] = bool(all(np.array_equal(full[f"IBS_{m}"].values, e7[f"IBS_{m}"].values) and
                                                          np.array_equal(full[f"UnoC_{m}"].values, e7[f"UnoC_{m}"].values) for m in ["M1", "M3"]))
        ntr, nte = full["n_train"].mean(), full["n_test"].mean()
        dI_full = full["IBS_M1"] - full["IBS_M3"]
        out.append(summ(dI_full, ntr, nte, part=part, ablation="full (E1/E7 reference)", quantity="dIBS M1-M3"))
        out.append(summ(full["UnoC_M3"] - full["UnoC_M1"], ntr, nte, part=part, ablation="full (E1/E7 reference)", quantity="dUnoC M3-M1"))
        for n in ABL:
            g = recs[n][1]
            dI = g["IBS_M1"] - g["IBS_M3"]
            rows = [summ(g["IBS_M1"], ntr, nte, quantity="IBS M1'"), summ(g["IBS_M3"], ntr, nte, quantity="IBS M3'"),
                    summ(g["UnoC_M1"], ntr, nte, quantity="UnoC M1'"), summ(g["UnoC_M3"], ntr, nte, quantity="UnoC M3'"),
                    summ(dI, ntr, nte, quantity="dIBS M1'-M3' (image added to reduced clinical)"),
                    summ(g["UnoC_M3"] - g["UnoC_M1"], ntr, nte, quantity="dUnoC M3'-M1'"),
                    summ(dI - dI_full, ntr, nte, quantity="H3: dIBS' - dIBS(full)"),
                    summ(g["IBS_M1"] - full["IBS_M1"], ntr, nte, quantity="removal cost M1: IBS(M1') - IBS(M1)"),
                    summ(g["IBS_M3"] - full["IBS_M3"], ntr, nte, quantity="removal cost M3: IBS(M3') - IBS(M3)")]
            if part == "primary":
                sw = pd.DataFrame(recs[n][0]["swaps"]).set_index(["repeat", "fold"]).sort_index()
                fs = pd.DataFrame(recs["full"][0]["swaps"]).set_index(["repeat", "fold"]).sort_index()
                rows.append(summ(sw["dC_C4"], ntr, nte, quantity="dC4 (M3')"))
                rows.append(summ(sw["dC_C4"] - fs["dC_C4"], ntr, nte, quantity="dC4(M3') - dC4(full M3)"))
                checks.setdefault("swaps", {})[n] = {"errors": int(sw.get("error", pd.Series(dtype=object)).notna().sum()),
                                                      "reconstruction_exact": int(sw["reconstruction_exact"].sum()),
                                                      "C4_valid": bool(sw["C4_valid"].all()), "C4_distinct_min": int(sw["C4_distinct"].min()),
                                                      "IBS_C0_mean": float(sw["IBS_C0"].mean())}
                sw.reset_index().to_csv(os.path.join(a.e4, f"e4_primary_swaps_{n}.csv"), index=False)
            for rr in rows:
                rr.update({"part": part, "ablation": n})
            out += rows
            checks.setdefault("params", {}).setdefault(part, {})[n] = {
                "M3": g["params_M3"].value_counts().to_dict(), "M1": g["params_M1"].value_counts().to_dict(),
                "img_off_M3": int(g["img_off_M3"].sum()),
                "converged": int(g["converged_M1"].sum() + g["converged_M3"].sum()),
                "inner_nonconverged": int(g["inner_nonconverged_M1"].sum() + g["inner_nonconverged_M3"].sum())}
            g.reset_index().to_csv(os.path.join(a.e4, f"e4_{part}_per_fold_{n}.csv"), index=False)
    tab = pd.DataFrame(out)[["part", "ablation", "quantity", "mean", "nb_lo", "nb_hi", "sd", "d", "folds_pos", "folds_zero", "folds", "interval_excludes_0"]]
    tab.to_csv(os.path.join(a.e4, "e4_summary.csv"), index=False)
    json.dump(checks, open(os.path.join(a.e4, "e4_checks.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(tab.round(5).to_string(index=False))
    print(json.dumps(checks, indent=1, default=str))


if __name__ == "__main__":
    main()
