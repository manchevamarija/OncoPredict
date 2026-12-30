#!/usr/bin/env python3
"""
Feasibility of exact uniform C3/C4 sampling on every fold that the analysis uses (no model is fitted;
outcomes enter only through the fold splits): the 15 real E1/E2 test folds and all 6000 E0 test folds.
For each fold and rule: components, sizes, window widths, DP states, exact admissible count, time;
checks that every component has the interval structure and at least one admissible derangement.
Usage: python exact_feasibility.py --config config_step1.json --trace <parquet> --out step1_outputs/e0_corrected
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0_run                                         # noqa: E402
from oncopredict import controls as C                 # noqa: E402
from oncopredict import simulate as SIM               # noqa: E402
from oncopredict.exact_swaps import ExactDerangementSampler   # noqa: E402

RULES = ["C3_sex", "C4_sex"]


def fold_stats(dte, cfg, tag):
    S = C.fixed_subset(C.compat(dte, cfg["c4_rule"]))
    dS = dte.iloc[S].reset_index(drop=True)
    out = []
    for rule in RULES:
        t0 = time.time()
        try:
            smp = ExactDerangementSampler(dS, rule)
            inf = smp.info()
            rec = {**tag, "rule": rule, "S_n": len(S), "ok": True, "log10_count": math.log10(inf["admissible_count"]),
                   **{k: v for k, v in inf.items() if k != "admissible_count"},
                   "count_str": str(inf["admissible_count"]) if inf["admissible_count"] < 10 ** 15 else ""}
        except Exception as exc:
            rec = {**tag, "rule": rule, "S_n": len(S), "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        rec["sec"] = time.time() - t0
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--e1", default="step1_outputs/e1")
    ap.add_argument("--with-e0", action="store_true", help="also all 6000 E0 folds (the corrected E0 run records these too)")
    a = ap.parse_args(); a.smoke = False
    os.makedirs(a.out, exist_ok=True)
    cfg, cfg_hash, sim_df, emb, comps, cens, lam0, seed_base, meta = e0_run.setup(a)
    rows = []
    # real E1/E2 folds (saved assignment)
    from oncopredict.cohort import load_cohort
    df, _ = load_cohort(os.path.join(os.path.dirname(os.path.abspath(a.config)), cfg["cohort"]["manifest"]), a.trace)
    X = df[["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]]
    fa = pd.read_csv(os.path.join(a.e1, "e1_fold_assignments.csv"))
    for (r, f), g in fa.groupby(["repeat", "fold"]):
        rows += fold_stats(X.loc[g["patient"].values].reset_index(drop=True), cfg,
                           {"set": "real_E1", "cell": -1, "sim": -1, "repeat": r, "fold": f})
    # all E0 folds (optional)
    cells = cfg["e0"]["cells"] if a.with_e0 else []
    for ci, (scen, hr) in enumerate(cells):
        for s in range(cfg["e0"]["sims_per_cell"]):
            rng = np.random.default_rng([seed_base, ci, s])
            t, d, e = SIM.simulate(scen, float(hr), sim_df, emb, comps, cens, lam0, cfg["e0"]["weibull_rho"], rng)
            seed = seed_base * 100 + ci * 100 + s
            for r in range(cfg["outer_repeats"]):
                skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=seed + r)
                for f, (_, te) in enumerate(skf.split(sim_df, d)):
                    rows += fold_stats(sim_df.iloc[te].reset_index(drop=True), cfg,
                                       {"set": "E0", "cell": ci, "sim": s, "repeat": r, "fold": f})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "exact_feasibility.csv"), index=False)
    pd.set_option("display.width", 220)
    summ = out.groupby(["set", "rule"]).agg(folds=("ok", "size"), all_ok=("ok", "all"), S_n_max=("S_n", "max"),
                                            comp_max=("max_component", "max"), window_max=("max_window", "max"),
                                            states_max=("dp_states", "max"), log10_count_min=("log10_count", "min"),
                                            log10_count_max=("log10_count", "max"), sec_mean=("sec", "mean"),
                                            sec_max=("sec", "max"), sec_total=("sec", "sum"))
    print(summ.to_string())
    print(out[out.set == "real_E1"][["repeat", "fold", "rule", "S_n", "n_components", "max_component", "max_window",
                                     "dp_states", "log10_count", "count_str", "sec"]].round(3).to_string(index=False))
    if not out["ok"].all():
        print(out.loc[~out.ok, ["set", "cell", "sim", "repeat", "fold", "rule", "error"]].to_string())


if __name__ == "__main__":
    main()
