#!/usr/bin/env python3
"""
Pre-E2 diagnostic (no model is fitted, no outcome is used except through the saved E1 fold assignment).
For every E1 outer test fold: build S under the C4 rule, count admissible C3/C4 derangements exactly per
connected component (capped), and count how many are reachable from the chain's start under the
donor-exchange move used by controls.sample_mcmc. Also runs the frozen sampler with the frozen settings
to record its distinct-derangement count.
Usage: python pre_e2_mcmc_reachability.py --config config_step1.json --trace <parquet> --e1 step1_outputs/e1
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import controls as C           # noqa: E402
from oncopredict.cohort import load_cohort      # noqa: E402
from phaseA_checks import _count, _enumerate, _reachable   # noqa: E402

CAP = 100000


def class_stats(M, start):
    ncomp, lab = connected_components(M | M.T, directed=False)
    total, reach, capped, stuck_3 = 1.0, 1.0, False, 0
    for k in range(ncomp):
        idx = np.flatnonzero(lab == k)
        sub = M[np.ix_(idx, idx)]
        cnt = _count(sub, CAP)
        if cnt >= CAP:
            capped = True; total *= cnt; reach = np.nan; continue
        total *= cnt
        if cnt > 1:
            pos = {g: q for q, g in enumerate(idx)}
            st = tuple(pos[int(start[g])] for g in idx)
            r = _reachable(_enumerate(sub), st) if cnt <= 20000 else np.nan
            reach = reach * r
            stuck_3 += int(len(idx) == 3 and r == 1)
    return {"components": int(ncomp), "admissible": total, "admissible_capped": capped,
            "reachable": reach, "reachable_share": reach / total if np.isfinite(reach) else np.nan,
            "stuck_3_components": stuck_3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--trace", required=True); ap.add_argument("--e1", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    df, _ = load_cohort(os.path.join(os.path.dirname(os.path.abspath(a.config)), cfg["cohort"]["manifest"]), a.trace)
    X = df[["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]]
    fa = pd.read_csv(os.path.join(a.e1, "e1_fold_assignments.csv"))
    rows = []
    for (r, f), g in fa.groupby(["repeat", "fold"]):
        dte = X.loc[g["patient"].values].reset_index(drop=True)
        S = C.fixed_subset(C.compat(dte, cfg["c4_rule"]))
        dS = dte.iloc[S].reset_index(drop=True)
        rng = np.random.default_rng([20261218, r, f])          # diagnostic seed, not the E2 seed
        for rule in [cfg["c4_rule"]]:        # C4 only: C3 components (no TSS constraint) are too large to enumerate
            M = C.compat(dS, rule)
            perms, acc = C.sample_mcmc(M, cfg["swap_B"], rng, burn=cfg["mcmc_burn"], thin=cfg["mcmc_thin"])
            st = class_stats(M, np.asarray(perms[0]))
            rows.append({"repeat": r, "fold": f, "rule": rule, "S_n": len(S), "acceptance": acc,
                         "distinct_of_B": len({tuple(p) for p in perms}), **st})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.e1, "pre_e2_mcmc_reachability.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.round(6).to_string(index=False))
    print(out.groupby("rule")[["S_n", "distinct_of_B", "reachable_share", "stuck_3_components"]].describe().round(4).T)


if __name__ == "__main__":
    main()
