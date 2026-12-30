#!/usr/bin/env python3
"""
Phase A (pre-E1) checks. Synthetic outcomes only; no real PFI outcome is modelled here.

1. v3.1 numerical equivalence: re-runs a subset of E0 datasets with the v3.1 code and compares every
   stored field with the original E0 checkpoints (IBS, Uno C, dIBS, chosen parameters must be identical;
   dC may differ only by floating-point rounding; detection decisions must be identical).
2. MCMC diagnostic: for every E0 fold with fewer than 10 distinct C4 derangements, rebuilds S, reproduces
   the original chain, runs a second independent chain (same burn-in, thinning and B), counts the
   admissible C4 derangements exactly (per connected component) and checks whether the swap move connects
   them (irreducibility).

Usage: python phaseA_checks.py --config config_step1.json --trace <parquet> --out step1_outputs/phaseA
"""
import argparse
import json
import os
import sys
import time
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0_run                                   # noqa: E402
from oncopredict import controls as C           # noqa: E402
from oncopredict import simulate as SIM         # noqa: E402

RECHECK = [(c, 0) for c in range(10)] + [(8, 9)]
FIELDS_EXACT = ["IBS_M1", "IBS_M3", "UnoC_M1", "UnoC_M3", "dIBS_M1_minus_M3", "params_M1", "params_M3",
                "img_off_M3", "S_n", "S_events", "IBS_C0", "IBS_C1", "IBS_C2", "IBS_C3", "IBS_C4",
                "C1_distinct", "C2_distinct", "C3_distinct", "C4_distinct", "G_tau"]


def recheck(cfg, cfg_hash, sim_df, emb, comps, cens, lam0, seed_base, e0_dir, out_dir):
    ck = os.path.join(out_dir, "e0_v31_recheck_checkpoints")
    os.makedirs(ck, exist_ok=True)
    cells = cfg["e0"]["cells"]
    Parallel(n_jobs=2, batch_size=1)(
        delayed(e0_run.one)(ci, cells[ci][0], float(cells[ci][1]), s, sim_df, emb, comps, cens, lam0, cfg,
                            seed_base, ck, cfg_hash) for ci, s in RECHECK)
    rows = []
    for ci, s in RECHECK:
        name = f"cell{ci:02d}_{cells[ci][0]}_hr{float(cells[ci][1]):g}_sim{s:02d}.json"
        old = json.load(open(os.path.join(e0_dir, "e0_checkpoints", name)))
        new = json.load(open(os.path.join(ck, name)))
        ro, rn = pd.DataFrame(old["rows"]), pd.DataFrame(new["rows"])
        exact = all(ro[f].equals(rn[f]) for f in FIELDS_EXACT if f in ro)
        dmax = float(np.nanmax(np.abs(ro[[f"dC_C{k}" for k in range(1, 5)]].values -
                                      rn[[f"dC_C{k}" for k in range(1, 5)]].values)))
        dec = all(old["summary"][f"{m}_detect"] == new["summary"][f"{m}_detect"] for m in e0_run.METRICS)
        off = rn["img_off_M3"] == True                                                    # noqa: E712
        off_zero = bool((rn.loc[off, [f"dC_C{k}" for k in range(1, 5)]].fillna(0) == 0).all().all())
        rows.append({"dataset": name, "fields_identical": exact, "max_abs_dC_change": dmax,
                     "detections_identical": dec, "img_off_folds": int(off.sum()),
                     "v31_dC_exact_zero_on_off_folds": off_zero})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ exact counting of C4 derangements
def _count(m, limit):
    """Number of permutations p with m[i, p[i]] (diagonal already False) by backtracking, capped at limit."""
    n = m.shape[0]
    order = np.argsort(m.sum(1))
    used = np.zeros(n, bool)
    cnt = [0]

    def rec(k):
        if cnt[0] >= limit:
            return
        if k == n:
            cnt[0] += 1
            return
        i = order[k]
        for j in np.flatnonzero(m[i] & ~used):
            used[j] = True
            rec(k + 1)
            used[j] = False
    rec(0)
    return cnt[0]


def _enumerate(m):
    n = m.shape[0]
    out, used, cur = [], np.zeros(n, bool), np.empty(n, int)

    def rec(i):
        if i == n:
            out.append(tuple(cur)); return
        for j in np.flatnonzero(m[i] & ~used):
            used[j] = True; cur[i] = j; rec(i + 1); used[j] = False
    rec(0)
    return out


def _reachable(perms, start):
    """BFS over the chain's move (exchange the donors of two recipients) inside the admissible set."""
    allowed = set(perms)
    seen, todo = {start}, [start]
    n = len(start)
    while todo:
        s = todo.pop()
        for i in range(n):
            for j in range(i + 1, n):
                t = list(s); t[i], t[j] = t[j], t[i]
                t = tuple(t)
                if t in allowed and t not in seen:
                    seen.add(t); todo.append(t)
    return len(seen)


def mcmc_diag(cfg, sim_df, emb, comps, cens, lam0, seed_base, e0_dir):
    pf = pd.read_csv(os.path.join(e0_dir, "e0_per_fold.csv"))
    bad = pf[pf["C4_distinct"] < 10]
    cells = cfg["e0"]["cells"]
    out = []
    for _, b in bad.iterrows():
        ci, s, r, f = int(b["cell"]), int(b["sim"]), int(b["repeat"]), int(b["fold"])
        scen, hr = cells[ci][0], float(cells[ci][1])
        rng = np.random.default_rng([seed_base, ci, s])
        t, d, e = SIM.simulate(scen, hr, sim_df, emb, comps, cens, lam0, cfg["e0"]["weibull_rho"], rng)
        seed = seed_base * 100 + ci * 100 + s
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=seed + r)
        tr, te = list(skf.split(sim_df, d))[f]
        dte = sim_df.iloc[te].reset_index(drop=True)
        S = C.fixed_subset(C.compat(dte, cfg["c4_rule"]))
        dS = dte.iloc[S].reset_index(drop=True)
        M = C.compat(dS, cfg["c4_rule"])
        # reproduce the original chain exactly (same rng stream order as pipeline.swap_eval)
        rng0 = np.random.default_rng([seed, r, f])
        B = cfg["swap_B"]
        C.sample_C1(len(S), B, rng0)
        C.sample_C2([np.flatnonzero(dS["tss_code"].values == v) for v in dS["tss_code"].unique()], len(S), B, rng0)
        C.sample_mcmc(C.compat(dS, "C3_sex"), B, rng0, burn=cfg["mcmc_burn"], thin=cfg["mcmc_thin"])
        p0, acc0 = C.sample_mcmc(M, B, rng0, burn=cfg["mcmc_burn"], thin=cfg["mcmc_thin"])
        # second, independent chain (other seed, hence random tie-breaking gives another start if one exists)
        rng1 = np.random.default_rng([424242, ci, s, r, f])
        p1, acc1 = C.sample_mcmc(M, B, rng1, burn=cfg["mcmc_burn"], thin=cfg["mcmc_thin"])
        # exact class size per connected component, and reachability under the swap move
        ncomp, lab = connected_components(M | M.T, directed=False)
        comp_sizes, comp_counts, comp_reach = [], [], []
        total, total_reach, exact = 1, 1, True
        start = np.asarray(p0[0])
        for k in range(ncomp):
            idx = np.flatnonzero(lab == k)
            sub = M[np.ix_(idx, idx)]
            cnt = _count(sub, 100000)
            comp_sizes.append(len(idx)); comp_counts.append(cnt)
            if cnt >= 100000:
                exact = False; comp_reach.append(None); continue
            pos = {g: q for q, g in enumerate(idx)}
            st = tuple(pos[int(start[g])] for g in idx)
            reach = _reachable(_enumerate(sub), st) if cnt <= 20000 else None
            comp_reach.append(reach)
            total *= cnt
            total_reach = total_reach * reach if (reach is not None and total_reach is not None) else None
        multi = [(sz, c, rr) for sz, c, rr in zip(comp_sizes, comp_counts, comp_reach) if c > 1]
        out.append({"cell": ci, "scenario": scen, "hr": hr, "sim": s, "repeat": r, "fold": f, "S_n": len(S),
                    "C4_distinct_E0": int(b["C4_distinct"]),
                    "C4_distinct_reproduced": len({tuple(p) for p in p0}), "acceptance_reproduced": acc0,
                    "C4_distinct_chain2": len({tuple(p) for p in p1}), "acceptance_chain2": acc1,
                    "chain2_valid": all(C.check_derangement(np.asarray(p), M) for p in p1),
                    "n_components": int(ncomp), "component_sizes": comp_sizes,
                    "admissible_derangements": total if exact else ">=1e5 in some component",
                    "reachable_from_start": total_reach,
                    "components_with_choice": multi})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--e0", default="step1_outputs/e0")
    a = ap.parse_args()
    a.smoke = False
    os.makedirs(a.out, exist_ok=True)
    cfg, cfg_hash, sim_df, emb, comps, cens, lam0, seed_base, meta = e0_run.setup(a)
    assert cfg_hash == json.load(open(os.path.join(a.e0, "e0_meta.json")))["config_sha256"]
    t0 = time.time()
    diag = mcmc_diag(cfg, sim_df, emb, comps, cens, lam0, seed_base, a.e0)
    json.dump(diag, open(os.path.join(a.out, "mcmc_diagnostic.json"), "w"), indent=1, default=str)
    print(json.dumps(diag, indent=1, default=str), flush=True)
    rc = recheck(cfg, cfg_hash, sim_df, emb, comps, cens, lam0, seed_base, a.e0, a.out)
    rc.to_csv(os.path.join(a.out, "e0_v31_recheck.csv"), index=False)
    print(rc.to_string(index=False))
    print(f"wall {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
