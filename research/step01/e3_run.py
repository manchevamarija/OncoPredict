#!/usr/bin/env python3
"""
E3: C4 sensitivity without the sex condition (protocol v2 B6 "Сензитивност: C4 без пол", B10 E3: M3, C0 and C4;
v3 section 4). Descriptive sensitivity analysis; not confirmatory.

Identical to E2 except the swap rule: in-memory config copy with c4_rule = "C4" (same TSS, stage, grade_model,
|age difference| <= 10; no sex condition). The fixed subset S is therefore recomputed under that rule
(controls.fixed_subset, outcome-independent), as in Step 0 (table 25_*_C4). Same 15 outer folds as E1/E2, M3 refitted
with the E1 hyperparameters of each fold (reconstruction must equal the E1 IBS exactly), exact uniform sampler
(exact_swaps.ExactDerangementSampler), B = 50. The corrected E0 validated the C4_sex rule only; this rule was not
validated by simulation.

Version 2 (2026-12-20). v1 called swaps_exact.swap_eval_exact, which also samples C1, C2 and C3 before C4; under the
rules without sex the exact DP for C3 (no TSS, no sex) exhausted memory in fold r0 f1 and the run was cancelled
(archived in step1_outputs/e3/aborted_v1, not used). C3 is not part of E3. v2 evaluates only C0 and C4 with
swap_eval_c0_c4 below: same S, same C0 prediction and IBS, same dC formula (mean of per-derangement differences) as
swap_eval_exact; the C4 derangements are drawn first and only from rng default_rng([seed, repeat, fold]). Fixed before
any v2 run and before any E3 dC4 value was looked at.

Parts
  audit : no model fits. Per fold: S under C4 and under C4_sex (sizes, events, overlap), composition of S,
          admissible-pair structure under C4 (share of admissible pairs that cross sex), exact count of admissible
          C4 derangements.
  run   : C0 and C4 on S, then a summary with the unchanged approximate Nadeau-Bengio rule and a descriptive
          comparison with E2 (C4_sex).

Usage: python e3_run.py --part audit|run --config config_step1.json --trace <parquet> --e1 step1_outputs/e1 --e2 step1_outputs/e2
       --out step1_outputs/e3 --freeze SHA256SUMS_E3_FREEZE.txt
"""
import argparse
import ast
import copy
import glob
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import controls as C                  # noqa: E402
from oncopredict import pipeline as P                  # noqa: E402
from oncopredict.cohort import load_cohort             # noqa: E402
from oncopredict.exact_swaps import ExactDerangementSampler   # noqa: E402
from oncopredict.metrics import KMCensoring, ibs, ipcw_support   # noqa: E402

COLS = ["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]
RULE = "C4"


def swap_eval_c0_c4(pre, cox, df_te, emb_te, t_te, d_te, G, cfg, rng):
    """C0 and C4 only; otherwise identical to swaps_exact.swap_eval_exact (S, C0, dC formula, diagnostics)."""
    grid = np.asarray(cfg["time_grid"], float)
    d_te_df = df_te.reset_index(drop=True)
    S = C.fixed_subset(C.compat(d_te_df, cfg["c4_rule"]))
    out = {"S_n": len(S), "S_events": int(d_te[S].sum()),
           "S_events_le_tau": int(((d_te[S] == 1) & (t_te[S] <= cfg["tau"])).sum())}
    if len(S) < 4:
        return out
    dS = d_te_df.iloc[S].reset_index(drop=True)
    eS, tS, dSv = emb_te[S], t_te[S], d_te[S]
    s0, _ = P.predict_surv(pre, cox, dS, eS, grid)
    out["IBS_C0"] = ibs(s0, tS, dSv, grid, G)
    smp = ExactDerangementSampler(dS, cfg["c4_rule"])
    perms = smp.sample_many(cfg["swap_B"], rng)
    inf = smp.info()
    out.update({"C4_log10_admissible": math.log10(inf["admissible_count"]), "C4_components": inf["n_components"],
                "C4_dp_states": inf["dp_states"], "C4_valid": bool(all(C.check_derangement(p, smp.A) for p in perms))})
    sx = dS["sex"].to_numpy(object)
    out["C4_cross_sex_pair_share"] = float(np.mean([np.mean(sx != sx[p]) for p in perms]))
    vals = [ibs(P.predict_surv(pre, cox, dS, eS[p], grid)[0], tS, dSv, grid, G) for p in perms]
    out["IBS_C4"] = float(np.mean(vals))
    out["dC_C4"] = float(np.mean(np.asarray(vals) - out["IBS_C0"]))
    out["C4_distinct"] = len({tuple(p) for p in perms})
    return out


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_freeze(freeze_file, root):
    bad = [n for h, n in (l.split() for l in open(freeze_file)) if sha256(os.path.join(root, n)) != h]
    if bad:
        sys.exit(f"refusing to run: files differ from the freeze: {bad}")


def nb(x, ntr, nte, alpha=0.05):
    x = np.asarray(x, float); J = len(x)
    m, v = x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / J + nte / ntr) * v)
    q = stats.t.ppf(1 - alpha / 2, J - 1); sd = x.std(ddof=1)
    return {"mean": m, "nb_lo": m - q * se, "nb_hi": m + q * se, "d": m / sd if sd > 0 else np.nan, "folds_pos": int((x > 0).sum()), "folds": J}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["audit", "run"])
    for k in ["config", "trace", "e1", "e2", "out", "freeze"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    cfg0 = json.load(open(a.config)); cfg_hash = sha256(a.config)
    cfg = copy.deepcopy(cfg0); cfg["c4_rule"] = RULE
    os.makedirs(a.out, exist_ok=True)
    df, emb = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    assert len(df) == 489 and d.sum() == 144
    X = df[COLS].reset_index(drop=True)
    fa = pd.read_csv(os.path.join(a.e1, "e1_fold_assignments.csv"))
    grid = np.asarray(cfg["time_grid"], float)
    folds = []
    for r in range(cfg["outer_repeats"]):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
        for f, (tr, te) in enumerate(skf.split(X, d)):
            assert set(df.index[te]) == set(fa[(fa.repeat == r) & (fa.fold == f)]["patient"])
            folds.append((r, f, tr, te))
    if a.part == "audit":
        rows = []
        for r, f, tr, te in folds:
            dte = X.iloc[te].reset_index(drop=True)
            S = C.fixed_subset(C.compat(dte, RULE)); Ssex = C.fixed_subset(C.compat(dte, "C4_sex"))
            dS = dte.iloc[S].reset_index(drop=True)
            A = C.compat(dS, RULE)
            sx = dS["sex"].to_numpy(object)
            cross = (sx[:, None] != sx[None, :])
            smp = ExactDerangementSampler(dS, RULE)
            info = smp.info() if hasattr(smp, "info") else {}
            rows.append({"repeat": r, "fold": f, "n_test": len(te), "S_n": len(S), "S_events": int(d[te][S].sum()),
                         "S_events_le_tau": int(((d[te][S] == 1) & (t[te][S] <= cfg["tau"])).sum()),
                         "S_sex_n": len(Ssex), "S_overlap_with_S_sex": len(set(S) & set(Ssex)), "S_only_no_sex": len(set(S) - set(Ssex)),
                         "S_male_share": float((dS["sex"] == "MALE").mean()), "S_stage_IV": int((dS["stage_group"] == "IV").sum()),
                         "S_G4": int((dS["grade_model"] == "G4").sum()), "S_n_tss": int(dS["tss_code"].nunique()),
                         "admissible_pairs": int(A.sum()), "admissible_pairs_cross_sex": int((A & cross).sum()),
                         "C4_log10_admissible": math.log10(info["admissible_count"]) if info.get("admissible_count") else None})
        aud = pd.DataFrame(rows)
        aud.to_csv(os.path.join(a.out, "e3_feasibility_audit.csv"), index=False)
        pd.set_option("display.width", 250)
        print(aud.to_string(index=False))
        print("feasible (every fold has S >= 4 and a valid derangement count):",
              bool((aud.S_n >= 4).all() and aud.C4_log10_admissible.notna().all()))
        return
    ck = os.path.join(a.out, "e3_checkpoints"); os.makedirs(ck, exist_ok=True)
    e1m3 = {(o["repeat"], o["fold"]): o for o in json.load(open(os.path.join(a.e1, "e1_checkpoints", "M3.json")))["rows"]}
    meta = {"version": 2, "config_sha256": cfg_hash, "freeze_sha256": sha256(a.freeze), "c4_rule": RULE, "swap_B": cfg["swap_B"],
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for r, f, tr, te in folds:
        path = os.path.join(ck, f"r{r}_f{f}.json")
        if os.path.exists(path):
            continue
        rec = {"repeat": r, "fold": f, "config_sha256": cfg_hash, "c4_rule": RULE}
        t0 = time.time()
        try:
            o = e1m3[(r, f)]; params = ast.literal_eval(o["params_M3"])
            pre, cox = P.fit_model("M3", X.iloc[tr], emb[tr], t[tr], d[tr], params, cfg)
            G = KMCensoring(t[tr], d[tr])
            sm, _ = P.predict_surv(pre, cox, X.iloc[te], emb[te], grid)
            rec.update({"params_M3": o["params_M3"], "img_off_M3": bool(params.get("img_off", False)), "IBS_M3": ibs(sm, t[te], d[te], grid, G),
                        "IBS_M3_E1": o["IBS_M3"], "n_train": len(tr), "n_test": len(te), **ipcw_support(G, t[te], d[te], cfg["tau"])})
            rec["reconstruction_exact"] = bool(rec["IBS_M3"] == o["IBS_M3"])
            rec.update(swap_eval_c0_c4(pre, cox, X.iloc[te], emb[te], t[te], d[te], G, cfg, np.random.default_rng([cfg["seed"], r, f])))
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
        rec["sec"] = round(time.time() - t0, 2)
        json.dump(rec, open(path + ".tmp", "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v)); os.replace(path + ".tmp", path)
        print(f"r{r} f{f}: {rec['sec']} s, recon {rec.get('reconstruction_exact')}, error {rec.get('error')}", flush=True)
    g = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(ck, "*.json"))]).set_index(["repeat", "fold"]).sort_index()
    e2 = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(a.e2, "e2_checkpoints", "*.json"))]).set_index(["repeat", "fold"]).sort_index()
    ntr, nte = g["n_train"].mean(), g["n_test"].mean()
    tab = pd.DataFrame([{"quantity": "dC4 (C4 without sex)", **nb(g["dC_C4"], ntr, nte)},
                        {"quantity": "dC4_sex (E2, reference)", **nb(e2["dC_C4"], ntr, nte)},
                        {"quantity": "dC4 - dC4_sex (different S)", **nb(g["dC_C4"] - e2["dC_C4"], ntr, nte)}])
    g.reset_index().to_csv(os.path.join(a.out, "e3_per_fold.csv"), index=False)
    tab.to_csv(os.path.join(a.out, "e3_summary.csv"), index=False)
    diag = {"errors": int(g["error"].notna().sum()) if "error" in g else 0, "reconstruction_exact": int(g["reconstruction_exact"].sum()),
            "C4_valid_all": bool(g["C4_valid"].all()), "C4_distinct_min": int(g["C4_distinct"].min()),
            "S_n": [int(g["S_n"].min()), int(g["S_n"].median()), int(g["S_n"].max())],
            "S_events_le_tau": [int(g["S_events_le_tau"].min()), int(g["S_events_le_tau"].median()), int(g["S_events_le_tau"].max())],
            "C4_log10_admissible": [float(g["C4_log10_admissible"].min()), float(g["C4_log10_admissible"].max())],
            "img_off_M3": int(g["img_off_M3"].sum()), "folds_with_dC4_exactly_0": int((g["dC_C4"] == 0).sum()),
            "C4_cross_sex_pair_share": [float(g["C4_cross_sex_pair_share"].min()), float(g["C4_cross_sex_pair_share"].median()), float(g["C4_cross_sex_pair_share"].max())]}
    json.dump(diag, open(os.path.join(a.out, "e3_diagnostics.json"), "w"), indent=1)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(meta, open(os.path.join(a.out, "e3_meta.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(tab.round(5).to_string(index=False)); print(json.dumps(diag, indent=1))
    print(g[["S_n", "S_events_le_tau", "IBS_C0", "IBS_C4", "dC_C4", "C4_distinct", "C4_log10_admissible"]].round(5).to_string())


if __name__ == "__main__":
    main()
