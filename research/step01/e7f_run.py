#!/usr/bin/env python3
"""
E7 final: remaining pre-specified sensitivity analyses (see oncopredict/e7_sensitivity.py).

Parts
  audit   : no model fits. Per analysis: n, events, events <= tau, outer-fold (3-fold x 20; repeats 0-4 are the
            primary x 5 folds) and inner-fold IPCW support, fixed subset S (C4_sex) per x 5 fold.
  primary : 3-fold x 5, M1 and M3, frozen run_cv (full nested tuning), then C0/C4 swaps for M3 on S
            (M3 refitted per fold with its own tuned parameters; exact sampler swaps_exact.swap_eval_exact;
            rng default_rng([seed, repeat, fold]) as in E2/E4).
  rep20   : 3-fold x 20, M1 and M3, no controls.
Outer folds are stratified by the event indicator of the analysed outcome (frozen run_cv), inside the
analysed cohort. In-memory config copy per analysis: tau and time grid replaced (e7_sensitivity.cfg_for).
One checkpoint per (part, analysis); an analysis whose IPCW support fails is recorded as infeasible, not run.

Usage: python e7f_run.py --part audit|primary|rep20 --config config_step1.json --trace <parquet> --out step1_outputs/e7_final
       --freeze SHA256SUMS_E7F_FREEZE.txt
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import controls as C                  # noqa: E402
from oncopredict import e7_sensitivity as S7           # noqa: E402
from oncopredict import pipeline as P                  # noqa: E402
from oncopredict.cohort import load_cohort             # noqa: E402
from oncopredict.metrics import KMCensoring, ibs, ipcw_support   # noqa: E402
from oncopredict.swaps_exact import swap_eval_exact    # noqa: E402

COLS = ["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_freeze(freeze_file, root):
    bad = [n for h, n in (l.split() for l in open(freeze_file)) if sha256(os.path.join(root, n)) != h]
    if bad:
        sys.exit(f"refusing to run: files differ from the freeze: {bad}")


def dump(rec, path):
    tmp = path + ".tmp"
    json.dump(rec, open(tmp, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
    os.replace(tmp, path)


def support(G, t, d, tau):
    try:
        s = ipcw_support(G, t, d, tau)
        return {**s, "ok": bool(s["G_min_needed"] > 0)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def audit_one(X, t, d, cfg, reps):
    out = {"n": len(t), "events": int(d.sum()), "events_le_tau": int(((d == 1) & (t <= cfg["tau"])).sum()),
           "max_time": float(t.max()), "outer": [], "inner_min_G": [], "S": []}
    for r in range(reps):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
        for f, (tr, te) in enumerate(skf.split(X, d)):
            G = KMCensoring(t[tr], d[tr])
            s = support(G, t[te], d[te], cfg["tau"])
            s.update({"repeat": r, "fold": f, "events_test_le_tau": int(((d[te] == 1) & (t[te] <= cfg["tau"])).sum()),
                      "test_at_risk_tau": int((t[te] >= cfg["tau"]).sum()), "grid_exceeds_test_max": bool(cfg["time_grid"][-1] > t[te].max())})
            out["outer"].append(s)
            iskf = StratifiedKFold(cfg["inner_folds"], shuffle=True, random_state=cfg["seed"] * 1000 + r * 10 + f)
            g_in = []
            for itr, iva in iskf.split(X.iloc[tr], d[tr]):
                si = support(KMCensoring(t[tr][itr], d[tr][itr]), t[tr][iva], d[tr][iva], cfg["tau"])
                g_in.append(si.get("G_min_needed", 0.0) if si["ok"] else 0.0)
            out["inner_min_G"].append(min(g_in))
            if r < cfg["outer_repeats"]:
                dte = X.iloc[te].reset_index(drop=True)
                Sidx = C.fixed_subset(C.compat(dte, cfg["c4_rule"]))
                out["S"].append({"repeat": r, "fold": f, "S_n": len(Sidx), "S_events": int(d[te][Sidx].sum()),
                                 "S_events_le_tau": int(((d[te][Sidx] == 1) & (t[te][Sidx] <= cfg["tau"])).sum())})
    out["feasible"] = bool(all(o["ok"] for o in out["outer"]) and min(out["inner_min_G"]) > 0)
    out["outer_G_min"] = float(min(o.get("G_min_needed", 0.0) for o in out["outer"]))
    out["inner_G_min"] = float(min(out["inner_min_G"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["audit", "primary", "rep20"])
    for k in ["config", "trace", "out", "freeze"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    cfg0 = json.load(open(a.config)); cfg_hash = sha256(a.config)
    f, emb = load_cohort(os.path.join(root, cfg0["cohort"]["manifest"]), a.trace)
    assert len(f) == 489
    os.makedirs(a.out, exist_ok=True)
    import scipy, sklearn
    meta_path = os.path.join(a.out, f"e7f_{a.part}_meta.json")
    meta = {"part": a.part, "config_sha256": cfg_hash, "freeze_sha256": sha256(a.freeze),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(meta_path, "w"), indent=1)
    t_all = time.time()
    if a.part == "audit":
        res = {}
        for name, key, outcome, L, tau in S7.ANALYSES:
            df, E, t, d, tau = S7.build(f, emb, name)
            cfg = S7.cfg_for(cfg0, tau)
            X = df[COLS].reset_index(drop=True)
            r = audit_one(X, t, d, cfg, cfg0["sensitivity_outer_repeats"])
            n0, pe, oe = S7.STEP0_COUNTS[key]
            r.update({"cohort": key, "outcome": outcome, "landmark_L": L, "tau": tau, "grid_last": cfg["time_grid"][-1],
                      "matches_step0_counts": bool(len(df) == n0 and int(df["PFI"].sum()) == pe and int(df["OS"].sum()) == oe)})
            res[name] = r
            print(name, {k: r[k] for k in ["n", "events", "events_le_tau", "outer_G_min", "inner_G_min", "feasible", "matches_step0_counts"]},
                  "S_n range", (min(s["S_n"] for s in r["S"]), max(s["S_n"] for s in r["S"])), flush=True)
        json.dump(res, open(os.path.join(a.out, "e7f_feasibility_audit.json"), "w"), indent=1)
    else:
        audit = json.load(open(os.path.join(a.out, "e7f_feasibility_audit.json")))
        reps = cfg0["outer_repeats"] if a.part == "primary" else cfg0["sensitivity_outer_repeats"]
        ck = os.path.join(a.out, f"{a.part}_checkpoints"); os.makedirs(ck, exist_ok=True)
        for name, key, outcome, L, tau in S7.ANALYSES:
            path = os.path.join(ck, f"{name}.json")
            if os.path.exists(path):
                print(f"{name}: checkpoint exists", flush=True); continue
            rec = {"analysis": name, "part": a.part, "cohort": key, "outcome": outcome, "landmark_L": L, "tau": tau,
                   "repeats": reps, "config_sha256": cfg_hash}
            if not audit[name]["feasible"]:
                rec["infeasible"] = "IPCW support failed in the feasibility audit"; dump(rec, path)
                print(name, "INFEASIBLE", flush=True); continue
            df, E, t, d, tau = S7.build(f, emb, name)
            cfg = S7.cfg_for(cfg0, tau)
            X = df[COLS].reset_index(drop=True)
            grid = np.asarray(cfg["time_grid"], float)
            test_sets, order = {}, []
            for r in range(reps):
                skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
                for fo, (_, te) in enumerate(skf.split(X, d)):
                    test_sets[(r, fo)] = set(int(i) for i in te); order.append((r, fo))
            t0 = time.time()
            P.AUDIT = []
            try:
                rows = P.run_cv(X, E, t, d, cfg, models=("M1", "M3"), repeats=reps, seed=cfg["seed"], controls=False)
                rec["rows"] = rows
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"; rec["traceback"] = traceback.format_exc()[-3000:]
            log, P.AUDIT = P.AUDIT, None
            k, leaks, fits, fold_ok, cur = -1, 0, 0, True, None
            for kind, idx in log:
                if kind == "fold":
                    k += 1; cur = set(int(i) for i in idx); fold_ok &= (cur == test_sets[order[k]])
                else:
                    fits += 1; leaks += int(bool(set(int(i) for i in idx) & cur))
            rec["audit"] = {"outer_folds_seen": k + 1, "fits": fits, "fits_with_test_rows": leaks, "folds_equal_assignment": bool(fold_ok)}
            if a.part == "primary" and "rows" in rec:
                swaps = []
                for row in rows:
                    r, fo = row["repeat"], row["fold"]
                    skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
                    tr, te = list(skf.split(X, d))[fo]
                    s = {"repeat": r, "fold": fo}
                    try:
                        params = ast.literal_eval(row["params_M3"])
                        pre, cox = P.fit_model("M3", X.iloc[tr], E[tr], t[tr], d[tr], params, cfg)
                        G = KMCensoring(t[tr], d[tr])
                        sm, _ = P.predict_surv(pre, cox, X.iloc[te], E[te], grid)
                        s["reconstruction_exact"] = bool(ibs(sm, t[te], d[te], grid, G) == row["IBS_M3"])
                        sw = swap_eval_exact(pre, cox, X.iloc[te], E[te], t[te], d[te], G, cfg, np.random.default_rng([cfg["seed"], r, fo]))
                        s.update(sw)   # C1-C3 come from the same call (same rng order as E2); stored, not reported
                    except Exception as exc:
                        s["error"] = f"{type(exc).__name__}: {exc}"
                    swaps.append(s)
                rec["swaps"] = swaps
            rec["sec_total"] = round(time.time() - t0, 1)
            dump(rec, path)
            print(f"{a.part} {name}: {rec['sec_total']} s, audit {rec['audit']}, error {rec.get('error')}", flush=True)
    meta.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_sec": round(time.time() - t_all, 1)})
    json.dump(meta, open(meta_path, "w"), indent=1)


if __name__ == "__main__":
    main()
