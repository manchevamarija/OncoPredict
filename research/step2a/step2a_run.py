#!/usr/bin/env python3
"""
STEP 2A runner (protocol STEP2_PROTOCOL_v1_1.md, config_step2a.json).

Phase "masks": generate every mask order (no model fit, no outcome read), save as CSV.gz with a SHA-256.
Phase "run":   verify the freeze and the mask hash, then per outer fold
  - refit E1 (x5) or E7 x20 (x20) M1 and M3 with their stored hyperparameters; IBS and Uno C must equal the
    stored values bit for bit (else stop);
  - fit the clinical and TITAN imputers (training rows only);
  - exact marginalisation over the (stage, grade) cells for configurations A-D;
  - x5 only: E4 pattern submodels refitted with E4 parameters (K4 at p = 1);
  - every scenario and proportion; K3, K5, K6, K7, K8, K11 recorded per fold.
One checkpoint JSON per fold (resume skips existing ones).

Usage: python step2a_run.py --phase masks|run --design x5|x20 --trace <parquet> --out step2a_outputs
       --freeze SHA256SUMS_STEP2A_FREEZE.txt
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict import pipeline as P                       # noqa: E402
from oncopredict import step2a as S2                        # noqa: E402
from oncopredict.ablation import use_ablation               # noqa: E402
from oncopredict.cohort import load_cohort                  # noqa: E402
from oncopredict.metrics import KMCensoring, brier_ipcw, ibs, ipcw_support, uno_c, IPCWSupportError  # noqa: E402

COLS = ["age", "sex", "stage_group", "grade_model", "grade", "tss_code"]
CONFIGS = {"A": ("M1", "clinical"), "B": ("M1", "titan"), "C": ("M3", "clinical"), "D": ("M3", "titan")}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_freeze(freeze_file, root):
    bad = [n for h, n in (l.split(None, 1) for l in open(freeze_file)) if sha256(os.path.join(root, n.strip())) != h]
    if bad:
        sys.exit(f"refusing to run: files differ from the freeze: {bad}")


def dump(rec, path):
    tmp = path + ".tmp"
    json.dump(rec, open(tmp, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
    os.replace(tmp, path)


def scenarios(design, c2):
    """(mechanism, pattern, replicate, proportions) per fold."""
    props = c2["proportions"]
    if design == "x20":
        return [("MCAR", "SG", 0, [0.0, 0.25])]
    out = []
    for mech, spec in c2["mechanisms"].items():
        for pat in spec["patterns"]:
            out.append((mech, pat, 0, props))
    lo, hi = c2["mask_replicates_secondary"]["replicates"]
    out += [("MCAR", "SG", rep, [0.25]) for rep in range(lo, hi + 1)]
    return out


def splits(X, d, cfg, R):
    for r in range(R):
        skf = StratifiedKFold(cfg["outer_folds"], shuffle=True, random_state=cfg["seed"] + r)
        for f, (tr, te) in enumerate(skf.split(X, d)):
            yield r, f, tr, te


def ibs_safe(S, t, d, grid, G):
    try:
        return ibs(S, t, d, grid, G)
    except IPCWSupportError as exc:
        return f"IPCWSupportError: {exc}"


def unoc_safe(lp, t, d, tau, G):
    try:
        return uno_c(lp, t, d, tau, G)
    except Exception as exc:                       # noqa: BLE001  (recorded, not hidden)
        return f"{type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["masks", "run"])
    ap.add_argument("--design", required=True, choices=["x5", "x20"])
    ap.add_argument("--trace", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freeze", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    verify_freeze(a.freeze, root)
    c2 = json.load(open(os.path.join(root, "config_step2a.json")))
    cfg = json.load(open(os.path.join(root, c2["step1_config"])))
    assert sha256(os.path.join(root, c2["step1_config"])) == c2["step1_config_sha256"]
    des = c2["designs"][a.design]
    R = des["repeats"]
    out = os.path.join(a.out, a.design); os.makedirs(out, exist_ok=True)
    df, emb = load_cohort(os.path.join(root, cfg["cohort"]["manifest"]), a.trace)
    t = df["PFI.time"].to_numpy(float); d = df["PFI"].astype(int).to_numpy()
    assert len(df) == 489 and d.sum() == 144
    X = df[COLS].reset_index(drop=True)
    pid = np.asarray(df.index)
    tau, grid = cfg["tau"], np.asarray(cfg["time_grid"], float)
    mask_file = os.path.join(out, f"masks_{a.design}.csv.gz")
    scen = scenarios(a.design, c2)

    # ---------------------------------------------------------------- phase masks
    if a.phase == "masks":
        recs = []
        for r, f, tr, te in splits(X, d, cfg, R):
            for mech, pat, rep, _ in scen:
                order = S2.mask_order(X.iloc[te], X.iloc[tr], pat, mech, r, f, rep, seed=c2["seed"],
                                      mar=c2["mechanisms"]["MAR"], mnar=c2["mechanisms"]["MNAR"])
                recs.append(pd.DataFrame({"repeat": r, "fold": f, "pattern": pat, "mechanism": mech, "replicate": rep,
                                          "rank": np.arange(len(te)), "pos": order, "patient": pid[te][order]}))
        M = pd.concat(recs, ignore_index=True)
        M.to_csv(mask_file, index=False, compression={"method": "gzip", "mtime": 0})
        h = sha256(mask_file)
        open(mask_file + ".sha256", "w").write(f"{h}  {os.path.basename(mask_file)}\n")
        print(f"masks {a.design}: {len(M)} rows, {M.groupby(['repeat','fold','pattern','mechanism','replicate']).ngroups} orders, sha256 {h}")
        return

    # ---------------------------------------------------------------- phase run
    h_saved = open(mask_file + ".sha256").read().split()[0]
    if sha256(mask_file) != h_saved:
        sys.exit("refusing to run: mask file differs from its saved hash")
    M = pd.read_csv(mask_file, dtype={"patient": str})
    orders = {k: g.sort_values("rank")["pos"].to_numpy() for k, g in M.groupby(["repeat", "fold", "pattern", "mechanism", "replicate"])}
    fa = pd.read_csv(os.path.join(root, des["fold_reference"]))
    load = lambda p, m: {(row["repeat"], row["fold"]): row for row in json.load(open(os.path.join(root, p, f"{m}.json")))["rows"]}
    ref = {m: load(des["prognostic_params_from"], m) for m in ("M1", "M3")}
    e4 = {}
    if a.design == "x5":
        for pat, name in c2["pattern_submodels"]["map"].items():
            rows = json.load(open(os.path.join(root, c2["pattern_submodels"]["params_from"], f"{name}.json")))["rows"]
            e4[pat] = {(row["repeat"], row["fold"]): row for row in rows}
    imp_cfg = c2["imputer"]
    schedule = [{"C": s["C"], "max_iter": s["max_iter"]} for s in imp_cfg["convergence_fallback"]]
    ck = os.path.join(out, "checkpoints"); os.makedirs(ck, exist_ok=True)
    import scipy, sklearn
    meta = {"design": a.design, "repeats": R, "config_step2a_sha256": sha256(os.path.join(root, "config_step2a.json")),
            "freeze_sha256": sha256(a.freeze), "mask_sha256": h_saved,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    t_all = time.time()
    for r, f, tr, te in splits(X, d, cfg, R):
        path = os.path.join(ck, f"r{r:02d}_f{f}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        rec = {"repeat": r, "fold": f, "n_train": len(tr), "n_test": len(te), "events_test": int(d[te].sum()),
               "events_test_le_tau": int(((d[te] == 1) & (t[te] <= tau)).sum())}
        # K2 folds
        refset = set(fa.query("repeat == @r and fold == @f")["patient"].astype(str))
        rec["K2_fold_equal_reference"] = bool(refset == set(pid[te].astype(str)))
        P.AUDIT = [("fold", np.asarray(X.index[te]))]
        G = KMCensoring(t[tr], d[tr])
        rec["ipcw_whole_fold"] = ipcw_support(G, t[te], d[te], tau)
        Xtr, Xte, etr, ete = X.iloc[tr], X.iloc[te].reset_index(drop=True), emb[tr], emb[te]
        # prognostic models: exact E1 / E7 x20 refits
        fitted, base = {}, {}
        for m in ("M1", "M3"):
            row = ref[m][(r, f)]
            params = ast.literal_eval(row[f"params_{m}"])
            pre, cox = P.fit_model(m, Xtr, etr, t[tr], d[tr], params, cfg)
            S0, lp0 = P.predict_surv(pre, cox, Xte, ete, grid)
            fitted[m], base[m] = (pre, cox), (S0, lp0)
            rec[f"repro_{m}"] = {"params": row[f"params_{m}"], "IBS_equal": bool(ibs(S0, t[te], d[te], grid, G) == row[f"IBS_{m}"]),
                                 "UnoC_equal": bool(uno_c(lp0, t[te], d[te], tau, G) == row[f"UnoC_{m}"]),
                                 "converged": bool(cox.converged_)}
        if not all(rec[f"repro_{m}"]["IBS_equal"] and rec[f"repro_{m}"]["UnoC_equal"] for m in ("M1", "M3")):
            rec["STOP"] = "prognostic model refit does not reproduce the stored IBS/Uno C bit for bit"
            dump(rec, path); sys.exit(f"STOP r{r} f{f}: {rec['STOP']}")
        # imputers (training rows only, no outcome)
        imps = {}
        for kind in ("clinical", "titan"):
            P.AUDIT.append(("fit", np.asarray(Xtr.index)))
            imps[kind] = S2.Imputer(kind, k_imp=imp_cfg["k_imp"], min_tss=cfg["tss_min_train"], schedule=schedule, tol=1e-6).fit(Xtr, etr)
        rec["imputer_info"] = {k: v.info() for k, v in imps.items()}
        rec["imputer_failed"] = {k: [s for s, i in v.info().items() if i["failed"]] for k, v in imps.items()}
        # all (s, g) cells for both prognostic models
        cells = {}
        for m in ("M1", "M3"):
            S12, LP12 = S2.combo_predict(*fitted[m], S2.masked_table(Xte, "SG"), ete, grid)
            cells[m] = (S12, LP12)
            rec[f"curves_cells_{m}"] = S2.check_curves(S12.reshape(-1, S12.shape[2]))
        pats = sorted({p for _, p, _, _ in scen})
        probs, mixes, rec["prob_checks"], rec["mix_checks"] = {}, {}, {}, {}
        for pat in pats:
            tab = S2.masked_table(Xte, pat)
            for kind, imp in imps.items():
                P12 = S2.combo_probs(imp, tab, ete, pat)
                probs[(kind, pat)] = P12
                rec["prob_checks"][f"{kind}_{pat}"] = S2.check_probs(P12)
                for m in ("M1", "M3"):
                    mixes[(m, kind, pat)] = S2.mix(P12, *cells[m])
                    rec["mix_checks"][f"{m}_{kind}_{pat}"] = S2.check_curves(mixes[(m, kind, pat)][0])
        # K7: altering the true masked values does not change any imputation probability
        rng7 = np.random.default_rng([c2["seed"], r, f, 77])
        alt = Xte.copy()
        alt["stage_group"] = rng7.choice(S2.STAGES, len(alt)).astype(object)
        alt["grade_model"] = rng7.choice(S2.GRADES, len(alt)).astype(object)
        alt["grade"] = alt["grade_model"]
        rec["K7_true_values_ignored"] = bool(all(
            np.array_equal(S2.combo_probs(imps[k], S2.masked_table(alt, "SG"), ete, "SG"), probs[(k, "SG")]) for k in imps))
        rec["K7_masked_cols_nan"] = bool(all(pd.isna(S2.masked_table(Xte, p)[c].to_numpy(object)).all()
                                             for p in pats for c in S2.MASK_COLS[p]))
        # pattern submodels (x5)
        subs = {}
        if e4:
            rec["K4"] = {}
            for pat in pats:
                name = c2["pattern_submodels"]["map"][pat]
                erow = e4[pat][(r, f)]
                subs_m = {}
                with use_ablation(name):
                    for m in ("M1", "M3"):
                        params = ast.literal_eval(erow[f"params_{m}"])
                        pre, cox = P.fit_model(m, Xtr, etr, t[tr], d[tr], params, cfg)
                        subs_m[m] = P.predict_surv(pre, cox, S2.masked_table(Xte, pat), ete, grid)
                subs[pat] = subs_m
                rec["K4"][pat] = {m: bool(ibs(subs_m[m][0], t[te], d[te], grid, G) == erow[f"IBS_{m}"]) for m in ("M1", "M3")}
        # K6 leakage audit
        log, P.AUDIT = P.AUDIT, None
        te_set = set(int(i) for i in log[0][1])
        rec["K6"] = {"fits": sum(1 for k, _ in log if k == "fit"),
                     "fits_with_test_rows": sum(1 for k, idx in log if k == "fit" and set(int(i) for i in idx) & te_set)}
        # scenarios
        rows = []
        tte, dte = t[te], d[te]
        for mech, pat, rep, props in scen:
            order = orders[(r, f, pat, mech, rep)]
            regen = S2.mask_order(X.iloc[te], Xtr, pat, mech, r, f, rep, seed=c2["seed"],
                                  mar=c2["mechanisms"]["MAR"], mnar=c2["mechanisms"]["MNAR"])
            k5_regen = bool(np.array_equal(order, regen))
            k5_perm = bool(np.array_equal(np.sort(order), np.arange(len(te))))
            for p in props:
                nm = S2.n_mask(p, len(te))
                m = np.zeros(len(te), bool); m[order[:nm]] = True
                row = {"mechanism": mech, "pattern": pat, "replicate": rep, "p": p, "n_mask": nm,
                       "masked_events": int(dte[m].sum()), "masked_events_le_tau": int(((dte == 1) & (tte <= tau) & m).sum()),
                       "K5_regenerated": k5_regen, "K5_permutation": k5_perm}
                preds = {}
                for cname, (mod, kind) in CONFIGS.items():
                    Sx, lpx = S2.assemble(*base[mod], *mixes[(mod, kind, pat)], m)
                    preds[cname] = (Sx, lpx)
                    row[f"IBS_{cname}"] = ibs(Sx, tte, dte, grid, G)
                    row[f"UnoC_{cname}"] = uno_c(lpx, tte, dte, tau, G)
                if subs and rep == 0:
                    for mod in ("M1", "M3"):
                        Sx, lpx = S2.assemble(*base[mod], *subs[pat][mod], m)
                        preds[f"{mod}pat"] = (Sx, lpx)
                        row[f"IBS_{mod}pat"] = ibs(Sx, tte, dte, grid, G)
                        row[f"UnoC_{mod}pat"] = uno_c(lpx, tte, dte, tau, G)
                for x, y in [("A", "B"), ("A", "D"), ("A", "C"), ("C", "D")]:
                    row[f"d{x}{y}"] = row[f"IBS_{x}"] - row[f"IBS_{y}"]
                if "IBS_M1pat" in row:
                    row["dPat_M1_M3"] = row["IBS_M1pat"] - row["IBS_M3pat"]
                if p == 0:
                    row["K3"] = {"A_eq_E1_M1": row["IBS_A"] == ref["M1"][(r, f)]["IBS_M1"] and row["UnoC_A"] == ref["M1"][(r, f)]["UnoC_M1"],
                                 "B_eq_E1_M1": row["IBS_B"] == ref["M1"][(r, f)]["IBS_M1"] and row["UnoC_B"] == ref["M1"][(r, f)]["UnoC_M1"],
                                 "C_eq_E1_M3": row["IBS_C"] == ref["M3"][(r, f)]["IBS_M3"] and row["UnoC_C"] == ref["M3"][(r, f)]["UnoC_M3"],
                                 "D_eq_E1_M3": row["IBS_D"] == ref["M3"][(r, f)]["IBS_M3"] and row["UnoC_D"] == ref["M3"][(r, f)]["UnoC_M3"],
                                 "dAB_exact_0": row["dAB"] == 0.0, "dCD_exact_0": row["dCD"] == 0.0}
                if nm > 0:
                    row["ipcw_masked"] = ipcw_support(G, tte[m], dte[m], tau)
                    for cname in preds:
                        row[f"mIBS_{cname}"] = ibs_safe(preds[cname][0][m], tte[m], dte[m], grid, G)
                        row[f"mUnoC_{cname}"] = unoc_safe(preds[cname][1][m], tte[m], dte[m], tau, G)
                    if all(isinstance(row[f"mIBS_{c}"], float) for c in "ABCD"):
                        for x, y in [("A", "B"), ("A", "D"), ("A", "C"), ("C", "D")]:
                            row[f"md{x}{y}"] = row[f"mIBS_{x}"] - row[f"mIBS_{y}"]
                        row["K11_residual"] = abs(row["dAB"] - nm / len(te) * row["mdAB"])
                        row["K11_residual_CD"] = abs(row["dCD"] - nm / len(te) * row["mdCD"])
                    if mech == "MCAR" and pat == "SG" and p == 0.25 and rep == 0:
                        row["logloss"] = {}
                        for kind in imps:
                            row["logloss"][f"{kind}_masked"] = S2.logloss_marginals(probs[(kind, "SG")][m], Xte.iloc[np.flatnonzero(m)])
                            row["logloss"][f"{kind}_whole_fold"] = S2.logloss_marginals(probs[(kind, "SG")], Xte)
                rows.append(row)
        rec["rows"] = rows
        rec["sec"] = round(time.time() - t0, 1)
        dump(rec, path)
        print(f"{a.design} r{r} f{f}: {rec['sec']} s, K6 {rec['K6']}, imputer failed {rec['imputer_failed']}", flush=True)
    meta.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_sec": round(time.time() - t_all, 1)})
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
