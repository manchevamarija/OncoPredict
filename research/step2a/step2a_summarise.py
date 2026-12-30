#!/usr/bin/env python3
"""
STEP 2A summariser: reads the per-fold checkpoints of step2a_run.py and writes
  per_fold_{design}.csv, checks.json (K1-K11 verdicts), primary.csv, secondary.csv, masked_subgroup.csv,
  mask_variability.csv (+ per-replicate values), x20_primary.csv, imputer_diagnostics.csv.
Intervals: approximate Nadeau-Bengio 95% (STEP 1 rule), no multiplicity correction; all but the primary
contrast are descriptive.

Usage: python step2a_summarise.py --out step2a_outputs
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncopredict.pipeline import nadeau_bengio  # noqa: E402

CONTRASTS = ["dAB", "dAD", "dAC", "dCD"]


def load(out, design):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, design, "checkpoints", "*.json")))]
    rows = []
    for rec in recs:
        for row in rec.get("rows", []):
            flat = {"repeat": rec["repeat"], "fold": rec["fold"], "n_train": rec["n_train"], "n_test": rec["n_test"]}
            flat.update({k: v for k, v in row.items() if not isinstance(v, dict)})
            rows.append(flat)
    return recs, pd.DataFrame(rows)


def summ(x, ntr, nte):
    x = np.asarray(x, float)
    m, lo, hi = nadeau_bengio(x, ntr, nte)
    sd = x.std(ddof=1)
    return {"mean": m, "nb_lo": lo, "nb_hi": hi, "sd": sd, "d": m / sd if sd > 0 else np.nan,
            "folds_gt0": int((x > 0).sum()), "folds": len(x)}


def checks(recs, df, design):
    c = {}
    c["K2_folds_equal_reference"] = all(r["K2_fold_equal_reference"] for r in recs)
    c["repro_prognostic_bit_exact"] = all(r[f"repro_{m}"]["IBS_equal"] and r[f"repro_{m}"]["UnoC_equal"] for r in recs for m in ("M1", "M3"))
    k3 = [row["K3"] for r in recs for row in r["rows"] if "K3" in row]
    c["K3_p0_all_folds"] = {k: all(x[k] for x in k3) for k in k3[0]} if k3 else "missing"
    c["K3_n_folds"] = len(k3)
    if design == "x5":
        c["K4_p1_pattern_submodels_equal_E4"] = {pat: {m: all(r["K4"][pat][m] for r in recs) for m in ("M1", "M3")} for pat in recs[0]["K4"]}
    c["K5_masks_regenerated_identical"] = bool(df["K5_regenerated"].all())
    c["K5_masks_are_permutations"] = bool(df["K5_permutation"].all())
    c["K5_exact_counts"] = bool((df["n_mask"] == (df["p"] * df["n_test"]).round().astype(int)).all())
    nest = df[df["replicate"] == 0].groupby(["repeat", "fold", "mechanism", "pattern"])["n_mask"].apply(lambda s: list(s) == sorted(s)).all()
    c["K5_nested_counts_increasing"] = bool(nest)
    c["K6_fits"] = int(sum(r["K6"]["fits"] for r in recs))
    c["K6_fits_with_test_rows"] = int(sum(r["K6"]["fits_with_test_rows"] for r in recs))
    c["K7_true_values_ignored"] = all(r["K7_true_values_ignored"] for r in recs)
    c["K7_masked_cols_nan"] = all(r["K7_masked_cols_nan"] for r in recs)
    errs = [v for col in df.columns if col.startswith("mIBS_") for v in df[col] if isinstance(v, str)]
    c["K8_whole_fold_ipcw_min_G_needed"] = float(min(r["ipcw_whole_fold"]["G_min_needed"] for r in recs))
    c["K8_masked_subgroup_ipcw_errors"] = len(errs)
    c["K9_prognostic_converged"] = all(r[f"repro_{m}"]["converged"] for r in recs for m in ("M1", "M3"))
    c["K9_imputer_failed_fits"] = [(r["repeat"], r["fold"], r["imputer_failed"]) for r in recs if any(r["imputer_failed"].values())]
    steps = {}
    for r in recs:
        for kind, inf in r["imputer_info"].items():
            for sub, i in inf.items():
                key = f"{kind}_{sub}_final_step"
                steps.setdefault(key, []).append(i["steps"][-1]["step"])
    c["K9_imputer_final_step_counts"] = {k: dict(pd.Series(v).value_counts().sort_index()) for k, v in steps.items()}
    c["prob_checks_ok"] = all(v["ok"] for r in recs for v in r["prob_checks"].values())
    c["prob_max_abs_sum_minus_1"] = max(v["max_abs_sum_minus_1"] for r in recs for v in r["prob_checks"].values())
    c["mixture_curves_ok"] = all(v["ok"] for r in recs for v in r["mix_checks"].values())
    c["cell_curves_ok"] = all(r[f"curves_cells_{m}"]["ok"] for r in recs for m in ("M1", "M3"))
    if "K11_residual" in df:
        c["K11_max_residual_AB"] = float(df["K11_residual"].max())
        c["K11_max_residual_CD"] = float(df["K11_residual_CD"].max())
        c["K11_ok"] = bool(df["K11_residual"].max() <= 1e-12 and df["K11_residual_CD"].max() <= 1e-12)
    c["absent_classes"] = sorted({(r["repeat"], r["fold"], kind, sub, tuple(i["absent_classes"]))
                                  for r in recs for kind, inf in r["imputer_info"].items() for sub, i in inf.items() if i["absent_classes"]})
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = a.out
    allchecks = {}
    recs5, d5 = load(out, "x5")
    d5.to_csv(os.path.join(out, "per_fold_x5.csv"), index=False)
    allchecks["x5"] = checks(recs5, d5, "x5")
    ntr, nte = d5["n_train"].mean(), d5["n_test"].mean()
    base = d5[d5["replicate"] == 0]

    # primary
    pr = base.query("mechanism == 'MCAR' and pattern == 'SG' and p == 0.25")
    assert len(pr) == 15
    prim = [{"quantity": "Delta_AB = IBS(A) - IBS(B)", **summ(pr["dAB"], ntr, nte)}]
    for cfgname in "ABCD":
        prim.append({"quantity": f"IBS({cfgname})", **summ(pr[f"IBS_{cfgname}"], ntr, nte)})
    pd.DataFrame(prim).to_csv(os.path.join(out, "primary.csv"), index=False)

    # secondary: every scenario, contrasts, cost of missingness, pattern submodels
    p0 = base[base["p"] == 0].drop_duplicates(["repeat", "fold"]).set_index(["repeat", "fold"])
    sec = []
    for (mech, pat, p), g in base[base["p"] > 0].groupby(["mechanism", "pattern", "p"]):
        g = g.set_index(["repeat", "fold"]).sort_index()
        q = {}
        for c in CONTRASTS:
            q[f"{c} (IBS diff)"] = g[c]
        for cfgname, mod in zip("ABCD", ["A", "A", "C", "C"]):
            q[f"cost of missingness {cfgname}"] = g[f"IBS_{cfgname}"] - p0.loc[g.index, f"IBS_{mod}"]
        if "dPat_M1_M3" in g:
            q["pattern submodels M1'-M3'"] = g["dPat_M1_M3"]
            q["cost of missingness M1 pattern"] = g["IBS_M1pat"] - p0.loc[g.index, "IBS_A"]
            q["cost of missingness M3 pattern"] = g["IBS_M3pat"] - p0.loc[g.index, "IBS_C"]
        for name, x in q.items():
            sec.append({"mechanism": mech, "pattern": pat, "p": p, "quantity": name, **summ(x, ntr, nte)})
        for cfgname in "ABCD":
            sec.append({"mechanism": mech, "pattern": pat, "p": p, "quantity": f"UnoC {cfgname}", **summ(g[f"UnoC_{cfgname}"], ntr, nte)})
    pd.DataFrame(sec).to_csv(os.path.join(out, "secondary.csv"), index=False)

    # masked subgroup (descriptive)
    ms = []
    for (mech, pat, p), g in base[base["p"] > 0].groupby(["mechanism", "pattern", "p"]):
        ev = g["masked_events_le_tau"]
        rec = {"mechanism": mech, "pattern": pat, "p": p, "n_mask": int(g["n_mask"].iloc[0]),
               "events_le_tau_mean": ev.mean(), "events_le_tau_min": int(ev.min()), "events_le_tau_max": int(ev.max()),
               "events_total_mean": g["masked_events"].mean(), "folds_lt5_events": int((ev < 5).sum())}
        for c in CONTRASTS:
            if f"m{c}" in g:
                x = g[f"m{c}"].astype(float)
                s = summ(x, ntr, nte)
                rec.update({f"m{c}_mean": s["mean"], f"m{c}_nb_lo": s["nb_lo"], f"m{c}_nb_hi": s["nb_hi"], f"m{c}_folds_gt0": s["folds_gt0"]})
        ms.append(rec)
    pd.DataFrame(ms).to_csv(os.path.join(out, "masked_subgroup.csv"), index=False)

    # 100 masks (descriptive stability; not independent patients or CV repeats)
    mv = d5.query("mechanism == 'MCAR' and pattern == 'SG' and p == 0.25 and replicate >= 1")
    per_rep = mv.groupby("replicate")[["dAB", "dAD", "dAC", "dCD"]].mean()
    per_rep.to_csv(os.path.join(out, "mask_variability_per_replicate.csv"))
    var = []
    for c in CONTRASTS:
        x = per_rep[c]
        var.append({"quantity": c, "replicates": len(x), "mean": x.mean(), "median": x.median(), "sd": x.std(ddof=1),
                    "p2.5": x.quantile(0.025), "p97.5": x.quantile(0.975), "share_gt0": float((x > 0).mean()),
                    "primary_mask_replicate0": float(pr[c].mean())})
    pd.DataFrame(var).to_csv(os.path.join(out, "mask_variability.csv"), index=False)

    # imputer diagnostics
    diag = []
    for r in recs5:
        for kind, inf in r["imputer_info"].items():
            for sub, i in inf.items():
                diag.append({"repeat": r["repeat"], "fold": r["fold"], "imputer": kind, "submodel": sub,
                             "train_logloss": i["train_logloss"], "final_step": i["steps"][-1]["step"],
                             "n_iter": i["steps"][-1]["n_iter"], "failed": i["failed"]})
        row = [x for x in r["rows"] if x.get("logloss")][0]
        for key, v in row["logloss"].items():
            for q, val in v.items():
                diag.append({"repeat": r["repeat"], "fold": r["fold"], "imputer": key, "submodel": "oof_" + q, "oof_logloss": val})
    D = pd.DataFrame(diag)
    D.to_csv(os.path.join(out, "imputer_diagnostics_per_fold.csv"), index=False)
    agg = D.groupby(["imputer", "submodel"]).agg(train_logloss=("train_logloss", "mean"), oof_logloss=("oof_logloss", "mean"),
                                                 oof_sd=("oof_logloss", "std"), failed=("failed", "sum")).reset_index()
    agg.to_csv(os.path.join(out, "imputer_diagnostics.csv"), index=False)

    # x20
    if glob.glob(os.path.join(out, "x20", "checkpoints", "*.json")):
        recs20, d20 = load(out, "x20")
        d20.to_csv(os.path.join(out, "per_fold_x20.csv"), index=False)
        allchecks["x20"] = checks(recs20, d20, "x20")
        g = d20[d20["p"] == 0.25]
        n2, t2 = d20["n_train"].mean(), d20["n_test"].mean()
        x20 = [{"quantity": c, **summ(g[c], n2, t2)} for c in CONTRASTS]
        x20 += [{"quantity": f"IBS({k})", **summ(g[f"IBS_{k}"], n2, t2)} for k in "ABCD"]
        pd.DataFrame(x20).to_csv(os.path.join(out, "x20_primary.csv"), index=False)
    json.dump(allchecks, open(os.path.join(out, "checks.json"), "w"), indent=1, default=str)
    print(json.dumps(allchecks, indent=1, default=str)[:6000])
    print(pd.DataFrame(prim).to_string())


if __name__ == "__main__":
    main()
