#!/usr/bin/env python3
"""
OncoPredict AI - Step 0 FINAL (TCGA-KIRC). No model is trained; PFI outcomes are used only to count
events and censoring (descriptive), never to fit or select anything.

Implements every cohort exclusion in code and writes:
  20_kirc_attrition.csv            sequential attrition with PFI events
  21_kirc_cohort_manifest.csv      one row per TCGA-CDR KIRC patient: inclusion flag, reason, IDs, covariates
  22_kirc_temporal_alignment.csv   procurement / collection / diagnosis-offset / pre-treatment checks
  23_kirc_c4_variants.csv          C4 matching variants on the final cohort (3-fold and 5-fold, 20 repeats)
  24_kirc_c4_replication_498.csv   replication of the ChatGPT numbers (complete case, before neoadjuvant exclusion)
  25_kirc_fixed_S_derangements_<rule>.csv  per outer fold: |S|, events in S, sampler diagnostics, pairwise balance
  26_kirc_ibs_support_<rule>.csv   IPCW support at the time horizons in outer, inner and S sets (+ 26b per fold)
  27_kirc_censoring_descriptive.csv censoring KM by stage and diagnosis-year tertile
  28_input_sha256.csv              SHA-256 of every input file
  29_run_settings.json             seeds, repeats, horizon, common time grid, GDC query
  30_kirc_sensitivity_cohorts.csv  sizes and events of the pre-specified sensitivity cohorts

Usage: python step0_final.py --inputs <inputs dir> --gdc <gdc_kirc_cases_samples.json> --out <dir>
Requires step0_audit.py and controls.py in the same folder.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step0_audit as A   # noqa: E402
import controls as C      # noqa: E402

SEED = 2026
REPEATS = 20
TAU = 1095                                  # primary horizon (fixed after Step 0 review); 1460 is a sensitivity horizon
HORIZONS = [730, 1095, 1460]
GRID = np.append(np.arange(30, TAU, 30), TAU)   # common IBS grid: 30, 60, ..., 1080, 1095 (tau is the last point)
GRADE_MODEL = {"G1": "G1-2", "G2": "G1-2", "G3": "G3", "G4": "G4"}
GRADE_2 = {"G1": "G1-2", "G2": "G1-2", "G3": "G3-4", "G4": "G3-4"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def km_at(time, event, grid):
    t, e = np.asarray(time, float), np.asarray(event, int)
    s, surv = 1.0, []
    ut = np.unique(t[e == 1])
    steps = []
    for u in ut:
        s *= 1 - ((t == u) & (e == 1)).sum() / (t >= u).sum()
        steps.append((u, s))
    for g in grid:
        v = [sv for u, sv in steps if u <= g]
        surv.append(v[-1] if v else 1.0)
    return np.array(surv)


# ----------------------------------------------------------------------------- GDC metadata
def load_gdc(path):
    g = json.load(open(path))
    rows, treat = [], []
    for h in g["hits"]:
        pid = h["submitter_id"]
        dg = h.get("diagnoses") or []
        prim = [d for d in dg if d.get("diagnosis_is_primary_disease") is True] or dg[:1]
        d0 = prim[0] if prim else {}
        dx_samples = [s for s in h.get("samples") or []
                      if any("-DX" in sl["submitter_id"] for po in s.get("portions") or [] for sl in po.get("slides") or [])
                      and s["submitter_id"][13:15] == "01"]
        s01a = [s for s in h.get("samples") or [] if s["submitter_id"].endswith("-01A")]
        for d in dg:
            for t in d.get("treatments") or []:
                treat.append({"patient": pid, **{k: t.get(k) for k in ["treatment_type", "treatment_or_therapy",
                                                                         "days_to_treatment_start"]}})
        rows.append({"patient": pid,
                     "gdc_n_diagnoses": len(dg),
                     "gdc_primary_days_to_diagnosis": d0.get("days_to_diagnosis"),
                     "gdc_prior_treatment": d0.get("prior_treatment"),
                     "gdc_dx_sample": dx_samples[0]["submitter_id"] if dx_samples else None,
                     "gdc_dx_days_to_procurement": dx_samples[0].get("days_to_sample_procurement") if dx_samples else None,
                     "gdc_dx_days_to_collection": dx_samples[0].get("days_to_collection") if dx_samples else None,
                     "gdc_01A_days_to_collection": s01a[0].get("days_to_collection") if s01a else None})
    df = pd.DataFrame(rows).set_index("patient")
    tr = pd.DataFrame(treat)
    pre = tr[(tr["treatment_or_therapy"] == "yes") & (pd.to_numeric(tr["days_to_treatment_start"], errors="coerce") < 0)]
    df["gdc_n_treatments_before_dx"] = pre.groupby("patient").size().reindex(df.index).fillna(0).astype(int)
    return df, {"retrieved_utc": g.get("retrieved_utc"), "query_url": g.get("query_url")}


# ----------------------------------------------------------------------------- cohort
def build_cohort(inp, gdc_path):
    cdr, tss_names = A.load_cdr(inp)
    cb = A.load_cbio(os.path.join(inp, "cbio"))
    tr = A.load_trace(inp)
    tr = tr[tr["type"] == "KIRC"]
    pe = A.patient_embeddings(tr).set_index("patient")
    prim_dx = tr[(tr.sample_code == "01") & (tr.slide_kind == "DX")]
    slides = prim_dx.groupby("patient").agg(dx_slide_ids=("slide_id", lambda s: ";".join(sorted(s))),
                                            gdc_file_ids=("gdc_file_id", lambda s: ";".join(sorted(s))))
    clin, core, ext = A.build_clinical(cdr, cb, "KIRC")
    c = cdr[cdr["type"] == "KIRC"]
    pt = cb["KIRC"].reindex(c.index)
    gdc, gmeta = load_gdc(gdc_path)

    m = clin[["age", "sex", "stage_group", "grade"]].copy()
    m["grade_model"] = m["grade"].map(GRADE_MODEL)
    m["grade_group2"] = m["grade"].map(GRADE_2)
    m = m.join(c[["PFI", "PFI.time", "OS", "OS.time", "Redaction"]])
    m["tss_code"] = m.index.str.split("-").str[1]
    m["institution"] = m["tss_code"].map(tss_names["source_site"])
    m = m.join(slides).join(pe[["n_dx_slides"]])
    m["neoadjuvant_cbio"] = pt["HISTORY_NEOADJUVANT_TRTYN"]
    m["prior_dx_cbio"] = pt["PRIOR_DX"]
    m["days_to_initial_dx_cbio"] = pd.to_numeric(pt["DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS"], errors="coerce")
    m = m.join(gdc)
    # prediction time t0: day of procurement of the diagnostic FFPE sample (GDC), relative to diagnosis
    m["t0_days"] = pd.to_numeric(m["gdc_dx_days_to_procurement"], errors="coerce")

    steps = [
        ("TCGA-CDR KIRC", pd.Series(True, index=m.index)),
        ("TRACE TITAN embedding (primary tumour 01, DX)", m["n_dx_slides"].notna()),
        ("not redacted in CDR", m["Redaction"].isna()),
        ("PFI and PFI.time present", m["PFI"].notna() & m["PFI.time"].notna()),
        ("PFI.time > 0", m["PFI.time"] > 0),
        ("no neoadjuvant therapy (cBioPortal = Yes excluded)", m["neoadjuvant_cbio"] != "Yes"),
        ("DX procurement day known", m["t0_days"].notna()),
        ("PFI.time > t0 (no event/censoring before slide)", m["PFI.time"] > m["t0_days"].fillna(np.inf)),
        ("complete case: age, sex, stage, model grade", m[["age", "sex", "stage_group", "grade_model"]].notna().all(1)),
    ]
    keep = pd.Series(True, index=m.index)
    reason = pd.Series("", index=m.index)
    att = []
    for name, cond in steps:
        newly = keep & ~cond
        reason[newly] = name
        keep &= cond
        att.append({"step": name, "patients": int(keep.sum()), "PFI_events": int(m.loc[keep, "PFI"].sum()),
                    "OS_events": int(m.loc[keep, "OS"].sum()), "removed_here": int(newly.sum())})
    m["included"] = keep
    m["exclusion_reason"] = reason.where(~keep, "")
    return m, pd.DataFrame(att), gmeta


def temporal_table(m):
    f = m[m["included"]]
    rows = []
    for label, d in [("all CDR KIRC (537)", m), ("final cohort", f)]:
        rows += [
            (label, "cBio DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS missing", int(d["days_to_initial_dx_cbio"].isna().sum())),
            (label, "cBio DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS = 0", int((d["days_to_initial_dx_cbio"] == 0).sum())),
            (label, "cBio DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS != 0", int((d["days_to_initial_dx_cbio"].notna() & (d["days_to_initial_dx_cbio"] != 0)).sum())),
            (label, "GDC primary days_to_diagnosis missing", int(pd.to_numeric(d["gdc_primary_days_to_diagnosis"], errors="coerce").isna().sum())),
            (label, "GDC primary days_to_diagnosis = 0", int((pd.to_numeric(d["gdc_primary_days_to_diagnosis"], errors="coerce") == 0).sum())),
            (label, "GDC primary days_to_diagnosis != 0", int((pd.to_numeric(d["gdc_primary_days_to_diagnosis"], errors="coerce").fillna(0) != 0).sum())),
            (label, "GDC DX sample days_to_sample_procurement missing", int(d["t0_days"].isna().sum())),
            (label, "GDC DX sample days_to_sample_procurement = 0", int((d["t0_days"] == 0).sum())),
            (label, "GDC DX sample days_to_sample_procurement > 0", int((d["t0_days"] > 0).sum())),
            (label, "GDC DX sample days_to_collection present", int(d["gdc_dx_days_to_collection"].notna().sum())),
            (label, "GDC 01A (frozen) days_to_collection present", int(d["gdc_01A_days_to_collection"].notna().sum())),
            (label, "GDC 01A days_to_collection median (days)", float(pd.to_numeric(d["gdc_01A_days_to_collection"], errors="coerce").median())),
            (label, "cBio neoadjuvant = Yes", int((d["neoadjuvant_cbio"] == "Yes").sum())),
            (label, "cBio neoadjuvant = No", int((d["neoadjuvant_cbio"] == "No").sum())),
            (label, "cBio neoadjuvant missing/unknown", int((~d["neoadjuvant_cbio"].isin(["Yes", "No"])).sum())),
            (label, "GDC prior_treatment = Yes", int((d["gdc_prior_treatment"] == "Yes").sum())),
            (label, "GDC prior_treatment = No", int((d["gdc_prior_treatment"] == "No").sum())),
            (label, "GDC prior_treatment missing/other", int((~d["gdc_prior_treatment"].isin(["Yes", "No"])).sum())),
            (label, "GDC >=1 treatment started before diagnosis", int((d["gdc_n_treatments_before_dx"] > 0).sum())),
            (label, "cBio PRIOR_DX starts with Yes", int(d["prior_dx_cbio"].astype(str).str.startswith("Yes").sum())),
            (label, "PFI events <= 30 d", int(((d["PFI"] == 1) & (d["PFI.time"] <= 30)).sum())),
            (label, "PFI events <= 90 d", int(((d["PFI"] == 1) & (d["PFI.time"] <= 90)).sum())),
        ]
    return pd.DataFrame(rows, columns=["set", "check", "value"])


# ----------------------------------------------------------------------------- C4 feasibility
def c4_table(d, rules, folds_list=(3, 5), repeats=REPEATS, seed=SEED):
    d = d.reset_index(drop=True)
    y = d["PFI"].astype(int).to_numpy()
    mats = {r: C.compat(d, r) for r in rules}
    rows = []
    for k in folds_list:
        for r in rules:
            cov, pat, ev = [], [], []
            for rep in range(repeats):
                p_, e_ = 0, 0
                for _, te in StratifiedKFold(k, shuffle=True, random_state=seed + rep).split(d, y):
                    S = C.fixed_subset(mats[r][np.ix_(te, te)])
                    cov.append(len(S) / len(te)); p_ += len(S); e_ += int(y[te][S].sum())
                pat.append(p_); ev.append(e_)
            cov = np.array(cov) * 100
            rows.append({"folds": k, "rule": r, "coverage_mean_pct": round(cov.mean(), 1),
                         "coverage_p5_pct": round(np.percentile(cov, 5), 1), "coverage_p95_pct": round(np.percentile(cov, 95), 1),
                         "S_patients_per_cv_pass": round(np.mean(pat), 1), "S_PFI_events_per_cv_pass": round(np.mean(ev), 1),
                         "S_PFI_events_per_fold": round(np.mean(ev) / k, 1)})
    return pd.DataFrame(rows)


def derangement_diagnostics(d, primary="C4", B=50, repeats=REPEATS, seed=SEED):
    d = d.reset_index(drop=True)
    y = d["PFI"].astype(int).to_numpy()
    M4 = C.compat(d, primary)
    rows = []
    for rep in range(repeats):
        for f, (_, te) in enumerate(StratifiedKFold(3, shuffle=True, random_state=seed + rep).split(d, y)):
            S = te[C.fixed_subset(M4[np.ix_(te, te)])]
            dS = d.iloc[S].reset_index(drop=True)
            n = len(S)
            rng = np.random.default_rng([seed, rep, f])
            blocks = [np.flatnonzero(dS["tss_code"].values == t) for t in dS["tss_code"].unique()]
            draws = {"C1": (C.sample_C1(n, B, rng), 1.0),
                     "C2": (C.sample_C2(blocks, n, B, rng), 1.0)}
            c3 = "C3_sex" if primary == "C4_sex" else "C3"
            for k in [c3, primary]:
                mk = C.compat(dS, k)
                draws[k] = C.sample_mcmc(mk, B, rng)
            # second C4 chain from a different start (diagnostic)
            mk4 = C.compat(dS, primary)
            chain2, _ = C.sample_mcmc(mk4, B, np.random.default_rng([seed, rep, f, 99]))
            for k, (perms, acc) in draws.items():
                mk = C.compat(dS, k)
                valid = all(C.check_derangement(p, mk) for p in perms)
                bal = pd.DataFrame([C.pair_balance(dS, p) for p in perms]).mean()
                row = {"repeat": rep, "fold": f, "control": k, "test_n": len(te), "S_n": n,
                       "S_PFI_events": int(y[S].sum()), "S_tss_blocks": len(blocks),
                       "draws": len(perms), "distinct_derangements": len({tuple(p) for p in perms}),
                       "mcmc_acceptance": round(acc, 3), "all_valid": valid, **bal.round(2).to_dict()}
                if k == primary:
                    row["chain2_mean_abs_dage"] = round(pd.DataFrame([C.pair_balance(dS, p) for p in chain2])["mean_abs_dage"].mean(), 2)
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- IBS support
def ibs_support(d, primary="C4", repeats=REPEATS, seed=SEED):
    d = d.reset_index(drop=True)
    y = d["PFI"].astype(int).to_numpy()
    t = d["PFI.time"].to_numpy(float)
    M4 = C.compat(d, primary)
    rec = []
    for rep in range(repeats):
        for f, (tr, te) in enumerate(StratifiedKFold(3, shuffle=True, random_state=seed + rep).split(d, y)):
            G = km_at(t[tr], 1 - y[tr], HORIZONS)
            S = te[C.fixed_subset(M4[np.ix_(te, te)])]
            row = {"repeat": rep, "fold": f}
            for h, gv in zip(HORIZONS, G):
                row[f"outer_train_G_{h}"] = gv
                row[f"outer_test_at_risk_{h}"] = int((t[te] >= h).sum())
                row[f"S_at_risk_{h}"] = int((t[S] >= h).sum())
            row["outer_test_max_time"] = t[te].max()
            row["grid_points_beyond_test_max"] = int((GRID > t[te].max()).sum())
            inner_G, inner_r = {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}
            for itr, iva in StratifiedKFold(5, shuffle=True, random_state=seed + 1000 * rep + f).split(tr, y[tr]):
                Gi = km_at(t[tr][itr], 1 - y[tr][itr], HORIZONS)
                for h, gv in zip(HORIZONS, Gi):
                    inner_G[h].append(gv); inner_r[h].append(int((t[tr][iva] >= h).sum()))
            for h in HORIZONS:
                row[f"inner_train_G_{h}_min"] = min(inner_G[h]); row[f"inner_val_at_risk_{h}_min"] = min(inner_r[h])
            rec.append(row)
    per = pd.DataFrame(rec)
    summ = []
    for h in HORIZONS:
        for col in [f"outer_train_G_{h}", f"outer_test_at_risk_{h}", f"S_at_risk_{h}",
                    f"inner_train_G_{h}_min", f"inner_val_at_risk_{h}_min"]:
            summ.append({"horizon_days": h, "quantity": col.replace(f"_{h}", ""), "min": round(per[col].min(), 3),
                         "median": round(per[col].median(), 3), "max": round(per[col].max(), 3)})
    summ.append({"horizon_days": TAU, "quantity": "folds where a grid point exceeds the test max time",
                 "min": int((per["grid_points_beyond_test_max"] > 0).sum()), "median": None, "max": None})
    return per, pd.DataFrame(summ)


def censoring_descriptive(d):
    rows = []
    g_all = km_at(d["PFI.time"], 1 - d["PFI"], HORIZONS)
    rows.append({"group": "all", "n": len(d), **{f"G_{h}": round(v, 3) for h, v in zip(HORIZONS, g_all)}})
    for col in ["stage_group"]:
        for k, sub in d.groupby(col):
            v = km_at(sub["PFI.time"], 1 - sub["PFI"], HORIZONS)
            rows.append({"group": f"{col}={k}", "n": len(sub), **{f"G_{h}": round(x, 3) for h, x in zip(HORIZONS, v)}})
    yr = d["dx_year"]
    for k, sub in d.groupby(pd.qcut(yr, 3, duplicates="drop"), observed=True):
        v = km_at(sub["PFI.time"], 1 - sub["PFI"], HORIZONS)
        rows.append({"group": f"dx_year {k}", "n": len(sub), **{f"G_{h}": round(x, 3) for h, x in zip(HORIZONS, v)}})
    return pd.DataFrame(rows)


def sensitivity_cohorts(f):
    sets = {
        "primary (complete case)": f,
        "exclude neoadjuvant unknown/missing": f[f["neoadjuvant_cbio"].isin(["No"])],
        "exclude GDC prior_treatment = Yes": f[f["gdc_prior_treatment"] != "Yes"],
        "exclude GDC treatment before diagnosis": f[f["gdc_n_treatments_before_dx"] == 0],
        "exclude all three": f[f["neoadjuvant_cbio"].isin(["No"]) & (f["gdc_prior_treatment"] != "Yes")
                               & (f["gdc_n_treatments_before_dx"] == 0)],
        "stage I-III": f[f["stage_group"].isin(["I", "II", "III"])],
        "landmark 90 d (PFI.time > 90)": f[f["PFI.time"] > 90],
        "no prior malignancy (cBio PRIOR_DX)": f[~f["prior_dx_cbio"].astype(str).str.startswith("Yes")],
    }
    return pd.DataFrame([{"cohort": k, "patients": len(v), "PFI_events": int(v["PFI"].sum()),
                          "OS_events": int(v["OS"].sum())} for k, v in sets.items()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--gdc", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = []
    for root, _, fs in os.walk(a.inputs):
        for fn in fs:
            p = os.path.join(root, fn)
            files.append({"file": os.path.relpath(p, a.inputs), "bytes": os.path.getsize(p), "sha256": sha256(p)})
    files.append({"file": os.path.basename(a.gdc), "bytes": os.path.getsize(a.gdc), "sha256": sha256(a.gdc)})
    pd.DataFrame(files).sort_values("file").to_csv(f"{a.out}/28_input_sha256.csv", index=False)

    m, att, gmeta = build_cohort(a.inputs, a.gdc)
    att.to_csv(f"{a.out}/20_kirc_attrition.csv", index=False)
    cdr, _ = A.load_cdr(a.inputs)
    m["dx_year"] = cdr.loc[m.index, "initial_pathologic_dx_year"]
    cols = ["included", "exclusion_reason", "tss_code", "institution", "dx_slide_ids", "gdc_file_ids", "n_dx_slides",
            "age", "sex", "stage_group", "grade", "grade_model", "PFI", "PFI.time", "OS", "OS.time", "t0_days",
            "neoadjuvant_cbio", "gdc_prior_treatment", "gdc_n_treatments_before_dx", "prior_dx_cbio", "dx_year"]
    m[cols].to_csv(f"{a.out}/21_kirc_cohort_manifest.csv", index_label="patient")
    temporal_table(m).to_csv(f"{a.out}/22_kirc_temporal_alignment.csv", index=False)

    f = m[m["included"]].copy()
    f["PFI"] = f["PFI"].astype(int)
    rules = ["C4_nograde", "C4_grade2", "C4", "C4_sex", "C4_exactgrade_sex"]
    c4_table(f, rules).to_csv(f"{a.out}/23_kirc_c4_variants.csv", index=False)

    # replication: complete case before the neoadjuvant exclusion (498 expected)
    rep = m[(m["n_dx_slides"].notna()) & m["Redaction"].isna() & m["PFI"].notna() & (m["PFI.time"] > 0)
            & m[["age", "sex", "stage_group", "grade_model"]].notna().all(1)].copy()
    rep["PFI"] = rep["PFI"].astype(int)
    r = c4_table(rep, ["C4", "C4_sex"], folds_list=(3,))
    r.insert(0, "cohort_n", len(rep)); r.insert(1, "cohort_PFI_events", int(rep["PFI"].sum()))
    r.to_csv(f"{a.out}/24_kirc_c4_replication_498.csv", index=False)

    # primary candidate C4_sex (full baseline: TSS + stage + model grade + sex + age +-10) and C4 (without sex)
    for prim in ["C4_sex", "C4"]:
        dg = derangement_diagnostics(f, primary=prim)
        dg.to_csv(f"{a.out}/25_kirc_fixed_S_derangements_{prim}.csv", index=False)
        per, summ = ibs_support(f, primary=prim)
        per.to_csv(f"{a.out}/26b_kirc_ibs_support_per_fold_{prim}.csv", index=False)
        summ.to_csv(f"{a.out}/26_kirc_ibs_support_{prim}.csv", index=False)
    censoring_descriptive(f).to_csv(f"{a.out}/27_kirc_censoring_descriptive.csv", index=False)
    sensitivity_cohorts(f).to_csv(f"{a.out}/30_kirc_sensitivity_cohorts.csv", index=False)
    json.dump({"gdc": gmeta, "seed": SEED, "repeats": REPEATS, "tau": TAU, "grid_days": GRID.tolist()},
              open(f"{a.out}/29_run_settings.json", "w"), indent=1)
    return m, att


if __name__ == "__main__":
    main()
