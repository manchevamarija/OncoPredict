#!/usr/bin/env python3
"""
OncoPredict AI - Step 0b: KIRC-specific checks requested after the ChatGPT review (no model training).

1. SHA-256 of every cBioPortal JSON that Step 0 used (pins the live-API snapshot).
2. Temporal alignment: PFI origin vs. tissue/slide availability (neoadjuvant therapy, prior malignancy,
   events very soon after diagnosis, stage IV / M1 at diagnosis, consistency of PFI.time with CDR fields).
3. Supported time horizons for IPCW IBS: KM of PFI and of censoring, number at risk per test fold.
4. 3-fold vs 5-fold repeated stratified CV: train/test sizes and events, and C4 swap coverage for the
   matching variants proposed in the ChatGPT review.

Usage: python step0b_kirc_checks.py --inputs <inputs dir> --tables <step0 tables dir> --out <dir>
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedKFold

HORIZONS = [180, 365, 730, 1095, 1460, 1825, 2190, 2555]   # days


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def km(time, event, grid):
    """Kaplan-Meier S(t) at each grid point."""
    t, e = np.asarray(time, float), np.asarray(event, int)
    out, s = [], 1.0
    ut = np.unique(t[e == 1])
    surv = {}
    for u in ut:
        r = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1 - d / r
        surv[u] = s
    keys = np.array(sorted(surv))
    for g in grid:
        k = keys[keys <= g]
        out.append(surv[k[-1]] if len(k) else 1.0)
    return np.array(out)


def swap_coverage(m):
    n = m.shape[0]
    cost = np.where(m, 0.0, 1e6)
    np.fill_diagonal(cost, 1.0)
    r, c = linear_sum_assignment(cost)
    sw = np.zeros(n, bool)
    sw[r] = (c != r) & (cost[r, c] == 0)
    return sw


def compat(d, variant):
    eq = lambda col: (lambda v: (v[:, None] == v[None, :]) & pd.notna(v)[:, None])(d[col].astype(object).values)
    age = d["age"].values.astype(float)
    m = eq("tss_code") & eq("stage_group") & (np.abs(age[:, None] - age[None, :]) <= 10)
    if variant in ("grade_group", "grade_group_sex"):
        m &= eq("grade_group")
    if variant in ("grade_group_sex", "exact_grade_sex"):
        m &= eq("sex")
    if variant == "exact_grade_sex":
        m &= eq("grade")
    np.fill_diagonal(m, False)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # 1. cBioPortal JSON checksums
    cb = os.path.join(a.inputs, "cbio")
    rows = [{"file": f, "bytes": os.path.getsize(os.path.join(cb, f)), "sha256": sha256(os.path.join(cb, f))}
            for f in sorted(os.listdir(cb))]
    pd.DataFrame(rows).to_csv(f"{a.out}/10_cbioportal_json_sha256.csv", index=False)

    # cohort
    d = pd.read_csv(os.path.join(a.tables, "cohort_KIRC.csv"), index_col=0, dtype={"tss_code": str})
    d["grade_group"] = d["grade"].map({"G1": "G1-2", "G2": "G1-2", "G3": "G3-4", "G4": "G3-4"})
    cdr = pd.read_excel(os.path.join(a.inputs, "TCGA-CDR-SupplementalTableS1.xlsx"), sheet_name="TCGA-CDR", index_col=0)
    cdr = cdr[cdr["type"] == "KIRC"].set_index("bcr_patient_barcode").loc[d.index]
    pt = pd.DataFrame(json.load(open(os.path.join(cb, "kirc_tcga_pan_can_atlas_2018_PATIENT.json"))))
    pt = pt.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first").reindex(d.index)
    leg = pd.DataFrame(json.load(open(os.path.join(cb, "kirc_tcga_PATIENT.json"))))
    leg = leg.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first").reindex(d.index)

    # 2. temporal alignment
    ev = d["PFI"] == 1
    ntd = pd.to_numeric(cdr["new_tumor_event_dx_days_to"], errors="coerce")
    dd = pd.to_numeric(cdr["death_days_to"], errors="coerce")
    lc = pd.to_numeric(cdr["last_contact_days_to"], errors="coerce")
    pft = d["PFI.time"]
    m_stage = pt.get("PATH_M_STAGE")
    ta = {
        "n": len(d), "PFI_events": int(ev.sum()),
        "neoadjuvant_yes": int((pt["HISTORY_NEOADJUVANT_TRTYN"] == "Yes").sum()),
        "neoadjuvant_yes_events": int(((pt["HISTORY_NEOADJUVANT_TRTYN"] == "Yes") & ev).sum()),
        "prior_dx_yes": int(pt["PRIOR_DX"].astype(str).str.startswith("Yes").sum()),
        "days_to_initial_dx_nonzero": int((pd.to_numeric(pt["DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS"], errors="coerce").fillna(0) != 0).sum()),
        "events_le_30d": int((ev & (pft <= 30)).sum()), "events_le_90d": int((ev & (pft <= 90)).sum()),
        "events_le_180d": int((ev & (pft <= 180)).sum()),
        "events_time_eq_new_tumor_event": int((ev & (pft == ntd)).sum()),
        "events_time_eq_death": int((ev & (pft == dd) & ~(pft == ntd)).sum()),
        "events_time_other": int((ev & ~(pft == ntd) & ~(pft == dd)).sum()),
        "censored_time_eq_last_contact": int((~ev & (pft == lc)).sum()),
        "new_tumor_event_negative_days": int((ntd < 0).sum()),
        "stage_IV": int((d["stage_group"] == "IV").sum()),
        "stage_IV_events": int(((d["stage_group"] == "IV") & ev).sum()),
        "M1": int((m_stage.astype(str).str.startswith("M1")).sum()) if m_stage is not None else None,
        "stage_IV_median_PFI_days_events": float(pft[(d["stage_group"] == "IV") & ev].median()),
        "treatment_outcome_first_course": cdr["treatment_outcome_first_course"].astype(str).value_counts().to_dict(),
        "tumor_status": cdr["tumor_status"].astype(str).value_counts().to_dict(),
        "dx_year_range": [int(cdr["initial_pathologic_dx_year"].min()), int(cdr["initial_pathologic_dx_year"].max())],
        "prospective_collection": leg.get("TISSUE_PROSPECTIVE_COLLECTION_INDICATOR", pd.Series(dtype=object)).value_counts().to_dict(),
    }
    json.dump(ta, open(f"{a.out}/11_kirc_temporal_alignment.json", "w"), indent=1, default=str)

    # 3. IBS horizons
    S = km(pft, d["PFI"], HORIZONS)
    G = km(pft, 1 - d["PFI"], HORIZONS)           # censoring survival
    hz = pd.DataFrame({"t_days": HORIZONS, "KM_PFI_free": S.round(3), "KM_censoring_G": G.round(3),
                       "at_risk_cohort": [int((pft >= t).sum()) for t in HORIZONS]})
    y = d["PFI"].astype(int).values
    for k in (3, 5):
        mins = {t: [] for t in HORIZONS}
        for r in range(a.repeats):
            for _, te in StratifiedKFold(k, shuffle=True, random_state=a.seed + r).split(d, y):
                tt = pft.values[te]
                for t in HORIZONS:
                    mins[t].append((tt >= t).sum())
        hz[f"min_at_risk_test_{k}fold"] = [int(np.min(mins[t])) for t in HORIZONS]
        hz[f"median_at_risk_test_{k}fold"] = [float(np.median(mins[t])) for t in HORIZONS]
    hz.to_csv(f"{a.out}/12_kirc_ibs_horizons.csv", index=False)

    # 4. CV design trade-off and C4 variants
    variants = ["base", "grade_group", "grade_group_sex", "exact_grade_sex"]
    mats = {v: compat(d.reset_index(drop=True), v) for v in variants}
    rows = []
    for k in (3, 5):
        stats = {v: {"cov": [], "pass_pat": [], "pass_ev": []} for v in variants}
        sizes = {"train_n": [], "train_ev": [], "test_n": [], "test_ev": []}
        for r in range(a.repeats):
            acc = {v: [0, 0] for v in variants}
            for tr, te in StratifiedKFold(k, shuffle=True, random_state=a.seed + r).split(d, y):
                sizes["train_n"].append(len(tr)); sizes["train_ev"].append(int(y[tr].sum()))
                sizes["test_n"].append(len(te)); sizes["test_ev"].append(int(y[te].sum()))
                for v in variants:
                    sw = swap_coverage(mats[v][np.ix_(te, te)])
                    stats[v]["cov"].append(sw.mean())
                    acc[v][0] += int(sw.sum()); acc[v][1] += int((sw & (y[te] == 1)).sum())
            for v in variants:
                stats[v]["pass_pat"].append(acc[v][0]); stats[v]["pass_ev"].append(acc[v][1])
        for v in variants:
            cov = np.array(stats[v]["cov"]) * 100
            rows.append({"folds": k, "variant": v,
                         "train_n_mean": round(np.mean(sizes["train_n"]), 1), "train_events_mean": round(np.mean(sizes["train_ev"]), 1),
                         "test_n_mean": round(np.mean(sizes["test_n"]), 1), "test_events_mean": round(np.mean(sizes["test_ev"]), 1),
                         "swap_coverage_mean_pct": round(cov.mean(), 1), "swap_coverage_p5_pct": round(np.percentile(cov, 5), 1),
                         "swap_coverage_p95_pct": round(np.percentile(cov, 95), 1),
                         "swappable_patients_per_pass": round(np.mean(stats[v]["pass_pat"]), 1),
                         "swappable_PFI_events_per_pass": round(np.mean(stats[v]["pass_ev"]), 1)})
    cv = pd.DataFrame(rows)
    cv.to_csv(f"{a.out}/13_kirc_cv_design_c4_variants.csv", index=False)
    return ta, hz, cv


if __name__ == "__main__":
    ta, hz, cv = main()
    print(json.dumps(ta, indent=1, default=str)); print(hz.to_string()); print(cv.to_string())
