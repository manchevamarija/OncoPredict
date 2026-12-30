#!/usr/bin/env python3
"""
OncoPredict AI - Does the Patient-Slide Match Matter?
Step 0: Dataset Feasibility Audit (no model training).

Every number in REPORT.md is produced by this script.

INPUTS (folder given by --inputs), all verified by SHA-256 against manifest.json:
  TCGA-CDR-SupplementalTableS1.xlsx
      Liu et al., Cell 2018 (TCGA-CDR). GDC: https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81
  trace/data/TCGA-<TYPE>/titan/20x/part-00000.parquet
      TRACE (IUCompPath/TRACE on Hugging Face), commit 956c631f932bf8901f43d31e43c7130a02b4b954,
      TITAN slide-level embeddings (768-d) at 20x.
  manifest.json   (source URL, size and SHA-256 of every file above)
  cbio/<study>_<PATIENT|SAMPLE>.json
      cBioPortal REST API, GET /api/studies/{study}/clinical-data?clinicalDataType=...&projection=SUMMARY
      PanCancer Atlas studies (<type>_tcga_pan_can_atlas_2018) and legacy studies (<type>_tcga),
      used ONLY (a) to test whether cBioPortal PFS equals TCGA-CDR PFI and (b) for clinical fields
      that TCGA-CDR lacks (BRCA ER/PR/HER2, HNSC HPV, smoking, T/N stage).

OUTPUTS (folder --out): CSV tables listed at the end of main().

Usage:  python step0_audit.py --inputs <dir> --out <dir> [--repeats 20] [--seed 2026]
Requires: numpy, pandas, scipy, scikit-learn (>=1.6), pyarrow, openpyxl.
"""
import argparse
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import GroupKFold, StratifiedKFold

TYPES = ["LUAD", "BRCA", "KIRC", "HNSC", "BLCA", "COAD"]
PANCAN = {"LUAD": "luad", "BRCA": "brca", "KIRC": "kirc", "HNSC": "hnsc", "BLCA": "blca", "COAD": "coadread"}
LEGACY = {"LUAD": "luad_tcga", "BRCA": "brca_tcga", "KIRC": "kirc_tcga", "HNSC": "hnsc_tcga",
          "BLCA": "blca_tcga", "COAD": "coadread_tcga"}

# GDC denominators: diagnostic (DX) slide images per project, from the GDC files API on 2026-12-17:
# filters project_id=<p>, data_type="Slide Image", experimental_strategy="Diagnostic Slide".
GDC_DX = {"LUAD": (541, 478), "BRCA": (1133, 1062), "KIRC": (519, 513),
          "HNSC": (472, 450), "BLCA": (457, 386), "COAD": (459, 451)}  # (slides, cases)

MISSING_TOKENS = {"", "nan", "none", "indeterminate", "equivocal", "gx", "rx", "tx", "nx", "mx",
                  "stage x", "unknown", "not reported"}
AGE_CALIPER = 10.0      # years, my pick (see REPORT decisions)
DAYS_PER_MONTH = 30.417  # cBioPortal's own days->months factor (median CDR days / cBio months = 30.417)


# ----------------------------------------------------------------------------- helpers
def clean(v):
    """Return None for TCGA missing codes ('[Not Available]', '[Unknown]', 'GX', ...)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    if s.startswith("[") or s.lower() in MISSING_TOKENS:
        return None
    return s


def stage_group(v):
    s = clean(v)
    if s is None:
        return None
    m = re.match(r"(?i)stage\s+(IV|III|II|I)(?![IV])", s)
    return m.group(1).upper() if m else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def km_median(time, event):
    """Kaplan-Meier median of `time` with `event` (1 = event). None if not reached."""
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    order = np.argsort(t)
    t, e = t[order], e[order]
    s, n = 1.0, len(t)
    for ut in np.unique(t):
        at_risk = (t >= ut).sum()
        d = e[t == ut].sum()
        if d:
            s *= 1 - d / at_risk
            if s <= 0.5:
                return float(ut)
    return None


# ----------------------------------------------------------------------------- loaders
def verify_inputs(inp):
    man = json.load(open(os.path.join(inp, "manifest.json")))
    rows = []
    for f in man["files"]:
        h = sha256(os.path.join(inp, f["name"]))
        rows.append({"file": f["name"], "source_url": f["url"], "bytes": f["bytes"],
                     "sha256": h, "matches_manifest": h == f["sha256"]})
    df = pd.DataFrame(rows)
    if not df["matches_manifest"].all():
        raise SystemExit("SHA-256 mismatch: " + ", ".join(df.loc[~df.matches_manifest, "file"]))
    return df, man


def load_cdr(inp):
    path = os.path.join(inp, "TCGA-CDR-SupplementalTableS1.xlsx")
    cdr = pd.read_excel(path, sheet_name="TCGA-CDR", index_col=0)
    cdr = cdr[cdr["type"].isin(TYPES)].copy()
    cdr = cdr.set_index("bcr_patient_barcode", verify_integrity=True)
    tss = pd.read_excel(path, sheet_name="TSS_Info", header=None, skiprows=3, dtype=str)
    tss = tss.iloc[:, :3]
    tss.columns = ["tss_code", "source_site", "disease_type"]
    tss = tss.dropna(subset=["tss_code"]).drop_duplicates("tss_code").set_index("tss_code")
    return cdr, tss


def _pivot(rows, key):
    df = pd.DataFrame(rows)
    w = df.pivot_table(index=key, columns="clinicalAttributeId", values="value", aggfunc="first")
    if key == "sampleId":
        w = w.join(df.drop_duplicates("sampleId").set_index("sampleId")["patientId"])
    return w


def load_cbio(cbio_dir):
    out = {}
    for t in TYPES:
        sid = f"{PANCAN[t]}_tcga_pan_can_atlas_2018"
        pt = _pivot(json.load(open(f"{cbio_dir}/{sid}_PATIENT.json")), "patientId")
        sm = _pivot(json.load(open(f"{cbio_dir}/{sid}_SAMPLE.json")), "sampleId")
        sm = sm.reset_index().sort_values("sampleId").drop_duplicates("patientId").set_index("patientId")
        pt = pt.join(sm[[c for c in ["sampleId", "TISSUE_SOURCE_SITE_CODE", "TISSUE_SOURCE_SITE"]
                         if c in sm.columns]], how="left")
        if t == "COAD":
            pt = pt[pt["CANCER_TYPE_ACRONYM"] == "COAD"]
        leg = _pivot(json.load(open(f"{cbio_dir}/{LEGACY[t]}_PATIENT.json")), "patientId").add_prefix("LEG_")
        out[t] = pt.join(leg, how="left")
    return out


def load_trace(inp):
    frames = []
    for t in TYPES:
        p = os.path.join(inp, f"trace/data/TCGA-{t}/titan/20x/part-00000.parquet")
        tab = pq.read_table(p)
        df = tab.drop_columns(["coords", "embeddings"]).to_pandas()
        emb = tab.column("embeddings").to_pylist()
        df["n_vectors"] = [len(e) for e in emb]
        df["emb"] = [np.asarray(e[0], dtype=np.float32) if len(e) == 1 else None for e in emb]
        df["type"] = t
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    sid = df["slide_id"].str.split(".").str[0]                       # TCGA-XX-YYYY-01Z-00-DX1
    parts = sid.str.split("-")
    df["patient"] = parts.str[:3].str.join("-")
    df["sample_code"] = parts.str[3].str[:2]                         # 01 = primary solid tumour
    df["slide_kind"] = parts.str[5].str.extract(r"^([A-Z]+)", expand=False)  # DX / TS / BS
    df["tss_code"] = parts.str[1]
    return df


# ----------------------------------------------------------------------------- analyses
def compare_pfi(cdr, cb):
    rows, mism = [], []
    for t in TYPES:
        c = cdr[cdr["type"] == t]
        b = cb[t]
        both = c.index.intersection(b.index)
        cs = c.loc[both, "PFI"]
        bs = b.loc[both, "PFS_STATUS"].map(lambda v: None if pd.isna(v) else float(str(v)[0]))
        ct = c.loc[both, "PFI.time"].astype(float)
        bt = pd.to_numeric(b.loc[both, "PFS_MONTHS"], errors="coerce") * DAYS_PER_MONTH
        have = cs.notna() & bs.notna()
        st_mis = have & (cs != bs)
        th = have & ct.notna() & bt.notna()
        dt = (ct - bt).abs()
        t_mis = th & (dt > 1.0)
        rows.append({"type": t, "cdr_patients": len(c), "cbio_patients": len(b),
                     "in_both": len(both), "cdr_only": len(c.index.difference(b.index)),
                     "cbio_only": len(b.index.difference(c.index)),
                     "cbio_missing_pfs_status": int(bs.isna().sum()),
                     "compared_status": int(have.sum()), "status_mismatch": int(st_mis.sum()),
                     "compared_time": int(th.sum()), "time_mismatch_gt1day": int(t_mis.sum()),
                     "max_abs_time_diff_days": round(float(dt[th].max()), 2) if th.any() else None,
                     "cdr_pfi_events": int(c["PFI"].sum()),
                     "cbio_pfs_events_all": int((b["PFS_STATUS"].astype(str).str[0] == "1").sum())})
        for pid in both[st_mis | t_mis]:
            mism.append({"type": t, "patient": pid, "cdr_PFI": cs[pid], "cbio_PFS": bs[pid],
                         "cdr_PFI_time": ct[pid], "cbio_PFS_days": round(bt[pid], 1)})
    return pd.DataFrame(rows), pd.DataFrame(mism)


def slide_qc(tr):
    rows = []
    for t in TYPES:
        d = tr[tr["type"] == t]
        prim_dx = d[(d.sample_code == "01") & (d.slide_kind == "DX")]
        per_pat = prim_dx.groupby("patient").size()
        embs = np.stack([e for e in prim_dx["emb"] if e is not None])
        dup = pd.Series([e.tobytes() for e in prim_dx["emb"]]).duplicated().sum()
        rows.append({"type": t, "trace_rows": len(d), "unique_slides": d["slide_id"].nunique(),
                     "rows_not_1_vector": int((d.n_vectors != 1).sum()),
                     "embedding_dim": sorted(d["embedding_dim"].unique().tolist()),
                     "slide_kinds": d["slide_kind"].value_counts().to_dict(),
                     "sample_codes": d["sample_code"].value_counts().to_dict(),
                     "case_id_matches_barcode": bool((d["case_submitter_id"] == d["patient"]).all()),
                     "primary_DX_slides": len(prim_dx), "primary_DX_patients": int(per_pat.size),
                     "patients_with_2plus_DX": int((per_pat > 1).sum()),
                     "max_DX_per_patient": int(per_pat.max()),
                     "gdc_DX_slides": GDC_DX[t][0], "gdc_DX_cases": GDC_DX[t][1],
                     "slide_coverage_vs_gdc_pct": round(100 * d["slide_id"].nunique() / GDC_DX[t][0], 1),
                     "nan_in_embeddings": int(np.isnan(embs).sum()),
                     "duplicate_embedding_vectors": int(dup)})
    return pd.DataFrame(rows)


def patient_embeddings(tr):
    """Primary-tumour (sample 01) diagnostic (DX) slides only; mean over a patient's DX slides."""
    d = tr[(tr.sample_code == "01") & (tr.slide_kind == "DX")]
    g = d.groupby(["type", "patient"])
    emb = g["emb"].apply(lambda s: np.mean(np.stack(s.values), axis=0))
    out = pd.DataFrame({"emb": emb, "n_dx_slides": g.size()}).reset_index()
    out["tss_code"] = out["patient"].str.split("-").str[1]
    return out


def build_clinical(cdr, cb, t):
    c = cdr[cdr["type"] == t]
    b = cb[t].reindex(c.index)
    f = pd.DataFrame(index=c.index)
    f["age"] = pd.to_numeric(c["age_at_initial_pathologic_diagnosis"], errors="coerce")
    f["sex"] = c["gender"].map(clean)
    f["stage_group"] = c["ajcc_pathologic_tumor_stage"].map(stage_group)
    f["stage_source"] = np.where(f["stage_group"].notna(), "pathologic", None)
    if t == "HNSC":  # many HNSC patients have clinical but no pathologic stage
        cl = c["clinical_stage"].map(stage_group)
        fill = f["stage_group"].isna() & cl.notna()
        f.loc[fill, "stage_group"] = cl[fill]
        f.loc[fill, "stage_source"] = "clinical"
    f["T"] = b["PATH_T_STAGE"].map(clean).str.extract(r"^(T\d)", expand=False) if "PATH_T_STAGE" in b else None
    f["N"] = b["PATH_N_STAGE"].map(clean).str.extract(r"^(N\d)", expand=False) if "PATH_N_STAGE" in b else None
    ext = []
    if t == "BRCA":
        f["ER"] = b["LEG_ER_STATUS_BY_IHC"].map(clean)
        f["PR"] = b["LEG_PR_STATUS_BY_IHC"].map(clean)
        ihc, fish = b["LEG_IHC_HER2"].map(clean), b["LEG_HER2_FISH_STATUS"].map(clean)
        her2 = pd.Series(None, index=f.index, dtype=object)
        her2[(ihc == "Positive") | (fish == "Positive")] = "Positive"
        her2[her2.isna() & (fish == "Negative")] = "Negative"
        her2[her2.isna() & (ihc == "Negative")] = "Negative"
        f["HER2"] = her2
        f["histology"] = c["histological_type"].map(clean)
        f["menopause"] = c["menopause_status"].map(clean)
        ext = ["ER", "PR", "HER2", "histology", "menopause"]
        f["marker"] = f["ER"]
    elif t == "LUAD":
        f["smoking"] = b["LEG_TOBACCO_SMOKING_HISTORY_INDICATOR"].map(clean)
        # TCGA-CDR's residual_tumor / margin_status are empty for LUAD, COAD and HNSC: legacy cBioPortal
        f["residual_tumor"] = b["LEG_RESIDUAL_TUMOR"].map(clean)
        ext = ["smoking", "residual_tumor"]
        f["marker"] = "all"
    elif t == "KIRC":
        f["grade"] = c["histological_grade"].map(clean)
        ext = ["grade"]
        f["marker"] = f["grade"].map({"G1": "G1-2", "G2": "G1-2", "G3": "G3-4", "G4": "G3-4"})
    elif t == "HNSC":
        f["HPV"] = b["SUBTYPE"].map({"HNSC_HPV+": "HPV+", "HNSC_HPV-": "HPV-"})
        f["grade"] = c["histological_grade"].map(clean)
        f["smoking"] = b["LEG_TOBACCO_SMOKING_HISTORY_INDICATOR"].map(clean)
        f["margin"] = b["LEG_PATH_MARGIN"].map(clean)
        f["subsite"] = b["ICD_O_3_SITE"].map(clean).str[:3]
        ext = ["HPV", "grade", "smoking", "margin", "subsite"]
        f["marker"] = f["HPV"]
    elif t == "BLCA":
        f["grade"] = c["histological_grade"].map(clean)
        f["papillary"] = b["LEG_HISTOLOGICAL_SUBTYPE"].map(clean)
        ext = ["grade", "papillary"]
        f["marker"] = f["grade"]
    elif t == "COAD":
        f["residual_tumor"] = b["LEG_RESIDUAL_TUMOR"].map(clean)
        f["lymphovascular"] = b["LEG_LYMPHOVASCULAR_INVASION_INDICATOR"].map(clean)
        ext = ["residual_tumor", "lymphovascular"]
        f["marker"] = "all"
    core = ["age", "sex", "stage_group"]
    return f, core, ext


def compat_matrix(d, rule):
    """Boolean n x n: may patient i receive patient j's embedding under `rule`? Diagonal False."""
    n = len(d)
    site = d["tss_code"].values
    same_site = site[:, None] == site[None, :]
    st = d["stage_group"].values
    age = d["age"].values.astype(float)
    mk = d["marker"].values
    st_ok = np.array([[a is not None and a == b for b in st] for a in st])
    age_ok = np.abs(age[:, None] - age[None, :]) <= AGE_CALIPER
    age_ok &= ~np.isnan(age)[:, None] & ~np.isnan(age)[None, :]
    mk_ok = np.array([[a is not None and a == b for b in mk] for a in mk])
    if rule == "C2_site":
        m = same_site
    elif rule == "C3_clin":
        m = st_ok & age_ok
    elif rule == "C4_loose":          # same site + same stage group
        m = same_site & st_ok
    elif rule == "C4_base":           # same site + same stage group + |age diff| <= 10 y
        m = same_site & st_ok & age_ok
    elif rule == "C4_strict":         # C4_base + cancer-specific marker
        m = same_site & st_ok & age_ok & mk_ok
    else:
        raise ValueError(rule)
    np.fill_diagonal(m, False)
    return m


def swap_coverage(m):
    """Largest share of patients that a fixed-point-free swap can cover (assignment problem),
    and share with >= 1 admissible partner."""
    n = m.shape[0]
    if n == 0:
        return np.nan, np.nan, np.zeros(0, bool)
    cost = np.where(m, 0.0, 1e6)
    np.fill_diagonal(cost, 1.0)
    r, c = linear_sum_assignment(cost)
    swapped = np.zeros(n, bool)
    swapped[r] = (c != r) & (cost[r, c] == 0)
    return swapped.mean(), m.any(1).mean(), swapped


RULES = ["C2_site", "C3_clin", "C4_loose", "C4_base", "C4_strict"]


def c4_feasibility(coh, t, repeats, seed):
    """Swap coverage inside real outer test folds of two CV designs."""
    d = coh.reset_index(drop=True)
    y = d["PFI"].astype(int).values
    rows = []
    for rule in RULES:
        cov, any1, cov_ev = [], [], []
        m_full = compat_matrix(d, rule)
        whole, whole_any, _ = swap_coverage(m_full)
        for design in ["random_5fold", "site_held_out_5fold"]:
            cov, any1, cov_ev, sizes, pass_pat, pass_ev = [], [], [], [], [], []
            for r in range(repeats):
                if design == "random_5fold":
                    splits = StratifiedKFold(5, shuffle=True, random_state=seed + r).split(d, y)
                else:
                    splits = GroupKFold(5, shuffle=True, random_state=seed + r).split(d, y, d["tss_code"])
                n_sw, n_sw_ev = 0, 0
                for _, te in splits:
                    m = m_full[np.ix_(te, te)]
                    cv, a1, sw = swap_coverage(m)
                    cov.append(cv); any1.append(a1); sizes.append(len(te))
                    ev = y[te] == 1
                    cov_ev.append(sw[ev].mean() if ev.any() else np.nan)
                    n_sw += int(sw.sum()); n_sw_ev += int((sw & ev).sum())
                pass_pat.append(n_sw); pass_ev.append(n_sw_ev)
            cov = np.array(cov) * 100
            rows.append({"type": t, "rule": rule, "design": design, "test_folds": len(cov),
                         "median_test_size": float(np.median(sizes)),
                         "swap_coverage_mean_pct": round(float(np.mean(cov)), 1),
                         "swap_coverage_p5_pct": round(float(np.percentile(cov, 5)), 1),
                         "swap_coverage_p95_pct": round(float(np.percentile(cov, 95)), 1),
                         "has_partner_mean_pct": round(float(np.mean(any1)) * 100, 1),
                         "swap_coverage_events_mean_pct": round(float(np.nanmean(cov_ev)) * 100, 1),
                         "swappable_patients_per_cv_pass": round(float(np.mean(pass_pat)), 1),
                         "swappable_PFI_events_per_cv_pass": round(float(np.mean(pass_ev)), 1),
                         "whole_cohort_swap_coverage_pct": round(whole * 100, 1)})
    return rows


def tss_stats(coh, tss_names, t):
    by = coh.groupby("tss_code").agg(n=("PFI", "size"), events=("PFI", "sum"))
    inst = coh["tss_code"].map(tss_names["source_site"]).fillna("unknown:" + coh["tss_code"])
    by_inst = coh.assign(inst=inst).groupby("inst").agg(n=("PFI", "size"), events=("PFI", "sum"))
    n = len(coh)
    return {"type": t, "tss_codes": len(by), "institutions": len(by_inst),
            "median_patients_per_tss": float(by.n.median()),
            "largest_tss_pct": round(100 * by.n.max() / n, 1),
            "top5_tss_pct": round(100 * by.n.nlargest(5).sum() / n, 1),
            "tss_ge10_patients": int((by.n >= 10).sum()),
            "pct_patients_in_tss_ge10": round(100 * by.n[by.n >= 10].sum() / n, 1),
            "tss_ge5_events": int((by.events >= 5).sum()),
            "pct_events_in_tss_ge5_events": round(100 * by.events[by.events >= 5].sum() / max(by.events.sum(), 1), 1),
            "singleton_tss": int((by.n == 1).sum()),
            "institutions_ge10_patients": int((by_inst.n >= 10).sum())}, by.assign(type=t)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--cbio", default=None, help="folder with cBioPortal JSON (default: <inputs>/cbio)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cbio_dir = a.cbio or os.path.join(a.inputs, "cbio")

    checks, man = verify_inputs(a.inputs)
    checks.to_csv(f"{a.out}/00_input_checksums.csv", index=False)
    cdr, tss_names = load_cdr(a.inputs)
    cb = load_cbio(cbio_dir)
    tr = load_trace(a.inputs)

    pfi_cmp, pfi_mism = compare_pfi(cdr, cb)
    pfi_cmp.to_csv(f"{a.out}/01_cbioportal_vs_cdr_pfi.csv", index=False)
    pfi_mism.to_csv(f"{a.out}/01b_pfi_mismatches.csv", index=False)

    qc = slide_qc(tr)
    qc.to_csv(f"{a.out}/02_trace_titan_slide_qc.csv", index=False)
    pe = patient_embeddings(tr)

    summary, compl_rows, c4_rows, tss_rows, tss_tables, attr_rows = [], [], [], [], [], []
    for t in TYPES:
        clin, core, ext = build_clinical(cdr, cb, t)
        c = cdr[cdr["type"] == t]
        e = pe[pe["type"] == t].set_index("patient")
        # attrition
        a0 = len(e)
        in_cdr = e.index.intersection(c.index)
        not_redacted = [p for p in in_cdr if pd.isna(c.at[p, "Redaction"])]
        pfi_ok = [p for p in not_redacted if pd.notna(c.at[p, "PFI"]) and pd.notna(c.at[p, "PFI.time"])]
        pos_time = [p for p in pfi_ok if c.at[p, "PFI.time"] > 0]
        attr_rows.append({"type": t, "trace_primary_DX_patients": a0, "in_cdr": len(in_cdr),
                          "not_redacted": len(not_redacted), "pfi_non_missing": len(pfi_ok),
                          "pfi_time_gt0 (analysis cohort)": len(pos_time),
                          "cdr_patients_without_trace_embedding": len(c.index.difference(e.index))})
        coh = clin.loc[pos_time].join(c[["PFI", "PFI.time", "OS", "OS.time"]]).join(e[["tss_code", "n_dx_slides"]])
        coh["PFI"] = coh["PFI"].astype(int)
        # outcomes
        os_ok = coh["OS"].notna() & coh["OS.time"].notna() & (coh["OS.time"] > 0)
        fu = km_median(coh["PFI.time"], 1 - coh["PFI"])  # reverse KM: censoring as event
        # completeness
        comp = {"type": t, "n": len(coh)}
        for v in core + ["T", "N"] + ext:
            comp[f"missing_{v}_pct"] = round(100 * coh[v].isna().mean(), 1)
        comp["complete_core_pct"] = round(100 * coh[core].notna().all(1).mean(), 1)
        comp["complete_core_plus_ext_pct"] = round(100 * coh[core + ext].notna().all(1).mean(), 1)
        comp["stage_from_clinical_n"] = int((coh["stage_source"] == "clinical").sum())
        compl_rows.append(comp)
        # TSS
        ts, tab = tss_stats(coh, tss_names, t)
        tss_rows.append(ts)
        tss_tables.append(tab)
        # C4 feasibility
        c4 = c4_feasibility(coh, t, a.repeats, a.seed)
        c4_rows += c4
        c4b = {(r["rule"], r["design"]): r for r in c4}
        summary.append({
            "type": t,
            "CDR_patients": len(c), "CDR_PFI_events": int(c["PFI"].sum()),
            "TRACE_TITAN_primary_DX_patients": a0,
            "patients_2plus_DX_slides": int((e["n_dx_slides"] > 1).sum()),
            "analysis_patients": len(coh), "PFI_events": int(coh["PFI"].sum()),
            "PFI_event_pct": round(100 * coh["PFI"].mean(), 1),
            "OS_events": int(coh.loc[os_ok, "OS"].sum()),
            "median_followup_PFI_days": fu,
            "TSS_codes": ts["tss_codes"], "TSS_ge10_patients": ts["tss_ge10_patients"],
            "pct_patients_in_TSS_ge10": ts["pct_patients_in_tss_ge10"],
            "TSS_ge5_PFI_events": ts["tss_ge5_events"],
            "complete_core_pct": comp["complete_core_pct"],
            "complete_core_plus_ext_pct": comp["complete_core_plus_ext_pct"],
            "C2_swap_pct_random5fold": c4b[("C2_site", "random_5fold")]["swap_coverage_mean_pct"],
            "C4_base_swap_pct_random5fold": c4b[("C4_base", "random_5fold")]["swap_coverage_mean_pct"],
            "C4_base_swap_pct_random5fold_p5": c4b[("C4_base", "random_5fold")]["swap_coverage_p5_pct"],
            "C4_base_swap_pct_events_random5fold": c4b[("C4_base", "random_5fold")]["swap_coverage_events_mean_pct"],
            "C4_base_swappable_PFI_events_random5fold": c4b[("C4_base", "random_5fold")]["swappable_PFI_events_per_cv_pass"],
            "C4_strict_swap_pct_random5fold": c4b[("C4_strict", "random_5fold")]["swap_coverage_mean_pct"],
            "C4_base_swap_pct_siteheldout": c4b[("C4_base", "site_held_out_5fold")]["swap_coverage_mean_pct"],
            "C4_base_swappable_PFI_events_siteheldout": c4b[("C4_base", "site_held_out_5fold")]["swappable_PFI_events_per_cv_pass"],
            "C4_base_swap_pct_whole_cohort": c4b[("C4_base", "random_5fold")]["whole_cohort_swap_coverage_pct"],
        })
        coh.drop(columns=[]).to_csv(f"{a.out}/cohort_{t}.csv")

    pd.DataFrame(attr_rows).to_csv(f"{a.out}/03_linkage_attrition.csv", index=False)
    pd.DataFrame(compl_rows).to_csv(f"{a.out}/04_clinical_completeness.csv", index=False)
    pd.DataFrame(tss_rows).to_csv(f"{a.out}/05_tss_summary.csv", index=False)
    pd.concat(tss_tables).reset_index().to_csv(f"{a.out}/05b_tss_counts.csv", index=False)
    pd.DataFrame(c4_rows).to_csv(f"{a.out}/06_swap_feasibility.csv", index=False)
    pd.DataFrame(summary).to_csv(f"{a.out}/07_comparison_table.csv", index=False)
    return pd.DataFrame(summary)


if __name__ == "__main__":
    print(main().T.to_string())
