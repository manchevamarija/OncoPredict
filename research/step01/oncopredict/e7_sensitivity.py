"""
E7 (final part): the remaining pre-specified sensitivity analyses (protocol v2 A1, B5, B10 E7; v3 section 4 and
decision 6). Cox-IPCW and 3-fold x 20 for the primary analysis were run in the E7 partial step and are not
repeated here.

Each analysis = (cohort filter, outcome, landmark L, tau). Cohort filters are copied verbatim from
step0_final.py (table step0_final_tables/30_kirc_sensitivity_cohorts.csv), applied to the 489-patient
primary cohort. The landmark cohort of that table ("landmark 90 d (PFI.time > 90)") is the landmark analysis
of v3 decision 6: patients event-free and uncensored at L = 90 days, clock restarted at L, tau' = 1005 (same
calendar window up to day 1095 from diagnosis); covariates and slides are baseline (diagnosis) data, so no
information after time 0 enters the model and no follow-up before L is counted (no immortal time).

Time grid for a horizon tau: 30-day steps from 30 below tau, then tau itself; for tau = 1095 this is exactly
config_step1.json's time_grid (tested). The config file is not changed: the runner derives an in-memory copy
with tau and time_grid replaced.
"""
import copy

import numpy as np

ANALYSES = [
    # name, cohort filter key, outcome, landmark L, tau
    ("excl_neoadjuvant_unknown", "exclude neoadjuvant unknown/missing", "PFI", None, 1095),
    ("excl_prior_treatment", "exclude GDC prior_treatment = Yes", "PFI", None, 1095),
    ("excl_treatment_before_dx", "exclude GDC treatment before diagnosis", "PFI", None, 1095),
    ("excl_all_three", "exclude all three", "PFI", None, 1095),
    ("stage_I_III", "stage I-III", "PFI", None, 1095),
    ("no_prior_malignancy", "no prior malignancy (cBio PRIOR_DX)", "PFI", None, 1095),
    ("landmark_90d", "landmark 90 d (PFI.time > 90)", "PFI", 90, 1005),
    ("OS", "primary (complete case)", "OS", None, 1095),
    ("tau_1460", "primary (complete case)", "PFI", None, 1460),
]

# Step 0 table 30 (patients, PFI events, OS events) for each cohort filter, used as a check
STEP0_COUNTS = {
    "primary (complete case)": (489, 144, 161),
    "exclude neoadjuvant unknown/missing": (466, 142, 155),
    "exclude GDC prior_treatment = Yes": (480, 143, 158),
    "exclude GDC treatment before diagnosis": (469, 140, 155),
    "exclude all three": (459, 139, 154),
    "stage I-III": (419, 80, 104),
    "landmark 90 d (PFI.time > 90)": (447, 122, 136),
    "no prior malignancy (cBio PRIOR_DX)": (437, 131, 143),
}


def cohort_mask(f, key):
    """Verbatim filters from step0_final.py; f is the 489-patient primary cohort (manifest rows)."""
    if key == "primary (complete case)":
        return np.ones(len(f), bool)
    if key == "exclude neoadjuvant unknown/missing":
        return f["neoadjuvant_cbio"].isin(["No"]).to_numpy()
    if key == "exclude GDC prior_treatment = Yes":
        return (f["gdc_prior_treatment"] != "Yes").to_numpy()
    if key == "exclude GDC treatment before diagnosis":
        return (f["gdc_n_treatments_before_dx"] == 0).to_numpy()
    if key == "exclude all three":
        return (f["neoadjuvant_cbio"].isin(["No"]) & (f["gdc_prior_treatment"] != "Yes")
                & (f["gdc_n_treatments_before_dx"] == 0)).to_numpy()
    if key == "stage I-III":
        return f["stage_group"].isin(["I", "II", "III"]).to_numpy()
    if key == "landmark 90 d (PFI.time > 90)":
        return (f["PFI.time"] > 90).to_numpy()
    if key == "no prior malignancy (cBio PRIOR_DX)":
        return (~f["prior_dx_cbio"].astype(str).str.startswith("Yes")).to_numpy()
    raise ValueError(key)


def time_grid(tau, step=30):
    g = list(range(step, int(tau), step))
    if not g or g[-1] != tau:
        g.append(int(tau))
    return g


def cfg_for(cfg, tau):
    c = copy.deepcopy(cfg)
    c["tau"] = int(tau)
    c["time_grid"] = time_grid(tau)
    return c


def build(f, emb, name):
    """Return (df, emb, t, d, tau) for one analysis. f: primary cohort manifest rows, emb aligned with f."""
    spec = {a[0]: a for a in ANALYSES}[name]
    _, key, outcome, L, tau = spec
    m = cohort_mask(f, key)
    df = f[m]; E = emb[m]
    t = df[f"{outcome}.time"].to_numpy(float); d = df[outcome].astype(int).to_numpy()
    if L is not None:
        # landmark on the PFI clock (the cohort filter already keeps PFI.time > L); restart the clock at L
        assert outcome == "PFI" and np.all(t > L)
        t = t - L
    return df, E, t, d, tau
