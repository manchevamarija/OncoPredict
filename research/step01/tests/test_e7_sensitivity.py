"""Tests for the E7 final sensitivity definitions. Run: python -m pytest -q tests/"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oncopredict import e7_sensitivity as S7        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config_step1.json")))


def manifest():
    m = pd.read_csv(os.path.join(ROOT, CFG["cohort"]["manifest"]), index_col=0, dtype={"tss_code": str})
    return m[m["included"]].copy()


def test_grid_rule_reproduces_frozen_grid_and_other_horizons():
    assert S7.time_grid(1095) == CFG["time_grid"]
    g = S7.time_grid(1460); assert g[0] == 30 and g[-2] == 1440 and g[-1] == 1460
    g = S7.time_grid(1005); assert g[-2] == 990 and g[-1] == 1005
    c = S7.cfg_for(CFG, 1460)
    assert c["tau"] == 1460 and CFG["tau"] == 1095 and CFG["time_grid"][-1] == 1095   # original untouched


def test_cohort_counts_match_step0_table():
    f = manifest()
    tab = pd.read_csv(os.path.join(ROOT, "step0_final_tables", "30_kirc_sensitivity_cohorts.csv"))
    for row in tab.itertuples():
        m = S7.cohort_mask(f, row.cohort)
        assert (m.sum(), int(f[m]["PFI"].sum()), int(f[m]["OS"].sum())) == (row.patients, row.PFI_events, row.OS_events)
        assert S7.STEP0_COUNTS[row.cohort] == (row.patients, row.PFI_events, row.OS_events)


def test_landmark_restarts_clock_and_keeps_only_at_risk():
    f = manifest(); E = np.zeros((len(f), 3))
    df, _, t, d, tau = S7.build(f, E, "landmark_90d")
    assert tau == 1005 and len(df) == 447 and np.all(t > 0)
    assert np.allclose(t, df["PFI.time"].to_numpy(float) - 90)
    assert np.array_equal(d, df["PFI"].astype(int).to_numpy())


def test_os_uses_os_columns():
    f = manifest(); E = np.zeros((len(f), 3))
    df, _, t, d, tau = S7.build(f, E, "OS")
    assert len(df) == 489 and d.sum() == 161 and np.array_equal(t, f["OS.time"].to_numpy(float))
