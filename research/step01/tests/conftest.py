"""Keep synthetic tests runnable on a public checkout without cohort files."""
from pathlib import Path
import pytest

TABLES = Path(__file__).resolve().parents[1] / "step0_final_tables"
MANIFEST = "21_kirc_cohort_manifest.csv"
REQUIRED = {
    "test_cohort_counts_match_step0_table": (MANIFEST, "30_kirc_sensitivity_cohorts.csv"),
    "test_landmark_restarts_clock_and_keeps_only_at_risk": (MANIFEST,),
    "test_os_uses_os_columns": (MANIFEST,),
}

def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name != "test_e7_sensitivity.py":
            continue
        missing = [f for f in REQUIRED.get(item.name, ()) if not (TABLES / f).is_file()]
        if missing:
            item.add_marker(pytest.mark.skip(reason="External cohort files required: " + ", ".join(missing)))
