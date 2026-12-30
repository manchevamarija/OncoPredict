# Reproducing OncoPredict checks

## Public checkout

From the repository root, use Python 3.12 and Node.js 22. The following commands use a separate environment for the research tests. They require no slides, GPU, model downloads or access token.

```powershell
node smoke.js
py -3.12 -m venv .venv-tests
$python = ".\.venv-tests\Scripts\python.exe"
& $python verify_results.py
& $python -m pip install -r requirements-test.txt
& $python -m pytest -q -rs research/step01/tests
& $python -m pytest -q -rs research/step2a/tests
```

Run the suites in separate processes. Each contains a different version of the package named oncopredict. [GitHub Actions](../.github/workflows/checks.yml) runs the same checks on Linux. To run the application, use the [launcher](../README.md#getting-started) and its own dependencies.

| Check | Scope |
| --- | --- |
| smoke.js | Probability bounds, normalization and monotone survival curves across 163 embedded profiles with fixed demonstration inputs |
| verify_results.py | Arithmetic and model rankings in the aggregate tables below |
| STEP 1 | Survival metrics, preprocessing, controls, swaps, ablations, sensitivity definitions and site splits |
| STEP 2A | Masking, imputation and averaging across compatible classes |

Three STEP 1 tests require cohort files. The test report lists their names and reasons when files are absent. To enable them, place the authorized original files in a private working copy under `research/step01/step0_final_tables/` and rerun STEP 1. The files are `21_kirc_cohort_manifest.csv` and `30_kirc_sensitivity_cohorts.csv`. Do not commit either file. Optional cross-checks use statsmodels and lifelines, included in the test dependencies.

## From results to claims

- [STEP 2A](../results/STEP2A_results_A_D.csv) — select MCAR, SG, p = 0.25. Compute 100 × (IBS_A − IBS_B) / IBS_A to obtain 4.62%. This is the overall relative error reduction when both labels were randomly masked for a quarter of the sample. The masked-only columns answer a separate question.
- [Complete records](../results/e1_comparisons.csv) — the corrected interval for the mean clinical minus multimodal IBS includes zero across 15 test folds.
- [External survival](../results/2B_reference.csv) — the CPTAC external column gives C-indices of 0.7920 and 0.7903. The paired difference interval includes zero. This analysis uses overall survival in 105 patients.
- [External classification](../results/OncoPredict_CPTAC_imputation.csv) — 110 cases. Accuracy measures the top choice. Log loss uses the probability assigned to the observed label. The two metrics can favor different models.

## Full research reproduction

The public checks validate code and saved summaries. They do not reproduce patient-level fitting, estimate fresh confidence intervals or validate clinical deployment.

The [STEP 1 configuration](../research/step01/config_step1.json) records the seed, time grid and resampling design. The [STEP 2A protocol](../research/step2a/STEP2_PROTOCOL_v1_1.md) and [configuration](../research/step2a/config_step2a.json) identify the masking designs and required fold assignments. The original checksum list also references private inputs that are intentionally absent. Preserve original line endings for byte-level verification.

For the first-split model export, use a separate private workspace and the original trusted archives. The fitting script executes code from the archives. It requires the original TRACE parquet, cohort manifest and training artifacts. Install the dependencies from model/requirements.txt in a separate environment. Supply a directory containing all three archives.

- OncoPredict_STEP0_STEP1_archive.zip
- step2a_package.zip
- oncopredict_step0_inputs.tar

```powershell
# Run from a private output folder with the research environment active.
python C:\Projects\OncoPredict\model\train4.py C:\Private\OncoPredictInputs
```

Keep generated arrays and patient-level files outside the repository. Full external validation additionally requires the original CPTAC inputs and processing environment. The public aggregate CSVs alone cannot reproduce it.
