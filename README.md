# OncoPredict v6

**Can a pathology slide improve kidney cancer risk estimates when clinical records are incomplete?**

OncoPredict is a research prototype for clear cell renal cell carcinoma (ccRCC). It combines clinical variables with features extracted from digitized tissue slides. The interactive application estimates the probability of a progression-free interval (PFI) event within three years and plots the probability of remaining event-free over time.

**Main finding.** Image features helped when both tumor stage and grade were hidden in a controlled experiment. With complete clinical information, the study found no clear improvement in survival prediction.

Marija Mancheva · Faculty of Computer Science and Engineering (FINKI), Ss. Cyril and Methodius University in Skopje · Smart Healthcare and Smart Cities

> For research and education only. Use de-identified data. The prototype does not diagnose cancer, recommend treatment or establish an individual's prognosis.

## What the project does

1. **Processes whole-slide images.** The local Python server reads an SVS slide or a DICOM WSI series, selects tissue patches and prepares them at approximately 20× magnification. The pretrained CONCH encoder extracts patch features. TITAN combines the features and their spatial positions into a 768-dimensional slide vector.
2. **Estimates risk with complete records.** The application compares a clinical Cox model with a model that also uses projected image features. Clinical inputs include age, sex, tumor stage, grade and collection site.
3. **Handles missing stage or grade.** The application assigns probabilities to compatible stage–grade combinations. Method A uses clinical information. Method B also uses TITAN features. Both average predictions from the same clinical survival model using those probabilities.
4. **Tests a separate neural classifier.** A multilayer perceptron (MLP) trained for this project uses age, sex, site and eight TITAN components. Its hidden layer has 16 ReLU units. It estimates probabilities for 12 combinations of four stages and three grade groups. Its output is displayed separately and does not change the survival curves.

The project uses pretrained CONCH and TITAN weights. The work includes slide processing, downstream model training, missing-data experiments, external evaluation and a local interface.

## Results

### Survival prediction

| Experiment | Comparison | Finding |
| --- | --- | --- |
| TCGA-KIRC, complete records, 15 test folds | Clinical model vs. clinical model with TITAN | Mean integrated Brier score (IBS) difference of 0.000058, corrected interval −0.002025 to 0.002142 |
| TCGA-KIRC, stage and grade hidden at random for 25% of records | Clinical vs. image-assisted imputation | Overall IBS fell from 0.099564 to 0.094965, a 4.62% relative reduction |
| CPTAC-CCRCC, 105 patients, overall survival | Clinical vs. clinical plus TITAN | C-index of 0.7920 vs. 0.7903 |

Lower IBS indicates smaller prediction error. The 4.62% reduction applies to the entire evaluation sample under the specified masking scenario. It measures prediction error, not a change in patient risk. The external analysis measured overall survival (OS), a different endpoint from PFI.

[Complete-record comparisons](results/e1_comparisons.csv) · [Missing-data experiments](results/STEP2A_results_A_D.csv) · [External survival metrics](results/2DE_metrics.csv)

### Predicting the hidden stage–grade combination

| Cohort | Clinical A | TITAN-assisted B | MLP |
| --- | ---: | ---: | ---: |
| TCGA-KIRC, one test split, 163 cases | 29.4% | 36.2% | 33.1% |
| CPTAC-CCRCC, 110 cases | 35.5% | 38.2% | 34.5% |

Each percentage measures how often the most probable combination matched both recorded labels. On CPTAC, B had the highest joint accuracy. The MLP had the lowest log loss for the joint task (2.0875), stage (1.2605) and grade (0.8520). Log loss also considers how much probability the model assigned to the correct answer.

[External imputation results](results/OncoPredict_CPTAC_imputation.csv)

## Run the offline demo

Open `index.html` directly, or run the following from the repository root in Windows PowerShell.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start.ps1 -Demo
```

No Python installation or GPU is required. The interface is in Macedonian.

1. Choose one of the 163 embedded test projections under **Тестен пример**.
2. Set both **Стадиум** (stage) and **Градус** (grade) to **Непознат** (unknown).
3. Compare the three-year risk estimates and expand **Невронска мрежа** to inspect the 12 class probabilities.
4. Enter known stage and grade values to switch to the complete-record comparison.

You can also load a compatible 768-dimensional TITAN `.npy` vector. Uploaded inputs use the fallback site category. Verify age and sex before interpreting the simulation.

## Process a local slide

Use 64-bit Python 3.12 on Windows. The launcher looks for an existing environment or creates `.venv`. Initial downloads may take several GB.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start.ps1
```

Add `-Cpu` for CPU mode. Open http://127.0.0.1:8765 and keep the terminal open. Stop the server with Ctrl+C.

- Obtain approved access to [TITAN](https://huggingface.co/MahmoodLab/TITAN). Enter a Hugging Face READ token only at the hidden local prompt. The loader uses a pinned revision with `trust_remote_code=True` in `core.py`.
- Select one de-identified H&E tumor SVS slide or all files from one compatible DICOM WSI series. Choose **Обработи препарат** to process the slide.
- SVS resampling to approximately 20× is experimental. See [resolution notes](README_SVS_20X.txt).

A local demonstration processed 2,525 patches from one SVS slide on an NVIDIA RTX 3050 Ti Laptop GPU. The case was part of the training set. This run demonstrates the processing workflow and cannot establish independent predictive accuracy.

## Code and reproducibility

| Path | Purpose |
| --- | --- |
| `index.html` | Browser interface, fitted parameters and inference |
| `server.py`, `core.py` | Local server, slide processing and feature extraction |
| `model/train4.py` | Downstream model fitting for the first outer split |
| `research/step01/`, `research/step2a/` | Cohort preparation, model comparisons and missing-data experiments |
| `results/` | Selected aggregate results |
| `smoke.js` | Numerical checks for the embedded examples |

Run `node smoke.js` with Node.js to check the 12-class probability distributions and survival curves for all 163 embedded examples at age 47, male, with both labels hidden. This checks numerical consistency. It does not rerun training, process slides or measure prediction accuracy.

Retraining with `model/train4.py` requires the original trusted archives `OncoPredict_STEP0_STEP1_archive.zip`, `step2a_package.zip` and `oncopredict_step0_inputs.tar`. Pass their containing directory as the first argument. Research scripts may require additional dependencies and adjustments to environment-specific paths.

The repository excludes raw slides, the local demonstration vector, access tokens and pretrained model weights. Follow the terms of the original datasets and models.
