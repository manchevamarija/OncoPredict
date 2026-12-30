# OncoPredict

### AI-Powered Multimodal Cancer Prognosis and Survival Analysis

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Research-00897B)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Digital%20Pathology-6A1B9A)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

[![OncoPredict checks](https://github.com/manchevamarija/OncoPredict/actions/workflows/checks.yml/badge.svg)](https://github.com/manchevamarija/OncoPredict/actions/workflows/checks.yml)

[Quick start](#getting-started) · [Results](#key-findings) · [Reproducibility guide](docs/REPRODUCIBILITY.md)

## Overview

OncoPredict is a multimodal artificial intelligence research project that
explores how digital pathology and clinical information can be combined
to improve cancer prognosis and survival prediction.

The system focuses on clear cell renal cell carcinoma (ccRCC), a form
of kidney cancer, and investigates whether deep learning representations
extracted from histopathology images can provide additional predictive
information when clinical records are incomplete.

By integrating computer vision, deep learning, statistical modeling and
survival analysis, OncoPredict provides an interactive environment for
exploring cancer progression risk, comparing predictive models and
evaluating the contribution of medical imaging to healthcare analytics.

![OncoPredict comparing two estimated three-year risks and event-free probability curves](docs/dashboard.png)

*Interactive simulation in Macedonian using the first built-in example. The curves show estimated probabilities of remaining free of a progression-free interval (PFI) event.*

## Motivation

Medical datasets frequently contain incomplete clinical information,
which can affect the reliability of predictive models.

At the same time, histopathology images contain rich morphological
information about tissue structure and tumor characteristics.

OncoPredict investigates whether this information can be extracted
automatically using artificial intelligence and incorporated into
predictive models to support more informative risk estimation.

The central research question is:

> Can artificial intelligence extract meaningful information from
> histopathology images to improve cancer prognosis when clinical
> information is incomplete?

## Key Features

- **Multimodal Machine Learning**  
  Integration of clinical information and image-derived representations.

- **Digital Pathology Analysis**  
  Automated processing of whole-slide histopathology images in SVS
  and DICOM formats.

- **Deep Learning Feature Extraction**  
  Extraction of high-dimensional visual representations using
  pretrained CONCH and TITAN foundation models.

- **Custom Neural Network**  
  A trained multilayer perceptron for estimating missing clinical
  characteristics from multimodal information.

- **Survival Analysis**  
  Statistical modeling of disease progression and time-dependent
  event probabilities.

- **Missing Data Imputation**  
  Evaluation of image-assisted methods for estimating unavailable
  clinical information.

- **Interactive Risk Simulation**  
  Dynamic visualization of predicted risk, survival curves and
  model comparisons.

- **External Validation**  
  Evaluation of model generalization using an independent dataset.

## System Architecture

```mermaid
flowchart TD
    A[Histopathology Images] --> B[Image Preprocessing]
    B --> C[Tissue Patch Extraction]
    C --> D[CONCH Feature Extraction]
    D --> E[TITAN Slide Representation]

    F[Clinical Information] --> G[Multimodal Integration]
    E --> G

    G --> H[Survival Modeling]
    G --> I[Missing Data Imputation]
    G --> J[Neural Classification]

    I --> H

    H --> K[Risk Estimation]
    K --> L[Interactive Dashboard]
    J --> L
```

## How It Works

### 1. Medical Image Processing

The system processes high-resolution histopathology images and
identifies relevant tissue regions. These regions are divided into
smaller patches suitable for deep learning analysis.

### 2. Deep Learning Representation

CONCH extracts visual features from individual tissue patches.
TITAN aggregates these features and their spatial relationships
into a compact, 768-dimensional representation of the entire slide.

This representation allows complex visual information to be
incorporated into machine learning models.

### 3. Multimodal Integration

Image-derived representations are combined with available clinical
information to support predictive modeling.

The system evaluates different approaches depending on the
availability of clinical information.

### 4. Prediction and Analysis

Survival models estimate event probabilities over time, while a
separate neural network estimates missing clinical characteristics.

The application allows users to explore how different inputs
influence the resulting predictions.

### 5. Interactive Visualization

The web interface presents model comparisons, probability
distributions, survival curves and experimental results through
an interactive dashboard.

## Datasets

The project uses two publicly available cancer research cohorts.

| Dataset | Purpose | Patients |
|---------|---------|---------:|
| TCGA-KIRC | Model development and internal evaluation | 489 |
| CPTAC-CCRCC | External imputation evaluation | 110 |
| CPTAC-CCRCC | External survival evaluation | 105 |

The two CPTAC analyses use overlapping patient populations with
different eligibility criteria.

## Research and Evaluation

The experimental framework investigates the predictive contribution
of histopathology images under different clinical data availability
scenarios.

The evaluation includes:

- Clinical baseline models
- Multimodal predictive models
- Neural network classification
- Missing data simulations
- Cross-validation
- Sensitivity and robustness analyses
- External cohort validation
- Probability calibration
- Statistical uncertainty estimation

### Evaluation Metrics

| Metric | Purpose |
|--------|---------|
| Integrated Brier Score (IBS) | Time-dependent prediction error |
| Concordance Index (C-index) | Risk ranking performance |
| Time-dependent AUC | Discrimination at specific time points |
| Log Loss | Quality of predicted class probabilities |
| Accuracy | Classification performance |

## Key Findings

| Experiment | Result |
|-----------|--------|
| Image-assisted imputation | 4.62% relative reduction in overall IBS under 25% random joint masking |
| Internal clinical imputation accuracy | 29.4% |
| Internal image-assisted imputation accuracy | 36.2% |
| External image-assisted joint accuracy | 38.2% |
| External clinical survival C-index | 0.7920 |
| External multimodal survival C-index | 0.7903 |

The internal classification results correspond to one held-out
split of 163 cases.

The experiments suggest that histopathology-derived features can
provide useful complementary information when clinical records
are incomplete.

When complete clinical information was available, the addition of
image representations did not demonstrate a consistent improvement
in survival prediction.

The custom neural network achieved the lowest external log loss
across all three evaluated classification tasks.

Detailed experimental results are available in the
[results directory](results/).

## Technologies

| Category | Technologies |
|----------|-------------|
| Programming Languages | Python, JavaScript |
| Deep Learning | PyTorch, Transformers |
| Machine Learning | Scikit-learn |
| Computer Vision | OpenCV, OpenSlide |
| Digital Pathology | CONCH, TITAN |
| Medical Imaging | DICOM, SVS, PyDICOM |
| Data Processing | NumPy, Pandas |
| Statistical Modeling | Cox Proportional Hazards |
| Frontend | HTML, CSS, JavaScript |
| Automation | PowerShell |

## Project Structure

```text
OncoPredict/
├── model/
│   └── train4.py
├── research/
│   ├── step01/
│   └── step2a/
├── results/
├── core.py
├── server.py
├── index.html
├── smoke.js
├── Start.ps1
├── requirements-app.txt
└── README.md
```

## Getting Started

### Clone the repository

```bash
git clone https://github.com/manchevamarija/OncoPredict.git
cd OncoPredict
```

### Run the interactive demo

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start.ps1 -Demo
```

The demo includes 163 embedded examples and can run directly in
a web browser without installing Python or downloading model weights.

### Run the full application

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start.ps1
```

Open the application at:

```text
http://127.0.0.1:8765
```

The full application supports local histopathology image processing
and requires Python 3.12 and approved access to the pretrained
foundation models.

### Run numerical verification

```bash
node smoke.js
```

The verification script checks probability distributions and
survival curves across all embedded examples.

## Scientific Contribution

The project brings together several areas of artificial intelligence
and computational healthcare within a unified experimental framework.

Its main contributions include:

- Integration of pathology foundation models with survival analysis.
- Development of a custom neural network for clinical imputation.
- Evaluation of multimodal learning under incomplete data conditions.
- Investigation of model generalization across independent cohorts.
- Development of an interactive application for exploring
  multimodal predictions and experimental results.

## Reproducibility

See the [reproduction guide](docs/REPRODUCIBILITY.md) for local tests, dependencies, input files and the distinction between verifying summaries and retraining.

The [external survival table](results/2B_reference.csv) reports overall survival. The internal PFI analysis uses a different endpoint.

The repository contains application source code, model training
scripts, experimental implementations and selected aggregated results.

Full experimental reproduction requires the original research
datasets, preprocessing artifacts and appropriate model access.

Raw medical images, access credentials and pretrained model weights
are excluded from this repository.

## Resources

- [The Cancer Genome Atlas (TCGA)](https://www.cancer.gov/tcga)
- [Clinical Proteomic Tumor Analysis Consortium (CPTAC)](https://proteomics.cancer.gov/programs/cptac)
- [TITAN](https://huggingface.co/MahmoodLab/TITAN)
- [CONCH](https://github.com/mahmoodlab/CONCH)

## Disclaimer

OncoPredict is an academic research prototype developed for
educational and experimental purposes.

It is not a certified medical device and must not be used for
clinical diagnosis, treatment recommendations or medical
decision-making.

