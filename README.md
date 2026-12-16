<p align="center">
  <img src="docs/assets/cayffein-hero.svg" alt="CAYFFEIN, Samsung Innovation Campus AI 2026, Group 26" width="1120">
</p>

# CAYFFEIN | Caffeine Crash Risk Prediction

A research dashboard for comparing feature representations and running four-class caffeine crash inference on simulated post-consumption data.

<p align="center">
  <img src="docs/assets/badges/python.svg" alt="Python 3.13">
  <img src="docs/assets/badges/streamlit.svg" alt="Streamlit 1.45.1">
  <img src="docs/assets/badges/scikit-learn.svg" alt="scikit-learn 1.8.0">
  <a href="PERFORMANCE_QA.md"><img src="docs/assets/badges/tests.svg" alt="22 automated tests passed"></a>
  <a href="https://cayffein-ai.streamlit.app/"><img src="docs/assets/badges/deployment.svg" alt="Public Streamlit deployment is live"></a>
</p>

**[Open the Live Demo](https://cayffein-ai.streamlit.app/)** · [Production QA](PRODUCTION_QA.md)

## Contents

[Overview](#overview) · [Application gallery](#application-gallery) · [Dataset](#dataset) · [Methodology](#methodology) · [Results](#results) · [Engineering](#engineering) · [Responsible use](#responsible-use) · [Team and acknowledgments](#team-and-acknowledgments)

## Overview

CAYFFEIN explores whether baseline habits, caffeine intake, and recorded post-consumption responses can distinguish four caffeine crash outcomes. The research compares **original processed features**, **autoencoder representations**, and a separate **eight-component PCA baseline**. The production dashboard serves the frozen original-feature Histogram Gradient Boosting classifier.

[![CAYFFEIN Overview showing three held-out metrics, class distribution, and the research pipeline](docs/assets/screenshots/overview.png)](https://cayffein-ai.streamlit.app/)

*Production Overview. Open the image to enter the live dashboard.*

| View | What it shows |
| --- | --- |
| Overview and Data Explorer | Held-out metrics, class balance, and filters for feature distributions and correlations |
| Model Evaluation Lab | Archived validation and PCA comparisons, plus a separate held-out view with confusion, ROC, and permutation evidence |
| Autoencoder Research | The 25-to-8 latent architecture and archived reconstruction loss curves |
| Live Prediction | Four simulated scenarios, manual entry, and the model probabilities for all four classes |
| About & Methodology | Split, model selection, responsible use, and contribution attribution |

**Try a case.** Open **Live Prediction**, select **Mild Afternoon Fatigue**, and click **Predict crash class**. The verified example returned **97.86% model probability** for that class, with all four probabilities available below the chart.

## Application gallery

Captured in Chrome. Data Explorer, both evaluation views, and the prediction results show the optimized local candidate awaiting release. The other captures show the public deployment. Select an image to open its full-resolution view.

<details>
<summary>Explore the data and evaluation pages</summary>

**Data Explorer** · Class and caffeine-source filters, distributions, and predictor correlations.

[![Data Explorer showing filters, data quality counts, distributions, and a correlation heatmap](docs/assets/screenshots/data-explorer.png)](docs/assets/screenshots/data-explorer.png)

**Model Evaluation Lab** · Archived original-feature and autoencoder comparisons alongside the separate PCA validation table.

[![Model Evaluation Lab validation view showing archived macro F1 comparisons and eight-component PCA results](docs/assets/screenshots/evaluation-validation.png)](docs/assets/screenshots/evaluation-validation.png)

**Held-out test** · Metric cards, observed-versus-predicted counts, per-class results, and ROC and permutation plots.

[![Held-out evaluation with test metrics, a confusion matrix, per-class results, four ROC curves, and permutation importance](docs/assets/screenshots/evaluation-held-out.png)](docs/assets/screenshots/evaluation-held-out.png)

**Autoencoder Research** · The eight-unit bottleneck and archived reconstruction losses.

[![Autoencoder Research showing the network architecture and training and validation reconstruction losses](docs/assets/screenshots/autoencoder-research.png)](docs/assets/screenshots/autoencoder-research.png)

</details>

<details>
<summary>Walk through Live Prediction on desktop and mobile</summary>

**Before submission** · The simulated case populates the 14 predictor fields.

[![Live Prediction form with the Mild Afternoon Fatigue simulated scenario loaded before submission](docs/assets/screenshots/live-prediction-before.png)](docs/assets/screenshots/live-prediction-before.png)

**After submission** · The frozen classifier returns Mild Afternoon Fatigue at 97.86%, with four labeled probabilities.

[![Successful Mild Afternoon Fatigue prediction showing 97.86 percent, a four-class probability chart, and an expanded score table](docs/assets/screenshots/live-prediction-result.png)](docs/assets/screenshots/live-prediction-result.png)

**Mobile** · The result and probability chart at a 390 px viewport width.

<a href="docs/assets/screenshots/mobile-prediction.png"><img src="docs/assets/screenshots/mobile-prediction.png" alt="Mobile Live Prediction view showing the Mild Afternoon Fatigue result and the four-class chart" width="340"></a>

</details>

<details>
<summary>Read the methodology and contribution credits</summary>

[![About and Methodology with dataset split, leakage safeguards, limitations, and Group 26 contributions](docs/assets/screenshots/about-methodology.png)](docs/assets/screenshots/about-methodology.png)

</details>

## Dataset

The release includes **8,000 simulated records** and **18 columns** from the team's copy of the [Caffeine Crash & Jitters dataset on Kaggle](https://www.kaggle.com/datasets/samartalwar/caffeine-crash-and-jitters-energy-drinks-and-anxiety). A data check found zero missing cells and zero duplicate rows in this copy. The predictors cover profile, baseline lifestyle, caffeine consumption, and post-consumption response.

| Observed class | Records |
| --- | ---: |
| Sustained / Negligible Crash | 1,036 |
| Mild Afternoon Fatigue | 2,377 |
| Moderate Crash & Lethargy | 2,426 |
| Severe Crash & Tachycardia | 2,161 |

The dataset includes heart-rate increase, jitters, and acute anxiety **after** intake. These measurements determine when the classifier can be used.

## Methodology

1. **Split before fitting.** The seed-42 stratified split used 5,120 training, 1,280 validation, and 1,600 held-out test records. `user_id`, `crash_risk_level`, `crash_severity_score`, and `crash_onset_hours` were excluded from the predictors.
2. **Fit preprocessing on training data.** Numeric predictors use median imputation and standard scaling. Categorical predictors use most-frequent imputation and one-hot encoding. The 14 raw predictors become 25 processed features.
3. **Select on validation.** Macro F1 gives each of the four classes equal weight. The original team comparison favored Histogram Gradient Boosting on the processed original features. The selected classifier was then refit on the transformed training and validation rows for held-out evaluation.
4. **Serve the frozen pipeline.** [The inference module](inference.py) checks the bundle hash and scikit-learn version, validates submitted inputs, and uses the saved preprocessor and classifier. The label encoder maps `predict_proba` outputs back to the four class names. The highest probability determines the displayed class.

<p align="center">
  <img src="docs/assets/inference-pipeline.svg" alt="Inference pipeline from 14 validated inputs through frozen preprocessing and 25 features to Histogram Gradient Boosting and four decoded probabilities" width="690">
</p>

## Results

### Held-out test

The frozen **Histogram Gradient Boosting** model on original processed features was evaluated on **1,600 held-out records**.

| Accuracy | Macro F1 | Macro OvR ROC-AUC |
| ---: | ---: | ---: |
| **78.31%** | **0.7856** | **0.9436** |

Read the [exact metrics](artifacts/metrics.json), [per-class report](artifacts/report.csv), and [production verification](PRODUCTION_QA.md).

### Archived validation comparison

Macro F1 on **1,280 validation records** from the original team experiments. The autoencoder learned an eight-dimensional representation by minimizing reconstruction loss. The original-feature scores were higher for all five classifiers on this split. [Archived validation results](artifacts/notebook_validation.csv).

| Classifier | Original features | Autoencoder · 8 dimensions |
| --- | ---: | ---: |
| Histogram Gradient Boosting | **0.7623** | 0.6327 |
| Logistic Regression | 0.7613 | 0.6233 |
| SVM (RBF) | 0.7592 | **0.6603** |
| Random Forest | 0.7563 | 0.6422 |
| Extra Trees | 0.7197 | 0.6319 |

### Separate PCA validation experiment

An additional AI-assisted experiment fit eight PCA components to the **processed training predictors** and scored the two classifiers on the 1,280-record validation set. It kept the held-out partition untouched. [PCA scores](artifacts/pca_validation.csv).

| Classifier | Original features · macro F1 | PCA · macro F1 |
| --- | ---: | ---: |
| Histogram Gradient Boosting | **0.7623** | 0.6382 |
| Logistic Regression | **0.7613** | 0.6366 |

## Engineering

| Layer | Tools |
| --- | --- |
| Runtime and interface | Python 3.13, Streamlit 1.45.1 |
| Model and artifacts | scikit-learn 1.8.0, joblib 1.5.3 |
| Data and charts | pandas 2.2.3, NumPy 2.3.5, Plotly 6.5.2 |
| Verification | Pytest 9.0.2 and Streamlit AppTest in the development suite, plus signed-out Chrome QA |

<details>
<summary>Release repository structure</summary>

```text
cayffein-ai/
├── app.py                     # Streamlit entry point
├── inference.py               # Bundle checks, preprocessing, and prediction
├── dashboard.css              # Application styling
├── requirements.txt           # Pinned runtime dependencies
├── data.csv                   # Released simulated records
├── artifacts/                 # Frozen bundle and saved evaluation artifacts
├── .streamlit/config.toml     # Streamlit configuration
├── .devcontainer/             # Existing Codespaces configuration
├── .gitignore
├── docs/assets/               # SVGs, badges, and production screenshots
├── PRODUCTION_QA.md           # Hosted acceptance evidence
├── PERFORMANCE_QA.md          # Candidate benchmarks and responsive checks
└── README.md
```

</details>

### Install and run

Use Python 3.13 and an authorized checkout of the private repository. From its root, create a virtual environment and install the pinned runtime dependencies.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

<details>
<summary>Windows PowerShell commands</summary>

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

</details>

Open `http://localhost:8501`. Inference uses the released local artifacts and requires no API key.

If the Windows launcher is unavailable, create the environment by running `-m venv .venv` with your installed Python 3.13 executable.

### Automated tests

The authorized development suite passed **22 tests** against the optimized candidate. It covers the data and bundle, validation, probability mapping, all six pages, both evaluation views, sorting, compact chart statistics, and prediction workflows. With the separately maintained test directory available, run the following from the release root in the active environment.

```bash
python -m pip install pytest==9.0.2
python -m pytest -q -p no:cacheprovider --import-mode=importlib /path/to/authorized-tests
```

Replace `/path/to/authorized-tests` with the directory containing the authorized suite. The GitHub release includes runtime files and the [production QA record](PRODUCTION_QA.md).

See [Performance and responsive QA](PERFORMANCE_QA.md) for the candidate measurements and browser checks.

### Deployment

[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud) serves `app.py` from `main`. The **app is public** and the **source repository is private**. Signed-out desktop and mobile browser checks covered all six pages. The four hosted desktop scenario vectors matched independent local inference from the frozen bundle. [Hosted verification details](PRODUCTION_QA.md).

## Responsible use

CAYFFEIN is an educational research project built on **simulated data**. Predictions rely on measurements taken after caffeine consumption. They have no medical or clinical validation. Model probabilities lack clinical calibration and should not guide health decisions. The evaluation describes the held-out simulation split. External performance and calibration remain open questions.

## Team and acknowledgments

**Group 26 · Samsung Innovation Campus AI 2026** produced the original research and model comparison. **Ibrahem Alhuossien** worked on evaluation, comparison, interpretation, and the interactive demo. He deployed the app and verified public access in Chrome Incognito. The Streamlit application development, additional PCA experiment, and automated verification were AI-assisted.

The dataset comes from [Caffeine Crash & Jitters on Kaggle](https://www.kaggle.com/datasets/samartalwar/caffeine-crash-and-jitters-energy-drinks-and-anxiety). The dashboard uses [Streamlit](https://streamlit.io/), [scikit-learn](https://scikit-learn.org/stable/), and [Plotly for Python](https://plotly.com/python/).
