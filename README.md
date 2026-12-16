# CAYFFEIN

[Open the public Streamlit app](https://cayffein-ai.streamlit.app/) · [Production QA](PRODUCTION_QA.md)

CAYFFEIN is Group 26's educational dashboard for four-class caffeine crash classification using 8,000 simulated records. The public app shows dataset distributions, evaluation results, and live inference with the frozen Histogram Gradient Boosting classifier. The model uses recorded post-consumption signals and its probabilities lack clinical calibration.

## Run the dashboard locally

Use Python 3.13. In an isolated environment, install and launch from the repository root.

```console
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit Community Cloud uses the `main` branch and `app.py` entry point. The GitHub repository is private and the app is publicly viewable. Keep those access settings independent when updating the deployment.

## Research and contributions

Group 26 produced the original research and model comparison. Ibrahem Alhuossien's project scope covered evaluation, model comparison, interpretation, and the interactive demo. The Streamlit application development and the additional PCA evaluation were AI-assisted. The PCA table reports a separate validation experiment. The frozen original-feature model and held-out evidence remain the team release baseline.

## Quick demo

Open **Live Prediction**, select **Mild Afternoon Fatigue**, and click **Predict crash class**. The production example returned **97.86%** model probability for that class and four labeled probability bars.
