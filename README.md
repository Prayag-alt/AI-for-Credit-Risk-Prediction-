# 🏦 Credit Risk Prediction with Explainable AI

An interactive Streamlit web application that predicts credit risk using three machine learning models (**Logistic Regression**, **Random Forest**, and **XGBoost**) with transparent, per-applicant **SHAP** explanations and side-by-side model comparison.

## Features

- **Predict Risk tab**: Enter applicant details in the sidebar, choose a model, get a risk probability verdict, probability breakdown chart, and live SHAP feature-contribution explanation.
- **Model Comparison tab**: Runs all three models on the same applicant input, flags agreement/disagreement, plots a probability comparison chart, and recommends the most confident/majority model.
- **Reproducible pipeline**: End-to-end training script (`train.py`) generates models, encoders, scaler, and evaluation plots in `models/`.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run App.py
```

To retrain all models and regenerate evaluation/SHAP/LIME plots:

```bash
python train.py
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (make sure `models/*.pkl` and `data/german_credit.csv` are included).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select this repository, branch `main`, and set the main file path to `app.py`.
4. Click **Deploy**.
