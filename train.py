"""
train.py
--------
End-to-end training pipeline for Explainable AI Credit Risk Prediction.

Usage:
    python train.py

Outputs (saved to models/):
    • logistic_regression.pkl
    • random_forest.pkl
    • xgboost.pkl
    • encoders.pkl
    • scaler.pkl
    • feature_names.pkl
    • confusion matrix PNGs
    • SHAP summary PNGs
    • SHAP individual PNGs
    • LIME PNGs
    • feature importance PNGs
    • model_comparison.png
"""

import logging
import os
from pathlib import Path

# ── Local imports ──────────────────────────────────────────────────────────
from utils.preprocessing import full_preprocessing_pipeline, save_artifact
from utils.models import (
    build_models, train_all_models, evaluate_all_models,
    plot_confusion_matrices, plot_model_comparison,
    plot_shap_summary, plot_shap_individual,
    plot_lime_explanation, plot_feature_importance,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH  = Path("data/german_credit.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def main():
    # ── 0. Generate dataset if it doesn't exist ───────────────────────────
    if not DATA_PATH.exists():
        logger.info("Dataset not found – generating synthetic data …")
        os.system(f"python data/generate_data.py")

    # ── 1. Preprocess ─────────────────────────────────────────────────────
    logger.info("─── Step 1: Preprocessing ───")
    (X_train, X_test,
     y_train, y_test,
     feature_names,
     encoders, scaler) = full_preprocessing_pipeline(str(DATA_PATH))

    # Save preprocessing artefacts
    save_artifact(encoders,      MODELS_DIR / "encoders.pkl")
    save_artifact(scaler,        MODELS_DIR / "scaler.pkl")
    save_artifact(feature_names, MODELS_DIR / "feature_names.pkl")

    # ── 2. Build & train models ──────────────────────────────────────────
    logger.info("─── Step 2: Training models ───")
    models = build_models()
    models = train_all_models(models, X_train, y_train)

    # Save each model
    for name, model in models.items():
        fname = MODELS_DIR / f"{name.replace(' ', '_').lower()}.pkl"
        save_artifact(model, fname)

    # ── 3. Evaluate ──────────────────────────────────────────────────────
    logger.info("─── Step 3: Evaluation ───")
    metrics_df = evaluate_all_models(models, X_test, y_test)
    print("\n📊  Metric Summary")
    print(metrics_df.round(4).to_string())

    # ── 4. Plots ─────────────────────────────────────────────────────────
    logger.info("─── Step 4: Confusion matrices ───")
    plot_confusion_matrices(models, X_test, y_test, save_dir=str(MODELS_DIR))

    logger.info("─── Step 4b: Model comparison chart ───")
    plot_model_comparison(metrics_df, save_dir=str(MODELS_DIR))

    logger.info("─── Step 4c: Feature importance plots ───")
    for name, model in models.items():
        plot_feature_importance(model, name, feature_names, save_dir=str(MODELS_DIR))

    # ── 5. SHAP ──────────────────────────────────────────────────────────
    logger.info("─── Step 5: SHAP Explainability ───")
    # Use first test sample as "individual" explanation example
    sample = X_test.iloc[[0]]

    for name, model in models.items():
        logger.info(f"  SHAP summary → {name}")
        plot_shap_summary(model, name, X_train, X_test,
                          feature_names, save_dir=str(MODELS_DIR))

        logger.info(f"  SHAP individual → {name}")
        plot_shap_individual(model, name, X_train, sample,
                             feature_names, save_dir=str(MODELS_DIR))

        logger.info(f"  LIME → {name}")
        plot_lime_explanation(model, name, X_train, sample,
                              feature_names, save_dir=str(MODELS_DIR))

    logger.info("═" * 55)
    logger.info("✅  Training complete!  All artefacts saved to models/")
    logger.info("   Run the Streamlit app: streamlit run app.py")
    logger.info("═" * 55)


if __name__ == "__main__":
    main()