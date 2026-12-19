"""
utils/models.py
---------------
Model building, evaluation, SHAP/LIME explainability helpers.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay,
)
import xgboost as xgb
import shap
import warnings, logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {"Logistic Regression": "#4C72B0",
           "Random Forest":       "#DD8452",
           "XGBoost":             "#55A868"}


# ══════════════════════════════════════════════════════════════════════════════
#  1.  Model factory
# ══════════════════════════════════════════════════════════════════════════════
def build_models() -> dict:
    """Return a dict of un-trained sklearn-compatible models."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42,
            class_weight="balanced", n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, scale_pos_weight=1
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  2.  Training
# ══════════════════════════════════════════════════════════════════════════════
def train_all_models(models: dict, X_train, y_train) -> dict:
    """Fit every model and return the same dict (mutated in-place)."""
    for name, model in models.items():
        logger.info(f"Training {name} …")
        model.fit(X_train, y_train)
        logger.info(f"  ✓ {name} trained.")
    return models


# ══════════════════════════════════════════════════════════════════════════════
#  3.  Evaluation
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Compute and print all metrics for one model."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1":        f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_test, y_proba),
    }

    print(f"\n{'═'*55}")
    print(f"  {name}")
    print(f"{'═'*55}")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")
    print("\n" + classification_report(y_test, y_pred,
                                       target_names=["Good Risk", "Bad Risk"]))
    return metrics


def evaluate_all_models(models: dict, X_test, y_test) -> pd.DataFrame:
    """Evaluate every model; return a comparison DataFrame."""
    records = {}
    for name, model in models.items():
        records[name] = evaluate_model(name, model, X_test, y_test)
    return pd.DataFrame(records).T


# ══════════════════════════════════════════════════════════════════════════════
#  4.  Confusion-matrix plots
# ══════════════════════════════════════════════════════════════════════════════
def plot_confusion_matrices(models: dict, X_test, y_test, save_dir: str = "models"):
    """Save a confusion-matrix PNG for every model."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        y_pred = model.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        disp    = ConfusionMatrixDisplay(cm, display_labels=["Good Risk", "Bad Risk"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion Matrix — {name}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fname = Path(save_dir) / f"cm_{name.replace(' ', '_').lower()}.png"
        fig.savefig(fname, dpi=120)
        plt.close(fig)
        logger.info(f"Saved confusion matrix → {fname}")


# ══════════════════════════════════════════════════════════════════════════════
#  5.  Metric comparison bar chart
# ══════════════════════════════════════════════════════════════════════════════
def plot_model_comparison(metrics_df: pd.DataFrame, save_dir: str = "models"):
    """Bar chart comparing all models across all metrics."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    x      = np.arange(len(metrics_df.columns))
    width  = 0.25
    for i, (idx, row) in enumerate(metrics_df.iterrows()):
        ax.bar(x + i * width, row.values, width, label=idx,
               color=list(PALETTE.values())[i], alpha=0.88, edgecolor="white")

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics_df.columns, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fname = Path(save_dir) / "model_comparison.png"
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    logger.info(f"Saved comparison chart → {fname}")


# ══════════════════════════════════════════════════════════════════════════════
#  6.  SHAP explainability
# ══════════════════════════════════════════════════════════════════════════════
def get_shap_explainer(model, X_train: pd.DataFrame, model_name: str):
    """Return the right SHAP explainer for the model type."""
    if "XGBoost" in model_name:
        return model
    if "Random Forest" in model_name:
        return shap.TreeExplainer(model)
    # Use KernelExplainer for Logistic Regression (slower but universal)
    background = shap.sample(X_train, 100, random_state=42)
    return shap.KernelExplainer(model.predict_proba, background)


def compute_shap_values(explainer, X: pd.DataFrame, model_name: str):
    """Compute SHAP values, always returning a 2-D array for class-1."""
    if "XGBoost" in model_name:
        import xgboost as xgb
        dmat = xgb.DMatrix(X)
        contribs = explainer.get_booster().predict(dmat, pred_contribs=True)
        return np.asarray(contribs[:, :-1], dtype=float)
    shap_values = explainer.shap_values(X)
    # TreeExplainer on RF returns list [class0, class1]
    if isinstance(shap_values, list):
        return shap_values[1]
    # KernelExplainer returns (n, features, 2) or (n, features)
    if shap_values.ndim == 3:
        return shap_values[:, :, 1]
    return shap_values


def plot_shap_summary(
    model, model_name: str,
    X_train: pd.DataFrame, X_test: pd.DataFrame,
    feature_names: list, save_dir: str = "models",
):
    """SHAP beeswarm summary plot saved to PNG."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"Computing SHAP values for {model_name} …")

    explainer   = get_shap_explainer(model, X_train, model_name)
    shap_vals   = compute_shap_values(explainer, X_test, model_name)

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_vals, X_test,
        feature_names=feature_names,
        plot_type="dot", show=False,
    )
    plt.title(f"SHAP Summary — {model_name}", fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    fname = Path(save_dir) / f"shap_summary_{model_name.replace(' ', '_').lower()}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved SHAP summary → {fname}")


def plot_shap_individual(
    model, model_name: str,
    X_train: pd.DataFrame,
    instance: pd.DataFrame,
    feature_names: list,
    save_dir: str = "models",
) -> np.ndarray:
    """
    SHAP waterfall plot for a single instance.
    Returns shap_values array (for reuse in Streamlit).
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    explainer = get_shap_explainer(model, X_train, model_name)
    shap_vals = compute_shap_values(explainer, instance, model_name)

    # ── waterfall (bar-style fallback) ───────────────────────────────────────
    sv_single   = shap_vals[0]                      # shape (n_features,)
    sorted_idx  = np.argsort(np.abs(sv_single))[::-1][:12]
    top_feats   = [feature_names[i] for i in sorted_idx]
    top_vals    = sv_single[sorted_idx]
    colors      = ["#d62728" if v > 0 else "#1f77b4" for v in top_vals]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top_feats[::-1], top_vals[::-1], color=colors[::-1], edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on log-odds)", fontsize=10)
    ax.set_title(f"Individual Prediction Explanation — {model_name}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fname = Path(save_dir) / f"shap_individual_{model_name.replace(' ', '_').lower()}.png"
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    logger.info(f"Saved SHAP individual → {fname}")
    return shap_vals


# ══════════════════════════════════════════════════════════════════════════════
#  7.  LIME explainability (optional)
# ══════════════════════════════════════════════════════════════════════════════
def plot_lime_explanation(
    model, model_name: str,
    X_train: pd.DataFrame,
    instance: pd.DataFrame,
    feature_names: list,
    save_dir: str = "models",
):
    """LIME bar chart for a single instance."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        logger.warning("LIME not installed – skipping. Run: pip install lime")
        return

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    explainer = LimeTabularExplainer(
        X_train.values,
        feature_names=feature_names,
        class_names=["Good Risk", "Bad Risk"],
        discretize_continuous=True,
        random_state=42,
    )
    exp = explainer.explain_instance(
        instance.values[0],
        model.predict_proba,
        num_features=12,
    )

    fig = exp.as_pyplot_figure()
    fig.suptitle(f"LIME Explanation — {model_name}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fname = Path(save_dir) / f"lime_{model_name.replace(' ', '_').lower()}.png"
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    logger.info(f"Saved LIME plot → {fname}")


# ══════════════════════════════════════════════════════════════════════════════
#  8.  Feature importance (tree models)
# ══════════════════════════════════════════════════════════════════════════════
def plot_feature_importance(
    model, model_name: str,
    feature_names: list,
    save_dir: str = "models",
):
    """Bar chart of built-in feature importances (RF / XGBoost only)."""
    if not hasattr(model, "feature_importances_"):
        logger.info(f"{model_name} has no built-in feature_importances_; skipping.")
        return

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    importances = model.feature_importances_
    sorted_idx  = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color="#4C72B0", edgecolor="white",
    )
    ax.set_xlabel("Importance", fontsize=10)
    ax.set_title(f"Feature Importances — {model_name}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fname = Path(save_dir) / f"feat_imp_{model_name.replace(' ', '_').lower()}.png"
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    logger.info(f"Saved feature importance → {fname}")
