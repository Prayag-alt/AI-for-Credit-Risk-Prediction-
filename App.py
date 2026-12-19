"""
app.py
------
Streamlit UI for Credit Risk Prediction with Explainable AI.

Run:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import pickle
from pathlib import Path
from sklearn.metrics import confusion_matrix
import warnings, os

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title  { font-size:2.4rem; font-weight:800; color:#1a3a5c; margin-bottom:0; }
    .sub-title   { font-size:1rem; color:#6b7280; margin-top:0; margin-bottom:2rem; }
    .risk-bad    { background:#fee2e2; border-left:6px solid #dc2626;
                   padding:1rem 1.5rem; border-radius:8px;
                   color:#7f1d1d !important; }
    .risk-bad h2 { color:#991b1b !important; font-size:1.6rem; margin:0 0 0.4rem 0; }
    .risk-bad p  { color:#7f1d1d !important; margin:0.2rem 0; font-size:0.95rem; }
    .risk-good   { background:#dcfce7; border-left:6px solid #16a34a;
                   padding:1rem 1.5rem; border-radius:8px;
                   color:#14532d !important; }
    .risk-good h2 { color:#166534 !important; font-size:1.6rem; margin:0 0 0.4rem 0; }
    .risk-good p  { color:#14532d !important; margin:0.2rem 0; font-size:0.95rem; }
    .metric-card { background:#f8fafc; border:1px solid #e2e8f0;
                   border-radius:10px; padding:1rem; text-align:center; }
    .stButton>button { background:#1a3a5c; color:white;
                       border-radius:8px; padding:0.6rem 2rem;
                       font-weight:600; width:100%; }
    .stButton>button:hover { background:#2563eb; }

    /* ── Model Comparison styles ───────────────────────────────── */
    .best-model-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
        color: white; border-radius: 14px; padding: 1.8rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(37,99,235,0.18);
    }
    .best-model-card h2 { color: #fbbf24 !important; font-size: 1.5rem;
                           margin: 0 0 0.6rem 0; }
    .best-model-card p  { color: #e0e7ff !important; margin: 0.25rem 0;
                           font-size: 0.95rem; line-height: 1.5; }
    .metric-highlight {
        background: #eff6ff; border: 2px solid #2563eb;
        border-radius: 10px; padding: 0.9rem; text-align: center;
    }
    .metric-highlight .value { font-size: 1.9rem; font-weight: 800;
                                color: #1e40af; }
    .metric-highlight .label { font-size: 0.78rem; color: #64748b;
                                text-transform: uppercase; letter-spacing: 0.5px; }

    /* Model prediction cards */
    .model-pred-card {
        border-radius: 12px; padding: 1.2rem 1.4rem;
        margin-bottom: 0.8rem; text-align: center;
        border: 2px solid #e2e8f0;
    }
    .model-pred-card.winner {
        border: 3px solid #2563eb;
        box-shadow: 0 4px 16px rgba(37,99,235,0.15);
    }
    .model-pred-card h3 { margin: 0 0 0.5rem 0; font-size: 1.1rem; }
    .model-pred-card .prob { font-size: 2rem; font-weight: 800; }
    .model-pred-card .verdict { font-size: 0.9rem; font-weight: 600;
                                 margin-top: 0.3rem; }

    .agree-banner {
        background: #dcfce7; border: 2px solid #16a34a; border-radius: 10px;
        padding: 0.8rem 1.2rem; text-align: center; color: #166534;
        font-weight: 600; font-size: 1rem; margin: 1rem 0;
    }
    .disagree-banner {
        background: #fef3c7; border: 2px solid #f59e0b; border-radius: 10px;
        padding: 0.8rem 1.2rem; text-align: center; color: #92400e;
        font-weight: 600; font-size: 1rem; margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_PATH  = BASE_DIR / "data" / "german_credit.csv"

CATEGORICAL_COLS = [
    "credit_history", "purpose", "savings",
    "checking_account", "employment", "housing",
]
NUMERICAL_COLS = [
    "age", "income", "loan_amount", "loan_duration",
    "existing_credits", "num_dependents", "telephone", "foreign_worker",
]

MODEL_FILES = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.pkl",
    "Random Forest":       MODELS_DIR / "random_forest.pkl",
    "XGBoost":             MODELS_DIR / "xgboost.pkl",
}

PALETTE = {
    "Logistic Regression": "#4C72B0",
    "Random Forest":       "#DD8452",
    "XGBoost":             "#55A868",
}

MODEL_ICONS = {
    "Logistic Regression": "📐",
    "Random Forest":       "🌲",
    "XGBoost":             "⚡",
}


# ══════════════════════════════════════════════════════════════════════════════
#  Helper: load artefacts
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_all_artefacts():
    """Load models, encoders, scaler, and feature names once."""
    missing = [p for p in MODEL_FILES.values() if not p.exists()]
    if missing:
        return None, None, None, None, None

    models = {}
    for name, path in MODEL_FILES.items():
        with open(path, "rb") as f:
            models[name] = pickle.load(f)

    def _load(fname):
        with open(MODELS_DIR / fname, "rb") as f:
            return pickle.load(f)

    encoders      = _load("encoders.pkl")
    scaler        = _load("scaler.pkl")
    feature_names = _load("feature_names.pkl")

    if DATA_PATH.exists():
        raw = pd.read_csv(DATA_PATH)
    else:
        raw = None

    return models, encoders, scaler, feature_names, raw


# ══════════════════════════════════════════════════════════════════════════════
#  Preprocess a single user input row
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_input(user_input: dict, encoders, scaler, feature_names) -> pd.DataFrame:
    """Transform raw user inputs into a model-ready DataFrame."""
    row = pd.DataFrame([user_input])

    for col, le in encoders.items():
        if col in row.columns:
            val = row[col].astype(str).values[0]
            if val in le.classes_:
                row[col] = le.transform([val])[0]
            else:
                row[col] = le.transform([le.classes_[0]])[0]

    for col in feature_names:
        if col not in row.columns:
            row[col] = 0
    row = row[feature_names]

    num_cols = [c for c in NUMERICAL_COLS if c in row.columns]
    row[num_cols] = scaler.transform(row[num_cols])

    return row


# ══════════════════════════════════════════════════════════════════════════════
#  SHAP for one instance
# ══════════════════════════════════════════════════════════════════════════════
def compute_shap_for_instance(model, model_name: str, instance: pd.DataFrame,
                               background_X: pd.DataFrame | None):
    """Return shap_values (1-D array for class-1) for a single row."""
    if "XGBoost" in model_name:
        import xgboost as xgb
        dmat = xgb.DMatrix(instance)
        contribs = model.get_booster().predict(dmat, pred_contribs=True)
        # Last column is the bias (expected value); exclude it
        return np.asarray(contribs[0, :-1], dtype=float)
    if "Random Forest" in model_name:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(instance)
        if isinstance(sv, list):
            return sv[1][0]
        if sv.ndim == 3:
            return sv[0, :, 1]
        return sv[0]
    if background_X is not None:
        bg = shap.sample(background_X, 80, random_state=42)
    else:
        bg = instance
    explainer = shap.KernelExplainer(model.predict_proba, bg)
    sv = explainer.shap_values(instance, nsamples=200)
    if isinstance(sv, list):
        return sv[1][0]
    if sv.ndim == 3:
        return sv[0, :, 1]
    return sv[0]


def shap_bar_chart(shap_vals: np.ndarray, feature_names: list, top_n: int = 12):
    """Matplotlib bar chart of SHAP values."""
    idx   = np.argsort(np.abs(shap_vals))[::-1][:top_n]
    feats = [feature_names[i] for i in idx][::-1]
    vals  = shap_vals[idx][::-1]
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in vals]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(feats, vals, color=colors, edgecolor="white", height=0.6)
    ax.axvline(0, color="#374151", linewidth=0.8)
    ax.set_xlabel("SHAP value  (+ → increases risk, − → decreases risk)", fontsize=9)
    ax.set_title("Feature Contributions to This Prediction", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  Per-prediction comparison helpers
# ══════════════════════════════════════════════════════════════════════════════
def run_all_models(models: dict, X_input: pd.DataFrame) -> dict:
    """Run every model on the same preprocessed input. Returns results dict."""
    results = {}
    for name, model in models.items():
        pred       = model.predict(X_input)[0]
        pred_proba = model.predict_proba(X_input)[0]
        results[name] = {
            "prediction": int(pred),
            "risk_prob":  float(pred_proba[1]),
            "safe_prob":  float(pred_proba[0]),
            "label":      "⚠️ HIGH RISK" if pred == 1 else "✅ LOW RISK",
        }
    return results


def get_best_model_reasoning(results: dict) -> tuple[str, str]:
    """
    Determine which model to trust most for THIS specific prediction
    and explain why.
    """
    predictions = {n: r["prediction"] for n, r in results.items()}
    all_agree   = len(set(predictions.values())) == 1

    # Confidence = how far from 0.5 the probability is
    confidences = {n: abs(r["risk_prob"] - 0.5) for n, r in results.items()}
    most_confident = max(confidences, key=confidences.get)

    # Majority vote
    from collections import Counter
    vote_counts = Counter(predictions.values())
    majority_pred = vote_counts.most_common(1)[0][0]
    majority_models = [n for n, p in predictions.items() if p == majority_pred]

    if all_agree:
        # All models agree — recommend the most confident one
        best = most_confident
        risk_word = "high risk" if results[best]["prediction"] == 1 else "low risk"
        explanation = (
            f"All three models <strong>unanimously agree</strong> that this applicant is "
            f"<strong>{risk_word}</strong>. "
            f"<strong>{best}</strong> is the most confident at "
            f"<strong>{results[best]['risk_prob']:.1%}</strong> risk probability."
        )
    else:
        # Models disagree — go with majority
        minority_models = [n for n in predictions if n not in majority_models]
        risk_word = "high risk" if majority_pred == 1 else "low risk"
        best = max(majority_models, key=lambda n: confidences[n])
        explanation = (
            f"The models <strong>disagree</strong> on this applicant. "
            f"<strong>{' & '.join(majority_models)}</strong> predict "
            f"<strong>{risk_word}</strong>, while "
            f"<strong>{' & '.join(minority_models)}</strong> "
            f"disagree. The majority vote suggests <strong>{risk_word}</strong>. "
            f"<strong>{best}</strong> has the strongest confidence among the majority."
        )

    # Add model-specific reasoning
    model_notes = {
        "Logistic Regression": "Being a linear model, it captures straightforward feature relationships and is highly interpretable.",
        "Random Forest": "As an ensemble of 200 trees, it is robust and handles non-linear patterns well.",
        "XGBoost": "Gradient boosting with regularisation makes it particularly strong at learning complex patterns.",
    }
    explanation += f"<br><br>💡 <em>{model_notes.get(best, '')}</em>"

    return best, explanation


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Title ────────────────────────────────────────────────────────────
    st.markdown('<p class="main-title">🏦 Credit Risk Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Explainable AI • Predict credit risk with transparent, SHAP-powered explanations</p>',
                unsafe_allow_html=True)

    # ── Load artefacts ────────────────────────────────────────────────────
    with st.spinner("Loading models …"):
        models, encoders, scaler, feature_names, raw_df = load_all_artefacts()

    if models is None:
        st.error("⚠️  Trained models not found.  Please run `python train.py` first.")
        st.code("python train.py", language="bash")
        return

    # ── Prepare background for SHAP ───────────────────────────────────────
    background_X = None
    if raw_df is not None:
        from utils.preprocessing import handle_missing_values
        df_bg = handle_missing_values(raw_df.drop(columns=["risk"], errors="ignore"))
        for col, le in encoders.items():
            if col in df_bg.columns:
                vals = df_bg[col].astype(str)
                known = set(le.classes_)
                vals = vals.where(vals.isin(known), le.classes_[0])
                df_bg[col] = le.transform(vals)
        feat_cols = [c for c in feature_names if c in df_bg.columns]
        df_bg = df_bg[feat_cols]
        num_cols = [c for c in NUMERICAL_COLS if c in df_bg.columns]
        df_bg[num_cols] = scaler.transform(df_bg[num_cols])
        background_X = df_bg

    # ══════════════════════════════════════════════════════════════════════
    #  Sidebar — User Inputs  (shared across both tabs)
    # ══════════════════════════════════════════════════════════════════════
    with st.sidebar:
        st.header("📋 Applicant Details")

        st.subheader("Personal Information")
        age    = st.slider("Age",           18, 80, 35)
        income = st.number_input("Annual Income (₹ / $)", min_value=5_000,
                                  max_value=500_000, value=50_000, step=1_000)
        telephone = st.selectbox("Has Telephone?", [1, 0],
                                  format_func=lambda x: "Yes" if x else "No")

        st.subheader("Loan Details")
        loan_amount   = st.number_input("Loan Amount", min_value=500,
                                         max_value=100_000, value=10_000, step=500)
        loan_duration = st.selectbox("Loan Duration (months)", [6, 12, 24, 36, 48, 60])
        purpose       = st.selectbox("Loan Purpose",
                                      ["car", "furniture", "education",
                                       "business", "repairs", "other"])

        st.subheader("Credit Profile")
        credit_history = st.selectbox("Credit History",
                                       ["all_paid", "existing_paid", "delayed_past",
                                        "critical", "no_credits"])
        savings          = st.selectbox("Savings Account",
                                         ["<100", "100-500", "500-1000", ">1000", "unknown"])
        checking_account = st.selectbox("Checking Account",
                                         ["no_account", "<0", "0-200", ">200"])
        employment       = st.selectbox("Employment Duration",
                                         [">7yr", "4-7yr", "1-4yr", "<1yr", "unemployed"])
        housing          = st.selectbox("Housing", ["own", "rent", "free"])
        existing_credits = st.slider("Existing Credit Lines", 1, 4, 1)
        num_dependents   = st.slider("Number of Dependents",  1, 3, 1)
        foreign_worker   = st.selectbox("Foreign Worker?", [1, 0],
                                         format_func=lambda x: "Yes" if x else "No")

        st.markdown("---")
        # Model selector only for Predict Risk tab (single model)
        st.subheader("Model (for Predict tab)")
        model_choice = st.selectbox("Choose Model", list(models.keys()))
        predict_btn  = st.button("🔍  Predict Risk", use_container_width=True)

    # Build user_input dict (shared)
    user_input = {
        "age": age, "income": income,
        "loan_amount": loan_amount, "loan_duration": loan_duration,
        "credit_history": credit_history, "purpose": purpose,
        "savings": savings, "checking_account": checking_account,
        "employment": employment, "housing": housing,
        "existing_credits": existing_credits,
        "num_dependents": num_dependents,
        "telephone": telephone, "foreign_worker": foreign_worker,
    }

    # ══════════════════════════════════════════════════════════════════════
    #  TABS
    # ══════════════════════════════════════════════════════════════════════
    tab_predict, tab_compare = st.tabs(["🔍 Predict Risk", "📊 Model Comparison"])

    # ══════════════════════════════════════════════════════════════════════
    #  TAB 1 — Predict Risk  (single model)
    # ══════════════════════════════════════════════════════════════════════
    with tab_predict:
        col_info, col_result = st.columns([1, 1], gap="large")

        with col_info:
            st.subheader("📊 Input Summary")
            summary = pd.DataFrame({
                "Feature": ["Age", "Income", "Loan Amount", "Loan Duration",
                            "Credit History", "Savings", "Employment", "Purpose"],
                "Value":   [str(age), f"{income:,}", f"{loan_amount:,}", f"{loan_duration} mo",
                            credit_history, savings, employment, purpose],
            })
            st.dataframe(summary, width=600, hide_index=True)

            lti = loan_amount / max(income, 1)
            st.metric("Loan-to-Income Ratio", f"{lti:.2%}",
                      delta="⚠ High" if lti > 0.4 else "✓ Normal",
                      delta_color="inverse" if lti > 0.4 else "normal")

        with col_result:
            if predict_btn:
                try:
                    X_input = preprocess_input(user_input, encoders, scaler, feature_names)
                    model   = models[model_choice]

                    pred        = model.predict(X_input)[0]
                    pred_proba  = model.predict_proba(X_input)[0]
                    risk_prob   = pred_proba[1]

                    st.subheader("🎯 Prediction Result")
                    if pred == 1:
                        st.markdown(
                            f'<div class="risk-bad">'
                            f'<h2>⚠️ HIGH RISK</h2>'
                            f'<p>Risk probability: <strong>{risk_prob:.1%}</strong></p>'
                            f'<p>This applicant is predicted to be a <strong>credit risk</strong>.</p>'
                            f'</div>', unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f'<div class="risk-good">'
                            f'<h2>✅ LOW RISK</h2>'
                            f'<p>Risk probability: <strong>{risk_prob:.1%}</strong></p>'
                            f'<p>This applicant is predicted to be <strong>creditworthy</strong>.</p>'
                            f'</div>', unsafe_allow_html=True
                        )

                    st.markdown("---")
                    st.write("**Probability Breakdown**")
                    prob_df = pd.DataFrame({
                        "Class":       ["Good Risk (0)", "Bad Risk (1)"],
                        "Probability": [pred_proba[0], pred_proba[1]],
                    })
                    st.bar_chart(prob_df.set_index("Class"))

                except Exception as e:
                    st.error(f"Prediction error: {e}")
                    return

                # ── SHAP explanation ──────────────────────────────────────
                st.markdown("---")
                st.subheader("🔎 SHAP Explanation")
                st.caption(
                    "SHAP (SHapley Additive exPlanations) shows which features "
                    "push the prediction towards **higher risk (red)** or **lower risk (blue)**."
                )
                with st.spinner("Computing SHAP values …"):
                    try:
                        shap_vals = compute_shap_for_instance(
                            model, model_choice, X_input, background_X
                        )
                        fig = shap_bar_chart(shap_vals, feature_names)
                        st.pyplot(fig)
                        plt.close(fig)

                        top_idx  = np.argsort(np.abs(shap_vals))[::-1][:6]
                        top_data = pd.DataFrame({
                            "Feature":    [feature_names[i] for i in top_idx],
                            "SHAP Value": shap_vals[top_idx].round(4),
                            "Direction":  ["↑ Risk" if v > 0 else "↓ Risk"
                                           for v in shap_vals[top_idx]],
                        })
                        st.dataframe(top_data, width=600, hide_index=True)

                    except Exception as e:
                        st.warning(f"SHAP computation error: {e}")
            else:
                st.info("👈  Fill in the details on the left and click **Predict Risk**.")

    # ══════════════════════════════════════════════════════════════════════
    #  TAB 2 — Per-Prediction Model Comparison
    # ══════════════════════════════════════════════════════════════════════
    with tab_compare:
        st.subheader("📊 Per-Prediction Model Comparison")
        st.caption(
            "All three models predict on the **same applicant input** from the sidebar. "
            "Click **Predict Risk** to compare."
        )

        if not predict_btn:
            st.info("👈  Fill in applicant details on the left and click **Predict Risk** "
                    "to see all three models compared side-by-side.")
        else:
            try:
                X_input = preprocess_input(user_input, encoders, scaler, feature_names)
                results = run_all_models(models, X_input)
                best_name, explanation = get_best_model_reasoning(results)

                # ── 1. Agreement / Disagreement Banner ────────────────────
                predictions_set = set(r["prediction"] for r in results.values())
                if len(predictions_set) == 1:
                    st.markdown(
                        '<div class="agree-banner">'
                        '✅ All three models AGREE on this prediction'
                        '</div>', unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        '<div class="disagree-banner">'
                        '⚠️ Models DISAGREE — see detailed comparison below'
                        '</div>', unsafe_allow_html=True
                    )

                # ── 2. Three prediction cards side-by-side ────────────────
                card_cols = st.columns(3)
                for i, (name, res) in enumerate(results.items()):
                    with card_cols[i]:
                        is_winner = (name == best_name)
                        card_class = "model-pred-card winner" if is_winner else "model-pred-card"
                        bg_color = "#fee2e2" if res["prediction"] == 1 else "#dcfce7"
                        prob_color = "#dc2626" if res["prediction"] == 1 else "#16a34a"
                        badge = " 🏆" if is_winner else ""

                        st.markdown(
                            f'<div class="{card_class}" style="background:{bg_color}">'
                            f'<h3>{MODEL_ICONS[name]} {name}{badge}</h3>'
                            f'<div class="prob" style="color:{prob_color}">{res["risk_prob"]:.1%}</div>'
                            f'<div class="verdict" style="color:{prob_color}">{res["label"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                st.markdown("---")

                # ── 3. Detailed probability table ─────────────────────────
                st.subheader("📋 Prediction Details")
                detail_data = []
                for name, res in results.items():
                    detail_data.append({
                        "Model": f"{MODEL_ICONS[name]} {name}",
                        "Prediction": res["label"],
                        "Risk Probability": f"{res['risk_prob']:.2%}",
                        "Safe Probability": f"{res['safe_prob']:.2%}",
                        "Confidence": f"{abs(res['risk_prob'] - 0.5) * 200:.1f}%",
                    })
                st.dataframe(pd.DataFrame(detail_data), width=900, hide_index=True)

                st.markdown("---")

                # ── 4. Probability comparison bar chart ───────────────────
                st.subheader("📈 Risk Probability Comparison")

                fig_prob, ax_prob = plt.subplots(figsize=(10, 4))
                model_names = list(results.keys())
                risk_probs  = [results[n]["risk_prob"] for n in model_names]
                safe_probs  = [results[n]["safe_prob"] for n in model_names]

                x = np.arange(len(model_names))
                width = 0.35

                bars1 = ax_prob.bar(x - width/2, safe_probs, width,
                                    label="Safe (Good Risk)", color="#22c55e",
                                    alpha=0.85, edgecolor="white")
                bars2 = ax_prob.bar(x + width/2, risk_probs, width,
                                    label="Risky (Bad Risk)", color="#ef4444",
                                    alpha=0.85, edgecolor="white")

                # Value labels
                for bar, val in zip(bars1, safe_probs):
                    ax_prob.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                                f"{val:.1%}", ha="center", va="bottom", fontsize=9, fontweight="bold")
                for bar, val in zip(bars2, risk_probs):
                    ax_prob.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                                f"{val:.1%}", ha="center", va="bottom", fontsize=9, fontweight="bold")

                ax_prob.set_xticks(x)
                ax_prob.set_xticklabels([f"{MODEL_ICONS[n]} {n}" for n in model_names],
                                        fontsize=11, fontweight="bold")
                ax_prob.set_ylim(0, 1.15)
                ax_prob.set_ylabel("Probability", fontsize=11)
                ax_prob.set_title("How Each Model Rates This Applicant",
                                  fontsize=14, fontweight="bold")
                ax_prob.legend(fontsize=10)
                ax_prob.grid(axis="y", linestyle="--", alpha=0.4)
                ax_prob.spines[["top", "right"]].set_visible(False)
                ax_prob.axhline(0.5, color="#6b7280", linewidth=1, linestyle="--", alpha=0.6)
                ax_prob.text(len(model_names) - 0.5, 0.51, "Decision boundary",
                            fontsize=8, color="#6b7280", ha="right")
                fig_prob.tight_layout()
                st.pyplot(fig_prob)
                plt.close(fig_prob)

                st.markdown("---")

                # ── 5. Best model recommendation ──────────────────────────
                st.subheader("🏆 Recommendation for This Applicant")
                res_best = results[best_name]
                st.markdown(
                    f'<div class="best-model-card">'
                    f'<h2>🏆 Most Reliable: {best_name}</h2>'
                    f'<p>{explanation}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # Quick metrics for the recommended model
                m_cols = st.columns(3)
                with m_cols[0]:
                    st.markdown(
                        f'<div class="metric-highlight">'
                        f'<div class="value">{res_best["risk_prob"]:.1%}</div>'
                        f'<div class="label">Risk Probability</div>'
                        f'</div>', unsafe_allow_html=True
                    )
                with m_cols[1]:
                    conf = abs(res_best["risk_prob"] - 0.5) * 200
                    st.markdown(
                        f'<div class="metric-highlight">'
                        f'<div class="value">{conf:.0f}%</div>'
                        f'<div class="label">Confidence</div>'
                        f'</div>', unsafe_allow_html=True
                    )
                with m_cols[2]:
                    st.markdown(
                        f'<div class="metric-highlight">'
                        f'<div class="value">{res_best["label"]}</div>'
                        f'<div class="label">Verdict</div>'
                        f'</div>', unsafe_allow_html=True
                    )

            except Exception as e:
                st.error(f"Comparison error: {e}")

    # ── Footer ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(
        "Built with ❤️  using Scikit-learn · XGBoost · SHAP · Streamlit  |  "
        "For educational purposes only — not financial advice."
    )


if __name__ == "__main__":
    main()
