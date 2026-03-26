# LIME Explanation Page
import numpy as np
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from lime.lime_tabular import LimeTabularExplainer
from rescale import rescale

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title='CreditLens AI — LIME Explanation',
    page_icon='🔍',
    layout='wide'
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 40%, #16213e 100%);
        font-family: 'Inter', sans-serif;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .page-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d4ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 4px;
    }
    .page-subtitle {
        text-align: center;
        color: #8892b0;
        font-size: 1rem;
        margin-bottom: 24px;
    }
    .glass-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 20px;
    }
    .glow-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,212,255,0.3), transparent);
        border: none;
        margin: 24px 0;
    }
    .result-approved {
        background: linear-gradient(135deg, rgba(0,200,83,0.15), rgba(0,200,83,0.05));
        border: 1px solid rgba(0,200,83,0.35);
        border-radius: 14px;
        padding: 20px 28px;
        text-align: center;
        color: #00c853;
        font-size: 1.3rem;
        font-weight: 700;
    }
    .result-denied {
        background: linear-gradient(135deg, rgba(255,82,82,0.15), rgba(255,82,82,0.05));
        border: 1px solid rgba(255,82,82,0.35);
        border-radius: 14px;
        padding: 20px 28px;
        text-align: center;
        color: #ff5252;
        font-size: 1.3rem;
        font-weight: 700;
    }
    .stButton > button {
        background: linear-gradient(135deg, #7b2ff7, #00d4ff) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 10px 28px !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)


PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#ccd6f6', family='Inter'),
    margin=dict(l=40, r=40, t=50, b=40),
    xaxis=dict(gridcolor='rgba(255,255,255,0.06)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.06)'),
)

# ---- Page Header ----
st.markdown('<div class="page-title">🔍 LIME Explanation</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Local Interpretable Model-agnostic Explanations — understand why the model made its decision</div>', unsafe_allow_html=True)

df_filename = "data/dataset_v3.xlsx"

if 'model_info' not in st.session_state:
    st.markdown("""
    <div class="glass-card" style="text-align:center; padding: 60px 20px;">
        <div style="font-size: 3rem; margin-bottom: 12px;">🔍</div>
        <div style="font-size: 1.3rem; color: #e0e0e0; font-weight: 600; margin-bottom: 8px;">
            No Prediction Data Available
        </div>
        <div style="color: #8892b0; font-size: 0.95rem;">
            Please go back to the main page and submit an application first.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button('🏠 Go to Application Form'):
        st.switch_page('App.py')

else:
    # Show result banner
    message = st.session_state["message"]
    pred = st.session_state['pred']

    if pred == 1:
        st.markdown(f'<div class="result-approved">🎉 {message}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result-denied">⚠️ {message}</div>', unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # ---- Load Data ----
    @st.cache_data
    def get_used_df(filename):
        return pd.read_excel(filename)

    new_col_scaler = st.session_state['new_col_scaler']
    credit_risk_scaler = st.session_state['credit_risk_scaler']

    engineered_info = get_used_df(df_filename)
    engineered_info.drop('Loan_Status', axis=1, inplace=True)

    eng_df_rescaled = rescale(engineered_info, new_col_scaler, credit_risk_scaler)

    model = st.session_state['model']
    instance = st.session_state['model_info']
    prediction = st.session_state['pred']

    instance_scaled = rescale(instance, new_col_scaler, credit_risk_scaler)

    feature_names = list(engineered_info.columns)
    class_names = [0, 1]

    explainer = LimeTabularExplainer(
        eng_df_rescaled.values,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification',
        random_state=42
    )

    if isinstance(prediction, (list, np.ndarray)):
        prediction = prediction[0]

    with st.spinner("🧠 Generating LIME explanation..."):
        exp = explainer.explain_instance(
            np.array(instance_scaled).flatten(),
            model.predict_proba,
            num_features=15,
            labels=(prediction,)
        )

    # ---- Parse LIME results into Plotly bar chart ----
    lime_list = exp.as_list(label=prediction)

    features = [item[0] for item in lime_list]
    weights = [item[1] for item in lime_list]
    colors = ['#00c853' if w > 0 else '#ff5252' for w in weights]

    # Sort by absolute value
    sorted_indices = sorted(range(len(weights)), key=lambda i: abs(weights[i]))
    features = [features[i] for i in sorted_indices]
    weights = [weights[i] for i in sorted_indices]
    colors = [colors[i] for i in sorted_indices]

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:1.15rem; font-weight:600; color:#e0e0e0; margin-bottom:14px;">
                📊 Feature Contributions
            </div>
        </div>
        """, unsafe_allow_html=True)

        fig = go.Figure(go.Bar(
            x=weights,
            y=features,
            orientation='h',
            marker=dict(
                color=colors,
                line=dict(width=0),
            ),
            hovertemplate='<b>%{y}</b><br>Weight: %{x:.4f}<extra></extra>'
        ))
        lime_layout = {k: v for k, v in PLOT_LAYOUT.items() if k != 'yaxis'}
        fig.update_layout(
            **lime_layout,
            height=max(400, len(features) * 30),
            xaxis_title='Contribution Weight',
            yaxis=dict(gridcolor='rgba(255,255,255,0.06)', automargin=True),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:1.15rem; font-weight:600; color:#e0e0e0; margin-bottom:14px;">
                🧠 What This Means
            </div>
            <div style="color:#8892b0; line-height:1.8; font-size:0.92rem;">
                <strong style="color:#00c853;">Green bars</strong> indicate features that
                <strong>positively</strong> contribute to the predicted class.<br><br>
                <strong style="color:#ff5252;">Red bars</strong> indicate features that
                <strong>negatively</strong> affect the prediction.<br><br>
                Longer bars = stronger influence on this specific decision.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Feature contribution table
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:1.15rem; font-weight:600; color:#e0e0e0; margin-bottom:14px;">
                📋 Contribution Table
            </div>
        </div>
        """, unsafe_allow_html=True)

        contrib_df = pd.DataFrame({
            'Feature': list(reversed(features)),
            'Weight': [round(w, 5) for w in reversed(weights)],
            'Direction': ['✅ Positive' if w > 0 else '❌ Negative' for w in reversed(weights)]
        })
        st.dataframe(contrib_df, use_container_width=True, hide_index=True)

    # ---- Navigation ----
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    nav_col1, nav_col2, nav_col3 = st.columns(3)
    with nav_col1:
        if st.button("🏠 Back to Application"):
            st.switch_page('App.py')
    with nav_col2:
        if st.button("📊 View Dashboard"):
            st.switch_page('pages/Dashboard.py')
    with nav_col3:
        if st.button("🔬 View SHAP Analysis"):
            st.switch_page('pages/XAI.py')