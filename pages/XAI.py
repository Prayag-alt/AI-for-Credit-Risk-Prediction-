# SHAP / XAI Explanation Page
import pickle
import shap
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title='CreditLens AI — SHAP Analysis',
    page_icon='🔬',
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
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #e0e0e0;
        margin-bottom: 14px;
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
st.markdown('<div class="page-title">🔬 SHAP Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">SHapley Additive exPlanations — global feature importance across the model</div>', unsafe_allow_html=True)


if 'model_info' not in st.session_state:
    st.markdown("""
    <div class="glass-card" style="text-align:center; padding: 60px 20px;">
        <div style="font-size: 3rem; margin-bottom: 12px;">🔬</div>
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
    pred = st.session_state.get('pred', 0)

    if pred == 1:
        st.markdown(f'<div class="result-approved">🎉 {message}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result-denied">⚠️ {message}</div>', unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # ---- Load Data ----
    @st.cache_data
    def get_data(x_train_filename, x_test_filename):
        x_train = pd.read_csv(x_train_filename, index_col="Loan_ID")
        x_test = pd.read_csv(x_test_filename, index_col="Loan_ID")
        return x_train, x_test

    @st.cache_data
    def sample_data(x, nsamples=100):
        return shap.sample(x, nsamples=nsamples)

    @st.cache_data
    def global_explainer(x_train, x_test, _model):
        explainer = shap.KernelExplainer(_model.predict_proba, x_train)
        shap_values = explainer.shap_values(x_test)
        return shap_values

    model_info = st.session_state['model_info']
    model = st.session_state['model']

    x_train_filename = "data/x_train.csv"
    x_test_filename = "data/x_test.csv"

    x_train, x_test = get_data(x_train_filename, x_test_filename)

    sampled_x_train = sample_data(x_train, 100)
    sampled_x_test = sample_data(x_test, 50)

    with st.spinner("🧠 Computing SHAP values — this may take a moment..."):
        shap_values = global_explainer(sampled_x_train, sampled_x_test, model)

    # ===================== CHART 1: Feature Importance Bar (Plotly) =====================
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">📊 Global Feature Importance</div>', unsafe_allow_html=True)

        # Compute mean absolute SHAP values for class 1 (approved)
        if isinstance(shap_values, list):
            sv = np.array(shap_values[1]) if len(shap_values) > 1 else np.array(shap_values[0])
        elif shap_values.ndim == 3:
            sv = shap_values[:, :, 1] if shap_values.shape[2] > 1 else shap_values[:, :, 0]
        else:
            sv = shap_values

        mean_abs_shap = np.mean(np.abs(sv), axis=0)
        feature_names = list(sampled_x_test.columns)

        # Sort features by importance
        sorted_idx = np.argsort(mean_abs_shap)
        sorted_features = [feature_names[i] for i in sorted_idx]
        sorted_values = mean_abs_shap[sorted_idx]

        # Create gradient colors
        n = len(sorted_values)
        colors = [f'rgba({int(0 + (123-0)*i/n)}, {int(212 - (212-47)*i/n)}, {int(255 - (255-247)*i/n)}, 0.85)' for i in range(n)]

        fig1 = go.Figure(go.Bar(
            x=sorted_values,
            y=sorted_features,
            orientation='h',
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate='<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>'
        ))
        shap_layout = {k: v for k, v in PLOT_LAYOUT.items() if k != 'yaxis'}
        fig1.update_layout(
            **shap_layout,
            height=max(400, n * 28),
            xaxis_title='Mean |SHAP Value|',
            yaxis=dict(gridcolor='rgba(255,255,255,0.06)', automargin=True),
        )
        st.plotly_chart(fig1, use_container_width=True)

    # ===================== CHART 2: Summary Dot/Beeswarm Plot =====================
    with col2:
        st.markdown('<div class="section-header">🐝 SHAP Beeswarm Plot</div>', unsafe_allow_html=True)

        try:
            fig2, ax2 = plt.subplots(figsize=(8, max(6, n * 0.35)))
            fig2.patch.set_facecolor('#1a1a2e')
            ax2.set_facecolor('#1a1a2e')

            shap.summary_plot(sv, sampled_x_test, plot_type='dot', show=False,
                              color_bar_label='Feature Value')

            # Style the plot for dark theme
            ax2 = plt.gca()
            ax2.set_facecolor('#1a1a2e')
            ax2.tick_params(colors='#ccd6f6', labelsize=10)
            ax2.xaxis.label.set_color('#ccd6f6')
            ax2.yaxis.label.set_color('#ccd6f6')
            for spine in ax2.spines.values():
                spine.set_color((1, 1, 1, 0.1))

            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
        except Exception as e:
            st.warning(f"Could not generate beeswarm plot: {str(e)}")

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # ===================== CHART 3: Top Features Bar (Plotly — Normalized) =====================
    st.markdown('<div class="section-header">🏆 Top 10 Most Influential Features</div>', unsafe_allow_html=True)

    top_n = min(10, len(feature_names))
    top_idx = np.argsort(mean_abs_shap)[-top_n:][::-1]
    top_features = [feature_names[i] for i in top_idx]
    top_values = mean_abs_shap[top_idx]

    # Normalize to percentage
    total_importance = top_values.sum()
    top_pct = (top_values / total_importance * 100) if total_importance > 0 else top_values

    fig3 = go.Figure(go.Bar(
        x=top_features,
        y=top_pct,
        marker=dict(
            color=top_pct,
            colorscale=[[0, '#7b2ff7'], [1, '#00d4ff']],
            line=dict(width=0),
        ),
        hovertemplate='<b>%{x}</b><br>Importance: %{y:.1f}%<extra></extra>',
        text=[f'{v:.1f}%' for v in top_pct],
        textposition='outside',
        textfont=dict(color='#ccd6f6', size=11),
    ))
    top10_layout = {k: v for k, v in PLOT_LAYOUT.items() if k != 'xaxis'}
    fig3.update_layout(
        **top10_layout,
        height=400,
        xaxis_title='Feature',
        yaxis_title='Relative Importance (%)',
        xaxis=dict(gridcolor='rgba(255,255,255,0.06)', tickangle=-30),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ---- Explanation Card ----
    st.markdown("""
    <div class="glass-card">
        <div class="section-header">🧠 Understanding SHAP Values</div>
        <div style="color:#8892b0; line-height:1.8; font-size:0.92rem;">
            <strong style="color:#00d4ff;">SHAP (SHapley Additive exPlanations)</strong> uses game theory to
            determine each feature's contribution to the prediction.<br><br>
            • <strong>Global Feature Importance</strong> shows which features matter most across all predictions.<br>
            • <strong>Beeswarm Plot</strong> shows how feature values affect predictions — each dot is one sample,
              color indicates feature value (red = high, blue = low), position shows SHAP impact.<br>
            • <strong>Top 10 Features</strong> highlights the most influential factors as a percentage of total importance.
        </div>
    </div>
    """, unsafe_allow_html=True)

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
        if st.button("🔍 View LIME Explanation"):
            st.switch_page('pages/LIME.py')