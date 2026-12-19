import pickle
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import __main__

from first_cleaning import first_cleaning
from engineering import engineering


# ✅ REQUIRED for pickle (IMPORTANT FIX)
def custom_combiner(feature, category):
    return str(feature) + "_" + str(category)

# 🔥 Register function for pickle
__main__.custom_combiner = custom_combiner


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title='CreditLens AI — Loan Risk Analyzer',
    page_icon='🏦',
    layout='wide',
    initial_sidebar_state='expanded'
)


# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    /* ---------- Global ---------- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 40%, #16213e 100%);
        font-family: 'Inter', sans-serif;
    }

    /* Hide default Streamlit menu/footer, keep header transparent for sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {
        background: transparent !important;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(0, 212, 255, 0.15);
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #e0e0e0 !important;
    }

    /* ---------- Cards ---------- */
    .glass-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 20px;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
    }
    .glass-card:hover {
        border-color: rgba(0, 212, 255, 0.25);
        box-shadow: 0 0 30px rgba(0,212,255,0.06);
    }

    /* ---------- Hero ---------- */
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d4ff, #7b2ff7, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -1px;
        margin-bottom: 4px;
        line-height: 1.1;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        color: #8892b0;
        font-weight: 300;
        margin-bottom: 30px;
    }

    /* ---------- Metric Cards ---------- */
    .metric-row {
        display: flex;
        gap: 16px;
        margin-bottom: 28px;
    }
    .metric-card {
        flex: 1;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 20px 24px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        border-color: rgba(0, 212, 255, 0.3);
        box-shadow: 0 8px 30px rgba(0,212,255,0.08);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d4ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8892b0;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* ---------- Result Cards ---------- */
    .result-approved {
        background: linear-gradient(135deg, rgba(0,200,83,0.12), rgba(0,200,83,0.04));
        border: 1px solid rgba(0,200,83,0.35);
        border-radius: 16px;
        padding: 32px;
        text-align: center;
    }
    .result-denied {
        background: linear-gradient(135deg, rgba(255,82,82,0.12), rgba(255,82,82,0.04));
        border: 1px solid rgba(255,82,82,0.35);
        border-radius: 16px;
        padding: 32px;
        text-align: center;
    }
    .result-icon {
        font-size: 3.5rem;
        margin-bottom: 8px;
    }
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #e0e0e0;
        margin-bottom: 8px;
    }
    .result-subtitle {
        font-size: 1rem;
        color: #8892b0;
    }

    /* ---------- Buttons ---------- */
    .stButton > button {
        background: linear-gradient(135deg, #7b2ff7, #00d4ff) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 32px !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(123,47,247,0.35) !important;
    }

    /* ---------- Inputs ---------- */
    .stSelectbox > div > div,
    .stNumberInput > div > div > input {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: #e0e0e0 !important;
    }

    /* Section Headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #e0e0e0;
        margin: 24px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid rgba(0, 212, 255, 0.2);
    }

    /* Divider */
    .glow-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,212,255,0.3), transparent);
        border: none;
        margin: 24px 0;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- FILE PATHS ----------------
df_filename = "data/dataset_v1.xlsx"
model_filename = "documentation/models_and_encoders/best_loan_model(SVC).pkl"
crs_filename = "documentation/models_and_encoders/credit_risk_scaler.pkl"
ncs_filename = "documentation/models_and_encoders/new_col_scaler.pkl"
ohe_filename = "documentation/models_and_encoders/one_hot_encoder.pkl"


# ---------------- LOAD DATA ----------------
@st.cache_data
def get_used_df(filename):
    return pd.read_excel(filename)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def get_model(model_filename, cr_scaler_filename, nc_scaler_filename, ohe_filename):
    import __main__
    __main__.custom_combiner = custom_combiner

    credit_risk_scaler = pickle.load(open(cr_scaler_filename, 'rb'))
    new_col_scaler = pickle.load(open(nc_scaler_filename, 'rb'))
    one_hot_encoder = pickle.load(open(ohe_filename, 'rb'))
    model = pickle.load(open(model_filename, 'rb'))
    return model, credit_risk_scaler, new_col_scaler, one_hot_encoder


# Load everything
model, credit_risk_scaler, new_col_scaler, one_hot_encoder = get_model(
    model_filename, crs_filename, ncs_filename, ohe_filename
)
df = get_used_df(df_filename)


# ======================= SIDEBAR — INPUT FORM =======================
with st.sidebar:
    st.markdown("### 🏦 Applicant Details")
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    gender = st.selectbox("👤 Gender", options=df.Gender.unique())
    married = st.selectbox("💍 Marital Status", options=df.Married.unique())
    dependents = st.selectbox("👨‍👩‍👧‍👦 Number of Dependents", options=df.Dependents.unique())
    education = st.selectbox("🎓 Education", options=df.Education.unique())
    self_employed = st.selectbox("💼 Self Employed?", options=df.Self_Employed.unique())

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 💰 Financial Details")

    applicant_income = st.number_input("Applicant Income ($)", min_value=1.0, value=5000.0)
    coapplicant_income = st.number_input("Co-Applicant Income ($)", min_value=0.0, value=0.0)
    loan_amount = st.number_input("Loan Amount ($)", min_value=1.0, value=150.0)

    loan_amt_term = st.number_input(
        "Loan Duration (Months)",
        min_value=1,
        max_value=int(np.array(df.Loan_Amount_Term).max()),
        value=360
    )

    credit_history = st.selectbox("📊 Credit History", options=['Yes', 'No'])
    property_area = st.selectbox("🏠 Property Area", options=df.Property_Area.unique())

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    predict_button = st.button("🚀 Analyze Loan Eligibility")


# ======================= MAIN AREA =======================

# --- Hero Section ---
st.markdown("""
<div style="text-align:center; padding: 40px 0 10px 0;">
    <div class="hero-title">CreditLens AI</div>
    <div class="hero-subtitle">Explainable AI-Powered Credit Risk Assessment & Loan Eligibility Analyzer</div>
</div>
""", unsafe_allow_html=True)

# --- Metric Cards ---
total_records = len(df)
approval_rate = round((df['Loan_Status'].value_counts(normalize=True).get('Y', 0)) * 100, 1)
num_features = len(df.columns) - 2  # exclude Loan_ID and Loan_Status
model_name = "Support Vector Classifier"

st.markdown(f"""
<div class="metric-row">
    <div class="metric-card">
        <div class="metric-value">{total_records}</div>
        <div class="metric-label">Training Records</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{approval_rate}%</div>
        <div class="metric-label">Approval Rate</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{num_features}</div>
        <div class="metric-label">Input Features</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">SVC</div>
        <div class="metric-label">ML Model</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

# --- How It Works ---
st.markdown("""
<div class="glass-card">
    <div class="section-header">🧠 How It Works</div>
    <div style="color:#8892b0; line-height:1.8;">
        <strong style="color:#00d4ff;">1. Enter Details</strong> — Fill in your applicant information in the sidebar<br>
        <strong style="color:#7b2ff7;">2. AI Analysis</strong> — Our SVC model processes your data through feature engineering & scaling<br>
        <strong style="color:#ff6b6b;">3. Get Explanation</strong> — View LIME & SHAP explanations to understand the decision
    </div>
</div>
""", unsafe_allow_html=True)


# ======================= PREDICTION =======================
if predict_button:
    infos = {
        "Gender": gender,
        "Married": married,
        "Dependents": str(dependents),
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amt_term,
        "Credit_History": 1 if credit_history == 'Yes' else 0,
        "Property_Area": property_area,
    }

    infos_df = pd.DataFrame(infos, index=[1], columns=df.columns[1:-1])
    st.session_state['infos_df'] = infos_df

    # Preprocessing
    cleaned_df = first_cleaning(infos_df, credit_risk_scaler, one_hot_encoder)

    # Feature Engineering
    engineered_df = engineering(infos_df, cleaned_df, new_col_scaler)

    # Prediction
    pred = model.predict(engineered_df)[0]

    # Store in session
    st.session_state['credit_risk_scaler'] = credit_risk_scaler
    st.session_state['new_col_scaler'] = new_col_scaler
    st.session_state['model_info'] = engineered_df
    st.session_state['model'] = model
    st.session_state['pred'] = pred
    st.session_state['message'] = "✅ Loan Approved" if pred == 1 else "❌ Loan Denied"

    # Probabilities
    try:
        proba = model.predict_proba(engineered_df)[0]
        st.session_state['confidence'] = round(max(proba) * 100, 1)
        st.session_state['proba'] = proba
    except Exception:
        st.session_state['confidence'] = None
        st.session_state['proba'] = None


# ---------------- DISPLAY RESULT & NAVIGATION ----------------
if 'pred' in st.session_state:
    pred = st.session_state['pred']
    confidence = st.session_state.get('confidence')

    if pred == 1:
        st.markdown(f"""
        <div class="result-approved">
            <div class="result-icon">🎉</div>
            <div class="result-title">Loan Approved!</div>
            <div class="result-subtitle">
                Based on your profile, you are <strong>eligible</strong> for the loan.
                {"<br>Model Confidence: <strong>" + str(confidence) + "%</strong>" if confidence is not None else ""}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-denied">
            <div class="result-icon">⚠️</div>
            <div class="result-title">Loan Not Approved</div>
            <div class="result-subtitle">
                Based on your profile, you are <strong>not eligible</strong> at this time.
                {"<br>Model Confidence: <strong>" + str(confidence) + "%</strong>" if confidence is not None else ""}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Confidence Gauge
    if confidence is not None:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            title={'text': "Model Confidence", 'font': {'size': 18, 'color': '#e0e0e0'}},
            number={'font': {'size': 36, 'color': '#e0e0e0'}, 'suffix': '%'},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#8892b0'},
                'bar': {'color': '#00d4ff'},
                'bgcolor': 'rgba(255,255,255,0.05)',
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 40], 'color': 'rgba(255,82,82,0.2)'},
                    {'range': [40, 70], 'color': 'rgba(255,193,7,0.2)'},
                    {'range': [70, 100], 'color': 'rgba(0,200,83,0.2)'},
                ],
            }
        ))
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#e0e0e0'},
            height=280,
            margin=dict(t=60, b=20, l=40, r=40)
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔍 View LIME Explanation"):
            st.switch_page('pages/LIME.py')
    with col2:
        if st.button("📊 View SHAP Analysis"):
            st.switch_page('pages/XAI.py')

else:
    # Show a placeholder when no prediction yet
    st.markdown("""
    <div class="glass-card" style="text-align:center; padding: 60px 20px;">
        <div style="font-size: 3rem; margin-bottom: 12px;">📋</div>
        <div style="font-size: 1.3rem; color: #e0e0e0; font-weight: 600; margin-bottom: 8px;">
            Ready to Analyze
        </div>
        <div style="color: #8892b0; font-size: 0.95rem;">
            Fill in the applicant details in the sidebar and click <strong style="color:#00d4ff;">"Analyze Loan Eligibility"</strong> to get started.
        </div>
    </div>
    """, unsafe_allow_html=True)
