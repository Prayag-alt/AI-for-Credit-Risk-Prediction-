import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title='CreditLens AI — Dashboard',
    page_icon='📊',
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
        margin-bottom: 30px;
    }
    .glass-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
    }
    .chart-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e0e0e0;
        margin-bottom: 12px;
    }
    .glow-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,212,255,0.3), transparent);
        border: none;
        margin: 24px 0;
    }
    .stat-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 18px 22px;
        text-align: center;
    }
    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d4ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-label {
        font-size: 0.8rem;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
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


# ---- Plotly dark template ----
PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#ccd6f6', family='Inter'),
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#8892b0')),
    xaxis=dict(gridcolor='rgba(255,255,255,0.06)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.06)'),
)

COLOR_PALETTE = ['#00d4ff', '#7b2ff7', '#ff6b6b', '#ffc107', '#00c853', '#ff4081']


# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_excel("data/dataset_v1.xlsx")
    return df

df = load_data()


# ---- Page Header ----
st.markdown('<div class="page-title">📊 Dataset Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Explore the loan application dataset with interactive visualizations</div>', unsafe_allow_html=True)

# ---- Quick Stats ----
total = len(df)
approved = len(df[df['Loan_Status'] == 'Y'])
denied = total - approved
avg_income = int(df['ApplicantIncome'].mean())
avg_loan = int(df['LoanAmount'].mean()) if 'LoanAmount' in df.columns else 0

cols = st.columns(5)
stats = [
    (str(total), "Total Records"),
    (str(approved), "Approved"),
    (str(denied), "Denied"),
    (f"${avg_income:,}", "Avg Income"),
    (f"${avg_loan:,}", "Avg Loan Amt"),
]
for col, (val, label) in zip(cols, stats):
    col.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{val}</div>
        <div class="stat-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)


# ======================= ROW 1 =======================
col1, col2 = st.columns(2)

# ----- Chart 1: Income Distribution -----
with col1:
    st.markdown('<div class="chart-title">💰 Income Distribution</div>', unsafe_allow_html=True)

    fig1 = go.Figure()
    fig1.add_trace(go.Histogram(
        x=df['ApplicantIncome'], name='Applicant',
        marker_color='#00d4ff', opacity=0.7, nbinsx=40
    ))
    fig1.add_trace(go.Histogram(
        x=df['CoapplicantIncome'], name='Co-Applicant',
        marker_color='#7b2ff7', opacity=0.7, nbinsx=40
    ))
    fig1.update_layout(**PLOT_LAYOUT, barmode='overlay', height=380,
                       xaxis_title='Income ($)', yaxis_title='Count',
                       title=None)
    st.plotly_chart(fig1, use_container_width=True)


# ----- Chart 2: Loan by Property Area (Pie) -----
with col2:
    st.markdown('<div class="chart-title">🏠 Loans by Property Area</div>', unsafe_allow_html=True)

    area_counts = df['Property_Area'].value_counts()
    fig2 = go.Figure(go.Pie(
        labels=area_counts.index, values=area_counts.values,
        hole=0.45, marker=dict(colors=COLOR_PALETTE[:3]),
        textinfo='label+percent', textfont=dict(size=13, color='#e0e0e0'),
    ))
    fig2.update_layout(**PLOT_LAYOUT, height=380, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)


# ======================= ROW 2 =======================
col3, col4 = st.columns(2)

# ----- Chart 3: Approval Rate by Education -----
with col3:
    st.markdown('<div class="chart-title">🎓 Approval Rate by Education & Gender</div>', unsafe_allow_html=True)

    approval_df = df.groupby(['Education', 'Gender'])['Loan_Status'].apply(
        lambda x: (x == 'Y').mean() * 100
    ).reset_index()
    approval_df.columns = ['Education', 'Gender', 'Approval Rate (%)']

    fig3 = px.bar(approval_df, x='Education', y='Approval Rate (%)', color='Gender',
                  barmode='group', color_discrete_sequence=['#00d4ff', '#ff6b6b'])
    fig3.update_layout(**PLOT_LAYOUT, height=380, title=None)
    st.plotly_chart(fig3, use_container_width=True)


# ----- Chart 4: Correlation Heatmap -----
with col4:
    st.markdown('<div class="chart-title">🔗 Feature Correlation Heatmap</div>', unsafe_allow_html=True)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    corr = df[num_cols].corr()

    fig4 = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale=[[0, '#0f0c29'], [0.5, '#7b2ff7'], [1, '#00d4ff']],
        zmin=-1, zmax=1,
        texttemplate='%{z:.2f}', textfont=dict(size=10, color='#e0e0e0'),
    ))
    fig4.update_layout(**PLOT_LAYOUT, height=380, title=None)
    st.plotly_chart(fig4, use_container_width=True)


# ======================= ROW 3 =======================
col5, col6 = st.columns(2)

# ----- Chart 5: Loan Amount vs Income Scatter -----
with col5:
    st.markdown('<div class="chart-title">📈 Loan Amount vs Applicant Income</div>', unsafe_allow_html=True)

    fig5 = px.scatter(
        df, x='ApplicantIncome', y='LoanAmount', color='Loan_Status',
        color_discrete_map={'Y': '#00c853', 'N': '#ff5252'},
        opacity=0.7, hover_data=['Gender', 'Education']
    )
    fig5.update_layout(**PLOT_LAYOUT, height=380, title=None,
                       xaxis_title='Applicant Income ($)',
                       yaxis_title='Loan Amount ($)')
    st.plotly_chart(fig5, use_container_width=True)


# ----- Chart 6: Credit History Impact -----
with col6:
    st.markdown('<div class="chart-title">📋 Credit History Impact on Approval</div>', unsafe_allow_html=True)

    credit_df = df.groupby('Credit_History')['Loan_Status'].value_counts(normalize=True).mul(100).reset_index()
    credit_df.columns = ['Credit_History', 'Loan_Status', 'Percentage']
    credit_df['Credit_History'] = credit_df['Credit_History'].map({1.0: 'Has Credit History', 0.0: 'No Credit History'})

    fig6 = px.bar(credit_df, x='Credit_History', y='Percentage', color='Loan_Status',
                  barmode='group',
                  color_discrete_map={'Y': '#00c853', 'N': '#ff5252'})
    fig6.update_layout(**PLOT_LAYOUT, height=380, title=None,
                       xaxis_title='', yaxis_title='Percentage (%)')
    st.plotly_chart(fig6, use_container_width=True)


# ---- Footer ----
st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#8892b0; font-size:0.85rem; padding-bottom:20px;">
    CreditLens AI — Explainable AI for Credit Risk Assessment
</div>
""", unsafe_allow_html=True)
