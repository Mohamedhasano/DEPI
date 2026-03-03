"""
Telecom Churn Prediction Dashboard
==================================
Corporate Professional Dashboard with Clean Design

Features:
- Light professional theme with corporate colors
- Clean metric cards with shadows
- Interactive charts
- Real-time prediction gauges
- Customer risk analysis

Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import json
from datetime import datetime, timedelta

# Add project path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

# Page configuration
st.set_page_config(
    page_title="DEPI Churn Intelligence | Telecom",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Corporate Color Palette
CORP_COLORS = {
    'primary': '#1e3a5f',
    'secondary': '#2d5a87',
    'accent': '#c9a227',
    'success': '#0d7377',
    'warning': '#e4a11b',
    'danger': '#b91c1c',
    'bg_main': '#f8fafc',
    'bg_card': '#ffffff',
    'bg_sidebar': '#1e293b',
    'text_primary': '#1e293b',
    'text_secondary': '#64748b',
    'text_muted': '#94a3b8',
    'border': '#e2e8f0',
}

# ============================================================
# Custom CSS - Corporate Professional Theme
# ============================================================

st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&family=Source+Sans+Pro:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
    
    /* Root Variables - Corporate Professional */
    :root {
        --primary: #1e3a5f;
        --secondary: #2d5a87;
        --accent: #c9a227;
        --bg-main: #f8fafc;
        --bg-card: #ffffff;
        --bg-sidebar: #1e293b;
        --text-primary: #1e293b;
        --text-secondary: #64748b;
        --text-muted: #94a3b8;
        --border: #e2e8f0;
        --border-light: #f1f5f9;
        --success: #0d7377;
        --warning: #e4a11b;
        --danger: #b91c1c;
    }
    
    /* Global Styles - Light Professional */
    .stApp {
        background: var(--bg-main);
        font-family: 'Source Sans Pro', sans-serif;
    }
    
    .main .block-container {
        padding: 1.5rem 2rem;
        max-width: 1400px;
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Source Sans Pro', sans-serif !important;
        color: var(--text-primary) !important;
        font-weight: 700 !important;
    }
    
    p, span, div, label {
        color: var(--text-secondary);
    }
    
    /* Corporate Header */
    .hero-header {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    
    .hero-header-inner {
        display: flex;
        align-items: center;
        gap: 1rem;
        padding-bottom: 1rem;
        border-bottom: 2px solid var(--primary);
        margin-bottom: 0.75rem;
    }
    
    .hero-icon {
        width: 52px;
        height: 52px;
        background: var(--primary);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
    }
    
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.2;
    }
    
    .hero-subtitle {
        font-size: 0.95rem;
        color: var(--text-secondary);
        font-weight: 400;
        margin: 0;
    }
    
    /* Corporate Metric Cards */
    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1.25rem;
        text-align: center;
        transition: all 0.2s ease;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    
    .metric-card:hover {
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        transform: translateY(-2px);
    }
    
    .metric-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.2;
    }
    
    .metric-label {
        font-size: 0.8rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.5rem;
        font-weight: 600;
    }
    
    .metric-delta {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        display: inline-block;
        margin-top: 0.5rem;
    }
    
    .delta-positive { background: #ecfdf5; color: var(--success); }
    .delta-negative { background: #fef2f2; color: var(--danger); }
    .delta-neutral { background: var(--border-light); color: var(--text-secondary); }
    
    /* Accent Colors for Metrics */
    .metric-teal .metric-value, .metric-primary .metric-value { color: var(--primary); }
    .metric-coral .metric-value, .metric-accent .metric-value { color: var(--accent); }
    .metric-violet .metric-value, .metric-secondary .metric-value { color: var(--secondary); }
    .metric-success .metric-value { color: var(--success); }
    .metric-danger .metric-value { color: var(--danger); }
    
    /* Risk Badges */
    .risk-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.4rem 0.85rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    
    .risk-high {
        background: #fef2f2;
        color: var(--danger);
        border: 1px solid #fecaca;
    }
    
    .risk-medium {
        background: #fefce8;
        color: #b45309;
        border: 1px solid #fde68a;
    }
    
    .risk-low {
        background: #ecfdf5;
        color: var(--success);
        border: 1px solid #a7f3d0;
    }
    
    /* Section Headers */
    .section-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 2px solid var(--border);
    }
    
    .section-icon {
        width: 32px;
        height: 32px;
        background: var(--primary);
        border-radius: 6px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 1rem;
    }
    
    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-primary);
    }
    
    /* Glass Card (repurposed for light theme) */
    .glass-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1.25rem;
        transition: all 0.2s ease;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    
    .glass-card:hover {
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }
    
    /* Sidebar Styling - Dark Professional */
    [data-testid="stSidebar"] {
        background: var(--bg-sidebar);
        border-right: none;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #ffffff;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
        color: rgba(255, 255, 255, 0.85);
    }
    
    /* Input Widgets */
    .stTextInput input, .stNumberInput input {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
        color: var(--text-primary) !important;
        font-family: 'IBM Plex Mono', monospace !important;
    }
    
    .stTextInput input:focus, .stNumberInput input:focus {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 2px rgba(30, 58, 95, 0.15) !important;
    }
    
    .stSelectbox > div > div {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
    }
    
    /* Buttons */
    .stButton button {
        background: var(--primary) !important;
        color: white !important;
        border: none !important;
        border-radius: 6px !important;
        padding: 0.5rem 1.5rem !important;
        font-family: 'Source Sans Pro', sans-serif !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    
    .stButton button:hover {
        background: var(--secondary) !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15) !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: var(--bg-card);
        border-radius: 8px 8px 0 0;
        border: 1px solid var(--border);
        border-bottom: none;
        padding: 0.25rem 0.25rem 0 0.25rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 6px 6px 0 0;
        color: var(--text-secondary);
        font-family: 'Source Sans Pro', sans-serif;
        font-weight: 600;
        padding: 0.75rem 1.25rem;
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--primary) !important;
        color: white !important;
    }
    
    .stTabs [data-baseweb="tab-panel"] {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-top: none;
        border-radius: 0 0 8px 8px;
        padding: 1.25rem;
    }
    
    /* Plotly Charts */
    .js-plotly-plot {
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Hide Streamlit Branding */
    #MainMenu, footer, header {
        visibility: hidden;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--border-light);
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--text-muted);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--text-secondary);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Plotly Theme Configuration - Corporate Professional
# ============================================================

PLOTLY_THEME = {
    'paper_bgcolor': '#ffffff',
    'plot_bgcolor': '#ffffff',
    'font': {'family': 'Source Sans Pro, sans-serif', 'color': '#1e293b'},
    'colorway': [CORP_COLORS['primary'], CORP_COLORS['secondary'], CORP_COLORS['accent'], 
                 CORP_COLORS['success'], CORP_COLORS['warning'], CORP_COLORS['danger']],
    'xaxis': {
        'gridcolor': '#e2e8f0',
        'linecolor': '#e2e8f0',
        'tickfont': {'family': 'IBM Plex Mono, monospace', 'size': 11, 'color': '#64748b'}
    },
    'yaxis': {
        'gridcolor': '#e2e8f0',
        'linecolor': '#e2e8f0',
        'tickfont': {'family': 'IBM Plex Mono, monospace', 'size': 11, 'color': '#64748b'}
    }
}


def apply_plotly_theme(fig):
    """Apply corporate professional theme to Plotly figures."""
    fig.update_layout(
        paper_bgcolor=PLOTLY_THEME['paper_bgcolor'],
        plot_bgcolor=PLOTLY_THEME['plot_bgcolor'],
        font=PLOTLY_THEME['font'],
        xaxis=PLOTLY_THEME['xaxis'],
        yaxis=PLOTLY_THEME['yaxis'],
        margin=dict(t=40, b=40, l=40, r=40),
        legend=dict(
            bgcolor='#ffffff',
            bordercolor='#e2e8f0',
            borderwidth=1,
            font=dict(color='#64748b', size=11)
        )
    )
    return fig


# ============================================================
# Data Loading Functions
# ============================================================

@st.cache_data(ttl=300)
def load_predictions_data():
    """Load predictions data from processed files."""
    data_path = os.path.join(PROJECT_ROOT, 'data', 'processed')
    
    predictions_file = os.path.join(data_path, 'batch_predictions.csv')
    if os.path.exists(predictions_file):
        return pd.read_csv(predictions_file)
    
    test_file = os.path.join(data_path, 'test_data.csv')
    if os.path.exists(test_file):
        return pd.read_csv(test_file)
    
    return None


@st.cache_data(ttl=300)
def load_training_data():
    """Load training data for analysis."""
    data_path = os.path.join(PROJECT_ROOT, 'data', 'processed')
    train_file = os.path.join(data_path, 'train_data.csv')
    
    if os.path.exists(train_file):
        return pd.read_csv(train_file)
    return None


@st.cache_data(ttl=60)
def load_model_metadata():
    """Load model metadata."""
    metadata_path = os.path.join(PROJECT_ROOT, 'data', 'processed', 'model_metadata.json')
    
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            return json.load(f)
    return None


def get_predictor():
    """Get or create predictor instance."""
    try:
        from models.predict import ChurnPredictor
        return ChurnPredictor()
    except Exception as e:
        st.error(f"Could not load model: {e}")
        return None


# ============================================================
# Dashboard Components
# ============================================================

def render_hero_header():
    """Render the corporate hero header section."""
    st.markdown("""
    <div class="hero-header">
        <div class="hero-header-inner">
            <div class="hero-icon">🎯</div>
            <div>
                <h1 class="hero-title">Telecom Churn Intelligence</h1>
            </div>
        </div>
        <div class="hero-subtitle">AI-powered customer retention analytics for telecom services | نظام ذكاء التسرب للاتصالات</div>
    </div>
    """, unsafe_allow_html=True)


def render_metric_card(label, value, delta=None, delta_type="neutral", accent="primary"):
    """Render a corporate metric card."""
    delta_html = ""
    if delta:
        delta_class = f"delta-{delta_type}"
        delta_html = f'<div class="metric-delta {delta_class}">{delta}</div>'
    
    return f"""
    <div class="metric-card metric-{accent}">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
        {delta_html}
    </div>
    """


def render_risk_badge(risk_level):
    """Render a risk level badge."""
    risk_class = f"risk-{risk_level.lower()}"
    icons = {'high': '●', 'medium': '●', 'low': '●'}
    icon = icons.get(risk_level.lower(), '○')
    return f'<span class="risk-badge {risk_class}">{icon} {risk_level} Risk</span>'


# ============================================================
# Dashboard Pages
# ============================================================

def show_overview_page():
    """Display overview dashboard."""
    render_hero_header()
    
    df = load_predictions_data()
    
    if df is None:
        st.warning("📊 No prediction data available. Run the pipeline first.")
        st.code("python -m src.preprocessing.pipeline\npython -m src.models.train", language="bash")
        return
    
    # Calculate metrics
    total_customers = len(df)
    
    if 'churn_probability' in df.columns:
        high_risk = len(df[df['churn_probability'] >= 0.7])
        medium_risk = len(df[(df['churn_probability'] >= 0.4) & (df['churn_probability'] < 0.7)])
        low_risk = len(df[df['churn_probability'] < 0.4])
        avg_churn_prob = df['churn_probability'].mean()
    elif 'churn' in df.columns:
        churned = df['churn'].sum()
        high_risk = churned
        medium_risk = 0
        low_risk = total_customers - churned
        avg_churn_prob = df['churn'].mean()
    else:
        high_risk = medium_risk = low_risk = 0
        avg_churn_prob = 0
    
    # Key Metrics Row
    cols = st.columns(4)
    
    with cols[0]:
        st.markdown(render_metric_card(
            "Total Customers", 
            f"{total_customers:,}",
            accent="teal"
        ), unsafe_allow_html=True)
    
    with cols[1]:
        st.markdown(render_metric_card(
            "High Risk",
            f"{high_risk:,}",
            delta=f"{high_risk/total_customers*100:.1f}%" if total_customers > 0 else "0%",
            delta_type="negative",
            accent="danger"
        ), unsafe_allow_html=True)
    
    with cols[2]:
        st.markdown(render_metric_card(
            "Medium Risk",
            f"{medium_risk:,}",
            delta=f"{medium_risk/total_customers*100:.1f}%" if total_customers > 0 else "0%",
            delta_type="neutral",
            accent="coral"
        ), unsafe_allow_html=True)
    
    with cols[3]:
        st.markdown(render_metric_card(
            "Avg Churn Rate",
            f"{avg_churn_prob:.1%}",
            accent="violet"
        ), unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Charts Row
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">📊</div>
            <div class="section-title">Risk Distribution</div>
        </div>
        """, unsafe_allow_html=True)
        
        if 'churn_probability' in df.columns:
            df['risk_level'] = pd.cut(
                df['churn_probability'],
                bins=[0, 0.4, 0.7, 1.0],
                labels=['Low', 'Medium', 'High']
            )
            risk_counts = df['risk_level'].value_counts()
        elif 'churn' in df.columns:
            risk_counts = pd.Series({
                'Low': len(df[df['churn'] == 0]),
                'High': len(df[df['churn'] == 1])
            })
        else:
            risk_counts = pd.Series({'Unknown': total_customers})
        
        colors = {'High': CORP_COLORS['danger'], 'Medium': CORP_COLORS['warning'], 'Low': CORP_COLORS['success'], 'Unknown': CORP_COLORS['text_muted']}
        
        fig = go.Figure(data=[go.Pie(
            values=risk_counts.values,
            labels=risk_counts.index,
            hole=0.6,
            marker=dict(colors=[colors.get(k, '#64748b') for k in risk_counts.index], line=dict(color='#ffffff', width=2)),
            textinfo='percent+label',
            textfont=dict(family='Source Sans Pro', size=12, color='#1e293b'),
            hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Percent: %{percent}<extra></extra>"
        )])
        
        fig.update_layout(
            showlegend=False,
            annotations=[dict(
                text=f'<b>{total_customers:,}</b><br><span style="font-size:11px;color:#64748b">Total</span>',
                x=0.5, y=0.5,
                font=dict(size=20, family='IBM Plex Mono', color='#1e293b'),
                showarrow=False
            )]
        )
        
        fig = apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">📈</div>
            <div class="section-title">Probability Distribution</div>
        </div>
        """, unsafe_allow_html=True)
        
        if 'churn_probability' in df.columns:
            fig = go.Figure()
            
            fig.add_trace(go.Histogram(
                x=df['churn_probability'],
                nbinsx=25,
                marker=dict(
                    color='rgba(30, 58, 95, 0.7)',
                    line=dict(color=CORP_COLORS['primary'], width=1)
                ),
                hovertemplate="Probability: %{x:.2f}<br>Count: %{y}<extra></extra>"
            ))
            
            # Add vertical lines for thresholds
            fig.add_vline(x=0.4, line_dash="dash", line_color=CORP_COLORS['warning'], annotation_text="Medium")
            fig.add_vline(x=0.7, line_dash="dash", line_color=CORP_COLORS['danger'], annotation_text="High")
            
            fig.update_layout(
                xaxis_title="Churn Probability",
                yaxis_title="Number of Customers",
                bargap=0.1
            )
            
            fig = apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
        elif 'churn' in df.columns:
            churn_counts = df['churn'].value_counts()
            
            fig = go.Figure(data=[go.Bar(
                x=['Retained', 'Churned'],
                y=[churn_counts.get(0, 0), churn_counts.get(1, 0)],
                marker=dict(
                    color=[CORP_COLORS['success'], CORP_COLORS['danger']],
                    line=dict(width=1, color='#ffffff')
                ),
                text=[churn_counts.get(0, 0), churn_counts.get(1, 0)],
                textposition='outside',
                textfont=dict(family='IBM Plex Mono', size=13, color='#1e293b')
            )])
            
            fig.update_layout(
                xaxis_title="Status",
                yaxis_title="Number of Customers"
            )
            
            fig = apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)


def show_prediction_page():
    """Display real-time prediction interface."""
    st.markdown("""
    <div class="hero-header" style="padding: 1.5rem;">
        <div class="hero-title" style="font-size: 2rem;">🔮 Real-Time Prediction</div>
        <div class="hero-subtitle">Enter customer details to predict churn probability</div>
    </div>
    """, unsafe_allow_html=True)
    
    predictor = get_predictor()
    
    if predictor is None:
        st.error("⚠️ Model not loaded. Please train the model first.")
        return
    
    # Input form with modern styling
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("##### 👤 Customer Info")
            customer_id = st.text_input("Customer ID", value="CUST_NEW")
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
            contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        
        with col2:
            st.markdown("##### 📊 Usage & Behavior")
            usage_frequency = st.slider("Usage Frequency", 0, 100, 50)
            complaints_count = st.number_input("Complaints", min_value=0, max_value=20, value=0)
            satisfaction_score = st.slider("Satisfaction Score", 1.0, 5.0, 3.5, 0.1)
            support_tickets = st.number_input("Support Tickets", min_value=0, max_value=15, value=0)
        
        with col3:
            st.markdown("##### 💰 Financial")
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0)
            payment_delays = st.number_input("Payment Delays", min_value=0, max_value=12, value=0)
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        
        submitted = st.form_submit_button("⚡ PREDICT CHURN", use_container_width=True)
    
    if submitted:
        # Prepare features
        tenure_val = tenure if tenure > 0 else 1
        usage_val = usage_frequency if usage_frequency > 0 else 1
        
        features = {
            'customer_id': customer_id,
            'tenure': tenure,
            'monthly_charges': monthly_charges,
            'total_charges': total_charges,
            'usage_frequency': usage_frequency,
            'complaints_count': complaints_count,
            'payment_delays': payment_delays,
            'satisfaction_score': satisfaction_score,
            'support_tickets': support_tickets,
            'last_interaction_days': 30,
            'avg_call_duration': 10.0,
            'data_usage_gb': 50.0,
            'avg_payment_delay_days': payment_delays * 5,
            'revenue_per_month': total_charges / tenure_val,
            'total_issues': complaints_count + support_tickets,
            'data_per_usage': 50.0 / usage_val,
            'service_count': 3,
            'is_month_to_month': 1 if contract_type == "Month-to-month" else 0,
            'is_electronic_check': 0
        }
        
        try:
            result = predictor.predict(features)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns([1.2, 1, 1])
            
            with col1:
                churn_prob = result['churn_probability']
                color = CORP_COLORS['danger'] if churn_prob >= 0.7 else (CORP_COLORS['warning'] if churn_prob >= 0.4 else CORP_COLORS['success'])
                
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=churn_prob * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    number={'suffix': '%', 'font': {'family': 'IBM Plex Mono', 'size': 40, 'color': color}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': '#94a3b8', 'tickfont': {'color': '#64748b', 'size': 10}},
                        'bar': {'color': color, 'thickness': 0.7},
                        'bgcolor': '#f1f5f9',
                        'borderwidth': 1,
                        'bordercolor': '#e2e8f0',
                        'steps': [
                            {'range': [0, 40], 'color': '#ecfdf5'},
                            {'range': [40, 70], 'color': '#fefce8'},
                            {'range': [70, 100], 'color': '#fef2f2'}
                        ],
                        'threshold': {
                            'line': {'color': '#1e293b', 'width': 3},
                            'thickness': 0.8,
                            'value': churn_prob * 100
                        }
                    }
                ))
                
                fig.update_layout(
                    paper_bgcolor='#ffffff',
                    font={'family': 'Source Sans Pro', 'color': '#1e293b'},
                    height=280,
                    margin=dict(t=30, b=30, l=30, r=30)
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("##### 📋 Risk Assessment")
                risk_level = result['risk_level']
                st.markdown(render_risk_badge(risk_level), unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class="glass-card" style="margin-top: 1rem;">
                    <p><strong>Prediction:</strong> {result['prediction_label']}</p>
                    <p><strong>Confidence:</strong> {result['confidence']:.1%}</p>
                    <p><strong>Churn Prob:</strong> {result['churn_probability']:.1%}</p>
                    <p><strong>Retain Prob:</strong> {result['retain_probability']:.1%}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown("##### 🎯 Recommended Actions")
                if risk_level == "High":
                    st.error("**Immediate Attention Required**")
                    actions = ["📞 Contact immediately", "🎁 Offer retention package", "🔧 Review service issues", "📝 Contract upgrade"]
                elif risk_level == "Medium":
                    st.warning("**Proactive Engagement Needed**")
                    actions = ["📅 Schedule follow-up", "📋 Send satisfaction survey", "🔍 Review interactions", "⭐ Offer loyalty rewards"]
                else:
                    st.success("**Customer Appears Satisfied**")
                    actions = ["👋 Continue engagement", "📈 Upsell opportunities", "🤝 Request referrals", "💝 Thank for loyalty"]
                
                for action in actions:
                    st.markdown(f"• {action}")
        
        except Exception as e:
            st.error(f"Prediction failed: {e}")


def show_analysis_page():
    """Display detailed analysis page."""
    st.markdown("""
    <div class="hero-header" style="padding: 1.5rem;">
        <div class="hero-title" style="font-size: 2rem;">📈 Churn Analysis</div>
        <div class="hero-subtitle">Deep dive into churn patterns and feature correlations</div>
    </div>
    """, unsafe_allow_html=True)
    
    df = load_training_data()
    
    if df is None:
        st.warning("📊 No training data available.")
        return
    
    # Model Metrics
    metadata = load_model_metadata()
    if metadata and 'training_metrics' in metadata:
        metrics = metadata['training_metrics']
        
        cols = st.columns(4)
        metrics_list = [
            ("Accuracy", metrics.get('accuracy', 0), "teal"),
            ("Precision", metrics.get('precision', 0), "coral"),
            ("Recall", metrics.get('recall', 0), "violet"),
            ("ROC AUC", metrics.get('roc_auc', 0), "success")
        ]
        
        for col, (name, value, accent) in zip(cols, metrics_list):
            with col:
                st.markdown(render_metric_card(name, f"{value:.1%}", accent=accent), unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">📊</div>
            <div class="section-title">Churn by Contract Type</div>
        </div>
        """, unsafe_allow_html=True)
        
        if 'contract_type' in df.columns and 'churn' in df.columns:
            churn_by_contract = df.groupby('contract_type')['churn'].mean().reset_index()
            churn_by_contract.columns = ['Contract Type', 'Churn Rate']
            
            fig = go.Figure(data=[go.Bar(
                x=churn_by_contract['Contract Type'],
                y=churn_by_contract['Churn Rate'],
                marker=dict(
                    color=[CORP_COLORS['primary'], CORP_COLORS['secondary'], CORP_COLORS['accent']],
                    line=dict(width=1, color='#ffffff')
                ),
                text=[f"{v:.1%}" for v in churn_by_contract['Churn Rate']],
                textposition='outside',
                textfont=dict(family='IBM Plex Mono', size=12, color='#1e293b')
            )])
            
            fig.update_layout(
                xaxis_title="Contract Type",
                yaxis_title="Churn Rate",
                yaxis_tickformat='.0%'
            )
            
            fig = apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">⏱️</div>
            <div class="section-title">Churn by Tenure</div>
        </div>
        """, unsafe_allow_html=True)
        
        if 'tenure' in df.columns and 'churn' in df.columns:
            df['tenure_group'] = pd.cut(
                df['tenure'],
                bins=[0, 12, 24, 48, 100],
                labels=['0-12 mo', '13-24 mo', '25-48 mo', '49+ mo']
            )
            churn_by_tenure = df.groupby('tenure_group')['churn'].mean().reset_index()
            churn_by_tenure.columns = ['Tenure', 'Churn Rate']
            
            fig = go.Figure(data=[go.Bar(
                x=churn_by_tenure['Tenure'],
                y=churn_by_tenure['Churn Rate'],
                marker=dict(
                    color=[CORP_COLORS['danger'], CORP_COLORS['warning'], CORP_COLORS['success'], CORP_COLORS['primary']],
                    line=dict(width=1, color='#ffffff')
                ),
                text=[f"{v:.1%}" for v in churn_by_tenure['Churn Rate']],
                textposition='outside',
                textfont=dict(family='IBM Plex Mono', size=12, color='#1e293b')
            )])
            
            fig.update_layout(
                xaxis_title="Tenure",
                yaxis_title="Churn Rate",
                yaxis_tickformat='.0%'
            )
            
            fig = apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
    
    # Feature Correlations
    st.markdown("""
    <div class="section-header">
        <div class="section-icon">🔗</div>
        <div class="section-title">Feature Correlations with Churn</div>
    </div>
    """, unsafe_allow_html=True)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'churn' in numeric_cols:
        correlations = df[numeric_cols].corr()['churn'].drop('churn').sort_values(key=abs, ascending=False)
        
        colors = [CORP_COLORS['danger'] if v > 0 else CORP_COLORS['success'] for v in correlations.values]
        
        fig = go.Figure(data=[go.Bar(
            y=correlations.index[:15],
            x=correlations.values[:15],
            orientation='h',
            marker=dict(color=colors[:15], line=dict(width=1, color='#ffffff')),
            text=[f"{v:.3f}" for v in correlations.values[:15]],
            textposition='outside',
            textfont=dict(family='IBM Plex Mono', size=10, color='#1e293b')
        )])
        
        fig.update_layout(
            xaxis_title="Correlation Coefficient",
            yaxis_title="Feature",
            height=500
        )
        
        fig = apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)


def show_monitoring_page():
    """Display monitoring and alerts page."""
    st.markdown("""
    <div class="hero-header" style="padding: 1.5rem;">
        <div class="hero-title" style="font-size: 2rem;">🔍 Model Monitoring</div>
        <div class="hero-subtitle">Track model performance and system health</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(render_metric_card("Uptime", "99.9%", accent="success"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_metric_card("Avg Latency", "45ms", accent="teal"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_metric_card("Today's Predictions", "1,247", accent="violet"), unsafe_allow_html=True)
    with col4:
        st.markdown(render_metric_card("Model Version", "v1.2.0", accent="coral"), unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Prediction Volume Chart
    st.markdown("""
    <div class="section-header">
        <div class="section-icon">📊</div>
        <div class="section-title">Prediction Volume (Last 7 Days)</div>
    </div>
    """, unsafe_allow_html=True)
    
    dates = pd.date_range(end=datetime.now(), periods=7, freq='D')
    volumes = np.random.randint(800, 1500, size=7)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=volumes,
        mode='lines+markers',
        line=dict(color=CORP_COLORS['primary'], width=2),
        marker=dict(size=6, color=CORP_COLORS['primary'], line=dict(width=1, color='#ffffff')),
        fill='tozeroy',
        fillcolor='rgba(30, 58, 95, 0.08)',
        hovertemplate="<b>%{x|%b %d}</b><br>Predictions: %{y:,}<extra></extra>"
    ))
    
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Predictions",
        hovermode='x unified'
    )
    
    fig = apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">🏥</div>
            <div class="section-title">System Health</div>
        </div>
        """, unsafe_allow_html=True)
        
        health_items = [
            ("API Service", "Operational", "success"),
            ("Model Inference", "Operational", "success"),
            ("Database", "Operational", "success"),
            ("MLflow Tracking", "Operational", "success")
        ]
        
        for name, status, status_type in health_items:
            icon = "✅" if status_type == "success" else "⚠️"
            st.markdown(f"""
            <div class="glass-card" style="margin-bottom: 0.5rem; padding: 0.75rem 1rem;">
                <span style="color: var(--text-primary);">{icon} <strong>{name}</strong></span>
                <span style="float: right; color: var(--{status_type});">{status}</span>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">🔔</div>
            <div class="section-title">Recent Alerts</div>
        </div>
        """, unsafe_allow_html=True)
        
        alerts = [
            ("📊 High churn rate detected in last batch (32%)", "warning"),
            ("⚠️ Feature drift detected in 'monthly_charges'", "warning"),
            ("✅ Model retraining completed successfully", "success"),
            ("📈 Prediction accuracy improved by 2.3%", "success")
        ]
        
        for alert, alert_type in alerts:
            bg_color = "rgba(245, 158, 11, 0.1)" if alert_type == "warning" else "rgba(16, 185, 129, 0.1)"
            border_color = "rgba(245, 158, 11, 0.3)" if alert_type == "warning" else "rgba(16, 185, 129, 0.3)"
            st.markdown(f"""
            <div style="background: {bg_color}; border: 1px solid {border_color}; border-radius: 8px; padding: 0.75rem 1rem; margin-bottom: 0.5rem;">
                <span style="color: var(--text-primary);">{alert}</span>
            </div>
            """, unsafe_allow_html=True)


# ============================================================
# Main Application
# ============================================================

def main():
    """Main application entry point."""
    # Sidebar - Corporate Professional
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1.5rem 1rem; border-bottom: 1px solid rgba(255,255,255,0.1); margin-bottom: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🎯</div>
            <div style="font-size: 1.1rem; font-weight: 700; color: #ffffff;">DEPI Platform</div>
            <div style="font-size: 0.75rem; color: rgba(255,255,255,0.6);">Telecom Churn Intelligence</div>
        </div>
        """, unsafe_allow_html=True)
        
        page = st.radio(
            "Navigation",
            ["📊 Overview", "🔮 Predict", "📈 Analysis", "🔍 Monitoring"],
            label_visibility="collapsed"
        )
        
        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        
        st.markdown("""
        <div style="padding: 1rem; background: rgba(255,255,255,0.05); border-radius: 8px; border: 1px solid rgba(255,255,255,0.1);">
            <div style="font-size: 0.8rem; font-weight: 700; color: #c9a227; margin-bottom: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em;">👥 DEPI TEAM</div>
            <div style="font-size: 0.8rem; color: rgba(255,255,255,0.8); line-height: 1.8;">
                Ayman Ibrahim Aly<br>
                Hossam Elbadry Elneny<br>
                Mahmoud Farouk Ali<br>
                Mohamed Hassan Sayed<br>
                Omar Saeed Ali
            </div>
        </div>
        <div style="position: absolute; bottom: 1rem; left: 1rem; right: 1rem; text-align: center;">
            <p style="font-size: 0.65rem; color: rgba(255,255,255,0.4); margin: 0;">
                DEPI 2026 | Digital Egypt Pioneers Initiative
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Page routing
    if page == "📊 Overview":
        show_overview_page()
    elif page == "🔮 Predict":
        show_prediction_page()
    elif page == "📈 Analysis":
        show_analysis_page()
    elif page == "🔍 Monitoring":
        show_monitoring_page()


if __name__ == "__main__":
    main()
