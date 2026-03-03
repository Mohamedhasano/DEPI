"""
Multi-Domain Churn Intelligence Platform
========================================
Corporate Professional Dashboard with Arabic-English Support
DEPI - Digital Egypt Pioneers Initiative
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
from datetime import datetime

# Add project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from domains import get_domain, list_domains, DomainRegistry

# Page configuration
st.set_page_config(
    page_title="DEPI Churn Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Corporate Professional Design System
# ============================================================

# Corporate Color Palette for each domain
DOMAIN_THEMES = {
    'telecom': {
        'primary': '#1e3a5f',
        'secondary': '#2d5a87',
        'accent': '#c9a227',
        'light': '#e8f4f8',
        'icon_bg': '#1e3a5f'
    },
    'education': {
        'primary': '#1a4d5c',
        'secondary': '#2d7a8c',
        'accent': '#d4a84b',
        'light': '#e6f3f5',
        'icon_bg': '#1a4d5c'
    },
    'health': {
        'primary': '#5c1a38',
        'secondary': '#8c2d5a',
        'accent': '#c9a227',
        'light': '#f8e8f0',
        'icon_bg': '#5c1a38'
    },
    'supply': {
        'primary': '#1a5c3d',
        'secondary': '#2d8c5e',
        'accent': '#c9a227',
        'light': '#e8f8f0',
        'icon_bg': '#1a5c3d'
    },
    'electricity': {
        'primary': '#5c4a1a',
        'secondary': '#8c722d',
        'accent': '#c9a227',
        'light': '#f8f4e8',
        'icon_bg': '#5c4a1a'
    }
}

# Shared corporate colors
CORPORATE_COLORS = {
    'bg_main': '#f8fafc',
    'bg_card': '#ffffff',
    'bg_sidebar': '#1e293b',
    'text_primary': '#1e293b',
    'text_secondary': '#64748b',
    'text_muted': '#94a3b8',
    'border': '#e2e8f0',
    'border_light': '#f1f5f9',
    'success': '#0d7377',
    'warning': '#e4a11b',
    'danger': '#b91c1c',
}

def get_corporate_css(theme: dict) -> str:
    """Generate corporate professional CSS with domain-specific theme."""
    return f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&family=Source+Sans+Pro:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
        
        :root {{
            --primary: {theme['primary']};
            --secondary: {theme['secondary']};
            --accent: {theme['accent']};
            --light: {theme['light']};
            --icon-bg: {theme['icon_bg']};
            --bg-main: {CORPORATE_COLORS['bg_main']};
            --bg-card: {CORPORATE_COLORS['bg_card']};
            --bg-sidebar: {CORPORATE_COLORS['bg_sidebar']};
            --text-primary: {CORPORATE_COLORS['text_primary']};
            --text-secondary: {CORPORATE_COLORS['text_secondary']};
            --text-muted: {CORPORATE_COLORS['text_muted']};
            --border: {CORPORATE_COLORS['border']};
            --border-light: {CORPORATE_COLORS['border_light']};
            --success: {CORPORATE_COLORS['success']};
            --warning: {CORPORATE_COLORS['warning']};
            --danger: {CORPORATE_COLORS['danger']};
        }}
        
        /* Global Styles - Light Professional Theme */
        .stApp {{
            background: var(--bg-main);
            font-family: 'Source Sans Pro', sans-serif;
        }}
        
        .main .block-container {{
            padding: 1.5rem 2rem;
            max-width: 1400px;
        }}
        
        /* Typography */
        h1, h2, h3, h4, h5, h6 {{
            font-family: 'Source Sans Pro', sans-serif !important;
            color: var(--text-primary) !important;
            font-weight: 700 !important;
        }}
        
        p, span, div, label {{
            color: var(--text-secondary);
        }}
        
        /* Sidebar - Professional Dark */
        [data-testid="stSidebar"] {{
            background: var(--bg-sidebar);
            border-right: none;
        }}
        
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
            color: #ffffff;
        }}
        
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {{
            color: rgba(255, 255, 255, 0.85);
        }}
        
        /* Corporate Header */
        .corporate-header {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}
        
        .header-top-bar {{
            display: flex;
            align-items: center;
            gap: 1rem;
            padding-bottom: 1rem;
            border-bottom: 2px solid var(--primary);
            margin-bottom: 1rem;
        }}
        
        .header-icon-box {{
            width: 56px;
            height: 56px;
            background: var(--primary);
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.75rem;
        }}
        
        .header-titles {{
            flex: 1;
        }}
        
        .header-title {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0;
            line-height: 1.2;
        }}
        
        .header-title-ar {{
            font-family: 'Cairo', sans-serif;
            font-size: 1.25rem;
            font-weight: 600;
            color: var(--text-secondary);
            margin: 0.25rem 0 0 0;
            direction: rtl;
        }}
        
        .header-desc {{
            display: flex;
            justify-content: space-between;
            gap: 2rem;
        }}
        
        .header-subtitle {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 0.95rem;
            color: var(--text-secondary);
            margin: 0;
            flex: 1;
        }}
        
        .header-subtitle-ar {{
            font-family: 'Cairo', sans-serif;
            font-size: 0.9rem;
            color: var(--text-muted);
            direction: rtl;
            text-align: right;
            flex: 1;
        }}
        
        /* Corporate Metric Cards */
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1.25rem;
            margin: 1.5rem 0;
        }}
        
        @media (max-width: 1200px) {{
            .metric-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}
        }}
        
        .metric-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 1.25rem;
            position: relative;
            transition: all 0.2s ease;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}
        
        .metric-card:hover {{
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
            transform: translateY(-2px);
        }}
        
        .metric-card-header {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }}
        
        .metric-icon-box {{
            width: 40px;
            height: 40px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.25rem;
        }}
        
        .metric-icon-box.primary {{
            background: var(--light);
            color: var(--primary);
        }}
        
        .metric-icon-box.danger {{
            background: #fef2f2;
            color: var(--danger);
        }}
        
        .metric-icon-box.warning {{
            background: #fefce8;
            color: var(--warning);
        }}
        
        .metric-icon-box.success {{
            background: #ecfdf5;
            color: var(--success);
        }}
        
        .metric-value {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 2rem;
            font-weight: 600;
            color: var(--text-primary);
            line-height: 1.1;
            margin-bottom: 0.25rem;
        }}
        
        .metric-value.danger {{
            color: var(--danger);
        }}
        
        .metric-value.warning {{
            color: var(--warning);
        }}
        
        .metric-value.success {{
            color: var(--success);
        }}
        
        .metric-labels {{
            display: flex;
            flex-direction: column;
            gap: 0.125rem;
        }}
        
        .metric-label {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 0.8rem;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            font-weight: 600;
        }}
        
        .metric-label-ar {{
            font-family: 'Cairo', sans-serif;
            font-size: 0.75rem;
            color: var(--text-muted);
            direction: rtl;
        }}
        
        /* Section Headers */
        .section-header {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin: 1.5rem 0 1rem 0;
            padding-bottom: 0.75rem;
            border-bottom: 2px solid var(--border);
        }}
        
        .section-icon {{
            width: 32px;
            height: 32px;
            background: var(--primary);
            border-radius: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 1rem;
        }}
        
        .section-title {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 1.1rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0;
        }}
        
        .section-line {{
            flex: 1;
            height: 2px;
            background: linear-gradient(90deg, var(--border), transparent);
        }}
        
        /* Chart Container */
        .chart-container {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}
        
        /* Recommendation Cards */
        .rec-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1rem;
            margin: 0.5rem 0;
            transition: all 0.2s ease;
            border-left: 4px solid var(--primary);
        }}
        
        .rec-card:hover {{
            background: var(--border-light);
        }}
        
        .rec-card.high {{
            border-left-color: var(--danger);
            background: #fef2f2;
        }}
        
        .rec-card.medium {{
            border-left-color: var(--warning);
            background: #fefce8;
        }}
        
        .rec-card.low {{
            border-left-color: var(--success);
            background: #ecfdf5;
        }}
        
        .rec-title {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 0.35rem;
        }}
        
        .rec-title-ar {{
            font-family: 'Cairo', sans-serif;
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--text-secondary);
            direction: rtl;
            margin-bottom: 0.35rem;
        }}
        
        .rec-desc {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 0.85rem;
            color: var(--text-muted);
        }}
        
        .rec-desc-ar {{
            font-family: 'Cairo', sans-serif;
            font-size: 0.8rem;
            color: var(--text-muted);
            direction: rtl;
        }}
        
        /* Sidebar Styling */
        .sidebar-logo {{
            text-align: center;
            padding: 1.5rem 1rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 1rem;
        }}
        
        .sidebar-logo-icon {{
            font-size: 2rem;
            margin-bottom: 0.5rem;
        }}
        
        .sidebar-logo-text {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 1.1rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0;
        }}
        
        .sidebar-logo-subtext {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 0.75rem;
            color: rgba(255, 255, 255, 0.6);
            margin: 0.25rem 0 0 0;
        }}
        
        .sidebar-section {{
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 8px;
            padding: 1rem;
            margin: 0.75rem 0;
        }}
        
        .sidebar-title {{
            font-family: 'Cairo', sans-serif;
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--accent);
            margin-bottom: 0.75rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        
        /* Team Section */
        .team-member {{
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 0.85rem;
            color: rgba(255, 255, 255, 0.8);
            padding: 0.35rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }}
        
        .team-member:last-child {{
            border-bottom: none;
        }}
        
        /* Risk Badge */
        .risk-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.4rem 0.85rem;
            border-radius: 4px;
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        
        .risk-badge.high {{
            background: #fef2f2;
            color: var(--danger);
            border: 1px solid #fecaca;
        }}
        
        .risk-badge.medium {{
            background: #fefce8;
            color: #b45309;
            border: 1px solid #fde68a;
        }}
        
        .risk-badge.low {{
            background: #ecfdf5;
            color: var(--success);
            border: 1px solid #a7f3d0;
        }}
        
        /* Data Table Styling */
        .stDataFrame {{
            border-radius: 8px;
            overflow: hidden;
        }}
        
        .stDataFrame [data-testid="stDataFrameContainer"] {{
            border: 1px solid var(--border);
            border-radius: 8px;
        }}
        
        /* Input Widgets */
        .stSelectbox > div > div {{
            background: var(--bg-card) !important;
            border: 1px solid var(--border) !important;
            border-radius: 6px !important;
        }}
        
        /* Buttons */
        .stButton button {{
            background: var(--primary) !important;
            color: white !important;
            border: none !important;
            border-radius: 6px !important;
            padding: 0.5rem 1.5rem !important;
            font-family: 'Source Sans Pro', sans-serif !important;
            font-weight: 600 !important;
            transition: all 0.2s ease !important;
        }}
        
        .stButton button:hover {{
            background: var(--secondary) !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15) !important;
        }}
        
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0;
            background: var(--bg-card);
            border-radius: 8px 8px 0 0;
            border: 1px solid var(--border);
            border-bottom: none;
            padding: 0.25rem 0.25rem 0 0.25rem;
        }}
        
        .stTabs [data-baseweb="tab"] {{
            background: transparent;
            border-radius: 6px 6px 0 0;
            color: var(--text-secondary);
            font-family: 'Source Sans Pro', sans-serif;
            font-weight: 600;
            padding: 0.75rem 1.25rem;
        }}
        
        .stTabs [aria-selected="true"] {{
            background: var(--primary) !important;
            color: white !important;
        }}
        
        .stTabs [data-baseweb="tab-panel"] {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-top: none;
            border-radius: 0 0 8px 8px;
            padding: 1.25rem;
        }}
        
        /* Hide Streamlit Elements */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        .stDeployButton {{display: none;}}
        
        /* Custom Scrollbar */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        
        ::-webkit-scrollbar-track {{
            background: var(--border-light);
        }}
        
        ::-webkit-scrollbar-thumb {{
            background: var(--text-muted);
            border-radius: 4px;
        }}
        
        ::-webkit-scrollbar-thumb:hover {{
            background: var(--text-secondary);
        }}
    </style>
    """

# ============================================================
# Data Loading
# ============================================================

@st.cache_data(ttl=300)
def load_domain_data(domain_id: str) -> pd.DataFrame:
    """Load data for a specific domain."""
    data_files = {
        'telecom': 'telecom_customers.csv',
        'education': 'education_students.csv',
        'health': 'health_patients.csv',
        'supply': 'supply_citizens.csv',
        'electricity': 'electricity_subscribers.csv'
    }
    
    filename = data_files.get(domain_id)
    if not filename:
        return None
    
    filepath = os.path.join(PROJECT_ROOT, 'data', 'raw', filename)
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    
    domain = get_domain(domain_id)
    if domain:
        return domain.get_sample_data(200)
    
    return None

# ============================================================
# Components
# ============================================================

def render_corporate_header(domain, theme):
    """Render corporate professional header."""
    st.markdown(f"""
    <div class="corporate-header">
        <div class="header-top-bar">
            <div class="header-icon-box">{domain.icon}</div>
            <div class="header-titles">
                <h1 class="header-title">{domain.domain_name} Analytics</h1>
                <h2 class="header-title-ar">{domain.domain_name_ar} - تحليلات</h2>
            </div>
        </div>
        <div class="header-desc">
            <p class="header-subtitle">{domain.churn_description}</p>
            <p class="header-subtitle-ar">{domain.churn_description_ar}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_metric_cards(df: pd.DataFrame, domain, theme):
    """Render corporate metric cards."""
    churn_col = domain.churn_label
    total = len(df)
    
    if churn_col in df.columns:
        churn_count = int(df[churn_col].sum())
        churn_rate = df[churn_col].mean() * 100
    else:
        churn_count = 0
        churn_rate = 0
    
    retained = total - churn_count
    
    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-card-header">
                <div class="metric-icon-box primary">👥</div>
            </div>
            <div class="metric-value">{total:,}</div>
            <div class="metric-labels">
                <div class="metric-label">Total {domain.entity_name}s</div>
                <div class="metric-label-ar">إجمالي {domain.entity_name_ar}</div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-card-header">
                <div class="metric-icon-box danger">⚠️</div>
            </div>
            <div class="metric-value danger">{churn_count:,}</div>
            <div class="metric-labels">
                <div class="metric-label">{domain.churn_name}</div>
                <div class="metric-label-ar">{domain.churn_name_ar}</div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-card-header">
                <div class="metric-icon-box warning">📊</div>
            </div>
            <div class="metric-value warning">{churn_rate:.1f}%</div>
            <div class="metric-labels">
                <div class="metric-label">{domain.churn_name} Rate</div>
                <div class="metric-label-ar">نسبة {domain.churn_name_ar}</div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-card-header">
                <div class="metric-icon-box success">✓</div>
            </div>
            <div class="metric-value success">{retained:,}</div>
            <div class="metric-labels">
                <div class="metric-label">Retained</div>
                <div class="metric-label-ar">تم الاحتفاظ بهم</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_corporate_charts(df: pd.DataFrame, domain, theme):
    """Render corporate styled charts."""
    churn_col = domain.churn_label
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">📊</div>
            <h3 class="section-title">Distribution Analysis / تحليل التوزيع</h3>
            <div class="section-line"></div>
        </div>
        """, unsafe_allow_html=True)
        
        if churn_col in df.columns:
            values = df[churn_col].value_counts()
            
            fig = go.Figure(data=[go.Pie(
                labels=['Retained / محتفظ', f'{domain.churn_name} / {domain.churn_name_ar}'],
                values=[values.get(0, 0), values.get(1, 0)],
                hole=0.65,
                marker=dict(
                    colors=[CORPORATE_COLORS['success'], CORPORATE_COLORS['danger']],
                    line=dict(color='#ffffff', width=2)
                ),
                textinfo='percent',
                textfont=dict(size=14, family='Source Sans Pro', color='#1e293b'),
                hovertemplate='<b>%{label}</b><br>Count: %{value:,}<br>Percentage: %{percent}<extra></extra>'
            )])
            
            fig.update_layout(
                paper_bgcolor='#ffffff',
                plot_bgcolor='#ffffff',
                font=dict(color='#1e293b', family='Source Sans Pro'),
                showlegend=True,
                legend=dict(
                    orientation='h',
                    yanchor='bottom',
                    y=-0.2,
                    xanchor='center',
                    x=0.5,
                    font=dict(size=11, color='#64748b')
                ),
                height=380,
                margin=dict(t=20, b=70, l=20, r=20),
                annotations=[
                    dict(
                        text=f'<b>{len(df):,}</b><br><span style="font-size:11px;color:#64748b">Total</span>',
                        x=0.5, y=0.5,
                        font=dict(size=24, color='#1e293b', family='IBM Plex Mono'),
                        showarrow=False
                    )
                ]
            )
            
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    
    with col2:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">📈</div>
            <h3 class="section-title">Feature Comparison / مقارنة الميزات</h3>
            <div class="section-line"></div>
        </div>
        """, unsafe_allow_html=True)
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = [churn_col, domain.entity_id_field]
        feature_cols = [c for c in numeric_cols if c not in exclude_cols][:4]
        
        if feature_cols and churn_col in df.columns:
            fig = go.Figure()
            
            for i, col in enumerate(feature_cols[:2]):
                retained_mean = df[df[churn_col] == 0][col].mean()
                churned_mean = df[df[churn_col] == 1][col].mean()
                
                fig.add_trace(go.Bar(
                    name=f'{col} (Retained)',
                    x=[col],
                    y=[retained_mean],
                    marker_color=theme['primary'],
                    marker_line=dict(color='#ffffff', width=1)
                ))
                
                fig.add_trace(go.Bar(
                    name=f'{col} ({domain.churn_name})',
                    x=[col],
                    y=[churned_mean],
                    marker_color=CORPORATE_COLORS['danger'],
                    marker_line=dict(color='#ffffff', width=1)
                ))
            
            fig.update_layout(
                paper_bgcolor='#ffffff',
                plot_bgcolor='#ffffff',
                font=dict(color='#1e293b', family='Source Sans Pro'),
                height=380,
                margin=dict(t=20, b=70, l=60, r=20),
                barmode='group',
                showlegend=True,
                legend=dict(
                    orientation='h',
                    yanchor='bottom',
                    y=-0.25,
                    xanchor='center',
                    x=0.5,
                    font=dict(size=10, color='#64748b')
                ),
                xaxis=dict(
                    showgrid=False,
                    showline=True,
                    linecolor='#e2e8f0',
                    tickfont=dict(color='#64748b')
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor='#f1f5f9',
                    showline=True,
                    linecolor='#e2e8f0',
                    tickfont=dict(color='#64748b')
                )
            )
            
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})


def render_risk_gauge(df: pd.DataFrame, domain, theme):
    """Render corporate risk gauge chart."""
    churn_col = domain.churn_label
    
    if churn_col in df.columns:
        risk_rate = df[churn_col].mean() * 100
    else:
        risk_rate = 15
    
    # Determine color based on risk level
    if risk_rate >= 60:
        gauge_color = CORPORATE_COLORS['danger']
    elif risk_rate >= 30:
        gauge_color = CORPORATE_COLORS['warning']
    else:
        gauge_color = CORPORATE_COLORS['success']
    
    st.markdown("""
    <div class="section-header">
        <div class="section-icon">🎯</div>
        <h3 class="section-title">Risk Level / مستوى المخاطر</h3>
        <div class="section-line"></div>
    </div>
    """, unsafe_allow_html=True)
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_rate,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"{domain.churn_name} Risk<br><span style='font-size:12px;color:#64748b'>مخاطر {domain.churn_name_ar}</span>", 
               'font': {'size': 16, 'color': '#1e293b', 'family': 'Source Sans Pro'}},
        number={'suffix': '%', 'font': {'size': 40, 'color': gauge_color, 'family': 'IBM Plex Mono'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': '#94a3b8', 
                     'tickfont': {'color': '#64748b', 'size': 10}},
            'bar': {'color': gauge_color, 'thickness': 0.7},
            'bgcolor': '#f1f5f9',
            'borderwidth': 1,
            'bordercolor': '#e2e8f0',
            'steps': [
                {'range': [0, 30], 'color': '#ecfdf5'},
                {'range': [30, 60], 'color': '#fefce8'},
                {'range': [60, 100], 'color': '#fef2f2'}
            ],
            'threshold': {
                'line': {'color': '#1e293b', 'width': 3},
                'thickness': 0.8,
                'value': risk_rate
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='#ffffff',
        plot_bgcolor='#ffffff',
        height=280,
        margin=dict(t=80, b=20, l=30, r=30),
        font=dict(color='#1e293b')
    )
    
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})


def render_recommendations(domain, theme):
    """Render corporate recommendation cards."""
    st.markdown("""
    <div class="section-header">
        <div class="section-icon">💡</div>
        <h3 class="section-title">Recommended Actions / التوصيات</h3>
        <div class="section-line"></div>
    </div>
    """, unsafe_allow_html=True)
    
    risk_levels = [
        ('high', '🔴 High Risk Actions / إجراءات عالية الخطورة', 'high'),
        ('medium', '🟡 Medium Risk Actions / إجراءات متوسطة الخطورة', 'medium'),
        ('low', '🟢 Low Risk Actions / إجراءات منخفضة الخطورة', 'low')
    ]
    
    for level, label, css_class in risk_levels:
        recs = domain.get_recommendations(level, 0.5)
        
        if recs:
            with st.expander(label, expanded=(level == 'high')):
                for rec in recs:
                    st.markdown(f"""
                    <div class="rec-card {css_class}">
                        <div class="rec-title">{rec['title']}</div>
                        <div class="rec-title-ar">{rec['title_ar']}</div>
                        <div class="rec-desc">{rec['desc']}</div>
                        <div class="rec-desc-ar">{rec['desc_ar']}</div>
                    </div>
                    """, unsafe_allow_html=True)


def render_sidebar(domain, theme):
    """Render corporate professional sidebar."""
    # Logo section
    st.sidebar.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-icon">🎯</div>
        <h1 class="sidebar-logo-text">DEPI Platform</h1>
        <p class="sidebar-logo-subtext">Churn Intelligence System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Domain selector
    st.sidebar.markdown("""
    <div class="sidebar-title" style="margin-top: 1rem;">🏢 SELECT DOMAIN</div>
    """, unsafe_allow_html=True)
    
    domains = list_domains()
    domain_options = {f"{d['icon']} {d['name']}": d['id'] for d in domains}
    
    selected = st.sidebar.selectbox(
        "Domain",
        options=list(domain_options.keys()),
        index=list(domain_options.values()).index(domain.domain_id) if domain else 0,
        label_visibility="collapsed"
    )
    
    selected_domain_id = domain_options[selected]
    
    st.sidebar.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
    
    # Domain Info
    st.sidebar.markdown(f"""
    <div class="sidebar-section">
        <div class="sidebar-title">📋 DOMAIN INFO</div>
        <div style="font-family: 'Source Sans Pro', sans-serif; color: rgba(255,255,255,0.85); font-size: 0.85rem; line-height: 1.6;">
            <div style="margin-bottom: 0.5rem;">
                <span style="color: rgba(255,255,255,0.5);">Entity:</span> {domain.entity_name}
            </div>
            <div style="font-family: 'Cairo', sans-serif; direction: rtl; margin-bottom: 0.75rem; color: rgba(255,255,255,0.7);">
                الكيان: {domain.entity_name_ar}
            </div>
            <div style="margin-bottom: 0.5rem;">
                <span style="color: rgba(255,255,255,0.5);">Target:</span> {domain.churn_name}
            </div>
            <div style="font-family: 'Cairo', sans-serif; direction: rtl; color: rgba(255,255,255,0.7);">
                الهدف: {domain.churn_name_ar}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Team Section
    st.sidebar.markdown("""
    <div class="sidebar-section">
        <div class="sidebar-title">👥 DEPI TEAM</div>
        <div class="team-member">Ayman Ibrahim Aly</div>
        <div class="team-member">Hossam Elbadry Elneny</div>
        <div class="team-member">Mahmoud Farouk Ali</div>
        <div class="team-member">Mohamed Hassan Sayed</div>
        <div class="team-member">Omar Saeed Ali</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Footer
    st.sidebar.markdown("""
    <div style="position: absolute; bottom: 1rem; left: 1rem; right: 1rem; text-align: center;">
        <p style="font-size: 0.7rem; color: rgba(255,255,255,0.4); margin: 0;">
            DEPI 2026 | Digital Egypt Pioneers Initiative
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    return selected_domain_id


# ============================================================
# Main Application
# ============================================================

def main():
    """Main application entry point."""
    
    # Get initial domain
    domains = list_domains()
    default_domain_id = st.session_state.get('domain_id', 'telecom')
    domain = get_domain(default_domain_id)
    
    if not domain:
        domain = get_domain('telecom')
    
    # Get theme
    theme = DOMAIN_THEMES.get(domain.domain_id, DOMAIN_THEMES['telecom'])
    
    # Apply CSS
    st.markdown(get_corporate_css(theme), unsafe_allow_html=True)
    
    # Render sidebar and get selected domain
    selected_domain_id = render_sidebar(domain, theme)
    
    # Update domain if changed
    if selected_domain_id != domain.domain_id:
        st.session_state['domain_id'] = selected_domain_id
        st.rerun()
    
    # Load data
    df = load_domain_data(domain.domain_id)
    
    if df is None or df.empty:
        df = domain.get_sample_data(200)
    
    # Render components
    render_corporate_header(domain, theme)
    render_metric_cards(df, domain, theme)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        render_corporate_charts(df, domain, theme)
    
    with col2:
        render_risk_gauge(df, domain, theme)
    
    # Tabs section
    tab1, tab2, tab3 = st.tabs(["📊 Data Explorer / مستكشف البيانات", "💡 Recommendations / التوصيات", "📈 Trends / الاتجاهات"])
    
    with tab1:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">📋</div>
            <h3 class="section-title">Data Explorer / مستكشف البيانات</h3>
            <div class="section-line"></div>
        </div>
        """, unsafe_allow_html=True)
        
        churn_col = domain.churn_label
        
        col1, col2 = st.columns([1, 4])
        with col1:
            if churn_col in df.columns:
                filter_opt = st.selectbox(
                    "Filter",
                    ["All / الكل", domain.churn_name, "Retained / محتفظ"],
                    label_visibility="collapsed"
                )
                
                if filter_opt == domain.churn_name:
                    display_df = df[df[churn_col] == 1]
                elif filter_opt == "Retained / محتفظ":
                    display_df = df[df[churn_col] == 0]
                else:
                    display_df = df
            else:
                display_df = df
        
        st.dataframe(display_df.head(100), use_container_width=True, height=400)
    
    with tab2:
        render_recommendations(domain, theme)
    
    with tab3:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon">📈</div>
            <h3 class="section-title">Trend Analysis / تحليل الاتجاهات</h3>
            <div class="section-line"></div>
        </div>
        """, unsafe_allow_html=True)
        
        # Simulated trend data
        dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
        np.random.seed(42)
        trend_data = pd.DataFrame({
            'Date': dates,
            'Risk Rate': np.cumsum(np.random.randn(30) * 0.5) + 20
        })
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=trend_data['Date'],
            y=trend_data['Risk Rate'],
            mode='lines+markers',
            line=dict(color=theme['primary'], width=2),
            marker=dict(size=6, color=theme['secondary'], line=dict(width=1, color='#ffffff')),
            fill='tozeroy',
            fillcolor=f"rgba({int(theme['primary'][1:3], 16)}, {int(theme['primary'][3:5], 16)}, {int(theme['primary'][5:7], 16)}, 0.08)",
            hovertemplate="<b>%{x|%b %d}</b><br>Risk Rate: %{y:.1f}%<extra></extra>"
        ))
        
        fig.update_layout(
            paper_bgcolor='#ffffff',
            plot_bgcolor='#ffffff',
            font=dict(color='#1e293b', family='Source Sans Pro'),
            height=350,
            margin=dict(t=20, b=40, l=60, r=20),
            xaxis=dict(
                showgrid=False,
                showline=True,
                linecolor='#e2e8f0',
                tickfont=dict(color='#64748b')
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor='#f1f5f9',
                showline=True,
                linecolor='#e2e8f0',
                tickfont=dict(color='#64748b'),
                title=dict(text=f'{domain.churn_name} Rate (%)', font=dict(color='#64748b', size=12))
            ),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})


if __name__ == "__main__":
    main()
