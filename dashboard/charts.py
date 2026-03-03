"""
Advanced Charts Module
======================
Corporate professional visualizations for the churn prediction dashboard.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# =============================================================================
# Corporate Professional Theme Configuration
# =============================================================================

COLORS = {
    'primary': '#1e3a5f',
    'secondary': '#2d5a87',
    'accent': '#c9a227',
    'success': '#0d7377',
    'warning': '#e4a11b',
    'danger': '#b91c1c',
    'text': '#1e293b',
    'text_secondary': '#64748b',
    'muted': '#94a3b8',
    'bg': '#ffffff',
    'bg_light': '#f8fafc',
    'border': '#e2e8f0'
}

THEME = {
    'paper_bgcolor': COLORS['bg'],
    'plot_bgcolor': COLORS['bg'],
    'font': {'family': 'Source Sans Pro, sans-serif', 'color': COLORS['text']},
    'colorway': [COLORS['primary'], COLORS['secondary'], COLORS['accent'], 
                 COLORS['success'], COLORS['warning'], COLORS['danger']]
}


def apply_theme(fig):
    """Apply corporate professional theme to figure."""
    fig.update_layout(
        paper_bgcolor=THEME['paper_bgcolor'],
        plot_bgcolor=THEME['plot_bgcolor'],
        font=THEME['font'],
        xaxis=dict(
            gridcolor=COLORS['border'], 
            linecolor=COLORS['border'],
            tickfont=dict(color=COLORS['text_secondary'], size=11)
        ),
        yaxis=dict(
            gridcolor=COLORS['border'], 
            linecolor=COLORS['border'],
            tickfont=dict(color=COLORS['text_secondary'], size=11)
        ),
        margin=dict(t=50, b=50, l=50, r=50),
        legend=dict(
            bgcolor=COLORS['bg'], 
            bordercolor=COLORS['border'],
            font=dict(color=COLORS['text_secondary'], size=11)
        )
    )
    return fig


# =============================================================================
# Customer Lifetime Value Scatter Plot
# =============================================================================

def create_lifetime_value_scatter(df: pd.DataFrame) -> go.Figure:
    """
    Create scatter plot of Customer Lifetime Value (Tenure vs Total Charges).
    
    Args:
        df: DataFrame with tenure, total_charges, and churn columns
    """
    if 'tenure' not in df.columns or 'total_charges' not in df.columns:
        return None
    
    # Create color based on churn
    if 'churn' in df.columns:
        color_col = df['churn'].map({0: 'Retained', 1: 'Churned'})
        color_map = {'Retained': COLORS['success'], 'Churned': COLORS['danger']}
    else:
        color_col = 'Customer'
        color_map = {'Customer': COLORS['primary']}
    
    fig = go.Figure()
    
    for status, color in color_map.items():
        mask = color_col == status
        fig.add_trace(go.Scatter(
            x=df.loc[mask, 'tenure'],
            y=df.loc[mask, 'total_charges'],
            mode='markers',
            name=status,
            marker=dict(
                size=8,
                color=color,
                opacity=0.75,
                line=dict(width=1, color=COLORS['bg'])
            ),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Tenure: %{x} months<br>"
                "Total Charges: $%{y:,.2f}<br>"
                "<extra></extra>"
            ),
            text=df.loc[mask, 'customer_id'] if 'customer_id' in df.columns else None
        ))
    
    fig.update_layout(
        title=dict(text='Customer Lifetime Value Analysis', font=dict(size=16, color=COLORS['text'])),
        xaxis_title='Tenure (months)',
        yaxis_title='Total Charges ($)',
        hovermode='closest'
    )
    
    return apply_theme(fig)


# =============================================================================
# Churn Heatmap by Contract & Service
# =============================================================================

def create_churn_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Create heatmap showing churn rates by Contract Type and Internet Service.
    """
    if 'contract_type' not in df.columns or 'churn' not in df.columns:
        # Try alternative column names
        if 'is_month_to_month' in df.columns:
            df = df.copy()
            df['contract_type'] = df['is_month_to_month'].map({
                1: 'Month-to-month', 
                0: 'Long-term'
            })
    
    if 'internet_service' not in df.columns:
        # Create synthetic data for demo
        if 'data_usage_gb' in df.columns:
            df = df.copy()
            df['internet_service'] = pd.cut(
                df['data_usage_gb'],
                bins=[0, 20, 50, 100],
                labels=['Low', 'Medium', 'High']
            )
    
    if 'contract_type' not in df.columns or 'churn' not in df.columns:
        return None
    
    # Calculate churn rates
    pivot = df.groupby(['contract_type', 'internet_service'])['churn'].mean().unstack()
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale=[
            [0, '#ecfdf5'],
            [0.3, COLORS['success']],
            [0.6, COLORS['warning']],
            [1, COLORS['danger']]
        ],
        text=[[f'{v:.1%}' for v in row] for row in pivot.values],
        texttemplate='%{text}',
        textfont=dict(size=13, family='IBM Plex Mono', color=COLORS['text']),
        hovertemplate=(
            "Contract: %{y}<br>"
            "Service: %{x}<br>"
            "Churn Rate: %{z:.1%}<br>"
            "<extra></extra>"
        )
    ))
    
    fig.update_layout(
        title=dict(text='Churn Rate by Contract & Service Type', font=dict(size=16, color=COLORS['text'])),
        xaxis_title='Internet Service',
        yaxis_title='Contract Type'
    )
    
    return apply_theme(fig)


# =============================================================================
# Feature Radar Chart
# =============================================================================

def create_feature_radar(df: pd.DataFrame, feature_importance: dict = None) -> go.Figure:
    """
    Create radar chart comparing top features for churned vs retained customers.
    """
    if 'churn' not in df.columns:
        return None
    
    # Select numeric columns for comparison
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = ['churn', 'customer_id']
    feature_cols = [c for c in numeric_cols if c not in exclude][:6]
    
    if len(feature_cols) < 3:
        return None
    
    # Normalize features to 0-1 scale
    retained = df[df['churn'] == 0][feature_cols].mean()
    churned = df[df['churn'] == 1][feature_cols].mean()
    
    # Normalize
    max_vals = df[feature_cols].max()
    min_vals = df[feature_cols].min()
    range_vals = max_vals - min_vals
    range_vals = range_vals.replace(0, 1)  # Avoid division by zero
    
    retained_norm = (retained - min_vals) / range_vals
    churned_norm = (churned - min_vals) / range_vals
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=retained_norm.values.tolist() + [retained_norm.values[0]],
        theta=feature_cols + [feature_cols[0]],
        fill='toself',
        fillcolor='rgba(13, 115, 119, 0.15)',
        line=dict(color=COLORS['success'], width=2),
        name='Retained'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=churned_norm.values.tolist() + [churned_norm.values[0]],
        theta=feature_cols + [feature_cols[0]],
        fill='toself',
        fillcolor='rgba(185, 28, 28, 0.15)',
        line=dict(color=COLORS['danger'], width=2),
        name='Churned'
    ))
    
    fig.update_layout(
        title=dict(text='Feature Comparison: Churned vs Retained', font=dict(size=16, color=COLORS['text'])),
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                gridcolor=COLORS['border'],
                tickfont=dict(color=COLORS['text_secondary'], size=10)
            ),
            angularaxis=dict(
                gridcolor=COLORS['border'],
                tickfont=dict(color=COLORS['text_secondary'], size=10)
            ),
            bgcolor=COLORS['bg_light']
        ),
        showlegend=True
    )
    
    return apply_theme(fig)


# =============================================================================
# Monthly Trend Line
# =============================================================================

def create_monthly_trend(df: pd.DataFrame = None, days: int = 30) -> go.Figure:
    """
    Create simulated monthly prediction trend chart.
    """
    # Generate sample trend data
    dates = pd.date_range(end=pd.Timestamp.now(), periods=days, freq='D')
    
    # Simulated metrics
    np.random.seed(42)
    predictions = np.random.randint(80, 150, days) + np.sin(np.linspace(0, 4*np.pi, days)) * 20
    high_risk = predictions * np.random.uniform(0.15, 0.25, days)
    churn_rate = 0.25 + np.random.uniform(-0.05, 0.05, days) + np.sin(np.linspace(0, 2*np.pi, days)) * 0.05
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=('Daily Predictions', 'Churn Rate Trend')
    )
    
    # Predictions area chart
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=predictions,
            mode='lines',
            name='Total Predictions',
            line=dict(color=COLORS['primary'], width=2),
            fill='tozeroy',
            fillcolor='rgba(30, 58, 95, 0.1)'
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=high_risk,
            mode='lines',
            name='High Risk',
            line=dict(color=COLORS['danger'], width=2),
            fill='tozeroy',
            fillcolor='rgba(185, 28, 28, 0.1)'
        ),
        row=1, col=1
    )
    
    # Churn rate line
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=churn_rate,
            mode='lines+markers',
            name='Churn Rate',
            line=dict(color=COLORS['accent'], width=2),
            marker=dict(size=5, color=COLORS['accent'], line=dict(width=1, color=COLORS['bg']))
        ),
        row=2, col=1
    )
    
    # Add threshold line
    fig.add_hline(
        y=0.3, line_dash='dash', line_color=COLORS['warning'],
        annotation_text='Target: 30%', row=2, col=1
    )
    
    fig.update_layout(
        title=dict(text='Prediction Trends (Last 30 Days)', font=dict(size=16, color=COLORS['text'])),
        height=500,
        showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, font=dict(color=COLORS['text_secondary']))
    )
    
    fig.update_yaxes(title_text='Count', row=1, col=1, title_font=dict(color=COLORS['text_secondary']))
    fig.update_yaxes(title_text='Rate', tickformat='.0%', row=2, col=1, title_font=dict(color=COLORS['text_secondary']))
    
    return apply_theme(fig)


# =============================================================================
# Cohort Analysis
# =============================================================================

def create_cohort_analysis(df: pd.DataFrame) -> go.Figure:
    """
    Create cohort analysis chart showing churn by tenure groups.
    """
    if 'tenure' not in df.columns or 'churn' not in df.columns:
        return None
    
    # Create tenure cohorts
    df = df.copy()
    df['cohort'] = pd.cut(
        df['tenure'],
        bins=[0, 6, 12, 24, 48, 72, float('inf')],
        labels=['0-6 mo', '7-12 mo', '13-24 mo', '25-48 mo', '49-72 mo', '72+ mo']
    )
    
    # Calculate metrics per cohort
    cohort_stats = df.groupby('cohort').agg({
        'churn': ['mean', 'count'],
        'total_charges': 'mean' if 'total_charges' in df.columns else 'count'
    }).round(3)
    
    cohort_stats.columns = ['churn_rate', 'customer_count', 'avg_revenue']
    cohort_stats = cohort_stats.reset_index()
    
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'bar'}, {'type': 'bar'}]],
        subplot_titles=('Churn Rate by Tenure', 'Customer Count by Tenure')
    )
    
    # Churn rate bars
    fig.add_trace(
        go.Bar(
            x=cohort_stats['cohort'],
            y=cohort_stats['churn_rate'],
            marker=dict(
                color=cohort_stats['churn_rate'],
                colorscale=[[0, '#ecfdf5'], [0.3, COLORS['success']], [0.6, COLORS['warning']], [1, COLORS['danger']]],
                showscale=False,
                line=dict(width=1, color=COLORS['bg'])
            ),
            text=[f'{v:.1%}' for v in cohort_stats['churn_rate']],
            textposition='outside',
            textfont=dict(family='IBM Plex Mono', size=11, color=COLORS['text']),
            name='Churn Rate'
        ),
        row=1, col=1
    )
    
    # Customer count bars
    fig.add_trace(
        go.Bar(
            x=cohort_stats['cohort'],
            y=cohort_stats['customer_count'],
            marker=dict(color=COLORS['secondary'], line=dict(width=1, color=COLORS['bg'])),
            text=cohort_stats['customer_count'],
            textposition='outside',
            textfont=dict(family='IBM Plex Mono', size=11, color=COLORS['text']),
            name='Customers'
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title=dict(text='Cohort Analysis by Customer Tenure', font=dict(size=16, color=COLORS['text'])),
        showlegend=False,
        height=400
    )
    
    fig.update_yaxes(tickformat='.0%', row=1, col=1)
    
    return apply_theme(fig)


# =============================================================================
# Feature Importance Bar Chart
# =============================================================================

def create_feature_importance_chart(importance_dict: dict, top_n: int = 10) -> go.Figure:
    """
    Create horizontal bar chart for feature importance.
    """
    if not importance_dict:
        return None
    
    # Sort and get top N
    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features = [f[0] for f in sorted_features]
    importances = [f[1] for f in sorted_features]
    
    # Create gradient colors using primary color
    colors = [f'rgba(30, 58, 95, {0.4 + 0.6 * (i / len(features))})' 
              for i in range(len(features), 0, -1)]
    
    fig = go.Figure(go.Bar(
        x=importances,
        y=features,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color=COLORS['primary'], width=1)
        ),
        text=[f'{v:.3f}' for v in importances],
        textposition='outside',
        textfont=dict(family='IBM Plex Mono', size=10, color=COLORS['text'])
    ))
    
    fig.update_layout(
        title=dict(text=f'Top {top_n} Feature Importance', font=dict(size=16, color=COLORS['text'])),
        xaxis_title='Importance Score',
        yaxis=dict(autorange='reversed'),
        height=400
    )
    
    return apply_theme(fig)


# =============================================================================
# Risk Score Gauge
# =============================================================================

def create_risk_gauge(probability: float, customer_id: str = '') -> go.Figure:
    """
    Create a gauge chart for churn risk score.
    """
    color = COLORS['danger'] if probability >= 0.7 else (
        COLORS['warning'] if probability >= 0.4 else COLORS['success']
    )
    
    fig = go.Figure(go.Indicator(
        mode='gauge+number+delta',
        value=probability * 100,
        number={'suffix': '%', 'font': {'size': 36, 'family': 'IBM Plex Mono', 'color': color}},
        delta={'reference': 50, 'increasing': {'color': COLORS['danger']}, 'decreasing': {'color': COLORS['success']}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': COLORS['muted'],
                     'tickfont': {'color': COLORS['text_secondary'], 'size': 10}},
            'bar': {'color': color, 'thickness': 0.7},
            'bgcolor': COLORS['bg_light'],
            'borderwidth': 1,
            'bordercolor': COLORS['border'],
            'steps': [
                {'range': [0, 40], 'color': '#ecfdf5'},
                {'range': [40, 70], 'color': '#fefce8'},
                {'range': [70, 100], 'color': '#fef2f2'}
            ],
            'threshold': {
                'line': {'color': COLORS['text'], 'width': 3},
                'thickness': 0.75,
                'value': probability * 100
            }
        },
        title={'text': f'Churn Risk{f" - {customer_id}" if customer_id else ""}', 
               'font': {'size': 14, 'color': COLORS['text']}}
    ))
    
    fig.update_layout(
        height=280,
        margin=dict(t=80, b=30, l=30, r=30)
    )
    
    return apply_theme(fig)


# =============================================================================
# Sankey Diagram for Customer Journey
# =============================================================================

def create_customer_journey_sankey(df: pd.DataFrame) -> go.Figure:
    """
    Create Sankey diagram showing customer journey to churn/retention.
    """
    if 'churn' not in df.columns:
        return None
    
    # Define journey stages
    labels = [
        'All Customers',
        'Month-to-Month', 'Long-term Contract',
        'High Usage', 'Low Usage',
        'Churned', 'Retained'
    ]
    
    # Calculate flows (simplified)
    total = len(df)
    mtm = len(df[df.get('is_month_to_month', 0) == 1]) if 'is_month_to_month' in df.columns else total // 2
    long_term = total - mtm
    
    high_usage = len(df[df.get('usage_frequency', 50) > 50]) if 'usage_frequency' in df.columns else total // 2
    low_usage = total - high_usage
    
    churned = df['churn'].sum()
    retained = total - churned
    
    fig = go.Figure(go.Sankey(
        node=dict(
            pad=20,
            thickness=20,
            line=dict(color=COLORS['border'], width=1),
            label=labels,
            color=[COLORS['primary'], COLORS['accent'], COLORS['secondary'],
                   COLORS['success'], COLORS['warning'], COLORS['danger'], COLORS['success']]
        ),
        link=dict(
            source=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
            target=[1, 2, 3, 4, 3, 4, 5, 6, 5, 6],
            value=[mtm, long_term, mtm//2, mtm//2, long_term//2, long_term//2,
                   churned//2, retained//2, churned//2, retained//2],
            color=['rgba(201, 162, 39, 0.3)', 'rgba(45, 90, 135, 0.3)',
                   'rgba(13, 115, 119, 0.3)', 'rgba(228, 161, 27, 0.3)',
                   'rgba(13, 115, 119, 0.3)', 'rgba(228, 161, 27, 0.3)',
                   'rgba(185, 28, 28, 0.3)', 'rgba(13, 115, 119, 0.3)',
                   'rgba(185, 28, 28, 0.3)', 'rgba(13, 115, 119, 0.3)']
        )
    ))
    
    fig.update_layout(
        title=dict(text='Customer Journey Analysis', font=dict(size=16, color=COLORS['text'])),
        height=500
    )
    
    return apply_theme(fig)
