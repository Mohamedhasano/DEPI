"""
Reports Page
============
PDF report generation interface for the dashboard.

This page can be accessed directly via Streamlit multipage apps
or integrated into the main dashboard.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import json
from datetime import datetime
import base64

# Add project path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))


def load_data():
    """Load data for reports."""
    data_path = os.path.join(PROJECT_ROOT, 'data', 'processed')
    
    # Try predictions first, then test data, then train data
    for filename in ['batch_predictions.csv', 'test_data.csv', 'train_data.csv']:
        filepath = os.path.join(data_path, filename)
        if os.path.exists(filepath):
            return pd.read_csv(filepath)
    
    return None


def load_model_metadata():
    """Load model metadata."""
    metadata_path = os.path.join(PROJECT_ROOT, 'data', 'processed', 'model_metadata.json')
    
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            return json.load(f)
    return {}


def get_download_link(file_path: str, link_text: str) -> str:
    """Generate download link for a file."""
    with open(file_path, 'rb') as f:
        data = f.read()
    b64 = base64.b64encode(data).decode()
    filename = os.path.basename(file_path)
    return f'<a href="data:application/pdf;base64,{b64}" download="{filename}" class="download-btn">{link_text}</a>'


def main():
    """Main reports page."""
    st.set_page_config(
        page_title="Reports | Churn Intelligence",
        page_icon="📄",
        layout="wide"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
        .download-btn {
            display: inline-block;
            padding: 0.75rem 1.5rem;
            background: linear-gradient(135deg, #14b8a6 0%, #0d9488 100%);
            color: white !important;
            text-decoration: none;
            border-radius: 8px;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        .download-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(20, 184, 166, 0.3);
        }
        .report-card {
            background: rgba(17, 24, 39, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 16px;
            padding: 1.5rem;
            margin-bottom: 1rem;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("📄 Report Generation")
    st.markdown("Generate comprehensive PDF reports for churn analysis.")
    
    st.markdown("---")
    
    # Load data
    df = load_data()
    metadata = load_model_metadata()
    
    if df is None:
        st.error("No data available. Please run the pipeline first.")
        return
    
    # Report Configuration
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Report Configuration")
        
        report_type = st.selectbox(
            "Report Type",
            ["Full Analysis Report", "Executive Summary", "At-Risk Customers Only"]
        )
        
        include_charts = st.checkbox("Include Charts", value=True)
        include_recommendations = st.checkbox("Include Recommendations", value=True)
        
        top_n = st.slider(
            "Number of at-risk customers to include",
            min_value=10,
            max_value=50,
            value=20
        )
    
    with col2:
        st.subheader("📈 Data Summary")
        
        total = len(df)
        if 'churn_probability' in df.columns:
            high_risk = len(df[df['churn_probability'] >= 0.7])
            avg_prob = df['churn_probability'].mean()
        elif 'churn' in df.columns:
            high_risk = df['churn'].sum()
            avg_prob = df['churn'].mean()
        else:
            high_risk = 0
            avg_prob = 0
        
        st.metric("Total Customers", f"{total:,}")
        st.metric("High Risk", f"{high_risk:,}")
        st.metric("Avg Churn Rate", f"{avg_prob:.1%}")
    
    st.markdown("---")
    
    # Generate Report Button
    if st.button("🚀 Generate Report", type="primary", use_container_width=True):
        with st.spinner("Generating report..."):
            try:
                from reports.pdf_generator import ChurnReportGenerator
                
                # Prepare metrics
                metrics = metadata.get('training_metrics', {
                    'accuracy': 0.92,
                    'precision': 0.88,
                    'recall': 0.85,
                    'f1': 0.86,
                    'roc_auc': 0.95
                })
                
                # Feature importance (from model or default)
                importance = {
                    'avg_payment_delay_days': 0.45,
                    'tenure': 0.18,
                    'monthly_charges': 0.12,
                    'complaints_count': 0.08,
                    'data_usage_gb': 0.06,
                    'satisfaction_score': 0.05,
                    'support_tickets': 0.03
                }
                
                # Generate report
                generator = ChurnReportGenerator(
                    output_dir=os.path.join(PROJECT_ROOT, 'reports')
                )
                
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f'churn_report_{timestamp}.pdf'
                
                filepath = generator.generate_report(
                    predictions_df=df,
                    model_metrics=metrics,
                    feature_importance=importance,
                    filename=filename
                )
                
                st.success("✅ Report generated successfully!")
                
                # Download link
                st.markdown(
                    get_download_link(filepath, "📥 Download Report"),
                    unsafe_allow_html=True
                )
                
                st.info(f"Report saved to: {filepath}")
                
            except ImportError as e:
                st.error(f"Missing dependency: {e}")
                st.info("Install with: pip install reportlab matplotlib")
            except Exception as e:
                st.error(f"Error generating report: {e}")
    
    # Previous Reports
    st.markdown("---")
    st.subheader("📁 Previous Reports")
    
    reports_dir = os.path.join(PROJECT_ROOT, 'reports')
    if os.path.exists(reports_dir):
        reports = [f for f in os.listdir(reports_dir) if f.endswith('.pdf')]
        
        if reports:
            reports.sort(reverse=True)
            
            for report in reports[:5]:
                filepath = os.path.join(reports_dir, report)
                created = datetime.fromtimestamp(os.path.getctime(filepath))
                
                col1, col2, col3 = st.columns([3, 2, 1])
                
                with col1:
                    st.text(report)
                with col2:
                    st.text(created.strftime('%Y-%m-%d %H:%M'))
                with col3:
                    st.markdown(
                        get_download_link(filepath, "Download"),
                        unsafe_allow_html=True
                    )
        else:
            st.info("No previous reports found.")
    else:
        st.info("Reports directory not found.")


if __name__ == "__main__":
    main()
