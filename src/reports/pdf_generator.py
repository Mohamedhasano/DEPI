"""
PDF Report Generator for Churn Analysis
========================================
Generate professional PDF reports with charts and insights.

Requirements:
    pip install reportlab matplotlib
"""

import os
import io
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
import tempfile

import pandas as pd
import numpy as np

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        Image, PageBreak, HRFlowable
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class ChurnReportGenerator:
    """
    Generate PDF reports for churn analysis.
    
    Features:
        - Executive summary
        - Key metrics overview
        - Risk distribution charts
        - Feature importance analysis
        - Top at-risk customers table
        - Recommendations
    """
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory to save reports
        """
        if not REPORTLAB_AVAILABLE:
            raise ImportError("reportlab is required. Install with: pip install reportlab")
        
        if output_dir is None:
            self.output_dir = os.path.join(
                os.path.dirname(__file__), '..', '..', 'reports'
            )
        else:
            self.output_dir = output_dir
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Colors
        self.colors = {
            'primary': colors.HexColor('#14b8a6'),
            'secondary': colors.HexColor('#8b5cf6'),
            'success': colors.HexColor('#10b981'),
            'warning': colors.HexColor('#f59e0b'),
            'danger': colors.HexColor('#ef4444'),
            'text': colors.HexColor('#1e293b'),
            'muted': colors.HexColor('#64748b'),
            'light': colors.HexColor('#f1f5f9'),
            'dark': colors.HexColor('#0f172a')
        }
        
        # Styles
        self.styles = getSampleStyleSheet()
        self._add_custom_styles()
    
    def _add_custom_styles(self):
        """Add custom paragraph styles."""
        self.styles.add(ParagraphStyle(
            name='ReportTitle',
            parent=self.styles['Heading1'],
            fontSize=28,
            textColor=self.colors['primary'],
            spaceAfter=30,
            alignment=TA_CENTER
        ))
        
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=self.colors['text'],
            spaceBefore=20,
            spaceAfter=10,
            borderColor=self.colors['primary'],
            borderWidth=2,
            borderPadding=5
        ))
        
        self.styles.add(ParagraphStyle(
            name='SubHeader',
            parent=self.styles['Heading3'],
            fontSize=12,
            textColor=self.colors['secondary'],
            spaceBefore=15,
            spaceAfter=8
        ))
        
        self.styles.add(ParagraphStyle(
            name='ReportBody',
            parent=self.styles['Normal'],
            fontSize=10,
            textColor=self.colors['text'],
            spaceAfter=8,
            leading=14
        ))
        
        self.styles.add(ParagraphStyle(
            name='MetricValue',
            parent=self.styles['Normal'],
            fontSize=24,
            textColor=self.colors['primary'],
            alignment=TA_CENTER
        ))
        
        self.styles.add(ParagraphStyle(
            name='MetricLabel',
            parent=self.styles['Normal'],
            fontSize=10,
            textColor=self.colors['muted'],
            alignment=TA_CENTER
        ))
    
    def generate_report(
        self,
        predictions_df: pd.DataFrame,
        model_metrics: Dict[str, float],
        feature_importance: Dict[str, float],
        filename: Optional[str] = None
    ) -> str:
        """
        Generate a complete churn analysis PDF report.
        
        Args:
            predictions_df: DataFrame with customer predictions
            model_metrics: Dictionary of model performance metrics
            feature_importance: Dictionary of feature importance scores
            filename: Output filename (auto-generated if None)
            
        Returns:
            Path to generated PDF file
        """
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'churn_report_{timestamp}.pdf'
        
        filepath = os.path.join(self.output_dir, filename)
        
        # Create document
        doc = SimpleDocTemplate(
            filepath,
            pagesize=letter,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=0.75*inch,
            bottomMargin=0.75*inch
        )
        
        # Build story
        story = []
        
        # Title page
        story.extend(self._create_title_page())
        story.append(PageBreak())
        
        # Executive Summary
        story.extend(self._create_executive_summary(predictions_df, model_metrics))
        story.append(Spacer(1, 20))
        
        # Key Metrics
        story.extend(self._create_metrics_section(predictions_df, model_metrics))
        story.append(Spacer(1, 20))
        
        # Risk Distribution
        story.extend(self._create_risk_distribution(predictions_df))
        story.append(PageBreak())
        
        # Feature Importance
        story.extend(self._create_feature_importance_section(feature_importance))
        story.append(Spacer(1, 20))
        
        # Top At-Risk Customers
        story.extend(self._create_at_risk_customers_table(predictions_df))
        story.append(PageBreak())
        
        # Recommendations
        story.extend(self._create_recommendations(predictions_df))
        
        # Build PDF
        doc.build(story)
        
        print(f"Report generated: {filepath}")
        return filepath
    
    def _create_title_page(self) -> List:
        """Create title page elements."""
        elements = []
        
        elements.append(Spacer(1, 2*inch))
        
        elements.append(Paragraph(
            "Telecom Customer Churn",
            self.styles['ReportTitle']
        ))
        
        elements.append(Paragraph(
            "Analysis Report",
            ParagraphStyle(
                name='Subtitle',
                fontSize=20,
                textColor=self.colors['secondary'],
                alignment=TA_CENTER
            )
        ))
        
        elements.append(Spacer(1, inch))
        
        elements.append(HRFlowable(
            width="60%",
            thickness=2,
            color=self.colors['primary'],
            spaceBefore=10,
            spaceAfter=10,
            hAlign='CENTER'
        ))
        
        elements.append(Spacer(1, 0.5*inch))
        
        elements.append(Paragraph(
            f"Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')}",
            ParagraphStyle(
                name='DateStyle',
                fontSize=11,
                textColor=self.colors['muted'],
                alignment=TA_CENTER
            )
        ))
        
        elements.append(Spacer(1, 0.3*inch))
        
        elements.append(Paragraph(
            "DEPI Team - AI-Enhanced Data Pipeline",
            ParagraphStyle(
                name='TeamStyle',
                fontSize=10,
                textColor=self.colors['muted'],
                alignment=TA_CENTER
            )
        ))
        
        return elements
    
    def _create_executive_summary(self, df: pd.DataFrame, metrics: Dict) -> List:
        """Create executive summary section."""
        elements = []
        
        elements.append(Paragraph("Executive Summary", self.styles['SectionHeader']))
        
        total = len(df)
        
        if 'churn_probability' in df.columns:
            high_risk = len(df[df['churn_probability'] >= 0.7])
            avg_churn = df['churn_probability'].mean()
        elif 'churn' in df.columns:
            high_risk = df['churn'].sum()
            avg_churn = df['churn'].mean()
        else:
            high_risk = 0
            avg_churn = 0
        
        summary_text = f"""
        This report presents a comprehensive analysis of customer churn patterns 
        based on {total:,} customer records. Our AI-powered prediction model has 
        identified <b>{high_risk:,} high-risk customers</b> ({high_risk/total*100:.1f}% of total) 
        who are likely to churn in the near future.
        <br/><br/>
        The model achieved an accuracy of <b>{metrics.get('accuracy', 0):.1%}</b> with 
        a ROC-AUC score of <b>{metrics.get('roc_auc', 0):.1%}</b>, demonstrating strong 
        predictive capability for identifying at-risk customers.
        <br/><br/>
        Key findings indicate that the average churn probability across the customer base 
        is <b>{avg_churn:.1%}</b>. Immediate action is recommended for high-risk customers 
        to improve retention rates.
        """
        
        elements.append(Paragraph(summary_text, self.styles['ReportBody']))
        
        return elements
    
    def _create_metrics_section(self, df: pd.DataFrame, metrics: Dict) -> List:
        """Create key metrics section with table."""
        elements = []
        
        elements.append(Paragraph("Model Performance Metrics", self.styles['SectionHeader']))
        
        # Metrics table
        metrics_data = [
            ['Metric', 'Value', 'Status'],
            ['Accuracy', f"{metrics.get('accuracy', 0):.1%}", self._get_status_text(metrics.get('accuracy', 0), 0.8)],
            ['Precision', f"{metrics.get('precision', 0):.1%}", self._get_status_text(metrics.get('precision', 0), 0.7)],
            ['Recall', f"{metrics.get('recall', 0):.1%}", self._get_status_text(metrics.get('recall', 0), 0.7)],
            ['F1 Score', f"{metrics.get('f1', 0):.1%}", self._get_status_text(metrics.get('f1', 0), 0.7)],
            ['ROC-AUC', f"{metrics.get('roc_auc', 0):.1%}", self._get_status_text(metrics.get('roc_auc', 0), 0.8)]
        ]
        
        table = Table(metrics_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('TOPPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), self.colors['light']),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TOPPADDING', (0, 1), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [self.colors['light'], colors.white])
        ]))
        
        elements.append(table)
        
        return elements
    
    def _get_status_text(self, value: float, threshold: float) -> str:
        """Get status text based on threshold."""
        if value >= threshold:
            return "✓ Good"
        elif value >= threshold - 0.1:
            return "△ Fair"
        else:
            return "✗ Needs Improvement"
    
    def _create_risk_distribution(self, df: pd.DataFrame) -> List:
        """Create risk distribution section."""
        elements = []
        
        elements.append(Paragraph("Risk Distribution Analysis", self.styles['SectionHeader']))
        
        total = len(df)
        
        if 'churn_probability' in df.columns:
            high = len(df[df['churn_probability'] >= 0.7])
            medium = len(df[(df['churn_probability'] >= 0.4) & (df['churn_probability'] < 0.7)])
            low = len(df[df['churn_probability'] < 0.4])
        elif 'churn' in df.columns:
            high = df['churn'].sum()
            medium = 0
            low = total - high
        else:
            high = medium = low = total // 3
        
        risk_data = [
            ['Risk Level', 'Count', 'Percentage', 'Action Required'],
            ['🔴 High Risk', str(high), f'{high/total*100:.1f}%', 'Immediate outreach'],
            ['🟡 Medium Risk', str(medium), f'{medium/total*100:.1f}%', 'Proactive engagement'],
            ['🟢 Low Risk', str(low), f'{low/total*100:.1f}%', 'Standard monitoring']
        ]
        
        table = Table(risk_data, colWidths=[1.5*inch, 1*inch, 1.2*inch, 2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['secondary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [self.colors['light'], colors.white])
        ]))
        
        elements.append(table)
        
        # Add chart if matplotlib available
        if MATPLOTLIB_AVAILABLE:
            chart_path = self._create_pie_chart(high, medium, low)
            if chart_path:
                elements.append(Spacer(1, 15))
                elements.append(Image(chart_path, width=4*inch, height=3*inch))
        
        return elements
    
    def _create_pie_chart(self, high: int, medium: int, low: int) -> Optional[str]:
        """Create pie chart for risk distribution."""
        try:
            fig, ax = plt.subplots(figsize=(6, 4))
            
            sizes = [high, medium, low]
            labels = ['High Risk', 'Medium Risk', 'Low Risk']
            colors_list = ['#ef4444', '#f59e0b', '#10b981']
            explode = (0.05, 0, 0)
            
            ax.pie(sizes, explode=explode, labels=labels, colors=colors_list,
                   autopct='%1.1f%%', startangle=90, 
                   textprops={'fontsize': 10})
            ax.axis('equal')
            
            # Save to temp file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
            plt.savefig(temp_file.name, format='png', dpi=150, 
                       bbox_inches='tight', facecolor='white')
            plt.close()
            
            return temp_file.name
        except Exception:
            return None
    
    def _create_feature_importance_section(self, importance: Dict) -> List:
        """Create feature importance section."""
        elements = []
        
        elements.append(Paragraph("Feature Importance Analysis", self.styles['SectionHeader']))
        
        elements.append(Paragraph(
            "The following features have the highest impact on churn prediction:",
            self.styles['ReportBody']
        ))
        
        # Sort and get top 10
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
        table_data = [['Rank', 'Feature', 'Importance Score']]
        for i, (feature, score) in enumerate(sorted_features, 1):
            table_data.append([str(i), feature.replace('_', ' ').title(), f'{score:.4f}'])
        
        table = Table(table_data, colWidths=[0.7*inch, 3*inch, 1.5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (0, -1), 'CENTER'),
            ('ALIGN', (2, 0), (2, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [self.colors['light'], colors.white])
        ]))
        
        elements.append(table)
        
        return elements
    
    def _create_at_risk_customers_table(self, df: pd.DataFrame, top_n: int = 20) -> List:
        """Create table of top at-risk customers."""
        elements = []
        
        elements.append(Paragraph(f"Top {top_n} At-Risk Customers", self.styles['SectionHeader']))
        
        # Sort by churn probability
        if 'churn_probability' in df.columns:
            sorted_df = df.nlargest(top_n, 'churn_probability')
        elif 'churn' in df.columns:
            sorted_df = df[df['churn'] == 1].head(top_n)
        else:
            sorted_df = df.head(top_n)
        
        # Build table
        columns = ['customer_id', 'churn_probability', 'tenure', 'monthly_charges']
        available_cols = [c for c in columns if c in sorted_df.columns]
        
        if not available_cols:
            available_cols = sorted_df.columns[:4].tolist()
        
        table_data = [['Customer ID', 'Churn Prob', 'Tenure', 'Monthly $']]
        
        for _, row in sorted_df.iterrows():
            row_data = []
            for col in available_cols:
                val = row.get(col, 'N/A')
                if col == 'churn_probability':
                    row_data.append(f'{val:.1%}' if isinstance(val, (int, float)) else str(val))
                elif col == 'monthly_charges':
                    row_data.append(f'${val:.2f}' if isinstance(val, (int, float)) else str(val))
                else:
                    row_data.append(str(val))
            table_data.append(row_data)
        
        table = Table(table_data, colWidths=[1.8*inch, 1.2*inch, 1*inch, 1.2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), self.colors['danger']),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.Color(1, 0.95, 0.95), colors.white])
        ]))
        
        elements.append(table)
        
        return elements
    
    def _create_recommendations(self, df: pd.DataFrame) -> List:
        """Create recommendations section."""
        elements = []
        
        elements.append(Paragraph("Recommendations", self.styles['SectionHeader']))
        
        total = len(df)
        if 'churn_probability' in df.columns:
            high_risk = len(df[df['churn_probability'] >= 0.7])
        elif 'churn' in df.columns:
            high_risk = df['churn'].sum()
        else:
            high_risk = 0
        
        recommendations = [
            f"<b>1. Immediate Action:</b> Prioritize outreach to the {high_risk} high-risk customers "
            f"identified in this report. Consider personalized retention offers and dedicated support.",
            
            "<b>2. Proactive Engagement:</b> Implement automated engagement campaigns for medium-risk "
            "customers to prevent them from moving to high-risk status.",
            
            "<b>3. Contract Strategy:</b> Encourage month-to-month customers to switch to longer-term "
            "contracts with appropriate incentives, as contract type is a key churn predictor.",
            
            "<b>4. Service Quality:</b> Monitor and address service complaints promptly. Payment delays "
            "and support tickets are strong indicators of potential churn.",
            
            "<b>5. Customer Feedback:</b> Implement regular satisfaction surveys for low-engagement "
            "customers to identify issues before they escalate.",
            
            "<b>6. Model Monitoring:</b> Continue tracking model performance and retrain periodically "
            "to maintain prediction accuracy as customer behavior evolves."
        ]
        
        for rec in recommendations:
            elements.append(Paragraph(rec, self.styles['ReportBody']))
            elements.append(Spacer(1, 8))
        
        return elements


def main():
    """Demo report generation."""
    # Create sample data
    np.random.seed(42)
    n = 100
    
    df = pd.DataFrame({
        'customer_id': [f'CUST_{i:04d}' for i in range(n)],
        'churn_probability': np.random.beta(2, 5, n),
        'tenure': np.random.randint(1, 72, n),
        'monthly_charges': np.random.uniform(20, 100, n),
        'churn': np.random.randint(0, 2, n)
    })
    
    metrics = {
        'accuracy': 0.92,
        'precision': 0.88,
        'recall': 0.85,
        'f1': 0.86,
        'roc_auc': 0.95
    }
    
    importance = {
        'avg_payment_delay_days': 0.45,
        'tenure': 0.18,
        'monthly_charges': 0.12,
        'complaints_count': 0.08,
        'data_usage_gb': 0.06,
        'satisfaction_score': 0.05,
        'support_tickets': 0.03,
        'last_interaction_days': 0.02,
        'service_count': 0.01
    }
    
    generator = ChurnReportGenerator()
    filepath = generator.generate_report(df, metrics, importance)
    print(f"Report saved to: {filepath}")


if __name__ == "__main__":
    main()
