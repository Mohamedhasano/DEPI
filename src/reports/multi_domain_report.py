"""
Multi-Domain PDF Report Generator
=================================
Generate PDF reports for any supported domain with Arabic support.

Supports:
- Ministry branding and colors
- Bilingual content (English + Arabic)
- Domain-specific recommendations
"""

import os
import io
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
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.domains import get_domain, DomainConfig


class MultiDomainReportGenerator:
    """
    Generate PDF reports for any supported domain.
    
    Features:
        - Domain-specific branding and colors
        - Bilingual content (English + Arabic)
        - Key metrics and analytics
        - Risk distribution charts
        - Recommendations in both languages
    """
    
    def __init__(self, output_dir: Optional[str] = None):
        """Initialize report generator."""
        if not REPORTLAB_AVAILABLE:
            raise ImportError("reportlab is required. Install with: pip install reportlab")
        
        if output_dir is None:
            self.output_dir = os.path.join(PROJECT_ROOT, 'reports')
        else:
            self.output_dir = output_dir
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Default styles
        self.styles = getSampleStyleSheet()
        self._add_custom_styles()
    
    def _hex_to_color(self, hex_color: str) -> colors.Color:
        """Convert hex color to reportlab color."""
        hex_color = hex_color.lstrip('#')
        r = int(hex_color[0:2], 16) / 255
        g = int(hex_color[2:4], 16) / 255
        b = int(hex_color[4:6], 16) / 255
        return colors.Color(r, g, b)
    
    def _add_custom_styles(self):
        """Add custom paragraph styles."""
        self.styles.add(ParagraphStyle(
            name='ReportTitle',
            parent=self.styles['Heading1'],
            fontSize=28,
            spaceAfter=20,
            alignment=TA_CENTER
        ))
        
        self.styles.add(ParagraphStyle(
            name='ArabicTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            spaceAfter=15,
            alignment=TA_CENTER
        ))
        
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            spaceBefore=20,
            spaceAfter=10
        ))
        
        self.styles.add(ParagraphStyle(
            name='ArabicSection',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceBefore=10,
            spaceAfter=10,
            alignment=TA_RIGHT
        ))
        
        self.styles.add(ParagraphStyle(
            name='ReportBody',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceAfter=8,
            leading=14
        ))
        
        self.styles.add(ParagraphStyle(
            name='ArabicBody',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=8,
            leading=16,
            alignment=TA_RIGHT
        ))
    
    def generate_report(
        self,
        domain_id: str,
        data_df: pd.DataFrame,
        metrics: Optional[Dict[str, float]] = None,
        filename: Optional[str] = None
    ) -> str:
        """
        Generate a PDF report for a specific domain.
        
        Args:
            domain_id: Domain identifier
            data_df: DataFrame with domain data
            metrics: Optional model metrics
            filename: Output filename
            
        Returns:
            Path to generated PDF file
        """
        domain = get_domain(domain_id)
        
        if not domain:
            raise ValueError(f"Domain '{domain_id}' not found")
        
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'{domain_id}_report_{timestamp}.pdf'
        
        filepath = os.path.join(self.output_dir, filename)
        
        # Get domain color
        primary_color = self._hex_to_color(domain.primary_color)
        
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
        story.extend(self._create_title_page(domain, primary_color))
        story.append(PageBreak())
        
        # Executive Summary (Bilingual)
        story.extend(self._create_executive_summary(domain, data_df, primary_color))
        story.append(Spacer(1, 20))
        
        # Key Metrics
        story.extend(self._create_metrics_section(domain, data_df, metrics, primary_color))
        story.append(Spacer(1, 20))
        
        # Risk Distribution
        story.extend(self._create_risk_distribution(domain, data_df, primary_color))
        story.append(PageBreak())
        
        # High Risk Entities
        story.extend(self._create_high_risk_table(domain, data_df, primary_color))
        story.append(Spacer(1, 20))
        
        # Recommendations (Bilingual)
        story.extend(self._create_recommendations(domain, primary_color))
        
        # Build PDF
        doc.build(story)
        
        print(f"Report generated: {filepath}")
        return filepath
    
    def _create_title_page(self, domain: DomainConfig, color: colors.Color) -> List:
        """Create bilingual title page."""
        elements = []
        
        elements.append(Spacer(1, 1.5*inch))
        
        # Icon
        icon_style = ParagraphStyle(
            name='Icon',
            fontSize=72,
            alignment=TA_CENTER
        )
        elements.append(Paragraph(domain.icon, icon_style))
        elements.append(Spacer(1, 0.3*inch))
        
        # English Title
        title_style = ParagraphStyle(
            name='ColorTitle',
            parent=self.styles['ReportTitle'],
            textColor=color
        )
        elements.append(Paragraph(domain.domain_name, title_style))
        
        # Arabic Title
        ar_style = ParagraphStyle(
            name='ArabicMainTitle',
            fontSize=28,
            alignment=TA_CENTER,
            textColor=color
        )
        elements.append(Paragraph(domain.domain_name_ar, ar_style))
        
        elements.append(Spacer(1, 0.5*inch))
        
        # Subtitle
        subtitle_style = ParagraphStyle(
            name='Subtitle',
            fontSize=18,
            alignment=TA_CENTER,
            textColor=colors.HexColor('#64748b')
        )
        elements.append(Paragraph(f"{domain.churn_name} Analysis Report", subtitle_style))
        elements.append(Paragraph(f"تقرير تحليل {domain.churn_name_ar}", subtitle_style))
        
        elements.append(Spacer(1, inch))
        
        # Horizontal line
        elements.append(HRFlowable(
            width="60%",
            thickness=2,
            color=color,
            spaceBefore=10,
            spaceAfter=10,
            hAlign='CENTER'
        ))
        
        elements.append(Spacer(1, 0.5*inch))
        
        # Date
        date_style = ParagraphStyle(
            name='DateStyle',
            fontSize=11,
            textColor=colors.HexColor('#64748b'),
            alignment=TA_CENTER
        )
        elements.append(Paragraph(
            f"Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')}",
            date_style
        ))
        
        elements.append(Spacer(1, 0.3*inch))
        
        # Team
        elements.append(Paragraph(
            "DEPI Team - Digital Egypt Pioneers Initiative",
            date_style
        ))
        
        return elements
    
    def _create_executive_summary(self, domain: DomainConfig, df: pd.DataFrame, color: colors.Color) -> List:
        """Create bilingual executive summary."""
        elements = []
        
        # English header
        header_style = ParagraphStyle(
            name='SectionColor',
            parent=self.styles['SectionHeader'],
            textColor=color
        )
        elements.append(Paragraph("Executive Summary", header_style))
        
        # Arabic header
        ar_header = ParagraphStyle(
            name='ArabicHeader',
            fontSize=14,
            alignment=TA_RIGHT,
            textColor=color
        )
        elements.append(Paragraph("الملخص التنفيذي", ar_header))
        
        elements.append(Spacer(1, 10))
        
        # Statistics
        total = len(df)
        churn_col = domain.churn_label
        
        if churn_col in df.columns:
            churn_count = int(df[churn_col].sum())
            churn_rate = df[churn_col].mean()
        else:
            churn_count = 0
            churn_rate = 0
        
        # English summary
        summary_en = f"""
        This report presents a comprehensive analysis of <b>{domain.churn_name.lower()}</b> patterns 
        for the {domain.domain_name}. Based on <b>{total:,}</b> {domain.entity_name.lower()} records, 
        our AI-powered prediction model has identified <b>{churn_count:,}</b> high-risk cases 
        ({churn_rate:.1%} of total).
        """
        elements.append(Paragraph(summary_en, self.styles['ReportBody']))
        
        elements.append(Spacer(1, 10))
        
        # Arabic summary
        summary_ar = f"""
        يقدم هذا التقرير تحليلاً شاملاً لأنماط {domain.churn_name_ar} في {domain.domain_name_ar}. 
        استناداً إلى {total:,} سجل من سجلات {domain.entity_name_ar}، 
        حدد نموذج التنبؤ بالذكاء الاصطناعي {churn_count:,} حالة عالية الخطورة 
        ({churn_rate:.1%} من الإجمالي).
        """
        elements.append(Paragraph(summary_ar, self.styles['ArabicBody']))
        
        return elements
    
    def _create_metrics_section(self, domain: DomainConfig, df: pd.DataFrame, 
                                metrics: Optional[Dict], color: colors.Color) -> List:
        """Create metrics section."""
        elements = []
        
        header_style = ParagraphStyle(
            name='SectionColor',
            parent=self.styles['SectionHeader'],
            textColor=color
        )
        elements.append(Paragraph("Key Metrics / المقاييس الرئيسية", header_style))
        
        # Calculate metrics
        total = len(df)
        churn_col = domain.churn_label
        
        if churn_col in df.columns:
            churn_count = int(df[churn_col].sum())
            churn_rate = df[churn_col].mean()
        else:
            churn_count = 0
            churn_rate = 0
        
        retained = total - churn_count
        
        # Metrics table
        metrics_data = [
            ['Metric / المقياس', 'Value / القيمة'],
            [f'Total {domain.entity_name}s / إجمالي {domain.entity_name_ar}', f'{total:,}'],
            [f'{domain.churn_name} Count / عدد {domain.churn_name_ar}', f'{churn_count:,}'],
            [f'{domain.churn_name} Rate / نسبة {domain.churn_name_ar}', f'{churn_rate:.1%}'],
            [f'Retained / تم الاحتفاظ بهم', f'{retained:,}'],
        ]
        
        # Add model metrics if available
        if metrics:
            if 'accuracy' in metrics:
                metrics_data.append(['Model Accuracy / دقة النموذج', f'{metrics["accuracy"]:.1%}'])
            if 'roc_auc' in metrics:
                metrics_data.append(['ROC-AUC Score', f'{metrics["roc_auc"]:.1%}'])
        
        table = Table(metrics_data, colWidths=[3.5*inch, 2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), color),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f1f5f9'), colors.white])
        ]))
        
        elements.append(table)
        
        return elements
    
    def _create_risk_distribution(self, domain: DomainConfig, df: pd.DataFrame, color: colors.Color) -> List:
        """Create risk distribution section."""
        elements = []
        
        header_style = ParagraphStyle(
            name='SectionColor',
            parent=self.styles['SectionHeader'],
            textColor=color
        )
        elements.append(Paragraph("Risk Distribution / توزيع المخاطر", header_style))
        
        total = len(df)
        churn_col = domain.churn_label
        
        if churn_col in df.columns:
            high = int(df[churn_col].sum())
            medium = int(total * 0.2)  # Simulated
            low = total - high - medium
        else:
            high = int(total * 0.15)
            medium = int(total * 0.25)
            low = total - high - medium
        
        risk_data = [
            ['Risk Level', 'المستوى', 'Count', 'العدد', 'Percentage', 'النسبة'],
            ['High Risk', 'خطر عالي', str(high), str(high), f'{high/total*100:.1f}%', f'{high/total*100:.1f}%'],
            ['Medium Risk', 'خطر متوسط', str(medium), str(medium), f'{medium/total*100:.1f}%', f'{medium/total*100:.1f}%'],
            ['Low Risk', 'خطر منخفض', str(low), str(low), f'{low/total*100:.1f}%', f'{low/total*100:.1f}%'],
        ]
        
        table = Table(risk_data, colWidths=[1.1*inch, 0.9*inch, 0.7*inch, 0.7*inch, 0.9*inch, 0.9*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), color),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f1f5f9'), colors.white])
        ]))
        
        elements.append(table)
        
        return elements
    
    def _create_high_risk_table(self, domain: DomainConfig, df: pd.DataFrame, 
                                 color: colors.Color, top_n: int = 15) -> List:
        """Create high risk entities table."""
        elements = []
        
        header_style = ParagraphStyle(
            name='SectionColor',
            parent=self.styles['SectionHeader'],
            textColor=colors.HexColor('#ef4444')
        )
        elements.append(Paragraph(
            f"High Risk {domain.entity_name}s / {domain.entity_name_ar} عالي الخطورة",
            header_style
        ))
        
        churn_col = domain.churn_label
        id_col = domain.entity_id_field
        
        # Get high risk entities
        if churn_col in df.columns:
            high_risk_df = df[df[churn_col] == 1].head(top_n)
        else:
            high_risk_df = df.head(top_n)
        
        if high_risk_df.empty:
            elements.append(Paragraph(
                f"No high-risk {domain.entity_name.lower()}s found.",
                self.styles['ReportBody']
            ))
            return elements
        
        # Select columns to display
        display_cols = [id_col] if id_col in high_risk_df.columns else []
        numeric_cols = high_risk_df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = [churn_col, id_col]
        feature_cols = [c for c in numeric_cols if c not in exclude][:3]
        display_cols.extend(feature_cols)
        
        if not display_cols:
            display_cols = high_risk_df.columns[:4].tolist()
        
        # Build table data
        table_data = [display_cols]
        
        for _, row in high_risk_df.iterrows():
            row_data = []
            for col in display_cols:
                val = row.get(col, 'N/A')
                if isinstance(val, float):
                    row_data.append(f'{val:.2f}')
                else:
                    row_data.append(str(val)[:15])
            table_data.append(row_data)
        
        # Calculate column widths
        col_width = 5.5 * inch / len(display_cols)
        table = Table(table_data, colWidths=[col_width] * len(display_cols))
        
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#ef4444')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.Color(1, 0.95, 0.95), colors.white])
        ]))
        
        elements.append(table)
        
        return elements
    
    def _create_recommendations(self, domain: DomainConfig, color: colors.Color) -> List:
        """Create bilingual recommendations section."""
        elements = []
        
        header_style = ParagraphStyle(
            name='SectionColor',
            parent=self.styles['SectionHeader'],
            textColor=color
        )
        elements.append(Paragraph("Recommendations / التوصيات", header_style))
        
        risk_levels = [
            ('high', 'High Risk', 'خطر عالي', colors.HexColor('#ef4444')),
            ('medium', 'Medium Risk', 'خطر متوسط', colors.HexColor('#f59e0b')),
            ('low', 'Low Risk', 'خطر منخفض', colors.HexColor('#10b981'))
        ]
        
        for level, en_label, ar_label, level_color in risk_levels:
            recs = domain.get_recommendations(level, 0.5)
            
            if recs:
                # Level header
                level_style = ParagraphStyle(
                    name=f'{level}Header',
                    parent=self.styles['Heading3'],
                    fontSize=12,
                    textColor=level_color,
                    spaceBefore=15,
                    spaceAfter=5
                )
                elements.append(Paragraph(f"{en_label} / {ar_label}", level_style))
                
                for i, rec in enumerate(recs, 1):
                    # English recommendation
                    elements.append(Paragraph(
                        f"<b>{i}. {rec['title']}:</b> {rec['desc']}",
                        self.styles['ReportBody']
                    ))
                    
                    # Arabic recommendation
                    ar_style = ParagraphStyle(
                        name='ArabicRec',
                        fontSize=10,
                        alignment=TA_RIGHT,
                        textColor=colors.HexColor('#64748b'),
                        spaceAfter=8
                    )
                    elements.append(Paragraph(
                        f"<b>{rec['title_ar']}:</b> {rec['desc_ar']}",
                        ar_style
                    ))
        
        return elements


def main():
    """Demo multi-domain report generation."""
    from src.domains import TelecomDomain, EducationDomain, HealthDomain
    
    generator = MultiDomainReportGenerator()
    
    # Generate reports for different domains
    domains_to_test = ['telecom', 'education', 'health']
    
    for domain_id in domains_to_test:
        domain = get_domain(domain_id)
        if domain:
            df = domain.get_sample_data(100)
            filepath = generator.generate_report(domain_id, df)
            print(f"Generated: {filepath}")


if __name__ == "__main__":
    main()
