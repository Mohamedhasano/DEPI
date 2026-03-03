"""
Email Notification Service
==========================
SMTP-based email service with bilingual template support.
"""

import os
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging
import jinja2

logger = logging.getLogger(__name__)


class EmailTemplate(Enum):
    """Available email templates."""
    HIGH_RISK_ALERT = "high_risk_alert"
    DAILY_SUMMARY = "daily_summary"
    WEEKLY_REPORT = "weekly_report"
    PREDICTION_BATCH = "prediction_batch"
    SYSTEM_ALERT = "system_alert"


@dataclass
class EmailConfig:
    """Email server configuration."""
    smtp_server: str = "smtp.gmail.com"
    smtp_port: int = 587
    use_tls: bool = True
    username: str = ""
    password: str = ""
    sender_email: str = ""
    sender_name: str = "DEPI Churn Intelligence"
    
    @classmethod
    def from_env(cls) -> 'EmailConfig':
        """Create config from environment variables."""
        return cls(
            smtp_server=os.getenv('SMTP_SERVER', 'smtp.gmail.com'),
            smtp_port=int(os.getenv('SMTP_PORT', '587')),
            use_tls=os.getenv('SMTP_USE_TLS', 'true').lower() == 'true',
            username=os.getenv('SMTP_USERNAME', ''),
            password=os.getenv('SMTP_PASSWORD', ''),
            sender_email=os.getenv('SMTP_SENDER_EMAIL', ''),
            sender_name=os.getenv('SMTP_SENDER_NAME', 'DEPI Churn Intelligence')
        )


# Email templates with Arabic support
TEMPLATES = {
    EmailTemplate.HIGH_RISK_ALERT: {
        'subject_en': '🚨 High Risk Alert: {{ entity_name }} {{ entity_id }}',
        'subject_ar': '🚨 تنبيه خطورة عالية: {{ entity_name }} {{ entity_id }}',
        'body_en': '''
<!DOCTYPE html>
<html dir="ltr">
<head>
    <meta charset="UTF-8">
    <style>
        body { font-family: 'Segoe UI', Arial, sans-serif; background: #f5f5f5; padding: 20px; }
        .container { max-width: 600px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); overflow: hidden; }
        .header { background: linear-gradient(135deg, #FF6B6B, #FF8E53); color: white; padding: 30px; text-align: center; }
        .header h1 { margin: 0; font-size: 24px; }
        .content { padding: 30px; }
        .alert-box { background: #fff3f3; border-left: 4px solid #FF6B6B; padding: 15px; margin: 20px 0; border-radius: 0 8px 8px 0; }
        .metric { display: inline-block; background: #f8f9fa; padding: 10px 20px; border-radius: 8px; margin: 5px; }
        .metric-value { font-size: 24px; font-weight: bold; color: #FF6B6B; }
        .metric-label { font-size: 12px; color: #666; }
        .recommendations { background: #f0fff4; border-radius: 8px; padding: 20px; margin-top: 20px; }
        .recommendations h3 { color: #2d7a4a; margin-top: 0; }
        .recommendations ul { margin: 0; padding-left: 20px; }
        .footer { background: #f8f9fa; padding: 20px; text-align: center; color: #666; font-size: 12px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>⚠️ High Risk Alert</h1>
            <p>{{ domain_name }} - Churn Prediction</p>
        </div>
        <div class="content">
            <div class="alert-box">
                <strong>{{ entity_name }} ID:</strong> {{ entity_id }}<br>
                <strong>Risk Level:</strong> HIGH<br>
                <strong>Detected:</strong> {{ timestamp }}
            </div>
            
            <div style="text-align: center;">
                <div class="metric">
                    <div class="metric-value">{{ probability }}%</div>
                    <div class="metric-label">Churn Probability</div>
                </div>
            </div>
            
            <div class="recommendations">
                <h3>📋 Recommended Actions</h3>
                <ul>
                {% for rec in recommendations %}
                    <li>{{ rec }}</li>
                {% endfor %}
                </ul>
            </div>
        </div>
        <div class="footer">
            <p>DEPI Churn Intelligence Platform</p>
            <p>This is an automated alert. Please do not reply directly.</p>
        </div>
    </div>
</body>
</html>
''',
        'body_ar': '''
<!DOCTYPE html>
<html dir="rtl">
<head>
    <meta charset="UTF-8">
    <style>
        body { font-family: 'Tajawal', 'Segoe UI', Arial, sans-serif; background: #f5f5f5; padding: 20px; direction: rtl; }
        .container { max-width: 600px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); overflow: hidden; }
        .header { background: linear-gradient(135deg, #FF6B6B, #FF8E53); color: white; padding: 30px; text-align: center; }
        .header h1 { margin: 0; font-size: 24px; }
        .content { padding: 30px; }
        .alert-box { background: #fff3f3; border-right: 4px solid #FF6B6B; padding: 15px; margin: 20px 0; border-radius: 8px 0 0 8px; }
        .metric { display: inline-block; background: #f8f9fa; padding: 10px 20px; border-radius: 8px; margin: 5px; }
        .metric-value { font-size: 24px; font-weight: bold; color: #FF6B6B; }
        .metric-label { font-size: 12px; color: #666; }
        .recommendations { background: #f0fff4; border-radius: 8px; padding: 20px; margin-top: 20px; }
        .recommendations h3 { color: #2d7a4a; margin-top: 0; }
        .recommendations ul { margin: 0; padding-right: 20px; }
        .footer { background: #f8f9fa; padding: 20px; text-align: center; color: #666; font-size: 12px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>⚠️ تنبيه خطورة عالية</h1>
            <p>{{ domain_name_ar }} - التنبؤ بالتسرب</p>
        </div>
        <div class="content">
            <div class="alert-box">
                <strong>رقم {{ entity_name_ar }}:</strong> {{ entity_id }}<br>
                <strong>مستوى الخطورة:</strong> عالي<br>
                <strong>الوقت:</strong> {{ timestamp }}
            </div>
            
            <div style="text-align: center;">
                <div class="metric">
                    <div class="metric-value">{{ probability }}%</div>
                    <div class="metric-label">احتمال التسرب</div>
                </div>
            </div>
            
            <div class="recommendations">
                <h3>📋 الإجراءات الموصى بها</h3>
                <ul>
                {% for rec in recommendations_ar %}
                    <li>{{ rec }}</li>
                {% endfor %}
                </ul>
            </div>
        </div>
        <div class="footer">
            <p>منصة DEPI للذكاء التنبؤي</p>
            <p>هذا تنبيه آلي. يرجى عدم الرد مباشرة.</p>
        </div>
    </div>
</body>
</html>
'''
    },
    
    EmailTemplate.DAILY_SUMMARY: {
        'subject_en': '📊 Daily Churn Summary - {{ domain_name }} ({{ date }})',
        'subject_ar': '📊 ملخص التسرب اليومي - {{ domain_name_ar }} ({{ date }})',
        'body_en': '''
<!DOCTYPE html>
<html dir="ltr">
<head>
    <meta charset="UTF-8">
    <style>
        body { font-family: 'Segoe UI', Arial, sans-serif; background: #f5f5f5; padding: 20px; }
        .container { max-width: 600px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); overflow: hidden; }
        .header { background: linear-gradient(135deg, #667eea, #764ba2); color: white; padding: 30px; text-align: center; }
        .header h1 { margin: 0; font-size: 24px; }
        .content { padding: 30px; }
        .stats-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin: 20px 0; }
        .stat-card { background: #f8f9fa; border-radius: 10px; padding: 20px; text-align: center; }
        .stat-value { font-size: 28px; font-weight: bold; color: #667eea; }
        .stat-label { font-size: 12px; color: #666; margin-top: 5px; }
        .risk-breakdown { margin-top: 20px; }
        .risk-bar { height: 30px; border-radius: 5px; display: flex; overflow: hidden; margin: 10px 0; }
        .risk-high { background: #FF6B6B; }
        .risk-medium { background: #FFE66D; }
        .risk-low { background: #4ECDC4; }
        .footer { background: #f8f9fa; padding: 20px; text-align: center; color: #666; font-size: 12px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Daily Summary Report</h1>
            <p>{{ domain_name }} | {{ date }}</p>
        </div>
        <div class="content">
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-value">{{ total_predictions }}</div>
                    <div class="stat-label">Total Predictions</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{{ at_risk_count }}</div>
                    <div class="stat-label">At Risk</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{{ risk_rate }}%</div>
                    <div class="stat-label">Risk Rate</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{{ high_risk_count }}</div>
                    <div class="stat-label">High Risk Alerts</div>
                </div>
            </div>
            
            <div class="risk-breakdown">
                <h3>Risk Distribution</h3>
                <div class="risk-bar">
                    <div class="risk-high" style="width: {{ high_risk_pct }}%"></div>
                    <div class="risk-medium" style="width: {{ medium_risk_pct }}%"></div>
                    <div class="risk-low" style="width: {{ low_risk_pct }}%"></div>
                </div>
                <p style="font-size: 12px; color: #666;">
                    🔴 High: {{ high_risk_count }} | 🟡 Medium: {{ medium_risk_count }} | 🟢 Low: {{ low_risk_count }}
                </p>
            </div>
        </div>
        <div class="footer">
            <p>DEPI Churn Intelligence Platform</p>
        </div>
    </div>
</body>
</html>
''',
        'body_ar': '''
<!DOCTYPE html>
<html dir="rtl">
<head>
    <meta charset="UTF-8">
    <style>
        body { font-family: 'Tajawal', 'Segoe UI', Arial, sans-serif; background: #f5f5f5; padding: 20px; direction: rtl; }
        .container { max-width: 600px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); overflow: hidden; }
        .header { background: linear-gradient(135deg, #667eea, #764ba2); color: white; padding: 30px; text-align: center; }
        .header h1 { margin: 0; font-size: 24px; }
        .content { padding: 30px; }
        .stats-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin: 20px 0; }
        .stat-card { background: #f8f9fa; border-radius: 10px; padding: 20px; text-align: center; }
        .stat-value { font-size: 28px; font-weight: bold; color: #667eea; }
        .stat-label { font-size: 12px; color: #666; margin-top: 5px; }
        .footer { background: #f8f9fa; padding: 20px; text-align: center; color: #666; font-size: 12px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 التقرير اليومي</h1>
            <p>{{ domain_name_ar }} | {{ date }}</p>
        </div>
        <div class="content">
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-value">{{ total_predictions }}</div>
                    <div class="stat-label">إجمالي التنبؤات</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{{ at_risk_count }}</div>
                    <div class="stat-label">معرضون للخطر</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{{ risk_rate }}%</div>
                    <div class="stat-label">نسبة الخطورة</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{{ high_risk_count }}</div>
                    <div class="stat-label">تنبيهات عالية الخطورة</div>
                </div>
            </div>
        </div>
        <div class="footer">
            <p>منصة DEPI للذكاء التنبؤي</p>
        </div>
    </div>
</body>
</html>
'''
    }
}


class EmailService:
    """
    Email notification service with template support.
    
    Features:
        - SMTP email sending
        - HTML templates with Jinja2
        - Bilingual support (English/Arabic)
        - Attachment support
        - Batch sending
    """
    
    def __init__(self, config: Optional[EmailConfig] = None):
        self.config = config or EmailConfig.from_env()
        self.jinja_env = jinja2.Environment(
            loader=jinja2.BaseLoader(),
            autoescape=True
        )
    
    def _render_template(
        self,
        template: EmailTemplate,
        language: str,
        context: Dict[str, Any]
    ) -> tuple:
        """Render email subject and body from template."""
        template_data = TEMPLATES.get(template, TEMPLATES[EmailTemplate.HIGH_RISK_ALERT])
        
        suffix = '_ar' if language == 'ar' else '_en'
        subject_template = self.jinja_env.from_string(template_data[f'subject{suffix}'])
        body_template = self.jinja_env.from_string(template_data[f'body{suffix}'])
        
        subject = subject_template.render(**context)
        body = body_template.render(**context)
        
        return subject, body
    
    def send_email(
        self,
        to_emails: List[str],
        subject: str,
        body: str,
        is_html: bool = True,
        attachments: Optional[List[Dict[str, Any]]] = None,
        cc: Optional[List[str]] = None,
        bcc: Optional[List[str]] = None
    ) -> bool:
        """
        Send an email.
        
        Args:
            to_emails: List of recipient email addresses
            subject: Email subject
            body: Email body
            is_html: Whether body is HTML
            attachments: List of {'filename': str, 'data': bytes, 'mime_type': str}
            cc: CC recipients
            bcc: BCC recipients
            
        Returns:
            True if sent successfully
        """
        if not self.config.username or not self.config.password:
            logger.warning("Email not configured. Skipping send.")
            return False
        
        try:
            # Create message
            msg = MIMEMultipart('alternative')
            msg['Subject'] = subject
            msg['From'] = f"{self.config.sender_name} <{self.config.sender_email}>"
            msg['To'] = ', '.join(to_emails)
            
            if cc:
                msg['Cc'] = ', '.join(cc)
            
            # Add body
            if is_html:
                msg.attach(MIMEText(body, 'html', 'utf-8'))
            else:
                msg.attach(MIMEText(body, 'plain', 'utf-8'))
            
            # Add attachments
            if attachments:
                for att in attachments:
                    part = MIMEBase('application', 'octet-stream')
                    part.set_payload(att['data'])
                    encoders.encode_base64(part)
                    part.add_header(
                        'Content-Disposition',
                        f"attachment; filename={att['filename']}"
                    )
                    msg.attach(part)
            
            # Connect and send
            all_recipients = to_emails + (cc or []) + (bcc or [])
            
            if self.config.use_tls:
                context = ssl.create_default_context()
                with smtplib.SMTP(self.config.smtp_server, self.config.smtp_port) as server:
                    server.starttls(context=context)
                    server.login(self.config.username, self.config.password)
                    server.sendmail(
                        self.config.sender_email,
                        all_recipients,
                        msg.as_string()
                    )
            else:
                with smtplib.SMTP(self.config.smtp_server, self.config.smtp_port) as server:
                    server.login(self.config.username, self.config.password)
                    server.sendmail(
                        self.config.sender_email,
                        all_recipients,
                        msg.as_string()
                    )
            
            logger.info(f"Email sent successfully to {len(all_recipients)} recipients")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email: {e}")
            return False
    
    def send_high_risk_alert(
        self,
        to_emails: List[str],
        domain_name: str,
        domain_name_ar: str,
        entity_name: str,
        entity_name_ar: str,
        entity_id: str,
        probability: float,
        recommendations: List[str],
        recommendations_ar: List[str],
        language: str = 'en'
    ) -> bool:
        """Send high risk alert email."""
        context = {
            'domain_name': domain_name,
            'domain_name_ar': domain_name_ar,
            'entity_name': entity_name,
            'entity_name_ar': entity_name_ar,
            'entity_id': entity_id,
            'probability': round(probability * 100, 1),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M'),
            'recommendations': recommendations,
            'recommendations_ar': recommendations_ar
        }
        
        subject, body = self._render_template(
            EmailTemplate.HIGH_RISK_ALERT,
            language,
            context
        )
        
        return self.send_email(to_emails, subject, body)
    
    def send_daily_summary(
        self,
        to_emails: List[str],
        domain_name: str,
        domain_name_ar: str,
        stats: Dict[str, Any],
        language: str = 'en'
    ) -> bool:
        """Send daily summary email."""
        total = stats.get('high_risk', 0) + stats.get('medium_risk', 0) + stats.get('low_risk', 0)
        
        context = {
            'domain_name': domain_name,
            'domain_name_ar': domain_name_ar,
            'date': datetime.now().strftime('%Y-%m-%d'),
            'total_predictions': stats.get('total_predictions', 0),
            'at_risk_count': stats.get('at_risk_count', 0),
            'risk_rate': round(stats.get('risk_rate', 0) * 100, 1),
            'high_risk_count': stats.get('high_risk', 0),
            'medium_risk_count': stats.get('medium_risk', 0),
            'low_risk_count': stats.get('low_risk', 0),
            'high_risk_pct': round(stats.get('high_risk', 0) / total * 100, 1) if total > 0 else 0,
            'medium_risk_pct': round(stats.get('medium_risk', 0) / total * 100, 1) if total > 0 else 0,
            'low_risk_pct': round(stats.get('low_risk', 0) / total * 100, 1) if total > 0 else 0
        }
        
        subject, body = self._render_template(
            EmailTemplate.DAILY_SUMMARY,
            language,
            context
        )
        
        return self.send_email(to_emails, subject, body)
