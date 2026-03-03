"""
Notifications Module
====================
Smart notification system with email and SMS support.
"""

from .email_service import EmailService, EmailTemplate
from .sms_service import SMSService
from .alert_engine import AlertEngine, AlertRule, AlertAction

__all__ = [
    'EmailService',
    'EmailTemplate',
    'SMSService',
    'AlertEngine',
    'AlertRule',
    'AlertAction'
]
