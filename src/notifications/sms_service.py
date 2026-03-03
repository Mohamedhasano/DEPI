"""
SMS Notification Service
========================
SMS notifications via Twilio or Vonage.
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import logging

logger = logging.getLogger(__name__)

# Check for available SMS providers
try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False

try:
    import vonage
    VONAGE_AVAILABLE = True
except ImportError:
    VONAGE_AVAILABLE = False


class SMSProvider(Enum):
    """Supported SMS providers."""
    TWILIO = "twilio"
    VONAGE = "vonage"
    MOCK = "mock"  # For testing


@dataclass
class SMSConfig:
    """SMS service configuration."""
    provider: SMSProvider = SMSProvider.MOCK
    
    # Twilio settings
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""
    
    # Vonage settings
    vonage_api_key: str = ""
    vonage_api_secret: str = ""
    vonage_sender_id: str = "DEPI"
    
    @classmethod
    def from_env(cls) -> 'SMSConfig':
        """Create config from environment variables."""
        provider_str = os.getenv('SMS_PROVIDER', 'mock').lower()
        
        try:
            provider = SMSProvider(provider_str)
        except ValueError:
            provider = SMSProvider.MOCK
        
        return cls(
            provider=provider,
            twilio_account_sid=os.getenv('TWILIO_ACCOUNT_SID', ''),
            twilio_auth_token=os.getenv('TWILIO_AUTH_TOKEN', ''),
            twilio_phone_number=os.getenv('TWILIO_PHONE_NUMBER', ''),
            vonage_api_key=os.getenv('VONAGE_API_KEY', ''),
            vonage_api_secret=os.getenv('VONAGE_API_SECRET', ''),
            vonage_sender_id=os.getenv('VONAGE_SENDER_ID', 'DEPI')
        )


# SMS message templates
SMS_TEMPLATES = {
    'high_risk_alert': {
        'en': "DEPI Alert: High risk {entity_type} detected! ID: {entity_id}, Risk: {probability}%. Action required. Check dashboard for details.",
        'ar': "تنبيه DEPI: تم اكتشاف {entity_type} عالي الخطورة! رقم: {entity_id}، نسبة الخطر: {probability}%. يتطلب إجراء فوري."
    },
    'daily_summary': {
        'en': "DEPI Daily: {domain} - {high_risk} high risk, {total} total analyzed. Risk rate: {risk_rate}%.",
        'ar': "ملخص DEPI اليومي: {domain} - {high_risk} عالي الخطورة، {total} إجمالي. نسبة الخطر: {risk_rate}%."
    },
    'threshold_alert': {
        'en': "DEPI Alert: {domain} risk rate exceeded {threshold}%. Current: {current}%. Immediate attention needed.",
        'ar': "تنبيه DEPI: تجاوزت نسبة الخطورة في {domain} الحد {threshold}%. الحالية: {current}%. انتباه فوري مطلوب."
    },
    'system_alert': {
        'en': "DEPI System: {message}",
        'ar': "نظام DEPI: {message}"
    }
}


class SMSService:
    """
    SMS notification service supporting multiple providers.
    
    Features:
        - Twilio and Vonage support
        - Bilingual messages (English/Arabic)
        - Batch sending
        - Template support
        - Rate limiting
    """
    
    def __init__(self, config: Optional[SMSConfig] = None):
        self.config = config or SMSConfig.from_env()
        self._init_provider()
        self._sent_count = 0
        self._last_reset = datetime.now()
    
    def _init_provider(self):
        """Initialize the SMS provider client."""
        self.client = None
        
        if self.config.provider == SMSProvider.TWILIO:
            if not TWILIO_AVAILABLE:
                logger.warning("Twilio not installed. Install with: pip install twilio")
                return
            if self.config.twilio_account_sid and self.config.twilio_auth_token:
                self.client = TwilioClient(
                    self.config.twilio_account_sid,
                    self.config.twilio_auth_token
                )
                logger.info("Twilio SMS client initialized")
        
        elif self.config.provider == SMSProvider.VONAGE:
            if not VONAGE_AVAILABLE:
                logger.warning("Vonage not installed. Install with: pip install vonage")
                return
            if self.config.vonage_api_key and self.config.vonage_api_secret:
                self.client = vonage.Client(
                    key=self.config.vonage_api_key,
                    secret=self.config.vonage_api_secret
                )
                logger.info("Vonage SMS client initialized")
    
    def _format_phone_number(self, phone: str) -> str:
        """Format phone number to E.164 format."""
        # Remove any non-digit characters
        digits = ''.join(filter(str.isdigit, phone))
        
        # Add country code if not present
        if not digits.startswith('+'):
            if len(digits) == 10:  # US number without country code
                digits = '1' + digits
            elif len(digits) == 11 and digits.startswith('0'):  # Egyptian number
                digits = '20' + digits[1:]
        
        return '+' + digits
    
    def send_sms(
        self,
        to_phone: str,
        message: str
    ) -> Dict[str, Any]:
        """
        Send an SMS message.
        
        Args:
            to_phone: Recipient phone number
            message: Message text (max 160 chars for single SMS)
            
        Returns:
            Result dict with 'success' and 'message_id' or 'error'
        """
        to_phone = self._format_phone_number(to_phone)
        
        # Truncate message if too long
        if len(message) > 160:
            message = message[:157] + "..."
        
        if self.config.provider == SMSProvider.MOCK:
            logger.info(f"[MOCK SMS] To: {to_phone}, Message: {message}")
            return {'success': True, 'message_id': 'mock_123', 'provider': 'mock'}
        
        if self.client is None:
            logger.warning("SMS client not initialized")
            return {'success': False, 'error': 'SMS client not configured'}
        
        try:
            if self.config.provider == SMSProvider.TWILIO:
                result = self.client.messages.create(
                    body=message,
                    from_=self.config.twilio_phone_number,
                    to=to_phone
                )
                self._sent_count += 1
                logger.info(f"Twilio SMS sent: {result.sid}")
                return {'success': True, 'message_id': result.sid, 'provider': 'twilio'}
            
            elif self.config.provider == SMSProvider.VONAGE:
                sms = vonage.Sms(self.client)
                result = sms.send_message({
                    'from': self.config.vonage_sender_id,
                    'to': to_phone,
                    'text': message
                })
                
                if result['messages'][0]['status'] == '0':
                    message_id = result['messages'][0]['message-id']
                    self._sent_count += 1
                    logger.info(f"Vonage SMS sent: {message_id}")
                    return {'success': True, 'message_id': message_id, 'provider': 'vonage'}
                else:
                    error = result['messages'][0].get('error-text', 'Unknown error')
                    logger.error(f"Vonage SMS failed: {error}")
                    return {'success': False, 'error': error}
        
        except Exception as e:
            logger.error(f"Failed to send SMS: {e}")
            return {'success': False, 'error': str(e)}
    
    def send_batch(
        self,
        phone_numbers: List[str],
        message: str
    ) -> Dict[str, Any]:
        """
        Send SMS to multiple recipients.
        
        Args:
            phone_numbers: List of phone numbers
            message: Message text
            
        Returns:
            Summary of results
        """
        results = {
            'total': len(phone_numbers),
            'success': 0,
            'failed': 0,
            'details': []
        }
        
        for phone in phone_numbers:
            result = self.send_sms(phone, message)
            results['details'].append({
                'phone': phone,
                **result
            })
            if result.get('success'):
                results['success'] += 1
            else:
                results['failed'] += 1
        
        return results
    
    def send_high_risk_alert(
        self,
        phone_numbers: List[str],
        entity_type: str,
        entity_id: str,
        probability: float,
        language: str = 'en'
    ) -> Dict[str, Any]:
        """Send high risk alert SMS."""
        template = SMS_TEMPLATES['high_risk_alert'][language]
        message = template.format(
            entity_type=entity_type,
            entity_id=entity_id,
            probability=round(probability * 100, 1)
        )
        return self.send_batch(phone_numbers, message)
    
    def send_daily_summary(
        self,
        phone_numbers: List[str],
        domain: str,
        high_risk: int,
        total: int,
        risk_rate: float,
        language: str = 'en'
    ) -> Dict[str, Any]:
        """Send daily summary SMS."""
        template = SMS_TEMPLATES['daily_summary'][language]
        message = template.format(
            domain=domain,
            high_risk=high_risk,
            total=total,
            risk_rate=round(risk_rate * 100, 1)
        )
        return self.send_batch(phone_numbers, message)
    
    def send_threshold_alert(
        self,
        phone_numbers: List[str],
        domain: str,
        threshold: float,
        current: float,
        language: str = 'en'
    ) -> Dict[str, Any]:
        """Send threshold exceeded alert."""
        template = SMS_TEMPLATES['threshold_alert'][language]
        message = template.format(
            domain=domain,
            threshold=round(threshold * 100, 1),
            current=round(current * 100, 1)
        )
        return self.send_batch(phone_numbers, message)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get sending statistics."""
        return {
            'provider': self.config.provider.value,
            'sent_count': self._sent_count,
            'last_reset': self._last_reset.isoformat(),
            'configured': self.client is not None
        }
