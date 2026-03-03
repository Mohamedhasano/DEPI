"""
Alert Engine
=============
Intelligent alert rules engine with configurable triggers.
"""

import os
import json
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
import logging
import threading
from collections import defaultdict

from .email_service import EmailService
from .sms_service import SMSService

logger = logging.getLogger(__name__)


class AlertCondition(Enum):
    """Types of alert conditions."""
    HIGH_RISK_INDIVIDUAL = "high_risk_individual"
    RISK_RATE_THRESHOLD = "risk_rate_threshold"
    HIGH_RISK_COUNT_THRESHOLD = "high_risk_count_threshold"
    DAILY_SUMMARY = "daily_summary"
    RISK_RATE_CHANGE = "risk_rate_change"
    BATCH_COMPLETE = "batch_complete"


class AlertAction(Enum):
    """Types of alert actions."""
    EMAIL = "email"
    SMS = "sms"
    WEBHOOK = "webhook"
    LOG = "log"
    CALLBACK = "callback"


class AlertPriority(Enum):
    """Alert priority levels."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class AlertRule:
    """
    Definition of an alert rule.
    
    Attributes:
        name: Human-readable rule name
        condition: Type of condition to check
        threshold: Threshold value for the condition
        actions: List of actions to take when triggered
        priority: Alert priority level
        domains: List of domains this rule applies to (empty = all)
        recipients_email: Email addresses for notifications
        recipients_sms: Phone numbers for SMS
        cooldown_minutes: Minimum time between alerts
        language: Preferred language for messages
        enabled: Whether the rule is active
    """
    name: str
    condition: AlertCondition
    threshold: float = 0.0
    actions: List[AlertAction] = field(default_factory=lambda: [AlertAction.LOG])
    priority: AlertPriority = AlertPriority.MEDIUM
    domains: List[str] = field(default_factory=list)
    recipients_email: List[str] = field(default_factory=list)
    recipients_sms: List[str] = field(default_factory=list)
    webhook_url: str = ""
    cooldown_minutes: int = 30
    language: str = "en"
    enabled: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['condition'] = self.condition.value
        data['actions'] = [a.value for a in self.actions]
        data['priority'] = self.priority.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AlertRule':
        data['condition'] = AlertCondition(data['condition'])
        data['actions'] = [AlertAction(a) for a in data['actions']]
        data['priority'] = AlertPriority(data['priority'])
        return cls(**data)


@dataclass
class AlertEvent:
    """An alert event that has been triggered."""
    rule_name: str
    condition: AlertCondition
    priority: AlertPriority
    domain_id: str
    entity_id: Optional[str]
    triggered_at: datetime
    message_en: str
    message_ar: str
    data: Dict[str, Any] = field(default_factory=dict)
    actions_taken: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['condition'] = self.condition.value
        data['priority'] = self.priority.value
        data['triggered_at'] = self.triggered_at.isoformat()
        return data


class AlertEngine:
    """
    Intelligent alert engine that monitors predictions and triggers actions.
    
    Features:
        - Configurable alert rules
        - Multiple action types (email, SMS, webhook)
        - Cooldown to prevent alert fatigue
        - Bilingual notifications
        - Alert history
    """
    
    def __init__(
        self,
        email_service: Optional[EmailService] = None,
        sms_service: Optional[SMSService] = None
    ):
        self.email_service = email_service or EmailService()
        self.sms_service = sms_service or SMSService()
        
        self.rules: List[AlertRule] = []
        self.alert_history: List[AlertEvent] = []
        self.last_triggered: Dict[str, datetime] = {}
        self.callbacks: Dict[str, Callable] = {}
        
        self._lock = threading.Lock()
        self._stats = defaultdict(int)
        
        # Load default rules
        self._init_default_rules()
    
    def _init_default_rules(self):
        """Initialize default alert rules."""
        default_rules = [
            AlertRule(
                name="High Risk Individual Alert",
                condition=AlertCondition.HIGH_RISK_INDIVIDUAL,
                threshold=0.8,
                actions=[AlertAction.LOG, AlertAction.EMAIL],
                priority=AlertPriority.HIGH,
                cooldown_minutes=60
            ),
            AlertRule(
                name="Critical Risk Rate Alert",
                condition=AlertCondition.RISK_RATE_THRESHOLD,
                threshold=0.25,
                actions=[AlertAction.LOG, AlertAction.EMAIL, AlertAction.SMS],
                priority=AlertPriority.CRITICAL,
                cooldown_minutes=120
            ),
            AlertRule(
                name="High Risk Count Alert",
                condition=AlertCondition.HIGH_RISK_COUNT_THRESHOLD,
                threshold=10,
                actions=[AlertAction.LOG, AlertAction.EMAIL],
                priority=AlertPriority.HIGH,
                cooldown_minutes=60
            ),
            AlertRule(
                name="Daily Summary",
                condition=AlertCondition.DAILY_SUMMARY,
                actions=[AlertAction.EMAIL],
                priority=AlertPriority.LOW,
                cooldown_minutes=1440  # 24 hours
            )
        ]
        
        for rule in default_rules:
            self.add_rule(rule)
    
    def add_rule(self, rule: AlertRule):
        """Add an alert rule."""
        with self._lock:
            self.rules.append(rule)
            logger.info(f"Added alert rule: {rule.name}")
    
    def remove_rule(self, rule_name: str):
        """Remove an alert rule by name."""
        with self._lock:
            self.rules = [r for r in self.rules if r.name != rule_name]
            logger.info(f"Removed alert rule: {rule_name}")
    
    def update_rule(self, rule_name: str, updates: Dict[str, Any]):
        """Update an existing rule."""
        with self._lock:
            for rule in self.rules:
                if rule.name == rule_name:
                    for key, value in updates.items():
                        if hasattr(rule, key):
                            setattr(rule, key, value)
                    logger.info(f"Updated alert rule: {rule_name}")
                    return True
        return False
    
    def register_callback(self, name: str, callback: Callable):
        """Register a callback for CALLBACK actions."""
        self.callbacks[name] = callback
    
    def _can_trigger(self, rule: AlertRule, domain_id: str) -> bool:
        """Check if a rule can be triggered (respecting cooldown)."""
        key = f"{rule.name}:{domain_id}"
        
        if key in self.last_triggered:
            elapsed = datetime.now() - self.last_triggered[key]
            if elapsed < timedelta(minutes=rule.cooldown_minutes):
                return False
        
        return True
    
    def _execute_actions(
        self,
        rule: AlertRule,
        event: AlertEvent,
        domain_config: Dict[str, Any]
    ):
        """Execute the actions for a triggered rule."""
        for action in rule.actions:
            try:
                if action == AlertAction.LOG:
                    logger.warning(
                        f"ALERT [{event.priority.name}] {rule.name}: "
                        f"{event.message_en}"
                    )
                    event.actions_taken.append("log")
                
                elif action == AlertAction.EMAIL and rule.recipients_email:
                    if event.condition == AlertCondition.HIGH_RISK_INDIVIDUAL:
                        self.email_service.send_high_risk_alert(
                            to_emails=rule.recipients_email,
                            domain_name=domain_config.get('name', 'Unknown'),
                            domain_name_ar=domain_config.get('name_ar', ''),
                            entity_name=domain_config.get('entity', 'Entity'),
                            entity_name_ar=domain_config.get('entity_ar', ''),
                            entity_id=event.entity_id or '',
                            probability=event.data.get('probability', 0),
                            recommendations=domain_config.get('recommendations', {}).get('high', []),
                            recommendations_ar=domain_config.get('recommendations_ar', {}).get('high', []),
                            language=rule.language
                        )
                    else:
                        self.email_service.send_daily_summary(
                            to_emails=rule.recipients_email,
                            domain_name=domain_config.get('name', 'Unknown'),
                            domain_name_ar=domain_config.get('name_ar', ''),
                            stats=event.data,
                            language=rule.language
                        )
                    event.actions_taken.append("email")
                
                elif action == AlertAction.SMS and rule.recipients_sms:
                    if event.condition == AlertCondition.HIGH_RISK_INDIVIDUAL:
                        self.sms_service.send_high_risk_alert(
                            phone_numbers=rule.recipients_sms,
                            entity_type=domain_config.get('entity', 'Entity'),
                            entity_id=event.entity_id or '',
                            probability=event.data.get('probability', 0),
                            language=rule.language
                        )
                    elif event.condition == AlertCondition.RISK_RATE_THRESHOLD:
                        self.sms_service.send_threshold_alert(
                            phone_numbers=rule.recipients_sms,
                            domain=domain_config.get('name', 'Unknown'),
                            threshold=rule.threshold,
                            current=event.data.get('risk_rate', 0),
                            language=rule.language
                        )
                    event.actions_taken.append("sms")
                
                elif action == AlertAction.WEBHOOK and rule.webhook_url:
                    self._send_webhook(rule.webhook_url, event)
                    event.actions_taken.append("webhook")
                
                elif action == AlertAction.CALLBACK:
                    for name, callback in self.callbacks.items():
                        callback(event)
                    event.actions_taken.append("callback")
                
            except Exception as e:
                logger.error(f"Failed to execute action {action.value}: {e}")
    
    def _send_webhook(self, url: str, event: AlertEvent):
        """Send alert to webhook URL."""
        try:
            import requests
            response = requests.post(
                url,
                json=event.to_dict(),
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            response.raise_for_status()
            logger.info(f"Webhook sent successfully to {url}")
        except Exception as e:
            logger.error(f"Webhook failed: {e}")
    
    def check_prediction(
        self,
        domain_id: str,
        entity_id: str,
        probability: float,
        risk_level: str,
        domain_config: Dict[str, Any]
    ):
        """
        Check a prediction against alert rules.
        
        Args:
            domain_id: Domain identifier
            entity_id: Entity identifier
            probability: Prediction probability
            risk_level: Calculated risk level
            domain_config: Domain configuration dict
        """
        for rule in self.rules:
            if not rule.enabled:
                continue
            
            if rule.domains and domain_id not in rule.domains:
                continue
            
            if not self._can_trigger(rule, domain_id):
                continue
            
            triggered = False
            
            if rule.condition == AlertCondition.HIGH_RISK_INDIVIDUAL:
                if probability >= rule.threshold:
                    triggered = True
            
            if triggered:
                event = AlertEvent(
                    rule_name=rule.name,
                    condition=rule.condition,
                    priority=rule.priority,
                    domain_id=domain_id,
                    entity_id=entity_id,
                    triggered_at=datetime.now(),
                    message_en=f"High risk {domain_config.get('entity', 'entity')} detected: {entity_id} with {probability:.1%} probability",
                    message_ar=f"تم اكتشاف {domain_config.get('entity_ar', '')} عالي الخطورة: {entity_id} باحتمال {probability:.1%}",
                    data={
                        'probability': probability,
                        'risk_level': risk_level
                    }
                )
                
                self._trigger_alert(rule, event, domain_config)
    
    def check_batch_stats(
        self,
        domain_id: str,
        stats: Dict[str, Any],
        domain_config: Dict[str, Any]
    ):
        """
        Check batch statistics against alert rules.
        
        Args:
            domain_id: Domain identifier
            stats: Batch statistics dict
            domain_config: Domain configuration dict
        """
        for rule in self.rules:
            if not rule.enabled:
                continue
            
            if rule.domains and domain_id not in rule.domains:
                continue
            
            if not self._can_trigger(rule, domain_id):
                continue
            
            triggered = False
            event_message_en = ""
            event_message_ar = ""
            
            if rule.condition == AlertCondition.RISK_RATE_THRESHOLD:
                risk_rate = stats.get('risk_rate', 0)
                if risk_rate >= rule.threshold:
                    triggered = True
                    event_message_en = f"Risk rate {risk_rate:.1%} exceeded threshold {rule.threshold:.1%}"
                    event_message_ar = f"نسبة الخطورة {risk_rate:.1%} تجاوزت الحد {rule.threshold:.1%}"
            
            elif rule.condition == AlertCondition.HIGH_RISK_COUNT_THRESHOLD:
                high_risk_count = stats.get('high_risk', 0)
                if high_risk_count >= rule.threshold:
                    triggered = True
                    event_message_en = f"{high_risk_count} high risk entities detected (threshold: {rule.threshold})"
                    event_message_ar = f"تم اكتشاف {high_risk_count} كيان عالي الخطورة (الحد: {rule.threshold})"
            
            elif rule.condition == AlertCondition.DAILY_SUMMARY:
                triggered = True
                event_message_en = f"Daily summary: {stats.get('total', 0)} analyzed, {stats.get('high_risk', 0)} high risk"
                event_message_ar = f"الملخص اليومي: {stats.get('total', 0)} تم تحليلهم، {stats.get('high_risk', 0)} عالي الخطورة"
            
            if triggered:
                event = AlertEvent(
                    rule_name=rule.name,
                    condition=rule.condition,
                    priority=rule.priority,
                    domain_id=domain_id,
                    entity_id=None,
                    triggered_at=datetime.now(),
                    message_en=event_message_en,
                    message_ar=event_message_ar,
                    data=stats
                )
                
                self._trigger_alert(rule, event, domain_config)
    
    def _trigger_alert(
        self,
        rule: AlertRule,
        event: AlertEvent,
        domain_config: Dict[str, Any]
    ):
        """Trigger an alert and execute actions."""
        with self._lock:
            key = f"{rule.name}:{event.domain_id}"
            self.last_triggered[key] = datetime.now()
            
            self._execute_actions(rule, event, domain_config)
            
            self.alert_history.append(event)
            if len(self.alert_history) > 1000:
                self.alert_history = self.alert_history[-1000:]
            
            self._stats[rule.name] += 1
            self._stats['total'] += 1
    
    def get_recent_alerts(
        self,
        domain_id: Optional[str] = None,
        priority: Optional[AlertPriority] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get recent alerts."""
        alerts = self.alert_history
        
        if domain_id:
            alerts = [a for a in alerts if a.domain_id == domain_id]
        
        if priority:
            alerts = [a for a in alerts if a.priority.value >= priority.value]
        
        alerts = sorted(alerts, key=lambda x: x.triggered_at, reverse=True)
        
        return [a.to_dict() for a in alerts[:limit]]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get alert statistics."""
        return {
            'total_alerts': self._stats['total'],
            'alerts_by_rule': dict(self._stats),
            'active_rules': len([r for r in self.rules if r.enabled]),
            'total_rules': len(self.rules)
        }
    
    def save_rules(self, path: str):
        """Save rules to JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        rules_data = [r.to_dict() for r in self.rules]
        with open(path, 'w') as f:
            json.dump(rules_data, f, indent=2)
        
        logger.info(f"Saved {len(self.rules)} rules to {path}")
    
    def load_rules(self, path: str):
        """Load rules from JSON file."""
        if not os.path.exists(path):
            logger.warning(f"Rules file not found: {path}")
            return
        
        with open(path, 'r') as f:
            rules_data = json.load(f)
        
        self.rules = [AlertRule.from_dict(r) for r in rules_data]
        logger.info(f"Loaded {len(self.rules)} rules from {path}")
