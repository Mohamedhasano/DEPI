"""
Event Broadcasting System
=========================
Manages events and broadcasts them to connected clients.
"""

import asyncio
from datetime import datetime
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
import logging
import queue
import threading

logger = logging.getLogger(__name__)


class EventType(Enum):
    """Types of events that can be broadcast."""
    PREDICTION = "prediction"
    ALERT = "alert"
    STATS_UPDATE = "stats_update"
    MODEL_UPDATE = "model_update"
    SYSTEM = "system"


class AlertSeverity(Enum):
    """Severity levels for alerts."""
    INFO = "info"
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class BaseEvent:
    """Base class for all events."""
    event_type: EventType
    timestamp: datetime = field(default_factory=datetime.now)
    domain_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert event to dictionary."""
        data = asdict(self)
        data['event_type'] = self.event_type.value
        data['timestamp'] = self.timestamp.isoformat()
        return data


@dataclass
class PredictionEvent(BaseEvent):
    """Event for a new prediction."""
    event_type: EventType = field(default=EventType.PREDICTION)
    entity_id: str = ""
    probability: float = 0.0
    risk_level: str = ""
    prediction: int = 0
    features: Dict[str, Any] = field(default_factory=dict)
    
    # Bilingual messages
    message_en: str = ""
    message_ar: str = ""


@dataclass
class AlertEvent(BaseEvent):
    """Event for an alert."""
    event_type: EventType = field(default=EventType.ALERT)
    severity: AlertSeverity = AlertSeverity.INFO
    entity_id: str = ""
    title_en: str = ""
    title_ar: str = ""
    message_en: str = ""
    message_ar: str = ""
    action_required: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data['severity'] = self.severity.value
        return data


@dataclass
class StatsUpdateEvent(BaseEvent):
    """Event for statistics update."""
    event_type: EventType = field(default=EventType.STATS_UPDATE)
    total_entities: int = 0
    at_risk_count: int = 0
    risk_rate: float = 0.0
    high_risk_count: int = 0
    medium_risk_count: int = 0
    low_risk_count: int = 0
    predictions_today: int = 0


class EventBroadcaster:
    """
    Central event broadcasting system.
    
    Manages event queue and distributes events to handlers.
    """
    
    def __init__(self):
        self._event_queue: asyncio.Queue = None
        self._handlers: Dict[EventType, List[Callable]] = {
            event_type: [] for event_type in EventType
        }
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._event_history: List[BaseEvent] = []
        self._max_history = 1000
    
    def register_handler(self, event_type: EventType, handler: Callable):
        """Register a handler for an event type."""
        self._handlers[event_type].append(handler)
        logger.info(f"Registered handler for {event_type.value}")
    
    def unregister_handler(self, event_type: EventType, handler: Callable):
        """Unregister a handler."""
        if handler in self._handlers[event_type]:
            self._handlers[event_type].remove(handler)
    
    async def start(self):
        """Start the event processing loop."""
        if self._running:
            return
        
        self._event_queue = asyncio.Queue()
        self._running = True
        self._task = asyncio.create_task(self._process_events())
        logger.info("EventBroadcaster started")
    
    async def stop(self):
        """Stop the event processing loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("EventBroadcaster stopped")
    
    async def publish(self, event: BaseEvent):
        """Publish an event to the queue."""
        if self._event_queue:
            await self._event_queue.put(event)
            
            # Store in history
            self._event_history.append(event)
            if len(self._event_history) > self._max_history:
                self._event_history = self._event_history[-self._max_history:]
    
    def publish_sync(self, event: BaseEvent):
        """Synchronously publish an event (for non-async contexts)."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.create_task(self.publish(event))
            else:
                loop.run_until_complete(self.publish(event))
        except RuntimeError:
            # No event loop, create new one
            asyncio.run(self.publish(event))
    
    async def _process_events(self):
        """Process events from the queue."""
        while self._running:
            try:
                event = await asyncio.wait_for(
                    self._event_queue.get(),
                    timeout=1.0
                )
                
                # Call all handlers for this event type
                handlers = self._handlers.get(event.event_type, [])
                for handler in handlers:
                    try:
                        if asyncio.iscoroutinefunction(handler):
                            await handler(event)
                        else:
                            handler(event)
                    except Exception as e:
                        logger.error(f"Error in event handler: {e}")
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error processing event: {e}")
    
    def get_recent_events(
        self,
        event_type: Optional[EventType] = None,
        domain_id: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Get recent events from history."""
        events = self._event_history
        
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        
        if domain_id:
            events = [e for e in events if e.domain_id == domain_id]
        
        events = events[-limit:]
        
        return [e.to_dict() for e in events]
    
    def create_prediction_event(
        self,
        domain_id: str,
        entity_id: str,
        probability: float,
        risk_level: str,
        entity_name: str,
        churn_name: str,
        features: Optional[Dict[str, Any]] = None
    ) -> PredictionEvent:
        """Create a prediction event with bilingual messages."""
        return PredictionEvent(
            domain_id=domain_id,
            entity_id=entity_id,
            probability=probability,
            risk_level=risk_level,
            prediction=1 if probability >= 0.5 else 0,
            features=features or {},
            message_en=f"Prediction for {entity_name} {entity_id}: {probability:.1%} {churn_name} probability ({risk_level} risk)",
            message_ar=f"تنبؤ لـ {entity_name} {entity_id}: احتمال {churn_name} بنسبة {probability:.1%} (خطورة {risk_level})"
        )
    
    def create_alert_event(
        self,
        domain_id: str,
        severity: AlertSeverity,
        entity_id: str,
        title_en: str,
        title_ar: str,
        message_en: str,
        message_ar: str,
        action_required: bool = False
    ) -> AlertEvent:
        """Create an alert event."""
        return AlertEvent(
            domain_id=domain_id,
            severity=severity,
            entity_id=entity_id,
            title_en=title_en,
            title_ar=title_ar,
            message_en=message_en,
            message_ar=message_ar,
            action_required=action_required
        )


# Global broadcaster instance
_broadcaster: Optional[EventBroadcaster] = None


def get_event_broadcaster() -> EventBroadcaster:
    """Get or create the global event broadcaster."""
    global _broadcaster
    if _broadcaster is None:
        _broadcaster = EventBroadcaster()
    return _broadcaster
