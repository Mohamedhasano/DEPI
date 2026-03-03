"""
Real-time Updates Module
========================
WebSocket-based real-time updates for live predictions and alerts.
"""

from .websocket_server import WebSocketManager, get_websocket_manager
from .event_broadcaster import EventBroadcaster, PredictionEvent, AlertEvent

__all__ = [
    'WebSocketManager',
    'get_websocket_manager',
    'EventBroadcaster',
    'PredictionEvent',
    'AlertEvent'
]
