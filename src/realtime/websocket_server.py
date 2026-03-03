"""
WebSocket Server for Real-time Updates
=======================================
FastAPI WebSocket endpoint for live prediction streaming.
"""

import asyncio
import json
from datetime import datetime
from typing import Dict, List, Set, Optional, Any
from dataclasses import dataclass, asdict
import logging

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


@dataclass
class ConnectionInfo:
    """Information about a WebSocket connection."""
    client_id: str
    domain_id: Optional[str]
    connected_at: datetime
    last_activity: datetime


class WebSocketManager:
    """
    Manages WebSocket connections for real-time updates.
    
    Features:
        - Multiple client connections
        - Domain-specific subscriptions
        - Broadcast to all or specific domains
        - Connection health monitoring
        - Automatic cleanup of dead connections
    """
    
    def __init__(self):
        self._connections: Dict[str, WebSocket] = {}
        self._connection_info: Dict[str, ConnectionInfo] = {}
        self._domain_subscriptions: Dict[str, Set[str]] = {}
        self._lock = asyncio.Lock()
        self._client_counter = 0
    
    async def connect(self, websocket: WebSocket, domain_id: Optional[str] = None) -> str:
        """
        Accept a new WebSocket connection.
        
        Args:
            websocket: The WebSocket connection
            domain_id: Optional domain to subscribe to
            
        Returns:
            Client ID for this connection
        """
        await websocket.accept()
        
        async with self._lock:
            self._client_counter += 1
            client_id = f"client_{self._client_counter}_{datetime.now().strftime('%H%M%S')}"
            
            self._connections[client_id] = websocket
            self._connection_info[client_id] = ConnectionInfo(
                client_id=client_id,
                domain_id=domain_id,
                connected_at=datetime.now(),
                last_activity=datetime.now()
            )
            
            if domain_id:
                if domain_id not in self._domain_subscriptions:
                    self._domain_subscriptions[domain_id] = set()
                self._domain_subscriptions[domain_id].add(client_id)
        
        logger.info(f"Client {client_id} connected (domain: {domain_id})")
        
        # Send welcome message
        await self.send_personal_message(client_id, {
            "type": "connection",
            "status": "connected",
            "client_id": client_id,
            "domain": domain_id,
            "timestamp": datetime.now().isoformat(),
            "message": "Connected to DEPI Real-time Service",
            "message_ar": "تم الاتصال بخدمة DEPI للتحديثات الفورية"
        })
        
        return client_id
    
    async def disconnect(self, client_id: str):
        """Disconnect a client."""
        async with self._lock:
            if client_id in self._connections:
                del self._connections[client_id]
            
            if client_id in self._connection_info:
                domain_id = self._connection_info[client_id].domain_id
                del self._connection_info[client_id]
                
                if domain_id and domain_id in self._domain_subscriptions:
                    self._domain_subscriptions[domain_id].discard(client_id)
        
        logger.info(f"Client {client_id} disconnected")
    
    async def subscribe_to_domain(self, client_id: str, domain_id: str):
        """Subscribe a client to a specific domain's updates."""
        async with self._lock:
            if client_id in self._connection_info:
                # Unsubscribe from previous domain
                old_domain = self._connection_info[client_id].domain_id
                if old_domain and old_domain in self._domain_subscriptions:
                    self._domain_subscriptions[old_domain].discard(client_id)
                
                # Subscribe to new domain
                self._connection_info[client_id].domain_id = domain_id
                if domain_id not in self._domain_subscriptions:
                    self._domain_subscriptions[domain_id] = set()
                self._domain_subscriptions[domain_id].add(client_id)
    
    async def send_personal_message(self, client_id: str, message: Dict[str, Any]):
        """Send a message to a specific client."""
        if client_id in self._connections:
            try:
                await self._connections[client_id].send_json(message)
                if client_id in self._connection_info:
                    self._connection_info[client_id].last_activity = datetime.now()
            except Exception as e:
                logger.error(f"Error sending to {client_id}: {e}")
                await self.disconnect(client_id)
    
    async def broadcast(self, message: Dict[str, Any]):
        """Broadcast a message to all connected clients."""
        dead_clients = []
        
        for client_id, websocket in list(self._connections.items()):
            try:
                await websocket.send_json(message)
            except Exception as e:
                logger.error(f"Error broadcasting to {client_id}: {e}")
                dead_clients.append(client_id)
        
        # Cleanup dead connections
        for client_id in dead_clients:
            await self.disconnect(client_id)
    
    async def broadcast_to_domain(self, domain_id: str, message: Dict[str, Any]):
        """Broadcast a message to all clients subscribed to a domain."""
        if domain_id not in self._domain_subscriptions:
            return
        
        client_ids = list(self._domain_subscriptions[domain_id])
        for client_id in client_ids:
            await self.send_personal_message(client_id, message)
    
    async def broadcast_prediction(
        self,
        domain_id: str,
        entity_id: str,
        probability: float,
        risk_level: str,
        entity_name: str,
        churn_name: str
    ):
        """Broadcast a new prediction to subscribed clients."""
        message = {
            "type": "prediction",
            "domain_id": domain_id,
            "entity_id": entity_id,
            "probability": probability,
            "risk_level": risk_level,
            "timestamp": datetime.now().isoformat(),
            "message": f"New {risk_level} risk {entity_name}: {entity_id}",
            "message_ar": f"{entity_name} جديد بخطورة {risk_level}: {entity_id}"
        }
        
        await self.broadcast_to_domain(domain_id, message)
        
        # Also broadcast high-risk alerts to all clients
        if risk_level == "high":
            alert_message = {
                "type": "alert",
                "severity": "high",
                "domain_id": domain_id,
                "entity_id": entity_id,
                "probability": probability,
                "timestamp": datetime.now().isoformat(),
                "message": f"HIGH RISK ALERT: {entity_name} {entity_id} has {probability:.1%} {churn_name} probability",
                "message_ar": f"تنبيه خطورة عالية: {entity_name} {entity_id} لديه احتمال {churn_name} بنسبة {probability:.1%}"
            }
            await self.broadcast(alert_message)
    
    async def broadcast_stats_update(self, domain_id: str, stats: Dict[str, Any]):
        """Broadcast updated statistics to subscribed clients."""
        message = {
            "type": "stats_update",
            "domain_id": domain_id,
            "stats": stats,
            "timestamp": datetime.now().isoformat()
        }
        await self.broadcast_to_domain(domain_id, message)
    
    def get_connection_count(self) -> int:
        """Get the number of active connections."""
        return len(self._connections)
    
    def get_domain_connection_count(self, domain_id: str) -> int:
        """Get the number of connections for a specific domain."""
        if domain_id in self._domain_subscriptions:
            return len(self._domain_subscriptions[domain_id])
        return 0
    
    def get_connection_stats(self) -> Dict[str, Any]:
        """Get connection statistics."""
        domain_counts = {
            domain: len(clients) 
            for domain, clients in self._domain_subscriptions.items()
        }
        
        return {
            "total_connections": len(self._connections),
            "domain_connections": domain_counts,
            "domains_active": list(self._domain_subscriptions.keys())
        }


# Global WebSocket manager instance
_websocket_manager: Optional[WebSocketManager] = None


def get_websocket_manager() -> WebSocketManager:
    """Get or create the global WebSocket manager."""
    global _websocket_manager
    if _websocket_manager is None:
        _websocket_manager = WebSocketManager()
    return _websocket_manager
