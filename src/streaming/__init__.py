# Streaming Module
"""
Real-time streaming components for churn prediction.

Modules:
    - event_hub: Azure Event Hub producer/consumer
    - stream_processor: Real-time prediction processor
"""

from .event_hub import EventHubClient
from .stream_processor import StreamProcessor

__all__ = ['EventHubClient', 'StreamProcessor']
