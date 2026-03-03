"""
Azure Event Hub Integration
===========================
Real-time event streaming for customer data and predictions.
"""

import os
import json
import asyncio
from datetime import datetime
from typing import Dict, Any, Optional, List, Callable
import threading

try:
    from azure.eventhub import EventHubProducerClient, EventHubConsumerClient, EventData
    from azure.eventhub.extensions.checkpointstoreblob import BlobCheckpointStore
    EVENTHUB_AVAILABLE = True
except ImportError:
    EVENTHUB_AVAILABLE = False
    print("Azure Event Hub SDK not installed. Install with: pip install azure-eventhub azure-eventhub-checkpointstoreblob")


class EventHubClient:
    """
    Azure Event Hub client for real-time event streaming.
    
    Features:
        - Send customer events
        - Receive events in real-time
        - Checkpointing for reliable processing
        - Batch operations
    """
    
    def __init__(self, connection_string: Optional[str] = None,
                 eventhub_name: Optional[str] = None,
                 consumer_group: str = "$Default",
                 storage_connection_string: Optional[str] = None,
                 blob_container_name: str = "eventhub-checkpoints"):
        """
        Initialize Event Hub client.
        
        Args:
            connection_string: Event Hub connection string
            eventhub_name: Event Hub name
            consumer_group: Consumer group for receiving
            storage_connection_string: Blob storage for checkpoints
            blob_container_name: Container for checkpoint storage
        """
        if not EVENTHUB_AVAILABLE:
            raise ImportError(
                "Azure Event Hub SDK not installed. "
                "Run: pip install azure-eventhub azure-eventhub-checkpointstoreblob"
            )
        
        self.connection_string = connection_string or os.getenv('AZURE_EVENTHUB_CONNECTION_STRING')
        self.eventhub_name = eventhub_name or os.getenv('AZURE_EVENTHUB_NAME', 'churn-events')
        self.consumer_group = consumer_group
        self.storage_connection_string = storage_connection_string or os.getenv('AZURE_STORAGE_CONNECTION_STRING')
        self.blob_container_name = blob_container_name
        
        if not self.connection_string:
            raise ValueError("Event Hub connection string required")
        
        self.producer: Optional[EventHubProducerClient] = None
        self.consumer: Optional[EventHubConsumerClient] = None
        self._is_running = False
    
    def _get_producer(self) -> EventHubProducerClient:
        """Get or create producer client."""
        if self.producer is None:
            self.producer = EventHubProducerClient.from_connection_string(
                conn_str=self.connection_string,
                eventhub_name=self.eventhub_name
            )
        return self.producer
    
    def send_event(self, event_data: Dict[str, Any]) -> bool:
        """
        Send a single event to Event Hub.
        
        Args:
            event_data: Event data dictionary
            
        Returns:
            Success status
        """
        try:
            producer = self._get_producer()
            
            # Add metadata
            event_data['timestamp'] = datetime.now().isoformat()
            event_data['source'] = 'churn-prediction-system'
            
            # Create event batch
            event_batch = producer.create_batch()
            event_batch.add(EventData(json.dumps(event_data)))
            
            # Send
            producer.send_batch(event_batch)
            
            return True
        except Exception as e:
            print(f"Error sending event: {e}")
            return False
    
    def send_customer_event(self, customer_id: str,
                            event_type: str,
                            data: Dict[str, Any]) -> bool:
        """
        Send a customer-related event.
        
        Args:
            customer_id: Customer identifier
            event_type: Type of event (e.g., 'profile_update', 'complaint', 'payment')
            data: Event data
            
        Returns:
            Success status
        """
        event = {
            'customer_id': customer_id,
            'event_type': event_type,
            'data': data
        }
        return self.send_event(event)
    
    def send_prediction_event(self, prediction: Dict[str, Any]) -> bool:
        """
        Send a prediction result event.
        
        Args:
            prediction: Prediction result
            
        Returns:
            Success status
        """
        event = {
            'event_type': 'prediction',
            'prediction': prediction
        }
        return self.send_event(event)
    
    def send_batch(self, events: List[Dict[str, Any]]) -> int:
        """
        Send a batch of events.
        
        Args:
            events: List of event dictionaries
            
        Returns:
            Number of events sent
        """
        try:
            producer = self._get_producer()
            event_batch = producer.create_batch()
            
            count = 0
            for event_data in events:
                event_data['timestamp'] = datetime.now().isoformat()
                event_data['source'] = 'churn-prediction-system'
                
                try:
                    event_batch.add(EventData(json.dumps(event_data)))
                    count += 1
                except ValueError:
                    # Batch is full, send it and create a new one
                    producer.send_batch(event_batch)
                    event_batch = producer.create_batch()
                    event_batch.add(EventData(json.dumps(event_data)))
                    count += 1
            
            # Send remaining events
            if count > 0:
                producer.send_batch(event_batch)
            
            return count
        except Exception as e:
            print(f"Error sending batch: {e}")
            return 0
    
    def start_receiving(self, event_handler: Callable[[Dict[str, Any]], None],
                        error_handler: Optional[Callable[[Exception], None]] = None) -> None:
        """
        Start receiving events in a background thread.
        
        Args:
            event_handler: Function to handle received events
            error_handler: Optional error handler function
        """
        def on_event(partition_context, event):
            try:
                event_data = json.loads(event.body_as_str())
                event_handler(event_data)
                partition_context.update_checkpoint(event)
            except Exception as e:
                if error_handler:
                    error_handler(e)
                else:
                    print(f"Error processing event: {e}")
        
        def on_error(partition_context, error):
            if error_handler:
                error_handler(error)
            else:
                print(f"Event Hub error: {error}")
        
        # Create checkpoint store
        checkpoint_store = None
        if self.storage_connection_string:
            checkpoint_store = BlobCheckpointStore.from_connection_string(
                self.storage_connection_string,
                self.blob_container_name
            )
        
        # Create consumer
        self.consumer = EventHubConsumerClient.from_connection_string(
            conn_str=self.connection_string,
            consumer_group=self.consumer_group,
            eventhub_name=self.eventhub_name,
            checkpoint_store=checkpoint_store
        )
        
        self._is_running = True
        
        def receive_thread():
            with self.consumer:
                self.consumer.receive(
                    on_event=on_event,
                    on_error=on_error,
                    starting_position="-1"  # Start from latest
                )
        
        thread = threading.Thread(target=receive_thread, daemon=True)
        thread.start()
        
        print(f"Started receiving events from: {self.eventhub_name}")
    
    def stop_receiving(self) -> None:
        """Stop receiving events."""
        self._is_running = False
        if self.consumer:
            self.consumer.close()
            self.consumer = None
        print("Stopped receiving events")
    
    def close(self) -> None:
        """Close all connections."""
        self.stop_receiving()
        if self.producer:
            self.producer.close()
            self.producer = None


class EventHubSimulator:
    """
    Event Hub simulator for local development without Azure.
    """
    
    def __init__(self):
        """Initialize simulator."""
        self.events: List[Dict[str, Any]] = []
        self.handlers: List[Callable] = []
        self._is_running = False
    
    def send_event(self, event_data: Dict[str, Any]) -> bool:
        """Simulate sending an event."""
        event_data['timestamp'] = datetime.now().isoformat()
        self.events.append(event_data)
        
        # Call handlers
        for handler in self.handlers:
            try:
                handler(event_data)
            except Exception as e:
                print(f"Handler error: {e}")
        
        return True
    
    def send_batch(self, events: List[Dict[str, Any]]) -> int:
        """Simulate batch send."""
        count = 0
        for event in events:
            if self.send_event(event):
                count += 1
        return count
    
    def start_receiving(self, event_handler: Callable,
                        error_handler: Optional[Callable] = None) -> None:
        """Register an event handler."""
        self.handlers.append(event_handler)
        self._is_running = True
        print("Simulator: Started receiving events")
    
    def stop_receiving(self) -> None:
        """Stop receiving."""
        self._is_running = False
        self.handlers.clear()
    
    def get_events(self) -> List[Dict[str, Any]]:
        """Get all stored events."""
        return self.events.copy()
    
    def clear(self) -> None:
        """Clear stored events."""
        self.events.clear()


def get_event_hub_client(use_simulator: bool = False) -> EventHubClient:
    """
    Get Event Hub client (or simulator for local dev).
    
    Args:
        use_simulator: Use local simulator instead of Azure
        
    Returns:
        Event Hub client or simulator
    """
    if use_simulator or not os.getenv('AZURE_EVENTHUB_CONNECTION_STRING'):
        print("Using Event Hub simulator (no Azure connection)")
        return EventHubSimulator()
    
    return EventHubClient()


if __name__ == "__main__":
    print("Event Hub Module")
    print("=" * 40)
    print("Required environment variables:")
    print("  AZURE_EVENTHUB_CONNECTION_STRING")
    print("  AZURE_EVENTHUB_NAME (optional, default: churn-events)")
    print("  AZURE_STORAGE_CONNECTION_STRING (for checkpointing)")
