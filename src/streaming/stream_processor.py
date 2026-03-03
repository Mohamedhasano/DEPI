"""
Stream Processor Module
=======================
Real-time prediction processing from event streams.
"""

import os
import sys
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional, Callable, List
from queue import Queue
import threading

# Add parent path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from .event_hub import EventHubClient, EventHubSimulator, get_event_hub_client


class StreamProcessor:
    """
    Real-time stream processor for churn predictions.
    
    Features:
        - Process incoming customer events
        - Generate real-time predictions
        - Aggregate streaming metrics
        - Handle backpressure
    """
    
    def __init__(self, model_path: Optional[str] = None,
                 use_simulator: bool = False):
        """
        Initialize stream processor.
        
        Args:
            model_path: Path to prediction model
            use_simulator: Use Event Hub simulator
        """
        self.model_path = model_path
        self.predictor = None
        
        # Event Hub client
        self.event_hub = get_event_hub_client(use_simulator)
        
        # Processing queue
        self.event_queue: Queue = Queue(maxsize=1000)
        
        # Metrics
        self.metrics = {
            'events_received': 0,
            'predictions_made': 0,
            'errors': 0,
            'avg_processing_time_ms': 0,
            'started_at': None
        }
        
        self._is_running = False
        self._processing_thread: Optional[threading.Thread] = None
    
    def _load_predictor(self) -> None:
        """Load prediction model."""
        try:
            from models.predict import ChurnPredictor
            self.predictor = ChurnPredictor(self.model_path)
            print("Predictor loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load predictor: {e}")
            self.predictor = None
    
    def start(self, prediction_callback: Optional[Callable[[Dict], None]] = None) -> None:
        """
        Start the stream processor.
        
        Args:
            prediction_callback: Optional callback for predictions
        """
        print("=" * 60)
        print("STREAM PROCESSOR STARTING")
        print("=" * 60)
        
        # Load predictor
        self._load_predictor()
        
        self._is_running = True
        self.metrics['started_at'] = datetime.now().isoformat()
        
        # Start event handler
        def event_handler(event_data: Dict[str, Any]) -> None:
            self.metrics['events_received'] += 1
            
            try:
                self.event_queue.put(event_data, timeout=1)
            except Exception:
                self.metrics['errors'] += 1
        
        def error_handler(error: Exception) -> None:
            print(f"Stream error: {error}")
            self.metrics['errors'] += 1
        
        # Start receiving events
        self.event_hub.start_receiving(event_handler, error_handler)
        
        # Start processing thread
        self._processing_thread = threading.Thread(
            target=self._process_events,
            args=(prediction_callback,),
            daemon=True
        )
        self._processing_thread.start()
        
        print("Stream processor started")
        print(f"Metrics: {self.metrics}")
    
    def _process_events(self, callback: Optional[Callable] = None) -> None:
        """Process events from the queue."""
        processing_times = []
        
        while self._is_running:
            try:
                # Get event from queue with timeout
                event = self.event_queue.get(timeout=1)
                start_time = time.time()
                
                # Process based on event type
                event_type = event.get('event_type', 'unknown')
                
                if event_type == 'customer_data':
                    result = self._process_customer_event(event)
                elif event_type == 'prediction_request':
                    result = self._process_prediction_request(event)
                else:
                    result = self._process_generic_event(event)
                
                # Calculate processing time
                processing_time = (time.time() - start_time) * 1000
                processing_times.append(processing_time)
                
                # Update average
                if len(processing_times) > 100:
                    processing_times = processing_times[-100:]
                self.metrics['avg_processing_time_ms'] = sum(processing_times) / len(processing_times)
                
                # Callback
                if callback and result:
                    callback(result)
                
            except Exception as e:
                if self._is_running:
                    pass  # Timeout is expected
    
    def _process_customer_event(self, event: Dict[str, Any]) -> Optional[Dict]:
        """Process a customer data event."""
        customer_id = event.get('customer_id')
        data = event.get('data', {})
        
        # If we have enough data, make a prediction
        if self.predictor and self._has_required_features(data):
            try:
                prediction = self.predictor.predict(data)
                self.metrics['predictions_made'] += 1
                
                # Send prediction event
                self.event_hub.send_prediction_event(prediction)
                
                return {
                    'type': 'prediction_result',
                    'customer_id': customer_id,
                    'prediction': prediction,
                    'triggered_by': event.get('event_type')
                }
            except Exception as e:
                self.metrics['errors'] += 1
                print(f"Prediction error: {e}")
        
        return None
    
    def _process_prediction_request(self, event: Dict[str, Any]) -> Optional[Dict]:
        """Process a direct prediction request."""
        if not self.predictor:
            return None
        
        features = event.get('features', event.get('data', {}))
        
        try:
            prediction = self.predictor.predict(features)
            self.metrics['predictions_made'] += 1
            
            return {
                'type': 'prediction_response',
                'request_id': event.get('request_id'),
                'prediction': prediction
            }
        except Exception as e:
            self.metrics['errors'] += 1
            return {
                'type': 'prediction_error',
                'request_id': event.get('request_id'),
                'error': str(e)
            }
    
    def _process_generic_event(self, event: Dict[str, Any]) -> Optional[Dict]:
        """Process a generic event."""
        return {
            'type': 'event_processed',
            'original_type': event.get('event_type'),
            'processed_at': datetime.now().isoformat()
        }
    
    def _has_required_features(self, data: Dict[str, Any]) -> bool:
        """Check if data has required features for prediction."""
        required = ['tenure', 'monthly_charges']
        return all(feat in data for feat in required)
    
    def stop(self) -> None:
        """Stop the stream processor."""
        print("Stopping stream processor...")
        self._is_running = False
        
        self.event_hub.stop_receiving()
        
        if self._processing_thread:
            self._processing_thread.join(timeout=5)
        
        print("Stream processor stopped")
        self._print_metrics()
    
    def _print_metrics(self) -> None:
        """Print processing metrics."""
        print("\n" + "-" * 40)
        print("STREAM PROCESSING METRICS")
        print("-" * 40)
        for key, value in self.metrics.items():
            print(f"  {key}: {value}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics."""
        return self.metrics.copy()
    
    def send_test_event(self, customer_data: Dict[str, Any]) -> bool:
        """
        Send a test event for processing.
        
        Args:
            customer_data: Customer data to process
            
        Returns:
            Success status
        """
        event = {
            'event_type': 'prediction_request',
            'customer_id': customer_data.get('customer_id', 'test'),
            'features': customer_data
        }
        return self.event_hub.send_event(event)


class StreamingPipeline:
    """
    Complete streaming pipeline for real-time predictions.
    """
    
    def __init__(self):
        """Initialize pipeline."""
        self.processor = StreamProcessor(use_simulator=True)
        self.predictions: List[Dict] = []
    
    def run_demo(self, duration_seconds: int = 30) -> None:
        """
        Run a demo of the streaming pipeline.
        
        Args:
            duration_seconds: How long to run
        """
        print("=" * 60)
        print("STREAMING PIPELINE DEMO")
        print("=" * 60)
        
        def on_prediction(result: Dict) -> None:
            self.predictions.append(result)
            print(f"  Prediction: {result}")
        
        # Start processor
        self.processor.start(prediction_callback=on_prediction)
        
        # Simulate some events
        print("\nSending test events...")
        
        test_customers = [
            {
                'customer_id': 'STREAM001',
                'tenure': 6,
                'monthly_charges': 95.0,
                'total_charges': 570.0,
                'complaints_count': 4,
                'payment_delays': 3
            },
            {
                'customer_id': 'STREAM002',
                'tenure': 48,
                'monthly_charges': 55.0,
                'total_charges': 2640.0,
                'complaints_count': 0,
                'payment_delays': 0
            },
            {
                'customer_id': 'STREAM003',
                'tenure': 12,
                'monthly_charges': 80.0,
                'total_charges': 960.0,
                'complaints_count': 2,
                'payment_delays': 1
            }
        ]
        
        for customer in test_customers:
            self.processor.send_test_event(customer)
            time.sleep(1)
        
        print(f"\nProcessing for {duration_seconds} seconds...")
        time.sleep(duration_seconds)
        
        # Stop
        self.processor.stop()
        
        print("\n" + "=" * 60)
        print(f"DEMO COMPLETE - {len(self.predictions)} predictions made")
        print("=" * 60)


def main():
    """Run streaming demo."""
    pipeline = StreamingPipeline()
    pipeline.run_demo(duration_seconds=10)


if __name__ == "__main__":
    main()
