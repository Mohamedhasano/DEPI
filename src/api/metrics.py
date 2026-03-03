"""
Prometheus Metrics for Churn Prediction API
============================================
Exposes metrics for monitoring with Prometheus/Grafana.
"""

import time
from functools import wraps
from typing import Callable, Any

from prometheus_client import (
    Counter, Histogram, Gauge, Info,
    generate_latest, CONTENT_TYPE_LATEST,
    CollectorRegistry, multiprocess, REGISTRY
)
from fastapi import Response


# =============================================================================
# Metrics Registry
# =============================================================================

# Prediction counters
PREDICTIONS_TOTAL = Counter(
    'predictions_total',
    'Total number of predictions made',
    ['endpoint', 'status']
)

PREDICTIONS_BY_RISK = Counter(
    'predictions_by_risk',
    'Predictions grouped by risk level',
    ['risk_level']
)

# Latency histogram
PREDICTION_LATENCY = Histogram(
    'prediction_latency_seconds',
    'Time spent processing prediction requests',
    ['endpoint'],
    buckets=(0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0)
)

# Error counter
PREDICTION_ERRORS = Counter(
    'prediction_errors_total',
    'Total number of prediction errors',
    ['endpoint', 'error_type']
)

# Gauges for current state
CHURN_RATE_GAUGE = Gauge(
    'churn_rate_gauge',
    'Current average churn rate from predictions'
)

HIGH_RISK_CUSTOMERS_GAUGE = Gauge(
    'high_risk_customers_gauge',
    'Current number of high-risk customers identified'
)

MODEL_ACCURACY_GAUGE = Gauge(
    'model_accuracy_gauge',
    'Current model accuracy'
)

MODEL_DRIFT_SCORE = Gauge(
    'model_drift_score',
    'Current model drift score'
)

# Model info
MODEL_INFO = Info(
    'model',
    'Information about the loaded model'
)

# Batch processing metrics
BATCH_SIZE_HISTOGRAM = Histogram(
    'batch_prediction_size',
    'Distribution of batch prediction sizes',
    buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000)
)


# =============================================================================
# Metric Decorators
# =============================================================================

def track_prediction_latency(endpoint: str):
    """Decorator to track prediction latency."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> Any:
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                PREDICTIONS_TOTAL.labels(endpoint=endpoint, status='success').inc()
                return result
            except Exception as e:
                PREDICTIONS_TOTAL.labels(endpoint=endpoint, status='error').inc()
                PREDICTION_ERRORS.labels(
                    endpoint=endpoint, 
                    error_type=type(e).__name__
                ).inc()
                raise
            finally:
                latency = time.time() - start_time
                PREDICTION_LATENCY.labels(endpoint=endpoint).observe(latency)
        return wrapper
    return decorator


def track_sync_latency(endpoint: str):
    """Decorator for sync functions to track latency."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                PREDICTIONS_TOTAL.labels(endpoint=endpoint, status='success').inc()
                return result
            except Exception as e:
                PREDICTIONS_TOTAL.labels(endpoint=endpoint, status='error').inc()
                PREDICTION_ERRORS.labels(
                    endpoint=endpoint,
                    error_type=type(e).__name__
                ).inc()
                raise
            finally:
                latency = time.time() - start_time
                PREDICTION_LATENCY.labels(endpoint=endpoint).observe(latency)
        return wrapper
    return decorator


# =============================================================================
# Metric Update Functions
# =============================================================================

def update_risk_metrics(risk_level: str):
    """Update risk-related metrics after a prediction."""
    PREDICTIONS_BY_RISK.labels(risk_level=risk_level.lower()).inc()
    
    if risk_level.lower() == 'high':
        HIGH_RISK_CUSTOMERS_GAUGE.inc()


def update_churn_rate(churn_probability: float):
    """Update the churn rate gauge with exponential moving average."""
    # Simple update - in production, use proper EMA
    current = CHURN_RATE_GAUGE._value.get()
    if current == 0:
        CHURN_RATE_GAUGE.set(churn_probability)
    else:
        # Exponential moving average with alpha=0.1
        new_value = 0.9 * current + 0.1 * churn_probability
        CHURN_RATE_GAUGE.set(new_value)


def set_model_info(model_type: str, features: int, accuracy: float):
    """Set model information metrics."""
    MODEL_INFO.info({
        'type': model_type,
        'features': str(features),
        'version': '1.0.0'
    })
    MODEL_ACCURACY_GAUGE.set(accuracy)


def update_batch_metrics(batch_size: int):
    """Update batch processing metrics."""
    BATCH_SIZE_HISTOGRAM.observe(batch_size)


def set_drift_score(score: float):
    """Set the current model drift score."""
    MODEL_DRIFT_SCORE.set(score)


# =============================================================================
# Metrics Endpoint
# =============================================================================

def get_metrics() -> Response:
    """Generate Prometheus metrics response."""
    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST
    )


# =============================================================================
# Utility Functions
# =============================================================================

def reset_metrics():
    """Reset all metrics (for testing)."""
    # Note: In production, be careful with resetting metrics
    CHURN_RATE_GAUGE.set(0)
    HIGH_RISK_CUSTOMERS_GAUGE.set(0)


def get_current_metrics_summary() -> dict:
    """Get a summary of current metrics for debugging."""
    return {
        'churn_rate': CHURN_RATE_GAUGE._value.get(),
        'high_risk_count': HIGH_RISK_CUSTOMERS_GAUGE._value.get(),
        'model_accuracy': MODEL_ACCURACY_GAUGE._value.get(),
        'drift_score': MODEL_DRIFT_SCORE._value.get()
    }
