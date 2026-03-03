"""
Monitoring Logger Module
========================
Extended logging for monitoring and alerting.
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List
from logging.handlers import RotatingFileHandler


class PredictionLogger:
    """
    Comprehensive logger for prediction monitoring.
    
    Extends the API logging with additional monitoring capabilities.
    """
    
    def __init__(self, log_dir: Optional[str] = None):
        """
        Initialize the prediction logger.
        
        Args:
            log_dir: Directory for log files
        """
        if log_dir is None:
            self.log_dir = os.path.join(
                os.path.dirname(__file__), '..', '..', 'logs'
            )
        else:
            self.log_dir = log_dir
            
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        # Prediction tracking
        self.predictions_file = os.path.join(self.log_dir, 'predictions.jsonl')
        self.alerts_file = os.path.join(self.log_dir, 'drift_alerts.log')
    
    def _setup_logging(self) -> None:
        """Setup logging handlers."""
        # Main logger
        self.logger = logging.getLogger('monitoring')
        self.logger.setLevel(logging.INFO)
        
        # Prevent duplicate handlers
        if not self.logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_formatter)
            self.logger.addHandler(console_handler)
            
            # File handler
            file_handler = RotatingFileHandler(
                os.path.join(self.log_dir, 'monitoring.log'),
                maxBytes=10_000_000,
                backupCount=5
            )
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(console_formatter)
            self.logger.addHandler(file_handler)
    
    def log_prediction(self, prediction: Dict[str, Any]) -> None:
        """Log a single prediction."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'prediction',
            **prediction
        }
        self._write_jsonl(entry)
        self.logger.info(
            f"Prediction logged: {prediction.get('customer_id')} - "
            f"Churn prob: {prediction.get('churn_probability', 0):.4f}"
        )
    
    def log_batch_prediction(self, batch_result: Dict[str, Any]) -> None:
        """Log batch prediction summary."""
        summary = batch_result.get('summary', {})
        entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'batch_prediction',
            'summary': summary
        }
        self._write_jsonl(entry)
        self.logger.info(
            f"Batch prediction: {summary.get('total_customers', 0)} customers, "
            f"Churn rate: {summary.get('churn_rate', 0):.2%}"
        )
    
    def log_drift_detection(self, drift_results: Dict[str, Any]) -> None:
        """Log drift detection results."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'drift_detection',
            'drift_detected': drift_results.get('drift_detected', False),
            'drifted_features': drift_results.get('drifted_features', []),
            'overall_score': drift_results.get('overall_drift_score', 0)
        }
        self._write_jsonl(entry)
        
        if drift_results.get('drift_detected'):
            self.logger.warning(
                f"DRIFT DETECTED: {len(drift_results.get('drifted_features', []))} features - "
                f"Score: {drift_results.get('overall_drift_score', 0):.4f}"
            )
            self._write_alert(drift_results)
        else:
            self.logger.info("No drift detected")
    
    def log_model_metrics(self, metrics: Dict[str, float]) -> None:
        """Log model performance metrics."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'model_metrics',
            'metrics': metrics
        }
        self._write_jsonl(entry)
        self.logger.info(f"Model metrics: {metrics}")
    
    def log_alert(self, alert_type: str, message: str, 
                  severity: str = 'warning',
                  details: Optional[Dict[str, Any]] = None) -> None:
        """Log a custom alert."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'alert',
            'alert_type': alert_type,
            'message': message,
            'severity': severity,
            'details': details or {}
        }
        self._write_jsonl(entry)
        
        log_method = getattr(self.logger, severity, self.logger.warning)
        log_method(f"ALERT [{alert_type}]: {message}")
    
    def _write_jsonl(self, entry: Dict[str, Any]) -> None:
        """Write entry to JSONL file."""
        try:
            with open(self.predictions_file, 'a') as f:
                f.write(json.dumps(entry) + '\n')
        except Exception as e:
            self.logger.error(f"Failed to write log entry: {e}")
    
    def _write_alert(self, drift_results: Dict[str, Any]) -> None:
        """Write drift alert to alerts file."""
        try:
            with open(self.alerts_file, 'a') as f:
                f.write(f"\n{'='*60}\n")
                f.write(f"DRIFT ALERT - {datetime.now().isoformat()}\n")
                f.write(f"{'='*60}\n")
                f.write(f"Overall Score: {drift_results.get('overall_drift_score', 0):.4f}\n")
                f.write(f"Drifted Features:\n")
                for feature in drift_results.get('drifted_features', []):
                    details = drift_results.get('drift_details', {}).get(feature, {})
                    f.write(f"  - {feature}: score={details.get('drift_score', 0):.4f}\n")
                f.write(f"{'='*60}\n")
        except Exception as e:
            self.logger.error(f"Failed to write alert: {e}")
    
    def get_recent_logs(self, log_type: Optional[str] = None,
                        limit: int = 100) -> List[Dict[str, Any]]:
        """
        Retrieve recent log entries.
        
        Args:
            log_type: Filter by log type (prediction, drift_detection, etc.)
            limit: Maximum entries to return
            
        Returns:
            List of log entries
        """
        if not os.path.exists(self.predictions_file):
            return []
        
        entries = []
        try:
            with open(self.predictions_file, 'r') as f:
                for line in f:
                    if line.strip():
                        entry = json.loads(line)
                        if log_type is None or entry.get('type') == log_type:
                            entries.append(entry)
        except Exception as e:
            self.logger.error(f"Failed to read logs: {e}")
        
        return entries[-limit:]
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Calculate statistics from logs.
        
        Returns:
            Statistics dictionary
        """
        logs = self.get_recent_logs(limit=10000)
        
        if not logs:
            return {'total_entries': 0}
        
        predictions = [l for l in logs if l.get('type') == 'prediction']
        batches = [l for l in logs if l.get('type') == 'batch_prediction']
        drifts = [l for l in logs if l.get('type') == 'drift_detection']
        alerts = [l for l in logs if l.get('type') == 'alert']
        
        stats = {
            'total_entries': len(logs),
            'total_predictions': len(predictions),
            'total_batch_predictions': len(batches),
            'total_drift_checks': len(drifts),
            'drift_alerts': sum(1 for d in drifts if d.get('drift_detected')),
            'total_alerts': len(alerts)
        }
        
        if predictions:
            churn_probs = [p.get('churn_probability', 0) for p in predictions]
            stats['avg_churn_probability'] = sum(churn_probs) / len(churn_probs)
        
        return stats


if __name__ == "__main__":
    # Test the logger
    logger = PredictionLogger()
    
    # Log a test prediction
    logger.log_prediction({
        'customer_id': 'TEST001',
        'prediction': 1,
        'churn_probability': 0.75,
        'confidence': 0.75,
        'risk_level': 'High'
    })
    
    # Log test drift
    logger.log_drift_detection({
        'drift_detected': True,
        'drifted_features': ['tenure', 'monthly_charges'],
        'overall_drift_score': 0.15,
        'drift_details': {
            'tenure': {'drift_score': 0.12},
            'monthly_charges': {'drift_score': 0.18}
        }
    })
    
    # Print statistics
    print("\nLog Statistics:")
    stats = logger.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
