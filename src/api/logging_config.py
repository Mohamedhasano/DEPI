"""
Logging Configuration Module
============================
Setup logging for API and prediction tracking.
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional
from logging.handlers import RotatingFileHandler


def setup_logging(log_dir: Optional[str] = None) -> None:
    """
    Setup logging configuration for the application.
    
    Args:
        log_dir: Directory for log files
    """
    if log_dir is None:
        log_dir = os.path.join(
            os.path.dirname(__file__), '..', '..', 'logs'
        )
    
    os.makedirs(log_dir, exist_ok=True)
    
    # Configure root logger
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                os.path.join(log_dir, 'api.log'),
                maxBytes=10_000_000,  # 10MB
                backupCount=5
            )
        ]
    )
    
    # Create prediction logger
    prediction_logger = logging.getLogger('predictions')
    prediction_logger.setLevel(logging.INFO)
    prediction_handler = RotatingFileHandler(
        os.path.join(log_dir, 'predictions.log'),
        maxBytes=10_000_000,
        backupCount=10
    )
    prediction_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(message)s')
    )
    prediction_logger.addHandler(prediction_handler)


class PredictionLogger:
    """
    Logger for tracking predictions and model behavior.
    
    Features:
        - Log individual predictions
        - Log batch predictions
        - Track prediction distributions
        - Monitor for data drift indicators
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
        
        self.logger = logging.getLogger('predictions')
        self.predictions_file = os.path.join(self.log_dir, 'predictions.jsonl')
        
    def log_prediction(self, prediction: Dict[str, Any]) -> None:
        """
        Log a single prediction result.
        
        Args:
            prediction: Prediction result dictionary
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'single',
            'customer_id': prediction.get('customer_id'),
            'prediction': prediction.get('prediction'),
            'churn_probability': prediction.get('churn_probability'),
            'confidence': prediction.get('confidence'),
            'risk_level': prediction.get('risk_level')
        }
        
        self._write_log(log_entry)
        self.logger.info(
            f"Prediction: customer={log_entry['customer_id']}, "
            f"churn_prob={log_entry['churn_probability']:.4f}, "
            f"risk={log_entry['risk_level']}"
        )
    
    def log_batch_prediction(self, batch_result: Dict[str, Any]) -> None:
        """
        Log a batch prediction result.
        
        Args:
            batch_result: Batch prediction result with summary
        """
        summary = batch_result.get('summary', {})
        
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'batch',
            'total_customers': summary.get('total_customers'),
            'predicted_churn': summary.get('predicted_churn'),
            'predicted_retain': summary.get('predicted_retain'),
            'churn_rate': summary.get('churn_rate'),
            'avg_churn_probability': summary.get('avg_churn_probability'),
            'high_risk_count': summary.get('high_risk_count'),
            'medium_risk_count': summary.get('medium_risk_count'),
            'low_risk_count': summary.get('low_risk_count')
        }
        
        self._write_log(log_entry)
        self.logger.info(
            f"Batch prediction: total={log_entry['total_customers']}, "
            f"churn_rate={log_entry['churn_rate']:.2%}, "
            f"high_risk={log_entry['high_risk_count']}"
        )
    
    def log_api_request(self, endpoint: str, method: str,
                        status_code: int, response_time_ms: float) -> None:
        """
        Log an API request.
        
        Args:
            endpoint: API endpoint called
            method: HTTP method
            status_code: Response status code
            response_time_ms: Response time in milliseconds
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'api_request',
            'endpoint': endpoint,
            'method': method,
            'status_code': status_code,
            'response_time_ms': response_time_ms
        }
        
        self._write_log(log_entry)
    
    def log_model_metrics(self, metrics: Dict[str, float]) -> None:
        """
        Log model performance metrics.
        
        Args:
            metrics: Dictionary of metric names and values
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'model_metrics',
            'metrics': metrics
        }
        
        self._write_log(log_entry)
        self.logger.info(f"Model metrics logged: {metrics}")
    
    def log_drift_alert(self, feature: str, baseline_value: float,
                        current_value: float, drift_score: float) -> None:
        """
        Log a data drift alert.
        
        Args:
            feature: Feature name that drifted
            baseline_value: Baseline distribution value
            current_value: Current distribution value
            drift_score: Calculated drift score
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': 'drift_alert',
            'feature': feature,
            'baseline_value': baseline_value,
            'current_value': current_value,
            'drift_score': drift_score
        }
        
        self._write_log(log_entry)
        self.logger.warning(
            f"DRIFT ALERT: feature={feature}, "
            f"baseline={baseline_value:.4f}, "
            f"current={current_value:.4f}, "
            f"drift={drift_score:.4f}"
        )
    
    def _write_log(self, entry: Dict[str, Any]) -> None:
        """Write log entry to JSONL file."""
        try:
            with open(self.predictions_file, 'a') as f:
                f.write(json.dumps(entry) + '\n')
        except Exception as e:
            self.logger.error(f"Failed to write log: {e}")
    
    def get_recent_predictions(self, n: int = 100) -> list:
        """
        Get the most recent predictions from the log.
        
        Args:
            n: Number of recent predictions to retrieve
            
        Returns:
            List of recent prediction log entries
        """
        if not os.path.exists(self.predictions_file):
            return []
        
        entries = []
        try:
            with open(self.predictions_file, 'r') as f:
                for line in f:
                    if line.strip():
                        entries.append(json.loads(line))
        except Exception as e:
            self.logger.error(f"Failed to read predictions log: {e}")
            return []
        
        # Return last n entries
        return entries[-n:]
    
    def get_prediction_stats(self) -> Dict[str, Any]:
        """
        Calculate statistics from prediction logs.
        
        Returns:
            Dictionary with prediction statistics
        """
        entries = self.get_recent_predictions(1000)
        
        if not entries:
            return {'total_predictions': 0}
        
        single_preds = [e for e in entries if e.get('type') == 'single']
        batch_preds = [e for e in entries if e.get('type') == 'batch']
        
        stats = {
            'total_single_predictions': len(single_preds),
            'total_batch_predictions': len(batch_preds),
            'total_predictions': len(entries),
        }
        
        if single_preds:
            churn_probs = [e.get('churn_probability', 0) for e in single_preds]
            stats['avg_churn_probability'] = sum(churn_probs) / len(churn_probs)
            stats['high_risk_predictions'] = sum(
                1 for e in single_preds if e.get('risk_level') == 'High'
            )
        
        return stats


if __name__ == "__main__":
    # Test logging
    setup_logging()
    logger = PredictionLogger()
    
    # Test single prediction log
    test_prediction = {
        'customer_id': 'TEST001',
        'prediction': 1,
        'churn_probability': 0.75,
        'confidence': 0.75,
        'risk_level': 'High'
    }
    logger.log_prediction(test_prediction)
    
    # Test batch prediction log
    test_batch = {
        'summary': {
            'total_customers': 100,
            'predicted_churn': 25,
            'predicted_retain': 75,
            'churn_rate': 0.25,
            'avg_churn_probability': 0.35,
            'high_risk_count': 15,
            'medium_risk_count': 30,
            'low_risk_count': 55
        }
    }
    logger.log_batch_prediction(test_batch)
    
    print("Logging test complete!")
    print(f"Logs written to: {logger.log_dir}")
