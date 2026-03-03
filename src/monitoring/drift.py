"""
Model Drift Detection Module
============================
Detect data drift and model performance degradation.
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
from scipy import stats


class DriftDetector:
    """
    Detect data drift in features used for churn prediction.
    
    Methods:
        - Statistical tests (KS test, Chi-square)
        - Distribution comparison
        - Threshold-based alerting
    """
    
    def __init__(self, baseline_data: Optional[pd.DataFrame] = None,
                 threshold: float = 0.1):
        """
        Initialize the drift detector.
        
        Args:
            baseline_data: Reference dataset for comparison
            threshold: P-value threshold for drift detection
        """
        self.baseline_data = baseline_data
        self.threshold = threshold
        self.baseline_stats: Dict[str, Dict[str, float]] = {}
        self.numeric_features: List[str] = []
        self.categorical_features: List[str] = []
        
        if baseline_data is not None:
            self.set_baseline(baseline_data)
    
    def set_baseline(self, df: pd.DataFrame) -> None:
        """
        Set baseline data for drift comparison.
        
        Args:
            df: Baseline DataFrame
        """
        self.baseline_data = df.copy()
        
        # Identify feature types
        self.numeric_features = df.select_dtypes(
            include=['int64', 'float64', 'int32', 'float32']
        ).columns.tolist()
        
        self.categorical_features = df.select_dtypes(
            include=['object', 'category']
        ).columns.tolist()
        
        # Calculate baseline statistics
        self._calculate_baseline_stats()
        
        print(f"Baseline set with {len(df)} records")
        print(f"  Numeric features: {len(self.numeric_features)}")
        print(f"  Categorical features: {len(self.categorical_features)}")
    
    def _calculate_baseline_stats(self) -> None:
        """Calculate statistical summaries for baseline data."""
        if self.baseline_data is None:
            return
        
        for col in self.numeric_features:
            if col in self.baseline_data.columns:
                data = self.baseline_data[col].dropna()
                self.baseline_stats[col] = {
                    'mean': float(data.mean()),
                    'std': float(data.std()),
                    'median': float(data.median()),
                    'min': float(data.min()),
                    'max': float(data.max()),
                    'q25': float(data.quantile(0.25)),
                    'q75': float(data.quantile(0.75))
                }
        
        for col in self.categorical_features:
            if col in self.baseline_data.columns:
                value_counts = self.baseline_data[col].value_counts(normalize=True)
                self.baseline_stats[col] = {
                    'distribution': value_counts.to_dict(),
                    'mode': value_counts.index[0] if len(value_counts) > 0 else None,
                    'unique_count': len(value_counts)
                }
    
    def detect_drift(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect drift between baseline and current data.
        
        Args:
            current_data: New data to compare against baseline
            
        Returns:
            Dictionary with drift detection results
        """
        if self.baseline_data is None:
            raise ValueError("Baseline data not set. Call set_baseline() first.")
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'total_features_checked': 0,
            'drifted_features': [],
            'drift_details': {},
            'overall_drift_score': 0.0
        }
        
        drift_scores = []
        
        # Check numeric features
        for col in self.numeric_features:
            if col in current_data.columns and col in self.baseline_data.columns:
                drift_result = self._check_numeric_drift(col, current_data[col])
                results['drift_details'][col] = drift_result
                results['total_features_checked'] += 1
                
                if drift_result['is_drifted']:
                    results['drifted_features'].append(col)
                
                drift_scores.append(drift_result['drift_score'])
        
        # Check categorical features
        for col in self.categorical_features:
            if col in current_data.columns and col in self.baseline_data.columns:
                drift_result = self._check_categorical_drift(col, current_data[col])
                results['drift_details'][col] = drift_result
                results['total_features_checked'] += 1
                
                if drift_result['is_drifted']:
                    results['drifted_features'].append(col)
                
                drift_scores.append(drift_result['drift_score'])
        
        # Calculate overall drift score
        if drift_scores:
            results['overall_drift_score'] = float(np.mean(drift_scores))
        
        results['drift_detected'] = len(results['drifted_features']) > 0
        
        return results
    
    def _check_numeric_drift(self, feature: str, 
                             current_values: pd.Series) -> Dict[str, Any]:
        """
        Check drift for a numeric feature using KS test.
        
        Args:
            feature: Feature name
            current_values: Current feature values
            
        Returns:
            Drift detection result
        """
        baseline_values = self.baseline_data[feature].dropna()
        current_values = current_values.dropna()
        
        # Kolmogorov-Smirnov test
        ks_statistic, p_value = stats.ks_2samp(baseline_values, current_values)
        
        # Calculate statistics
        baseline_mean = baseline_values.mean()
        current_mean = current_values.mean()
        mean_diff_pct = abs(current_mean - baseline_mean) / (baseline_mean + 1e-10) * 100
        
        return {
            'feature_type': 'numeric',
            'test': 'ks_test',
            'statistic': float(ks_statistic),
            'p_value': float(p_value),
            'is_drifted': p_value < self.threshold,
            'drift_score': float(ks_statistic),
            'baseline_mean': float(baseline_mean),
            'current_mean': float(current_mean),
            'mean_diff_percent': float(mean_diff_pct)
        }
    
    def _check_categorical_drift(self, feature: str,
                                  current_values: pd.Series) -> Dict[str, Any]:
        """
        Check drift for a categorical feature using Chi-square test.
        
        Args:
            feature: Feature name
            current_values: Current feature values
            
        Returns:
            Drift detection result
        """
        baseline_dist = self.baseline_data[feature].value_counts(normalize=True)
        current_dist = current_values.value_counts(normalize=True)
        
        # Align distributions
        all_categories = set(baseline_dist.index) | set(current_dist.index)
        
        baseline_aligned = [baseline_dist.get(cat, 0) for cat in all_categories]
        current_aligned = [current_dist.get(cat, 0) for cat in all_categories]
        
        # Chi-square test (using counts, not proportions)
        baseline_counts = self.baseline_data[feature].value_counts()
        current_counts = current_values.value_counts()
        
        baseline_counts_aligned = [baseline_counts.get(cat, 0) for cat in all_categories]
        current_counts_aligned = [current_counts.get(cat, 0) for cat in all_categories]
        
        # Add small value to avoid division by zero
        baseline_counts_aligned = [max(c, 1) for c in baseline_counts_aligned]
        
        try:
            chi2, p_value = stats.chisquare(
                current_counts_aligned,
                f_exp=baseline_counts_aligned
            )
        except Exception:
            chi2, p_value = 0, 1.0
        
        # Calculate Jensen-Shannon divergence as drift score
        js_divergence = self._jensen_shannon_divergence(
            np.array(baseline_aligned) + 1e-10,
            np.array(current_aligned) + 1e-10
        )
        
        return {
            'feature_type': 'categorical',
            'test': 'chi_square',
            'statistic': float(chi2),
            'p_value': float(p_value),
            'is_drifted': p_value < self.threshold,
            'drift_score': float(js_divergence),
            'new_categories': list(set(current_dist.index) - set(baseline_dist.index))
        }
    
    def _jensen_shannon_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """Calculate Jensen-Shannon divergence between two distributions."""
        m = 0.5 * (p + q)
        return float(0.5 * (stats.entropy(p, m) + stats.entropy(q, m)))
    
    def get_drift_summary(self, drift_results: Dict[str, Any]) -> str:
        """
        Generate human-readable drift summary.
        
        Args:
            drift_results: Results from detect_drift()
            
        Returns:
            Summary string
        """
        lines = [
            "=" * 60,
            "DRIFT DETECTION SUMMARY",
            "=" * 60,
            f"Timestamp: {drift_results['timestamp']}",
            f"Features checked: {drift_results['total_features_checked']}",
            f"Drifted features: {len(drift_results['drifted_features'])}",
            f"Overall drift score: {drift_results['overall_drift_score']:.4f}",
            ""
        ]
        
        if drift_results['drifted_features']:
            lines.append("DRIFTED FEATURES:")
            for feature in drift_results['drifted_features']:
                details = drift_results['drift_details'][feature]
                lines.append(f"  - {feature}:")
                lines.append(f"      Score: {details['drift_score']:.4f}")
                lines.append(f"      P-value: {details['p_value']:.4f}")
        else:
            lines.append("No significant drift detected.")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def save_baseline(self, filepath: str) -> None:
        """
        Save baseline statistics to file.
        
        Args:
            filepath: Path to save baseline
        """
        save_data = {
            'baseline_stats': self.baseline_stats,
            'numeric_features': self.numeric_features,
            'categorical_features': self.categorical_features,
            'threshold': self.threshold,
            'created_at': datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"Baseline saved to {filepath}")
    
    @classmethod
    def load_baseline(cls, filepath: str) -> 'DriftDetector':
        """
        Load baseline from file.
        
        Args:
            filepath: Path to baseline file
            
        Returns:
            DriftDetector with loaded baseline
        """
        with open(filepath, 'r') as f:
            save_data = json.load(f)
        
        detector = cls(threshold=save_data['threshold'])
        detector.baseline_stats = save_data['baseline_stats']
        detector.numeric_features = save_data['numeric_features']
        detector.categorical_features = save_data['categorical_features']
        
        return detector


class ModelPerformanceMonitor:
    """
    Monitor model performance over time.
    """
    
    def __init__(self, window_size: int = 1000):
        """
        Initialize performance monitor.
        
        Args:
            window_size: Number of predictions to track
        """
        self.window_size = window_size
        self.predictions: List[Dict[str, Any]] = []
        self.performance_history: List[Dict[str, Any]] = []
    
    def add_prediction(self, prediction: Dict[str, Any], 
                       actual: Optional[int] = None) -> None:
        """
        Add a prediction to the monitor.
        
        Args:
            prediction: Prediction result
            actual: Actual outcome (if known)
        """
        entry = {
            'timestamp': datetime.now().isoformat(),
            'churn_probability': prediction.get('churn_probability'),
            'prediction': prediction.get('prediction'),
            'confidence': prediction.get('confidence'),
            'actual': actual
        }
        
        self.predictions.append(entry)
        
        # Keep only recent predictions
        if len(self.predictions) > self.window_size:
            self.predictions = self.predictions[-self.window_size:]
    
    def calculate_metrics(self) -> Dict[str, Any]:
        """
        Calculate performance metrics from tracked predictions.
        
        Returns:
            Dictionary of metrics
        """
        if not self.predictions:
            return {'message': 'No predictions tracked yet'}
        
        probs = [p['churn_probability'] for p in self.predictions]
        preds = [p['prediction'] for p in self.predictions]
        actuals = [p['actual'] for p in self.predictions if p['actual'] is not None]
        
        metrics = {
            'total_predictions': len(self.predictions),
            'avg_churn_probability': float(np.mean(probs)),
            'std_churn_probability': float(np.std(probs)),
            'prediction_rate': float(np.mean(preds)),
            'avg_confidence': float(np.mean([p['confidence'] for p in self.predictions]))
        }
        
        # Calculate accuracy if we have actual outcomes
        if len(actuals) >= 10:
            preds_with_actuals = [
                (p['prediction'], p['actual']) 
                for p in self.predictions 
                if p['actual'] is not None
            ]
            correct = sum(1 for p, a in preds_with_actuals if p == a)
            metrics['observed_accuracy'] = correct / len(preds_with_actuals)
        
        return metrics


if __name__ == "__main__":
    # Example usage
    print("Drift Detection Demo")
    print("=" * 60)
    
    # Load sample data
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
    train_path = os.path.join(data_path, 'processed', 'train_data.csv')
    test_path = os.path.join(data_path, 'processed', 'test_data.csv')
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        # Initialize detector with training data as baseline
        detector = DriftDetector(baseline_data=train_df, threshold=0.05)
        
        # Check for drift in test data
        results = detector.detect_drift(test_df)
        
        # Print summary
        print(detector.get_drift_summary(results))
    else:
        print("Sample data not found. Run preprocessing pipeline first.")
