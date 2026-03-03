"""
Model Evaluation Module
=======================
Comprehensive model evaluation and performance metrics.
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report, average_precision_score
)

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from .predict import ChurnPredictor


class ModelEvaluator:
    """
    Comprehensive model evaluator for churn prediction.
    
    Features:
        - Classification metrics
        - ROC and PR curves
        - Confusion matrix analysis
        - Threshold optimization
        - Report generation
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the evaluator.
        
        Args:
            model_path: Path to saved model file
        """
        self.predictor = ChurnPredictor(model_path)
        self.evaluation_results: Dict[str, Any] = {}
        
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series,
                 threshold: float = 0.5) -> Dict[str, Any]:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            threshold: Classification threshold
            
        Returns:
            Dictionary of evaluation metrics
        """
        print("=" * 60)
        print("MODEL EVALUATION")
        print("=" * 60)
        
        # Get predictions
        y_proba = self._get_probabilities(X_test)
        y_pred = (y_proba >= threshold).astype(int)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_proba)
        
        # Confusion matrix analysis
        cm_analysis = self._analyze_confusion_matrix(y_test, y_pred)
        
        # Threshold analysis
        threshold_analysis = self._analyze_thresholds(y_test, y_proba)
        
        # Compile results
        self.evaluation_results = {
            'metrics': metrics,
            'confusion_matrix': cm_analysis,
            'threshold_analysis': threshold_analysis,
            'test_size': len(y_test),
            'evaluated_at': datetime.now().isoformat(),
            'threshold_used': threshold
        }
        
        # Print summary
        self._print_evaluation_summary()
        
        return self.evaluation_results
    
    def _get_probabilities(self, X: pd.DataFrame) -> np.ndarray:
        """Get probability predictions from model."""
        df_features = self.predictor._prepare_features(X)
        return self.predictor.model.predict_proba(df_features)[:, 1]
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray,
                          y_proba: np.ndarray) -> Dict[str, float]:
        """Calculate classification metrics."""
        return {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1_score': float(f1_score(y_true, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_true, y_proba)),
            'average_precision': float(average_precision_score(y_true, y_proba)),
            'specificity': float(self._calculate_specificity(y_true, y_pred))
        }
    
    def _calculate_specificity(self, y_true: pd.Series, y_pred: np.ndarray) -> float:
        """Calculate specificity (true negative rate)."""
        cm = confusion_matrix(y_true, y_pred)
        tn, fp = cm[0, 0], cm[0, 1]
        return tn / (tn + fp) if (tn + fp) > 0 else 0
    
    def _analyze_confusion_matrix(self, y_true: pd.Series, 
                                   y_pred: np.ndarray) -> Dict[str, Any]:
        """Analyze confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        tn, fp, fn, tp = cm.ravel()
        
        return {
            'matrix': cm.tolist(),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'total_actual_positive': int(tp + fn),
            'total_actual_negative': int(tn + fp),
            'total_predicted_positive': int(tp + fp),
            'total_predicted_negative': int(tn + fn)
        }
    
    def _analyze_thresholds(self, y_true: pd.Series, 
                            y_proba: np.ndarray) -> Dict[str, Any]:
        """Analyze different classification thresholds."""
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        results = []
        
        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)
            results.append({
                'threshold': thresh,
                'precision': float(precision_score(y_true, y_pred, zero_division=0)),
                'recall': float(recall_score(y_true, y_pred, zero_division=0)),
                'f1': float(f1_score(y_true, y_pred, zero_division=0)),
                'predicted_positive_rate': float(y_pred.mean())
            })
        
        # Find optimal threshold (maximize F1)
        optimal = max(results, key=lambda x: x['f1'])
        
        return {
            'threshold_results': results,
            'optimal_threshold': optimal['threshold'],
            'optimal_f1': optimal['f1']
        }
    
    def _print_evaluation_summary(self) -> None:
        """Print evaluation summary to console."""
        metrics = self.evaluation_results['metrics']
        cm = self.evaluation_results['confusion_matrix']
        
        print("\n" + "-" * 40)
        print("CLASSIFICATION METRICS")
        print("-" * 40)
        print(f"  Accuracy:          {metrics['accuracy']:.4f}")
        print(f"  Precision:         {metrics['precision']:.4f}")
        print(f"  Recall:            {metrics['recall']:.4f}")
        print(f"  F1 Score:          {metrics['f1_score']:.4f}")
        print(f"  ROC AUC:           {metrics['roc_auc']:.4f}")
        print(f"  Avg Precision:     {metrics['average_precision']:.4f}")
        print(f"  Specificity:       {metrics['specificity']:.4f}")
        
        print("\n" + "-" * 40)
        print("CONFUSION MATRIX")
        print("-" * 40)
        print(f"                  Predicted")
        print(f"                  Retain  Churn")
        print(f"  Actual Retain   {cm['true_negatives']:5d}  {cm['false_positives']:5d}")
        print(f"  Actual Churn    {cm['false_negatives']:5d}  {cm['true_positives']:5d}")
        
        thresh = self.evaluation_results['threshold_analysis']
        print("\n" + "-" * 40)
        print("THRESHOLD OPTIMIZATION")
        print("-" * 40)
        print(f"  Optimal threshold: {thresh['optimal_threshold']:.2f}")
        print(f"  Optimal F1 score:  {thresh['optimal_f1']:.4f}")
    
    def get_classification_report(self, X_test: pd.DataFrame, 
                                  y_test: pd.Series,
                                  threshold: float = 0.5) -> str:
        """
        Get sklearn classification report.
        
        Args:
            X_test: Test features
            y_test: Test labels
            threshold: Classification threshold
            
        Returns:
            Classification report string
        """
        y_proba = self._get_probabilities(X_test)
        y_pred = (y_proba >= threshold).astype(int)
        
        return classification_report(
            y_test, y_pred,
            target_names=['Retain', 'Churn']
        )
    
    def get_roc_curve_data(self, X_test: pd.DataFrame, 
                           y_test: pd.Series) -> Dict[str, Any]:
        """
        Get ROC curve data for plotting.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with FPR, TPR, and thresholds
        """
        y_proba = self._get_probabilities(X_test)
        fpr, tpr, thresholds = roc_curve(y_test, y_proba)
        
        return {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist(),
            'auc': float(roc_auc_score(y_test, y_proba))
        }
    
    def get_precision_recall_curve_data(self, X_test: pd.DataFrame,
                                        y_test: pd.Series) -> Dict[str, Any]:
        """
        Get Precision-Recall curve data for plotting.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with precision, recall, and thresholds
        """
        y_proba = self._get_probabilities(X_test)
        precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
        
        return {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'thresholds': thresholds.tolist(),
            'average_precision': float(average_precision_score(y_test, y_proba))
        }
    
    def save_evaluation_report(self, filepath: Optional[str] = None) -> str:
        """
        Save evaluation results to JSON file.
        
        Args:
            filepath: Output file path
            
        Returns:
            Path to saved report
        """
        if not self.evaluation_results:
            raise ValueError("No evaluation results. Run evaluate() first.")
        
        if filepath is None:
            filepath = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed',
                'evaluation_report.json'
            )
        
        with open(filepath, 'w') as f:
            json.dump(self.evaluation_results, f, indent=2)
        
        print(f"\nEvaluation report saved to {filepath}")
        return filepath


def main():
    """Main entry point for model evaluation."""
    print("=" * 60)
    print("TELECOM CHURN - MODEL EVALUATION")
    print("=" * 60)
    
    # Load test data
    test_path = os.path.join(
        os.path.dirname(__file__), '..', '..', 'data', 'processed', 'test_data.csv'
    )
    
    if not os.path.exists(test_path):
        print(f"Test data not found at {test_path}")
        print("Please run the preprocessing pipeline first.")
        return
    
    test_df = pd.read_csv(test_path)
    
    # Prepare features
    exclude_cols = ['customer_id', 'churn', 'tenure_group', 'charges_category']
    feature_cols = [col for col in test_df.columns 
                   if col not in exclude_cols 
                   and test_df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    X_test = test_df[feature_cols]
    y_test = test_df['churn']
    
    print(f"\nTest data shape: {X_test.shape}")
    print(f"Actual churn rate: {y_test.mean():.2%}")
    
    # Evaluate
    evaluator = ModelEvaluator()
    results = evaluator.evaluate(X_test, y_test)
    
    # Print classification report
    print("\n" + "-" * 40)
    print("CLASSIFICATION REPORT")
    print("-" * 40)
    print(evaluator.get_classification_report(X_test, y_test))
    
    # Save report
    evaluator.save_evaluation_report()
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
