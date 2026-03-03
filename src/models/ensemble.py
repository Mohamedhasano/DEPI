"""
Ensemble Model for Churn Prediction
====================================
Combines XGBoost and Deep Learning models for improved predictions.

Features:
- Weighted averaging
- Stacking ensemble
- Model comparison utilities
- Automatic weight optimization
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime

import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)
from sklearn.linear_model import LogisticRegression


class EnsemblePredictor:
    """
    Ensemble predictor combining XGBoost and Deep Learning models.
    
    Strategies:
        - 'average': Simple averaging of probabilities
        - 'weighted': Weighted average based on validation performance
        - 'stacking': Meta-learner trained on base model predictions
    """
    
    def __init__(self, model_dir: Optional[str] = None):
        """
        Initialize ensemble predictor.
        
        Args:
            model_dir: Directory containing trained models
        """
        if model_dir is None:
            self.model_dir = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed'
            )
        else:
            self.model_dir = model_dir
        
        self.xgb_model = None
        self.dl_model = None
        self.meta_learner = None
        self.weights = {'xgboost': 0.5, 'deep_learning': 0.5}
        self.feature_names: List[str] = []
        self.is_fitted = False
    
    def load_models(self) -> bool:
        """
        Load trained XGBoost and Deep Learning models.
        
        Returns:
            True if both models loaded successfully
        """
        print("Loading ensemble models...")
        
        # Load XGBoost model
        xgb_path = os.path.join(self.model_dir, 'churn_model.joblib')
        if os.path.exists(xgb_path):
            model_data = joblib.load(xgb_path)
            self.xgb_model = model_data['model']
            self.feature_names = model_data.get('feature_names', [])
            print(f"  ✓ XGBoost model loaded from {xgb_path}")
        else:
            print(f"  ✗ XGBoost model not found at {xgb_path}")
            return False
        
        # Load Deep Learning model
        dl_path = os.path.join(self.model_dir, 'deep_learning_model.pt')
        if os.path.exists(dl_path):
            try:
                from .deep_learning import DeepLearningTrainer
                self.dl_model = DeepLearningTrainer.load_model(dl_path)
                print(f"  ✓ Deep Learning model loaded from {dl_path}")
            except Exception as e:
                print(f"  ✗ Failed to load Deep Learning model: {e}")
                self.dl_model = None
        else:
            print(f"  ! Deep Learning model not found at {dl_path}")
            self.dl_model = None
        
        self.is_fitted = self.xgb_model is not None
        return self.is_fitted
    
    def _get_xgb_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get XGBoost prediction probabilities."""
        return self.xgb_model.predict_proba(X)[:, 1]
    
    def _get_dl_proba(self, X: pd.DataFrame) -> Optional[np.ndarray]:
        """Get Deep Learning prediction probabilities."""
        if self.dl_model is None:
            return None
        return self.dl_model.predict_proba(X)
    
    def optimize_weights(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
        """
        Optimize ensemble weights using validation data.
        
        Args:
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Optimized weights dictionary
        """
        print("\nOptimizing ensemble weights...")
        
        xgb_proba = self._get_xgb_proba(X_val)
        dl_proba = self._get_dl_proba(X_val)
        
        if dl_proba is None:
            self.weights = {'xgboost': 1.0, 'deep_learning': 0.0}
            print("  Using XGBoost only (Deep Learning not available)")
            return self.weights
        
        # Grid search for best weights
        best_auc = 0
        best_weights = (0.5, 0.5)
        
        for xgb_weight in np.arange(0, 1.05, 0.1):
            dl_weight = 1 - xgb_weight
            ensemble_proba = xgb_weight * xgb_proba + dl_weight * dl_proba
            
            try:
                auc = roc_auc_score(y_val, ensemble_proba)
                if auc > best_auc:
                    best_auc = auc
                    best_weights = (xgb_weight, dl_weight)
            except:
                continue
        
        self.weights = {
            'xgboost': round(best_weights[0], 2),
            'deep_learning': round(best_weights[1], 2)
        }
        
        print(f"  Optimal weights: XGBoost={self.weights['xgboost']}, "
              f"Deep Learning={self.weights['deep_learning']}")
        print(f"  Best validation AUC: {best_auc:.4f}")
        
        return self.weights
    
    def fit_stacking(self, X_train: pd.DataFrame, y_train: pd.Series) -> 'EnsemblePredictor':
        """
        Fit stacking ensemble with meta-learner.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Self for chaining
        """
        print("\nFitting stacking ensemble...")
        
        # Get base model predictions
        xgb_proba = self._get_xgb_proba(X_train)
        dl_proba = self._get_dl_proba(X_train)
        
        if dl_proba is not None:
            meta_features = np.column_stack([xgb_proba, dl_proba])
        else:
            meta_features = xgb_proba.reshape(-1, 1)
        
        # Train meta-learner
        self.meta_learner = LogisticRegression(random_state=42)
        self.meta_learner.fit(meta_features, y_train)
        
        print("  ✓ Stacking meta-learner trained")
        return self
    
    def predict_proba(self, X: pd.DataFrame, 
                      strategy: str = 'weighted') -> np.ndarray:
        """
        Get ensemble prediction probabilities.
        
        Args:
            X: Feature matrix
            strategy: 'average', 'weighted', or 'stacking'
            
        Returns:
            Prediction probabilities
        """
        if not self.is_fitted:
            raise ValueError("Models not loaded. Call load_models() first.")
        
        xgb_proba = self._get_xgb_proba(X)
        dl_proba = self._get_dl_proba(X)
        
        if strategy == 'stacking' and self.meta_learner is not None:
            if dl_proba is not None:
                meta_features = np.column_stack([xgb_proba, dl_proba])
            else:
                meta_features = xgb_proba.reshape(-1, 1)
            return self.meta_learner.predict_proba(meta_features)[:, 1]
        
        elif strategy == 'weighted' or strategy == 'average':
            if dl_proba is None:
                return xgb_proba
            
            if strategy == 'average':
                return (xgb_proba + dl_proba) / 2
            else:
                return (self.weights['xgboost'] * xgb_proba + 
                        self.weights['deep_learning'] * dl_proba)
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def predict(self, X: pd.DataFrame, strategy: str = 'weighted',
                threshold: float = 0.5) -> np.ndarray:
        """
        Make ensemble predictions.
        
        Args:
            X: Feature matrix
            strategy: Ensemble strategy
            threshold: Classification threshold
            
        Returns:
            Predicted labels
        """
        proba = self.predict_proba(X, strategy)
        return (proba >= threshold).astype(int)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series,
                 strategy: str = 'weighted') -> Dict[str, float]:
        """
        Evaluate ensemble performance.
        
        Args:
            X: Feature matrix
            y: True labels
            strategy: Ensemble strategy
            
        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X, strategy)
        y_proba = self.predict_proba(X, strategy)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba) if len(np.unique(y)) > 1 else 0.5
        }
        
        return metrics
    
    def compare_models(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Compare individual models and ensemble strategies.
        
        Args:
            X: Feature matrix
            y: True labels
            
        Returns:
            DataFrame with comparison results
        """
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        
        results = []
        
        # XGBoost
        xgb_proba = self._get_xgb_proba(X)
        xgb_pred = (xgb_proba >= 0.5).astype(int)
        results.append({
            'Model': 'XGBoost',
            'Accuracy': accuracy_score(y, xgb_pred),
            'Precision': precision_score(y, xgb_pred, zero_division=0),
            'Recall': recall_score(y, xgb_pred, zero_division=0),
            'F1': f1_score(y, xgb_pred, zero_division=0),
            'ROC-AUC': roc_auc_score(y, xgb_proba) if len(np.unique(y)) > 1 else 0.5
        })
        
        # Deep Learning (if available)
        dl_proba = self._get_dl_proba(X)
        if dl_proba is not None:
            dl_pred = (dl_proba >= 0.5).astype(int)
            results.append({
                'Model': 'Deep Learning',
                'Accuracy': accuracy_score(y, dl_pred),
                'Precision': precision_score(y, dl_pred, zero_division=0),
                'Recall': recall_score(y, dl_pred, zero_division=0),
                'F1': f1_score(y, dl_pred, zero_division=0),
                'ROC-AUC': roc_auc_score(y, dl_proba) if len(np.unique(y)) > 1 else 0.5
            })
            
            # Ensemble strategies
            for strategy in ['average', 'weighted']:
                metrics = self.evaluate(X, y, strategy)
                results.append({
                    'Model': f'Ensemble ({strategy})',
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1': metrics['f1'],
                    'ROC-AUC': metrics['roc_auc']
                })
            
            # Stacking (if meta-learner is trained)
            if self.meta_learner is not None:
                metrics = self.evaluate(X, y, 'stacking')
                results.append({
                    'Model': 'Ensemble (stacking)',
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1': metrics['f1'],
                    'ROC-AUC': metrics['roc_auc']
                })
        
        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)
        
        print("\nModel Performance Comparison:")
        print(comparison_df.to_string(index=False))
        
        return comparison_df
    
    def save(self, filename: str = 'ensemble_config.json') -> str:
        """
        Save ensemble configuration.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to saved config
        """
        filepath = os.path.join(self.model_dir, filename)
        
        config = {
            'weights': self.weights,
            'feature_names': self.feature_names,
            'has_deep_learning': self.dl_model is not None,
            'has_meta_learner': self.meta_learner is not None,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Save meta-learner if present
        if self.meta_learner is not None:
            meta_path = os.path.join(self.model_dir, 'meta_learner.joblib')
            joblib.dump(self.meta_learner, meta_path)
        
        print(f"\nEnsemble configuration saved to {filepath}")
        return filepath


def main():
    """Main entry point for ensemble model."""
    print("=" * 60)
    print("TELECOM CHURN - ENSEMBLE MODEL")
    print("=" * 60)
    
    # Load data
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
    processed_dir = os.path.join(data_dir, 'processed')
    
    train_path = os.path.join(processed_dir, 'train_data.csv')
    test_path = os.path.join(processed_dir, 'test_data.csv')
    
    if not os.path.exists(train_path):
        print("Error: Preprocessed data not found.")
        return
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if os.path.exists(test_path) else None
    
    # Prepare features
    exclude_cols = ['customer_id', 'churn', 'tenure_group', 'charges_category']
    feature_cols = [col for col in train_df.columns 
                   if col not in exclude_cols 
                   and train_df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    X_train = train_df[feature_cols]
    y_train = train_df['churn']
    
    # Initialize ensemble
    ensemble = EnsemblePredictor()
    
    # Load models
    if not ensemble.load_models():
        print("\nError: Could not load models. Train them first.")
        return
    
    # Optimize weights
    ensemble.optimize_weights(X_train, y_train)
    
    # Fit stacking
    ensemble.fit_stacking(X_train, y_train)
    
    # Compare models
    if test_df is not None:
        X_test = test_df[feature_cols]
        y_test = test_df['churn']
        ensemble.compare_models(X_test, y_test)
    else:
        ensemble.compare_models(X_train, y_train)
    
    # Save configuration
    ensemble.save()
    
    print("\n" + "=" * 60)
    print("ENSEMBLE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
