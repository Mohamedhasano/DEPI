"""
Model Training Module
=====================
Train XGBoost classifier for customer churn prediction.
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List

import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report
)

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from preprocessing.pipeline import PreprocessingPipeline


class ChurnModelTrainer:
    """
    Trainer class for XGBoost churn prediction model.
    
    Features:
        - Model training with hyperparameter tuning
        - Cross-validation
        - Model persistence
        - Training metrics logging
    """
    
    def __init__(self, model_dir: Optional[str] = None):
        """
        Initialize the model trainer.
        
        Args:
            model_dir: Directory to save models (defaults to data/processed)
        """
        if model_dir is None:
            self.model_dir = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed'
            )
        else:
            self.model_dir = model_dir
            
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.model: Optional[XGBClassifier] = None
        self.best_params: Dict[str, Any] = {}
        self.training_metrics: Dict[str, float] = {}
        self.feature_names: List[str] = []
        
    def get_default_model(self) -> XGBClassifier:
        """
        Get default XGBoost model with reasonable hyperparameters.
        
        Returns:
            XGBClassifier with default settings
        """
        return XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            gamma=0,
            reg_alpha=0,
            reg_lambda=1,
            scale_pos_weight=1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=-1
        )
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              hyperparameter_tuning: bool = False) -> XGBClassifier:
        """
        Train the XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            hyperparameter_tuning: Whether to perform grid search
            
        Returns:
            Trained XGBClassifier
        """
        print("=" * 60)
        print("MODEL TRAINING")
        print("=" * 60)
        
        self.feature_names = X_train.columns.tolist()
        
        if hyperparameter_tuning:
            print("\nPerforming hyperparameter tuning...")
            self.model = self._tune_hyperparameters(X_train, y_train)
        else:
            print("\nTraining with default parameters...")
            self.model = self.get_default_model()
            self.model.fit(X_train, y_train)
        
        # Calculate training metrics
        self._calculate_training_metrics(X_train, y_train)
        
        return self.model
    
    def _tune_hyperparameters(self, X: pd.DataFrame, 
                               y: pd.Series) -> XGBClassifier:
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Best model from grid search
        """
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'min_child_weight': [1, 3, 5]
        }
        
        base_model = XGBClassifier(
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=-1
        )
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X, y)
        
        self.best_params = grid_search.best_params_
        print(f"\nBest parameters: {self.best_params}")
        print(f"Best CV AUC: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def _calculate_training_metrics(self, X: pd.DataFrame, 
                                    y: pd.Series) -> Dict[str, float]:
        """
        Calculate training metrics.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Dictionary of metrics
        """
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)[:, 1]
        
        self.training_metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1': f1_score(y, y_pred),
            'roc_auc': roc_auc_score(y, y_proba)
        }
        
        print("\nTraining Metrics:")
        for metric, value in self.training_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        return self.training_metrics
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series,
                       cv: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            cv: Number of folds
            
        Returns:
            Dictionary with mean and std of CV scores
        """
        print(f"\nPerforming {cv}-fold cross-validation...")
        
        if self.model is None:
            self.model = self.get_default_model()
        
        scoring_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        cv_results = {}
        
        stratified_cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        for metric in scoring_metrics:
            scores = cross_val_score(
                self.model, X, y, 
                cv=stratified_cv, 
                scoring=metric
            )
            cv_results[f'{metric}_mean'] = scores.mean()
            cv_results[f'{metric}_std'] = scores.std()
            print(f"  {metric}: {scores.mean():.4f} (+/- {scores.std():.4f})")
        
        return cv_results
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from trained model.
        
        Returns:
            DataFrame with feature importances
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        importance = self.model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_model(self, filename: str = 'churn_model.joblib') -> str:
        """
        Save trained model to disk.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to saved model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        filepath = os.path.join(self.model_dir, filename)
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'best_params': self.best_params,
            'training_metrics': self.training_metrics,
            'trained_at': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        print(f"\nModel saved to {filepath}")
        
        # Also save metadata as JSON
        metadata_path = os.path.join(self.model_dir, 'model_metadata.json')
        metadata = {
            'feature_names': self.feature_names,
            'best_params': self.best_params,
            'training_metrics': self.training_metrics,
            'trained_at': datetime.now().isoformat()
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Model metadata saved to {metadata_path}")
        
        return filepath
    
    @classmethod
    def load_model(cls, filepath: str) -> 'ChurnModelTrainer':
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to saved model
            
        Returns:
            ChurnModelTrainer with loaded model
        """
        model_data = joblib.load(filepath)
        
        instance = cls()
        instance.model = model_data['model']
        instance.feature_names = model_data['feature_names']
        instance.best_params = model_data.get('best_params', {})
        instance.training_metrics = model_data.get('training_metrics', {})
        
        return instance


def main():
    """Main entry point for model training."""
    print("=" * 60)
    print("TELECOM CHURN - MODEL TRAINING PIPELINE")
    print("=" * 60)
    
    # Load preprocessed data
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
    processed_dir = os.path.join(data_dir, 'processed')
    
    # Check if preprocessed data exists
    train_path = os.path.join(processed_dir, 'train_data.csv')
    
    if not os.path.exists(train_path):
        print("\nPreprocessed data not found. Running preprocessing pipeline...")
        pipeline = PreprocessingPipeline(data_dir=data_dir)
        train_df, test_df = pipeline.run(save_outputs=True)
    else:
        print(f"\nLoading preprocessed data from {train_path}")
        train_df = pd.read_csv(train_path)
    
    # Prepare features
    exclude_cols = ['customer_id', 'churn', 'tenure_group', 'charges_category']
    
    # Get feature columns
    feature_cols = [col for col in train_df.columns 
                   if col not in exclude_cols 
                   and train_df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    X_train = train_df[feature_cols]
    y_train = train_df['churn']
    
    print(f"\nTraining data shape: {X_train.shape}")
    print(f"Features: {len(feature_cols)}")
    print(f"Churn rate: {y_train.mean():.2%}")
    
    # Train model
    trainer = ChurnModelTrainer()
    trainer.train(X_train, y_train, hyperparameter_tuning=False)
    
    # Cross-validate
    trainer.cross_validate(X_train, y_train)
    
    # Feature importance
    print("\nTop 10 Feature Importances:")
    importance_df = trainer.get_feature_importance()
    print(importance_df.head(10).to_string(index=False))
    
    # Save model
    trainer.save_model()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
