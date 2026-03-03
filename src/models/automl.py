"""
AutoML Training Module
======================
Automated machine learning for model selection and hyperparameter tuning.
"""

import os
import json
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, make_scorer
)

# Model imports
from xgboost import XGBClassifier
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

try:
    from sklearn.experimental import enable_halving_search_cv
    from sklearn.model_selection import HalvingGridSearchCV
    HALVING_AVAILABLE = True
except ImportError:
    HALVING_AVAILABLE = False

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


class AutoMLTrainer:
    """
    Automated Machine Learning trainer for churn prediction.
    
    Features:
        - Multiple model comparison
        - Automated hyperparameter tuning
        - Cross-validation
        - Best model selection
        - Model versioning
    """
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize AutoML trainer.
        
        Args:
            output_dir: Directory for saving models and results
        """
        if output_dir is None:
            self.output_dir = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed'
            )
        else:
            self.output_dir = output_dir
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.models: Dict[str, Any] = {}
        self.results: List[Dict[str, Any]] = []
        self.best_model = None
        self.best_model_name = None
        self.best_params = {}
        self.best_score = 0.0
    
    def get_model_configs(self) -> Dict[str, Dict[str, Any]]:
        """
        Get model configurations and parameter grids.
        
        Returns:
            Dictionary of model configs
        """
        return {
            'XGBoost': {
                'model': XGBClassifier(
                    use_label_encoder=False,
                    eval_metric='logloss',
                    random_state=42,
                    n_jobs=-1
                ),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                }
            },
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 1.0]
                }
            },
            'LogisticRegression': {
                'model': LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1),
                'params': {
                    'C': [0.01, 0.1, 1.0, 10.0],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                }
            },
            'AdaBoost': {
                'model': AdaBoostClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.5, 1.0]
                }
            }
        }
    
    def compare_models(self, X: pd.DataFrame, y: pd.Series,
                       cv: int = 5) -> pd.DataFrame:
        """
        Compare multiple models using cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds
            
        Returns:
            DataFrame with comparison results
        """
        print("=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        
        model_configs = self.get_model_configs()
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        results = []
        
        for name, config in model_configs.items():
            print(f"\nEvaluating {name}...")
            model = config['model']
            
            try:
                # Cross-validation scores
                accuracy = cross_val_score(model, X, y, cv=cv_splitter, scoring='accuracy').mean()
                precision = cross_val_score(model, X, y, cv=cv_splitter, scoring='precision').mean()
                recall = cross_val_score(model, X, y, cv=cv_splitter, scoring='recall').mean()
                f1 = cross_val_score(model, X, y, cv=cv_splitter, scoring='f1').mean()
                roc_auc = cross_val_score(model, X, y, cv=cv_splitter, scoring='roc_auc').mean()
                
                result = {
                    'model': name,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'roc_auc': roc_auc
                }
                
                results.append(result)
                self.models[name] = model
                
                print(f"  Accuracy: {accuracy:.4f}")
                print(f"  ROC AUC:  {roc_auc:.4f}")
                
            except Exception as e:
                print(f"  Error: {e}")
        
        self.results = results
        results_df = pd.DataFrame(results).sort_values('roc_auc', ascending=False)
        
        print("\n" + "-" * 60)
        print("COMPARISON RESULTS (sorted by ROC AUC)")
        print("-" * 60)
        print(results_df.to_string(index=False))
        
        return results_df
    
    def tune_best_model(self, X: pd.DataFrame, y: pd.Series,
                        model_name: Optional[str] = None,
                        method: str = 'grid') -> Tuple[Any, Dict[str, Any]]:
        """
        Tune hyperparameters for the best model.
        
        Args:
            X: Feature matrix
            y: Target vector
            model_name: Specific model to tune (defaults to best from comparison)
            method: Tuning method ('grid', 'halving', 'optuna')
            
        Returns:
            Tuple of (best_model, best_params)
        """
        if model_name is None:
            if self.results:
                model_name = self.results[0]['model']  # Best from comparison
            else:
                model_name = 'XGBoost'
        
        print(f"\n" + "=" * 60)
        print(f"HYPERPARAMETER TUNING: {model_name}")
        print("=" * 60)
        
        model_configs = self.get_model_configs()
        config = model_configs[model_name]
        
        if method == 'optuna' and OPTUNA_AVAILABLE:
            best_model, best_params = self._tune_with_optuna(
                X, y, model_name, config
            )
        elif method == 'halving' and HALVING_AVAILABLE:
            best_model, best_params = self._tune_with_halving(
                X, y, config['model'], config['params']
            )
        else:
            best_model, best_params = self._tune_with_grid(
                X, y, config['model'], config['params']
            )
        
        self.best_model = best_model
        self.best_model_name = model_name
        self.best_params = best_params
        
        # Calculate final metrics
        best_model.fit(X, y)
        y_pred = best_model.predict(X)
        y_proba = best_model.predict_proba(X)[:, 1]
        
        self.best_score = roc_auc_score(y, y_proba)
        
        print(f"\nBest Parameters: {best_params}")
        print(f"Best ROC AUC: {self.best_score:.4f}")
        
        return best_model, best_params
    
    def _tune_with_grid(self, X: pd.DataFrame, y: pd.Series,
                        model: Any, param_grid: Dict) -> Tuple[Any, Dict]:
        """Tune using GridSearchCV."""
        from sklearn.model_selection import GridSearchCV
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        grid_search = GridSearchCV(
            model, param_grid,
            cv=cv, scoring='roc_auc',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X, y)
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def _tune_with_halving(self, X: pd.DataFrame, y: pd.Series,
                           model: Any, param_grid: Dict) -> Tuple[Any, Dict]:
        """Tune using HalvingGridSearchCV (faster)."""
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        halving_search = HalvingGridSearchCV(
            model, param_grid,
            cv=cv, scoring='roc_auc',
            n_jobs=-1, verbose=1,
            factor=3
        )
        
        halving_search.fit(X, y)
        
        return halving_search.best_estimator_, halving_search.best_params_
    
    def _tune_with_optuna(self, X: pd.DataFrame, y: pd.Series,
                          model_name: str, config: Dict) -> Tuple[Any, Dict]:
        """Tune using Optuna (Bayesian optimization)."""
        
        def objective(trial):
            if model_name == 'XGBoost':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'min_child_weight': trial.suggest_int('min_child_weight', 1, 10)
                }
                model = XGBClassifier(
                    **params,
                    use_label_encoder=False,
                    eval_metric='logloss',
                    random_state=42,
                    n_jobs=-1
                )
            elif model_name == 'RandomForest':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'max_depth': trial.suggest_int('max_depth', 5, 20),
                    'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                    'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10)
                }
                model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
            else:
                return 0.0
            
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
            
            return scores.mean()
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=50, show_progress_bar=True)
        
        best_params = study.best_params
        
        # Create final model with best params
        if model_name == 'XGBoost':
            best_model = XGBClassifier(
                **best_params,
                use_label_encoder=False,
                eval_metric='logloss',
                random_state=42,
                n_jobs=-1
            )
        elif model_name == 'RandomForest':
            best_model = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
        else:
            best_model = config['model']
        
        return best_model, best_params
    
    def train_and_save(self, X: pd.DataFrame, y: pd.Series,
                       feature_names: List[str]) -> str:
        """
        Train the best model and save it.
        
        Args:
            X: Feature matrix
            y: Target vector
            feature_names: List of feature names
            
        Returns:
            Path to saved model
        """
        if self.best_model is None:
            raise ValueError("No model trained. Run compare_models or tune_best_model first.")
        
        # Final training
        self.best_model.fit(X, y)
        
        # Calculate metrics
        y_pred = self.best_model.predict(X)
        y_proba = self.best_model.predict_proba(X)[:, 1]
        
        metrics = {
            'accuracy': float(accuracy_score(y, y_pred)),
            'precision': float(precision_score(y, y_pred)),
            'recall': float(recall_score(y, y_pred)),
            'f1_score': float(f1_score(y, y_pred)),
            'roc_auc': float(roc_auc_score(y, y_proba))
        }
        
        # Save model
        version = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_filename = f'churn_model_automl_{version}.joblib'
        model_path = os.path.join(self.output_dir, model_filename)
        
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'feature_names': feature_names,
            'best_params': self.best_params,
            'training_metrics': metrics,
            'trained_at': datetime.now().isoformat(),
            'version': version
        }
        
        joblib.dump(model_data, model_path)
        
        # Also save as latest
        latest_path = os.path.join(self.output_dir, 'churn_model.joblib')
        joblib.dump(model_data, latest_path)
        
        # Save metadata
        metadata_path = os.path.join(self.output_dir, 'model_metadata.json')
        metadata = {
            'model_name': self.best_model_name,
            'version': version,
            'best_params': self.best_params,
            'training_metrics': metrics,
            'feature_names': feature_names,
            'trained_at': datetime.now().isoformat()
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\nModel saved to: {model_path}")
        print(f"Latest model: {latest_path}")
        print(f"Metadata: {metadata_path}")
        
        return model_path


def main():
    """Run AutoML training."""
    print("=" * 60)
    print("AUTOML TRAINING")
    print("=" * 60)
    
    # Load data
    data_path = os.path.join(
        os.path.dirname(__file__), '..', '..', 'data', 'processed'
    )
    train_path = os.path.join(data_path, 'train_data.csv')
    
    if not os.path.exists(train_path):
        print("Training data not found. Run preprocessing pipeline first.")
        return
    
    train_df = pd.read_csv(train_path)
    
    # Prepare features
    exclude_cols = ['customer_id', 'churn', 'tenure_group', 'charges_category']
    feature_cols = [col for col in train_df.columns 
                   if col not in exclude_cols 
                   and train_df[col].dtype in ['int64', 'float64']]
    
    X = train_df[feature_cols]
    y = train_df['churn']
    
    print(f"\nTraining data: {X.shape}")
    print(f"Features: {len(feature_cols)}")
    
    # AutoML
    automl = AutoMLTrainer()
    
    # Compare models
    automl.compare_models(X, y)
    
    # Tune best model
    automl.tune_best_model(X, y)
    
    # Save
    automl.train_and_save(X, y, feature_cols)
    
    print("\n" + "=" * 60)
    print("AUTOML COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
