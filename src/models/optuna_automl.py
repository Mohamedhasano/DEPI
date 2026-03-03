"""
Optuna AutoML
=============
Advanced hyperparameter optimization using Optuna.
Supports multiple model types with intelligent search.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
import logging
import json
import os
from datetime import datetime

try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    AdaBoostClassifier, ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Supported model types for AutoML."""
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"
    RANDOM_FOREST = "random_forest"
    GRADIENT_BOOSTING = "gradient_boosting"
    EXTRA_TREES = "extra_trees"
    LOGISTIC_REGRESSION = "logistic_regression"
    SVM = "svm"
    KNN = "knn"


@dataclass
class OptimizationResult:
    """Result from AutoML optimization."""
    best_model_type: str
    best_params: Dict[str, Any]
    best_score: float
    best_model: Any
    all_trials: List[Dict[str, Any]]
    optimization_time: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'best_model_type': self.best_model_type,
            'best_params': self.best_params,
            'best_score': self.best_score,
            'optimization_time': self.optimization_time,
            'n_trials': len(self.all_trials)
        }


class OptunaAutoML:
    """
    AutoML system using Optuna for hyperparameter optimization.
    
    Features:
        - Multi-model optimization
        - Intelligent hyperparameter search
        - Early pruning of poor trials
        - Cross-validation scoring
        - Feature importance analysis
    """
    
    def __init__(
        self,
        n_trials: int = 100,
        timeout: Optional[int] = 3600,
        cv_folds: int = 5,
        scoring: str = 'roc_auc',
        n_jobs: int = -1,
        random_state: int = 42,
        early_stopping_rounds: int = 20,
        model_types: Optional[List[ModelType]] = None
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna is required. Install with: pip install optuna")
        
        self.n_trials = n_trials
        self.timeout = timeout
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds
        
        # Determine available models
        if model_types:
            self.model_types = model_types
        else:
            self.model_types = self._get_available_models()
        
        self.best_model = None
        self.best_params = None
        self.best_score = None
        self.study = None
        self.optimization_result: Optional[OptimizationResult] = None
    
    def _get_available_models(self) -> List[ModelType]:
        """Get list of available model types."""
        models = [
            ModelType.RANDOM_FOREST,
            ModelType.GRADIENT_BOOSTING,
            ModelType.EXTRA_TREES,
            ModelType.LOGISTIC_REGRESSION
        ]
        
        if XGBOOST_AVAILABLE:
            models.append(ModelType.XGBOOST)
        if LIGHTGBM_AVAILABLE:
            models.append(ModelType.LIGHTGBM)
        if CATBOOST_AVAILABLE:
            models.append(ModelType.CATBOOST)
        
        return models
    
    def _create_xgboost_params(self, trial: 'optuna.Trial') -> Dict[str, Any]:
        """Create XGBoost hyperparameters."""
        return {
            'n_estimators': trial.suggest_int('xgb_n_estimators', 50, 500),
            'max_depth': trial.suggest_int('xgb_max_depth', 3, 12),
            'learning_rate': trial.suggest_float('xgb_learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('xgb_subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('xgb_colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('xgb_min_child_weight', 1, 10),
            'gamma': trial.suggest_float('xgb_gamma', 0, 1),
            'reg_alpha': trial.suggest_float('xgb_reg_alpha', 1e-8, 10, log=True),
            'reg_lambda': trial.suggest_float('xgb_reg_lambda', 1e-8, 10, log=True),
            'random_state': self.random_state,
            'use_label_encoder': False,
            'eval_metric': 'logloss'
        }
    
    def _create_lightgbm_params(self, trial: 'optuna.Trial') -> Dict[str, Any]:
        """Create LightGBM hyperparameters."""
        return {
            'n_estimators': trial.suggest_int('lgb_n_estimators', 50, 500),
            'max_depth': trial.suggest_int('lgb_max_depth', 3, 12),
            'learning_rate': trial.suggest_float('lgb_learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('lgb_subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('lgb_colsample_bytree', 0.6, 1.0),
            'min_child_samples': trial.suggest_int('lgb_min_child_samples', 5, 100),
            'reg_alpha': trial.suggest_float('lgb_reg_alpha', 1e-8, 10, log=True),
            'reg_lambda': trial.suggest_float('lgb_reg_lambda', 1e-8, 10, log=True),
            'num_leaves': trial.suggest_int('lgb_num_leaves', 20, 100),
            'random_state': self.random_state,
            'verbosity': -1
        }
    
    def _create_catboost_params(self, trial: 'optuna.Trial') -> Dict[str, Any]:
        """Create CatBoost hyperparameters."""
        return {
            'iterations': trial.suggest_int('cb_iterations', 50, 500),
            'depth': trial.suggest_int('cb_depth', 4, 10),
            'learning_rate': trial.suggest_float('cb_learning_rate', 0.01, 0.3, log=True),
            'l2_leaf_reg': trial.suggest_float('cb_l2_leaf_reg', 1e-8, 10, log=True),
            'bagging_temperature': trial.suggest_float('cb_bagging_temperature', 0, 1),
            'random_strength': trial.suggest_float('cb_random_strength', 0, 1),
            'border_count': trial.suggest_int('cb_border_count', 32, 255),
            'random_seed': self.random_state,
            'verbose': False
        }
    
    def _create_random_forest_params(self, trial: 'optuna.Trial') -> Dict[str, Any]:
        """Create Random Forest hyperparameters."""
        return {
            'n_estimators': trial.suggest_int('rf_n_estimators', 50, 500),
            'max_depth': trial.suggest_int('rf_max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('rf_min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('rf_min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('rf_max_features', ['sqrt', 'log2', None]),
            'random_state': self.random_state,
            'n_jobs': self.n_jobs
        }
    
    def _create_gradient_boosting_params(self, trial: 'optuna.Trial') -> Dict[str, Any]:
        """Create Gradient Boosting hyperparameters."""
        return {
            'n_estimators': trial.suggest_int('gb_n_estimators', 50, 300),
            'max_depth': trial.suggest_int('gb_max_depth', 3, 10),
            'learning_rate': trial.suggest_float('gb_learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('gb_subsample', 0.6, 1.0),
            'min_samples_split': trial.suggest_int('gb_min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('gb_min_samples_leaf', 1, 10),
            'random_state': self.random_state
        }
    
    def _create_logistic_regression_params(self, trial: 'optuna.Trial') -> Dict[str, Any]:
        """Create Logistic Regression hyperparameters."""
        return {
            'C': trial.suggest_float('lr_C', 1e-4, 10, log=True),
            'penalty': trial.suggest_categorical('lr_penalty', ['l1', 'l2']),
            'solver': 'saga',
            'max_iter': 1000,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs
        }
    
    def _create_model(
        self,
        model_type: ModelType,
        params: Dict[str, Any]
    ) -> Any:
        """Create a model instance with given parameters."""
        if model_type == ModelType.XGBOOST:
            return XGBClassifier(**params)
        elif model_type == ModelType.LIGHTGBM:
            return LGBMClassifier(**params)
        elif model_type == ModelType.CATBOOST:
            return CatBoostClassifier(**params)
        elif model_type == ModelType.RANDOM_FOREST:
            return RandomForestClassifier(**params)
        elif model_type == ModelType.GRADIENT_BOOSTING:
            return GradientBoostingClassifier(**params)
        elif model_type == ModelType.EXTRA_TREES:
            return ExtraTreesClassifier(**params)
        elif model_type == ModelType.LOGISTIC_REGRESSION:
            return LogisticRegression(**params)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _get_params_for_model(
        self,
        model_type: ModelType,
        trial: 'optuna.Trial'
    ) -> Dict[str, Any]:
        """Get hyperparameters for a specific model type."""
        if model_type == ModelType.XGBOOST:
            return self._create_xgboost_params(trial)
        elif model_type == ModelType.LIGHTGBM:
            return self._create_lightgbm_params(trial)
        elif model_type == ModelType.CATBOOST:
            return self._create_catboost_params(trial)
        elif model_type == ModelType.RANDOM_FOREST:
            return self._create_random_forest_params(trial)
        elif model_type == ModelType.GRADIENT_BOOSTING:
            return self._create_gradient_boosting_params(trial)
        elif model_type == ModelType.LOGISTIC_REGRESSION:
            return self._create_logistic_regression_params(trial)
        else:
            return self._create_random_forest_params(trial)
    
    def optimize(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        verbose: bool = True
    ) -> OptimizationResult:
        """
        Run hyperparameter optimization.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            verbose: Print progress
            
        Returns:
            OptimizationResult with best model and parameters
        """
        start_time = datetime.now()
        
        X_array = X.values
        y_array = y.values
        
        cv = StratifiedKFold(
            n_splits=self.cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        def objective(trial):
            # Select model type
            model_type_str = trial.suggest_categorical(
                'model_type',
                [mt.value for mt in self.model_types]
            )
            model_type = ModelType(model_type_str)
            
            # Get hyperparameters
            params = self._get_params_for_model(model_type, trial)
            
            # Create and evaluate model
            try:
                model = self._create_model(model_type, params)
                scores = cross_val_score(
                    model, X_array, y_array,
                    cv=cv,
                    scoring=self.scoring,
                    n_jobs=self.n_jobs
                )
                return scores.mean()
            except Exception as e:
                logger.warning(f"Trial failed: {e}")
                return 0.0
        
        # Create study
        sampler = TPESampler(seed=self.random_state)
        pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5)
        
        self.study = optuna.create_study(
            direction='maximize',
            sampler=sampler,
            pruner=pruner
        )
        
        # Run optimization
        optuna.logging.set_verbosity(
            optuna.logging.INFO if verbose else optuna.logging.WARNING
        )
        
        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            n_jobs=1,
            show_progress_bar=verbose
        )
        
        # Get best model
        best_trial = self.study.best_trial
        best_model_type = ModelType(best_trial.params['model_type'])
        
        # Reconstruct best params (filter by model prefix)
        best_params = self._get_params_for_model(best_model_type, best_trial)
        
        # Train final model on full data
        self.best_model = self._create_model(best_model_type, best_params)
        self.best_model.fit(X_array, y_array)
        self.best_params = best_params
        self.best_score = best_trial.value
        
        # Collect all trials
        all_trials = []
        for trial in self.study.trials:
            all_trials.append({
                'number': trial.number,
                'value': trial.value,
                'params': trial.params,
                'state': str(trial.state)
            })
        
        optimization_time = (datetime.now() - start_time).total_seconds()
        
        self.optimization_result = OptimizationResult(
            best_model_type=best_model_type.value,
            best_params=best_params,
            best_score=self.best_score,
            best_model=self.best_model,
            all_trials=all_trials,
            optimization_time=optimization_time
        )
        
        logger.info(
            f"Optimization complete! Best model: {best_model_type.value}, "
            f"Score: {self.best_score:.4f}, Time: {optimization_time:.1f}s"
        )
        
        return self.optimization_result
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with best model."""
        if self.best_model is None:
            raise ValueError("No model trained. Call optimize() first.")
        return self.best_model.predict(X.values)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if self.best_model is None:
            raise ValueError("No model trained. Call optimize() first.")
        return self.best_model.predict_proba(X.values)
    
    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """Get feature importance from best model."""
        if self.best_model is None:
            raise ValueError("No model trained. Call optimize() first.")
        
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            importances = np.abs(self.best_model.coef_[0])
        else:
            return pd.DataFrame()
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        })
        return df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    def get_optimization_history(self) -> pd.DataFrame:
        """Get optimization history as DataFrame."""
        if self.study is None:
            return pd.DataFrame()
        
        trials_data = []
        for trial in self.study.trials:
            trials_data.append({
                'trial': trial.number,
                'value': trial.value,
                'model_type': trial.params.get('model_type', 'unknown'),
                'state': str(trial.state)
            })
        
        return pd.DataFrame(trials_data)
    
    def save_results(self, path: str):
        """Save optimization results to JSON."""
        if self.optimization_result is None:
            raise ValueError("No results to save. Run optimize() first.")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(self.optimization_result.to_dict(), f, indent=2)
        
        logger.info(f"Results saved to {path}")
