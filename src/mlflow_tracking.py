"""
MLflow Tracking Integration
===========================
Experiment tracking and model registry with MLflow.

Features:
- Automatic parameter and metric logging
- Model artifact storage
- Experiment comparison
- Model staging workflow
"""

import os
import json
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)


class MLflowTracker:
    """
    MLflow integration for experiment tracking and model registry.
    
    Features:
        - Experiment management
        - Parameter/metric logging
        - Artifact storage
        - Model versioning
    """
    
    def __init__(self, experiment_name: str = "churn-prediction",
                 tracking_uri: Optional[str] = None):
        """
        Initialize MLflow tracker.
        
        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: MLflow tracking server URI (local or remote)
        """
        self.experiment_name = experiment_name
        
        # Set tracking URI
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        else:
            # Default to local mlruns directory
            mlruns_dir = os.path.join(
                os.path.dirname(__file__), '..', 'mlruns'
            )
            os.makedirs(mlruns_dir, exist_ok=True)
            mlflow.set_tracking_uri(f"file://{os.path.abspath(mlruns_dir)}")
        
        # Set or create experiment
        mlflow.set_experiment(experiment_name)
        self.experiment = mlflow.get_experiment_by_name(experiment_name)
        
        print(f"MLflow tracking initialized")
        print(f"  Experiment: {experiment_name}")
        print(f"  Tracking URI: {mlflow.get_tracking_uri()}")
    
    def start_run(self, run_name: Optional[str] = None, 
                  tags: Optional[Dict[str, str]] = None) -> mlflow.ActiveRun:
        """
        Start a new MLflow run.
        
        Args:
            run_name: Name for the run
            tags: Dictionary of tags
            
        Returns:
            Active MLflow run
        """
        run = mlflow.start_run(run_name=run_name)
        
        if tags:
            mlflow.set_tags(tags)
        
        # Log default tags
        mlflow.set_tag("project", "telecom-churn")
        mlflow.set_tag("timestamp", datetime.now().isoformat())
        
        return run
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log parameters.
        
        Args:
            params: Dictionary of parameters
        """
        for key, value in params.items():
            mlflow.log_param(key, value)
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metrics
            step: Optional step number for tracking over time
        """
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=step)
    
    def log_model_sklearn(self, model: Any, artifact_path: str = "model",
                          registered_name: Optional[str] = None) -> None:
        """
        Log a scikit-learn compatible model.
        
        Args:
            model: Trained sklearn model
            artifact_path: Path in artifacts
            registered_name: Name for model registry
        """
        mlflow.sklearn.log_model(
            model, 
            artifact_path,
            registered_model_name=registered_name
        )
        print(f"  Model logged to MLflow: {artifact_path}")
    
    def log_model_pytorch(self, model: Any, artifact_path: str = "model",
                          registered_name: Optional[str] = None) -> None:
        """
        Log a PyTorch model.
        
        Args:
            model: Trained PyTorch model
            artifact_path: Path in artifacts
            registered_name: Name for model registry
        """
        mlflow.pytorch.log_model(
            model,
            artifact_path,
            registered_model_name=registered_name
        )
        print(f"  PyTorch model logged to MLflow: {artifact_path}")
    
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """
        Log a file or directory as artifact.
        
        Args:
            local_path: Local path to file/directory
            artifact_path: Path in artifacts
        """
        mlflow.log_artifact(local_path, artifact_path)
    
    def log_dict(self, data: Dict[str, Any], filename: str) -> None:
        """
        Log a dictionary as JSON artifact.
        
        Args:
            data: Dictionary to log
            filename: Output filename
        """
        mlflow.log_dict(data, filename)
    
    def log_dataframe_profile(self, df: pd.DataFrame, name: str = "data_profile") -> None:
        """
        Log DataFrame statistics as artifact.
        
        Args:
            df: DataFrame to profile
            name: Name for the profile
        """
        profile = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_stats': df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {}
        }
        
        self.log_dict(profile, f"{name}.json")
    
    def log_feature_importance(self, importance_df: pd.DataFrame) -> None:
        """
        Log feature importance as artifact and metric.
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
        """
        # Log as JSON
        importance_dict = dict(zip(
            importance_df['feature'].tolist(),
            importance_df['importance'].tolist()
        ))
        self.log_dict(importance_dict, "feature_importance.json")
        
        # Log top features as metrics
        for idx, row in importance_df.head(10).iterrows():
            mlflow.log_metric(f"feat_importance_{row['feature']}", row['importance'])
    
    def end_run(self) -> None:
        """End the current run."""
        mlflow.end_run()
    
    @staticmethod
    def get_best_run(experiment_name: str, metric: str = "roc_auc") -> Optional[Dict]:
        """
        Get the best run from an experiment based on a metric.
        
        Args:
            experiment_name: Name of experiment
            metric: Metric to optimize
            
        Returns:
            Best run info or None
        """
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            return None
        
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"metrics.{metric} DESC"],
            max_results=1
        )
        
        if len(runs) == 0:
            return None
        
        return runs.iloc[0].to_dict()
    
    @staticmethod
    def compare_runs(experiment_name: str, n_runs: int = 5) -> pd.DataFrame:
        """
        Compare recent runs in an experiment.
        
        Args:
            experiment_name: Name of experiment
            n_runs: Number of runs to compare
            
        Returns:
            DataFrame with run comparisons
        """
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            return pd.DataFrame()
        
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=n_runs
        )
        
        return runs


def train_with_tracking(X_train: pd.DataFrame, y_train: pd.Series,
                        X_test: pd.DataFrame, y_test: pd.Series,
                        model_type: str = "xgboost",
                        hyperparameters: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Train a model with full MLflow tracking.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        model_type: 'xgboost' or 'deep_learning'
        hyperparameters: Model hyperparameters
        
    Returns:
        Dictionary with run info and metrics
    """
    tracker = MLflowTracker()
    
    # Default hyperparameters
    if hyperparameters is None:
        if model_type == "xgboost":
            hyperparameters = {
                'n_estimators': 100,
                'max_depth': 5,
                'learning_rate': 0.1,
                'subsample': 0.8
            }
        else:
            hyperparameters = {
                'epochs': 100,
                'batch_size': 32,
                'learning_rate': 0.001,
                'dropout_rate': 0.3
            }
    
    run_name = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    with tracker.start_run(run_name=run_name, tags={'model_type': model_type}):
        # Log parameters
        tracker.log_params(hyperparameters)
        tracker.log_params({
            'train_size': len(X_train),
            'test_size': len(X_test),
            'n_features': X_train.shape[1],
            'churn_rate_train': y_train.mean(),
            'churn_rate_test': y_test.mean()
        })
        
        # Log data profile
        tracker.log_dataframe_profile(X_train, "train_data_profile")
        
        # Train model
        if model_type == "xgboost":
            from xgboost import XGBClassifier
            
            model = XGBClassifier(
                **hyperparameters,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )
            model.fit(X_train, y_train)
            
            # Log model
            tracker.log_model_sklearn(model, "xgboost_model", "churn-xgboost")
            
            # Feature importance
            importance_df = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            tracker.log_feature_importance(importance_df)
            
        else:  # deep_learning
            from .models.deep_learning import DeepLearningTrainer
            
            trainer = DeepLearningTrainer()
            model = trainer.train(X_train, y_train, **hyperparameters)
            
            # Log training history
            for epoch, (train_loss, val_loss) in enumerate(
                zip(trainer.training_history['train_loss'],
                    trainer.training_history['val_loss'])
            ):
                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("val_loss", val_loss, step=epoch)
        
        # Evaluate on test set
        if model_type == "xgboost":
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_pred = trainer.predict(X_test)
            y_proba = trainer.predict_proba(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
        }
        
        # Log metrics
        tracker.log_metrics(metrics)
        
        print(f"\n{'=' * 40}")
        print(f"Run: {run_name}")
        print(f"{'=' * 40}")
        print(f"Model: {model_type}")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        return {
            'run_name': run_name,
            'run_id': mlflow.active_run().info.run_id,
            'model_type': model_type,
            'metrics': metrics,
            'hyperparameters': hyperparameters
        }


def main():
    """Main entry point for MLflow tracking demo."""
    print("=" * 60)
    print("MLFLOW TRACKING DEMONSTRATION")
    print("=" * 60)
    
    # Load data
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
    
    train_path = os.path.join(data_dir, 'train_data.csv')
    test_path = os.path.join(data_dir, 'test_data.csv')
    
    if not os.path.exists(train_path):
        print("Error: Data not found. Run preprocessing first.")
        return
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if os.path.exists(test_path) else train_df
    
    # Prepare features
    exclude_cols = ['customer_id', 'churn', 'tenure_group', 'charges_category']
    feature_cols = [col for col in train_df.columns 
                   if col not in exclude_cols 
                   and train_df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    X_train = train_df[feature_cols]
    y_train = train_df['churn']
    X_test = test_df[feature_cols]
    y_test = test_df['churn']
    
    # Train with tracking
    print("\nTraining XGBoost with MLflow tracking...")
    result = train_with_tracking(
        X_train, y_train, X_test, y_test,
        model_type="xgboost",
        hyperparameters={
            'n_estimators': 100,
            'max_depth': 5,
            'learning_rate': 0.1,
            'subsample': 0.8
        }
    )
    
    # Show best run
    print("\n" + "=" * 40)
    print("BEST RUN")
    print("=" * 40)
    best = MLflowTracker.get_best_run("churn-prediction", "roc_auc")
    if best:
        print(f"Run ID: {best.get('run_id', 'N/A')}")
        print(f"ROC-AUC: {best.get('metrics.roc_auc', 'N/A')}")
    
    print("\n" + "=" * 60)
    print("MLFLOW TRACKING COMPLETE")
    print("=" * 60)
    print(f"\nView experiments at: mlflow ui --port 5000")


if __name__ == "__main__":
    main()
