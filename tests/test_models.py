"""
Model Tests
===========
Unit tests for model training, prediction, and evaluation.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch
import tempfile

# Add project path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))


# =============================================================================
# XGBoost Model Tests
# =============================================================================

class TestChurnModelTrainer:
    """Tests for ChurnModelTrainer class."""
    
    def test_initialization(self, temp_data_dir):
        """Test trainer initialization."""
        from models.train import ChurnModelTrainer
        
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        
        assert trainer.model is None
        assert trainer.best_params == {}
        assert trainer.training_metrics == {}
        assert os.path.exists(trainer.model_dir)
    
    def test_get_default_model(self, temp_data_dir):
        """Test default model creation."""
        from models.train import ChurnModelTrainer
        
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        model = trainer.get_default_model()
        
        assert model is not None
        assert model.n_estimators == 100
        assert model.max_depth == 5
        assert model.random_state == 42
    
    def test_train_basic(self, temp_data_dir, sample_training_data):
        """Test basic model training."""
        from models.train import ChurnModelTrainer
        
        X, y = sample_training_data
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        
        model = trainer.train(X, y, hyperparameter_tuning=False)
        
        assert model is not None
        assert trainer.training_metrics is not None
        assert 'accuracy' in trainer.training_metrics
        assert 'precision' in trainer.training_metrics
        assert 'recall' in trainer.training_metrics
        assert 'f1' in trainer.training_metrics
        assert 'roc_auc' in trainer.training_metrics
    
    def test_cross_validate(self, temp_data_dir, sample_training_data):
        """Test cross-validation."""
        from models.train import ChurnModelTrainer
        
        X, y = sample_training_data
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        trainer.train(X, y)
        
        cv_results = trainer.cross_validate(X, y, cv=3)
        
        assert 'accuracy_mean' in cv_results
        assert 'accuracy_std' in cv_results
        assert cv_results['accuracy_mean'] >= 0
        assert cv_results['accuracy_mean'] <= 1
    
    def test_feature_importance(self, temp_data_dir, sample_training_data):
        """Test feature importance extraction."""
        from models.train import ChurnModelTrainer
        
        X, y = sample_training_data
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        trainer.train(X, y)
        
        importance_df = trainer.get_feature_importance()
        
        assert isinstance(importance_df, pd.DataFrame)
        assert 'feature' in importance_df.columns
        assert 'importance' in importance_df.columns
        assert len(importance_df) == len(X.columns)
        assert importance_df['importance'].sum() > 0
    
    def test_save_and_load_model(self, temp_data_dir, sample_training_data):
        """Test model save and load."""
        from models.train import ChurnModelTrainer
        
        X, y = sample_training_data
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        trainer.train(X, y)
        
        # Save
        saved_path = trainer.save_model('test_model.joblib')
        assert os.path.exists(saved_path)
        
        # Load
        loaded_trainer = ChurnModelTrainer.load_model(saved_path)
        assert loaded_trainer.model is not None
        assert loaded_trainer.feature_names == trainer.feature_names
        
        # Verify predictions match
        original_pred = trainer.model.predict(X)
        loaded_pred = loaded_trainer.model.predict(X)
        np.testing.assert_array_equal(original_pred, loaded_pred)
    
    def test_model_not_trained_error(self, temp_data_dir):
        """Test error when model not trained."""
        from models.train import ChurnModelTrainer
        
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        
        with pytest.raises(ValueError, match="Model not trained"):
            trainer.get_feature_importance()
        
        with pytest.raises(ValueError, match="No model to save"):
            trainer.save_model()


# =============================================================================
# Predictor Tests
# =============================================================================

class TestChurnPredictor:
    """Tests for ChurnPredictor class."""
    
    def test_initialization_with_model(self, mock_model_path):
        """Test predictor initialization with existing model."""
        from models.predict import ChurnPredictor
        
        predictor = ChurnPredictor(model_path=mock_model_path)
        
        assert predictor.model is not None
        assert predictor.feature_names is not None
    
    def test_single_prediction(self, mock_model_path, sample_customer_data):
        """Test single customer prediction."""
        from models.predict import ChurnPredictor
        
        predictor = ChurnPredictor(model_path=mock_model_path)
        result = predictor.predict(sample_customer_data)
        
        assert 'customer_id' in result
        assert 'churn_probability' in result
        assert 'prediction' in result
        assert 'prediction_label' in result
        assert 'risk_level' in result
        assert 'confidence' in result
        
        assert 0 <= result['churn_probability'] <= 1
        assert result['prediction'] in [0, 1]
        assert result['risk_level'] in ['Low', 'Medium', 'High']
    
    def test_batch_prediction(self, mock_model_path, sample_dataframe):
        """Test batch prediction."""
        from models.predict import ChurnPredictor
        
        predictor = ChurnPredictor(model_path=mock_model_path)
        
        # Prepare batch data
        batch_data = []
        for _, row in sample_dataframe.head(10).iterrows():
            customer = row.to_dict()
            customer['avg_payment_delay_days'] = customer.get('payment_delays', 0) * 5
            customer['revenue_per_month'] = customer.get('total_charges', 0) / max(customer.get('tenure', 1), 1)
            customer['total_issues'] = customer.get('complaints_count', 0) + customer.get('support_tickets', 0)
            customer['data_per_usage'] = customer.get('data_usage_gb', 0) / max(customer.get('usage_frequency', 1), 1)
            customer['service_count'] = 3
            customer['is_month_to_month'] = 1 if customer.get('contract_type') == 'Month-to-month' else 0
            customer['is_electronic_check'] = 0
            batch_data.append(customer)
        
        results = predictor.batch_predict(batch_data)
        
        assert len(results) == 10
        assert all('churn_probability' in r for r in results)
    
    def test_risk_level_classification(self, mock_model_path, sample_customer_data):
        """Test risk level classification."""
        from models.predict import ChurnPredictor
        
        predictor = ChurnPredictor(model_path=mock_model_path)
        
        # Test low risk (probability < 0.4)
        with patch.object(predictor.model, 'predict_proba', return_value=np.array([[0.8, 0.2]])):
            result = predictor.predict(sample_customer_data)
            assert result['risk_level'] == 'Low'
        
        # Test medium risk (0.4 <= probability < 0.7)
        with patch.object(predictor.model, 'predict_proba', return_value=np.array([[0.45, 0.55]])):
            result = predictor.predict(sample_customer_data)
            assert result['risk_level'] == 'Medium'
        
        # Test high risk (probability >= 0.7)
        with patch.object(predictor.model, 'predict_proba', return_value=np.array([[0.2, 0.8]])):
            result = predictor.predict(sample_customer_data)
            assert result['risk_level'] == 'High'


# =============================================================================
# Evaluator Tests
# =============================================================================

class TestModelEvaluator:
    """Tests for ModelEvaluator class."""
    
    def test_evaluate_model(self, mock_model_path, sample_training_data):
        """Test model evaluation."""
        from models.evaluate import ModelEvaluator
        import joblib
        
        X, y = sample_training_data
        model_data = joblib.load(mock_model_path)
        
        evaluator = ModelEvaluator(model_data['model'])
        metrics = evaluator.evaluate(X, y)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1'] <= 1
    
    def test_confusion_matrix(self, mock_model_path, sample_training_data):
        """Test confusion matrix generation."""
        from models.evaluate import ModelEvaluator
        import joblib
        
        X, y = sample_training_data
        model_data = joblib.load(mock_model_path)
        
        evaluator = ModelEvaluator(model_data['model'])
        cm = evaluator.get_confusion_matrix(X, y)
        
        assert cm is not None
        assert cm.shape == (2, 2)
        assert cm.sum() == len(y)


# =============================================================================
# Deep Learning Model Tests
# =============================================================================

class TestDeepLearningModel:
    """Tests for Deep Learning model (if available)."""
    
    @pytest.mark.slow
    def test_deep_learning_training(self, temp_data_dir, sample_training_data):
        """Test deep learning model training."""
        try:
            from models.deep_learning import DeepLearningTrainer
        except ImportError:
            pytest.skip("PyTorch not installed")
        
        X, y = sample_training_data
        trainer = DeepLearningTrainer(model_dir=temp_data_dir)
        
        # Train with minimal epochs for testing
        model = trainer.train(X, y, epochs=5, batch_size=32)
        
        assert model is not None
        assert trainer.training_metrics is not None
    
    @pytest.mark.slow
    def test_deep_learning_prediction(self, temp_data_dir, sample_training_data):
        """Test deep learning model prediction."""
        try:
            from models.deep_learning import DeepLearningTrainer
        except ImportError:
            pytest.skip("PyTorch not installed")
        
        X, y = sample_training_data
        trainer = DeepLearningTrainer(model_dir=temp_data_dir)
        trainer.train(X, y, epochs=5)
        
        predictions = trainer.predict(X)
        probabilities = trainer.predict_proba(X)
        
        assert len(predictions) == len(X)
        assert len(probabilities) == len(X)
        assert all(p in [0, 1] for p in predictions)
        assert all(0 <= p <= 1 for p in probabilities)


# =============================================================================
# Ensemble Model Tests
# =============================================================================

class TestEnsembleModel:
    """Tests for ensemble model."""
    
    def test_ensemble_initialization(self, temp_data_dir):
        """Test ensemble predictor initialization."""
        from models.ensemble import EnsemblePredictor
        
        ensemble = EnsemblePredictor(model_dir=temp_data_dir)
        
        assert ensemble.xgb_model is None
        assert ensemble.dl_model is None
        assert ensemble.weights == {'xgboost': 0.5, 'deep_learning': 0.5}
    
    def test_ensemble_load_models(self, mock_model_path, temp_data_dir):
        """Test loading models for ensemble."""
        from models.ensemble import EnsemblePredictor
        import shutil
        
        # Copy mock model to temp dir
        dest_path = os.path.join(temp_data_dir, 'churn_model.joblib')
        shutil.copy(mock_model_path, dest_path)
        
        ensemble = EnsemblePredictor(model_dir=temp_data_dir)
        result = ensemble.load_models()
        
        assert result is True
        assert ensemble.xgb_model is not None
