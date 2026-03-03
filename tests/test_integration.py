"""
Integration Tests
=================
Tests for component integration and data flow.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil

# Add project path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))


# =============================================================================
# Pipeline Integration Tests
# =============================================================================

@pytest.mark.integration
class TestPreprocessingPipeline:
    """Integration tests for preprocessing pipeline."""
    
    def test_full_preprocessing_pipeline(self, temp_data_dir):
        """Test complete preprocessing pipeline."""
        from preprocessing.pipeline import PreprocessingPipeline
        
        # Create sample raw data
        raw_dir = os.path.join(temp_data_dir, 'raw')
        
        # Technical data
        technical_df = pd.DataFrame({
            'customer_id': [f'CUST_{i:04d}' for i in range(50)],
            'network_quality': np.random.uniform(0, 10, 50),
            'data_speed': np.random.uniform(10, 100, 50),
            'coverage_score': np.random.uniform(1, 5, 50),
            'outage_count': np.random.randint(0, 10, 50),
            'latency_ms': np.random.uniform(10, 100, 50)
        })
        technical_df.to_csv(os.path.join(raw_dir, 'technical_data.csv'), index=False)
        
        # Behavioral data
        behavioral_df = pd.DataFrame({
            'customer_id': [f'CUST_{i:04d}' for i in range(50)],
            'tenure': np.random.randint(1, 72, 50),
            'usage_frequency': np.random.randint(0, 100, 50),
            'satisfaction_score': np.random.uniform(1, 5, 50),
            'support_tickets': np.random.randint(0, 10, 50),
            'complaints_count': np.random.randint(0, 10, 50),
            'last_interaction_days': np.random.randint(0, 60, 50),
            'avg_call_duration': np.random.uniform(1, 30, 50),
            'data_usage_gb': np.random.uniform(0, 100, 50),
            'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], 50),
            'internet_service': np.random.choice(['Fiber optic', 'DSL', 'No'], 50),
            'churn': np.random.randint(0, 2, 50)
        })
        behavioral_df.to_csv(os.path.join(raw_dir, 'behavioral_data.csv'), index=False)
        
        # Transaction data
        transaction_df = pd.DataFrame({
            'customer_id': [f'CUST_{i:04d}' for i in range(50)],
            'monthly_charges': np.random.uniform(20, 100, 50),
            'total_charges': np.random.uniform(100, 5000, 50),
            'payment_delays': np.random.randint(0, 5, 50),
            'payment_method': np.random.choice(['Credit Card', 'Bank Transfer', 'Electronic Check'], 50)
        })
        transaction_df.to_csv(os.path.join(raw_dir, 'transaction_data.csv'), index=False)
        
        # Run pipeline
        pipeline = PreprocessingPipeline(data_dir=temp_data_dir)
        train_df, test_df = pipeline.run(save_outputs=True)
        
        # Verify outputs
        assert train_df is not None
        assert test_df is not None
        assert len(train_df) > 0
        assert len(test_df) > 0
        assert 'churn' in train_df.columns
        
        # Check saved files
        processed_dir = os.path.join(temp_data_dir, 'processed')
        assert os.path.exists(os.path.join(processed_dir, 'train_data.csv'))
        assert os.path.exists(os.path.join(processed_dir, 'test_data.csv'))
        assert os.path.exists(os.path.join(processed_dir, 'preprocessing_pipeline.joblib'))
    
    def test_pipeline_handles_missing_data(self, temp_data_dir):
        """Test pipeline handles missing values."""
        from preprocessing.data_cleaner import DataCleaner
        
        # Create data with missing values
        df = pd.DataFrame({
            'customer_id': ['C1', 'C2', 'C3', 'C4'],
            'tenure': [12, None, 24, 36],
            'monthly_charges': [50.0, 60.0, None, 80.0],
            'satisfaction_score': [3.5, None, 4.0, 3.0]
        })
        
        cleaner = DataCleaner()
        cleaned_df = cleaner.handle_missing_values(df)
        
        assert cleaned_df['tenure'].isnull().sum() == 0
        assert cleaned_df['monthly_charges'].isnull().sum() == 0
        assert cleaned_df['satisfaction_score'].isnull().sum() == 0


@pytest.mark.integration
class TestModelTrainingPipeline:
    """Integration tests for model training pipeline."""
    
    def test_training_and_evaluation_pipeline(self, temp_data_dir, sample_training_data):
        """Test complete training and evaluation pipeline."""
        from models.train import ChurnModelTrainer
        from models.evaluate import ModelEvaluator
        from sklearn.model_selection import train_test_split
        
        X, y = sample_training_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        model = trainer.train(X_train, y_train)
        
        # Evaluate
        evaluator = ModelEvaluator(model)
        metrics = evaluator.evaluate(X_test, y_test)
        
        assert model is not None
        assert metrics['accuracy'] > 0
        
        # Save and load
        model_path = trainer.save_model()
        loaded_trainer = ChurnModelTrainer.load_model(model_path)
        
        # Verify loaded model works
        y_pred = loaded_trainer.model.predict(X_test)
        assert len(y_pred) == len(y_test)
    
    def test_prediction_after_training(self, temp_data_dir, sample_training_data, sample_customer_data):
        """Test prediction works after training."""
        from models.train import ChurnModelTrainer
        from models.predict import ChurnPredictor
        
        X, y = sample_training_data
        
        # Train
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        trainer.train(X, y)
        model_path = trainer.save_model()
        
        # Predict
        predictor = ChurnPredictor(model_path=model_path)
        result = predictor.predict(sample_customer_data)
        
        assert result is not None
        assert 'churn_probability' in result
        assert 0 <= result['churn_probability'] <= 1


@pytest.mark.integration
class TestDataFlowIntegration:
    """Test data flow between components."""
    
    def test_raw_to_prediction_flow(self, temp_data_dir):
        """Test complete flow from raw data to predictions."""
        from preprocessing.pipeline import PreprocessingPipeline
        from models.train import ChurnModelTrainer
        from models.predict import ChurnPredictor
        
        # Create raw data
        raw_dir = os.path.join(temp_data_dir, 'raw')
        
        # Minimal raw data
        behavioral_df = pd.DataFrame({
            'customer_id': [f'CUST_{i:04d}' for i in range(50)],
            'tenure': np.random.randint(1, 72, 50),
            'monthly_charges': np.random.uniform(20, 100, 50),
            'total_charges': np.random.uniform(100, 5000, 50),
            'usage_frequency': np.random.randint(0, 100, 50),
            'complaints_count': np.random.randint(0, 10, 50),
            'payment_delays': np.random.randint(0, 5, 50),
            'satisfaction_score': np.random.uniform(1, 5, 50),
            'support_tickets': np.random.randint(0, 10, 50),
            'last_interaction_days': np.random.randint(0, 60, 50),
            'avg_call_duration': np.random.uniform(1, 30, 50),
            'data_usage_gb': np.random.uniform(0, 100, 50),
            'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], 50),
            'internet_service': np.random.choice(['Fiber optic', 'DSL', 'No'], 50),
            'churn': np.random.randint(0, 2, 50)
        })
        behavioral_df.to_csv(os.path.join(raw_dir, 'behavioral_data.csv'), index=False)
        
        # Transaction data
        transaction_df = pd.DataFrame({
            'customer_id': [f'CUST_{i:04d}' for i in range(50)],
            'monthly_charges': np.random.uniform(20, 100, 50),
            'total_charges': np.random.uniform(100, 5000, 50),
            'payment_delays': np.random.randint(0, 5, 50),
            'payment_method': np.random.choice(['Credit Card', 'Bank Transfer'], 50)
        })
        transaction_df.to_csv(os.path.join(raw_dir, 'transaction_data.csv'), index=False)
        
        # Technical data
        technical_df = pd.DataFrame({
            'customer_id': [f'CUST_{i:04d}' for i in range(50)],
            'network_quality': np.random.uniform(0, 10, 50),
            'data_speed': np.random.uniform(10, 100, 50)
        })
        technical_df.to_csv(os.path.join(raw_dir, 'technical_data.csv'), index=False)
        
        # Step 1: Preprocess
        pipeline = PreprocessingPipeline(data_dir=temp_data_dir)
        train_df, test_df = pipeline.run(save_outputs=True)
        
        assert train_df is not None
        assert 'churn' in train_df.columns
        
        # Step 2: Train
        exclude_cols = ['customer_id', 'churn', 'tenure_group', 'charges_category']
        feature_cols = [col for col in train_df.columns 
                       if col not in exclude_cols 
                       and train_df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
        
        X_train = train_df[feature_cols]
        y_train = train_df['churn']
        
        trainer = ChurnModelTrainer(model_dir=os.path.join(temp_data_dir, 'processed'))
        trainer.train(X_train, y_train)
        model_path = trainer.save_model()
        
        # Step 3: Predict
        predictor = ChurnPredictor(model_path=model_path)
        
        sample_customer = {col: train_df[col].iloc[0] for col in feature_cols}
        sample_customer['customer_id'] = 'TEST_001'
        
        result = predictor.predict(sample_customer)
        
        assert result is not None
        assert 'churn_probability' in result
        assert result['risk_level'] in ['Low', 'Medium', 'High']
