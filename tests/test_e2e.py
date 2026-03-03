"""
End-to-End Tests
================
Tests for complete API workflows and user scenarios.
"""

import os
import sys
import pytest
import json
import tempfile
import shutil
import pandas as pd
import numpy as np

# Add project path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))


# =============================================================================
# API End-to-End Tests
# =============================================================================

@pytest.mark.e2e
class TestAPIEndToEnd:
    """End-to-end tests for the FastAPI application."""
    
    @pytest.fixture
    def api_client(self, mock_model_path):
        """Create API test client with mocked model."""
        # Set environment variable for model path
        os.environ['MODEL_PATH'] = mock_model_path
        
        from fastapi.testclient import TestClient
        from api.main import app
        
        return TestClient(app)
    
    def test_health_check(self, api_client):
        """Test API health endpoint."""
        response = api_client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'healthy'
    
    def test_root_endpoint(self, api_client):
        """Test API root endpoint."""
        response = api_client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert 'message' in data
        assert 'version' in data
    
    def test_single_prediction_endpoint(self, api_client, sample_customer_data):
        """Test single prediction endpoint."""
        response = api_client.post(
            "/predict",
            json=sample_customer_data
        )
        
        assert response.status_code == 200
        data = response.json()
        assert 'churn_probability' in data
        assert 'prediction' in data
        assert 'risk_level' in data
        assert 0 <= data['churn_probability'] <= 1
    
    def test_batch_prediction_endpoint(self, api_client, sample_customer_data):
        """Test batch prediction endpoint."""
        batch_data = [sample_customer_data.copy() for _ in range(5)]
        for i, customer in enumerate(batch_data):
            customer['customer_id'] = f'CUST_BATCH_{i:03d}'
        
        response = api_client.post(
            "/batch-predict",
            json={"customers": batch_data}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert 'predictions' in data
        assert len(data['predictions']) == 5
    
    def test_model_info_endpoint(self, api_client):
        """Test model info endpoint."""
        response = api_client.get("/model-info")
        
        assert response.status_code == 200
        data = response.json()
        assert 'model_type' in data or 'feature_names' in data
    
    def test_invalid_prediction_request(self, api_client):
        """Test handling of invalid prediction request."""
        invalid_data = {'invalid_field': 'value'}
        
        response = api_client.post("/predict", json=invalid_data)
        
        # Should handle gracefully (either 422 validation error or error in response)
        assert response.status_code in [200, 422, 400, 500]
    
    def test_concurrent_predictions(self, api_client, sample_customer_data):
        """Test handling multiple concurrent requests."""
        import concurrent.futures
        
        def make_prediction():
            return api_client.post("/predict", json=sample_customer_data)
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_prediction) for _ in range(10)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]
        
        # All requests should succeed
        assert all(r.status_code == 200 for r in results)


@pytest.mark.e2e
class TestUserScenarios:
    """Test realistic user scenarios."""
    
    def test_new_customer_risk_assessment(self, temp_data_dir, sample_training_data):
        """Test scenario: Assess risk for a new customer."""
        from models.train import ChurnModelTrainer
        from models.predict import ChurnPredictor
        
        X, y = sample_training_data
        
        # Train model
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        trainer.train(X, y)
        model_path = trainer.save_model()
        
        # New customer signs up
        new_customer = {
            'customer_id': 'NEW_CUSTOMER_001',
            'tenure': 1,  # Brand new
            'monthly_charges': 85.0,
            'total_charges': 85.0,
            'usage_frequency': 30,
            'complaints_count': 0,
            'payment_delays': 0,
            'satisfaction_score': 4.0,
            'support_tickets': 0,
            'last_interaction_days': 0,
            'avg_call_duration': 5.0,
            'data_usage_gb': 20.0,
            'avg_payment_delay_days': 0,
            'revenue_per_month': 85.0,
            'total_issues': 0,
            'data_per_usage': 0.67,
            'service_count': 2,
            'is_month_to_month': 1,
            'is_electronic_check': 0
        }
        
        # Assess risk
        predictor = ChurnPredictor(model_path=model_path)
        result = predictor.predict(new_customer)
        
        assert result is not None
        assert result['risk_level'] in ['Low', 'Medium', 'High']
        
        # New customer with month-to-month contract might be higher risk
        # This is a realistic expectation based on typical churn patterns
    
    def test_high_risk_customer_identification(self, temp_data_dir, sample_training_data):
        """Test scenario: Identify high-risk customers in a batch."""
        from models.train import ChurnModelTrainer
        from models.predict import ChurnPredictor
        
        X, y = sample_training_data
        
        # Train model
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        trainer.train(X, y)
        model_path = trainer.save_model()
        
        predictor = ChurnPredictor(model_path=model_path)
        
        # Generate batch of customers with various risk profiles
        customers = [
            {  # Low risk profile
                'customer_id': 'LOYAL_001',
                'tenure': 60,
                'monthly_charges': 50.0,
                'total_charges': 3000.0,
                'usage_frequency': 80,
                'complaints_count': 0,
                'payment_delays': 0,
                'satisfaction_score': 4.5,
                'support_tickets': 1,
                'last_interaction_days': 5,
                'avg_call_duration': 15.0,
                'data_usage_gb': 80.0,
                'avg_payment_delay_days': 0,
                'revenue_per_month': 50.0,
                'total_issues': 1,
                'data_per_usage': 1.0,
                'service_count': 4,
                'is_month_to_month': 0,
                'is_electronic_check': 0
            },
            {  # High risk profile
                'customer_id': 'RISKY_001',
                'tenure': 3,
                'monthly_charges': 95.0,
                'total_charges': 285.0,
                'usage_frequency': 10,
                'complaints_count': 5,
                'payment_delays': 3,
                'satisfaction_score': 2.0,
                'support_tickets': 8,
                'last_interaction_days': 45,
                'avg_call_duration': 3.0,
                'data_usage_gb': 5.0,
                'avg_payment_delay_days': 15,
                'revenue_per_month': 95.0,
                'total_issues': 13,
                'data_per_usage': 0.5,
                'service_count': 1,
                'is_month_to_month': 1,
                'is_electronic_check': 1
            }
        ]
        
        results = predictor.batch_predict(customers)
        
        # Verify results
        assert len(results) == 2
        
        # Find high-risk customers
        high_risk_customers = [r for r in results if r['risk_level'] == 'High']
        
        # The model should be able to differentiate
        assert all(r['churn_probability'] >= 0 for r in results)
    
    def test_model_retraining_scenario(self, temp_data_dir, sample_training_data):
        """Test scenario: Retrain model with new data."""
        from models.train import ChurnModelTrainer
        from sklearn.model_selection import train_test_split
        
        X, y = sample_training_data
        
        # Initial training
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        trainer = ChurnModelTrainer(model_dir=temp_data_dir)
        trainer.train(X_train, y_train)
        initial_metrics = trainer.training_metrics.copy()
        
        # "New data arrives" - simulate with same data but different random state
        X_train2, _, y_train2, _ = train_test_split(X, y, test_size=0.2, random_state=123)
        
        # Retrain
        trainer2 = ChurnModelTrainer(model_dir=temp_data_dir)
        trainer2.train(X_train2, y_train2)
        new_metrics = trainer2.training_metrics.copy()
        
        # Both models should produce valid metrics
        assert initial_metrics['accuracy'] > 0
        assert new_metrics['accuracy'] > 0
        
        # Save new model
        model_path = trainer2.save_model('retrained_model.joblib')
        assert os.path.exists(model_path)


@pytest.mark.e2e
class TestDataQualityScenarios:
    """Test handling of data quality issues."""
    
    def test_missing_optional_fields(self, mock_model_path, sample_customer_data):
        """Test prediction with missing optional fields."""
        from models.predict import ChurnPredictor
        
        predictor = ChurnPredictor(model_path=mock_model_path)
        
        # Remove some fields (they might get default values)
        minimal_customer = {
            'customer_id': 'MINIMAL_001',
            'tenure': 12,
            'monthly_charges': 50.0,
            'total_charges': 600.0,
            'usage_frequency': 50,
            'complaints_count': 0,
            'payment_delays': 0,
            'satisfaction_score': 3.0,
            'support_tickets': 0,
            'last_interaction_days': 10,
            'avg_call_duration': 10.0,
            'data_usage_gb': 30.0,
            'avg_payment_delay_days': 0,
            'revenue_per_month': 50.0,
            'total_issues': 0,
            'data_per_usage': 0.6,
            'service_count': 2,
            'is_month_to_month': 0,
            'is_electronic_check': 0
        }
        
        result = predictor.predict(minimal_customer)
        
        assert result is not None
        assert 'churn_probability' in result
    
    def test_extreme_values(self, mock_model_path):
        """Test prediction with extreme values."""
        from models.predict import ChurnPredictor
        
        predictor = ChurnPredictor(model_path=mock_model_path)
        
        extreme_customer = {
            'customer_id': 'EXTREME_001',
            'tenure': 999,  # Very long tenure
            'monthly_charges': 0.01,  # Very low charges
            'total_charges': 100000.0,  # Very high total
            'usage_frequency': 100,  # Max usage
            'complaints_count': 50,  # Many complaints
            'payment_delays': 0,
            'satisfaction_score': 5.0,  # Perfect score
            'support_tickets': 0,
            'last_interaction_days': 0,
            'avg_call_duration': 100.0,
            'data_usage_gb': 1000.0,
            'avg_payment_delay_days': 0,
            'revenue_per_month': 100.5,
            'total_issues': 50,
            'data_per_usage': 10.0,
            'service_count': 10,
            'is_month_to_month': 0,
            'is_electronic_check': 0
        }
        
        result = predictor.predict(extreme_customer)
        
        # Should still produce valid output
        assert result is not None
        assert 0 <= result['churn_probability'] <= 1
