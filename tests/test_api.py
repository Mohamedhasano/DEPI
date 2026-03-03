"""
API Module Tests
================
Tests for FastAPI endpoints.
"""

import pytest
from fastapi.testclient import TestClient
import sys
import os

# Add project path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


# Skip tests if model not available
MODEL_PATH = os.path.join(
    os.path.dirname(__file__), '..', 'data', 'processed', 'churn_model.joblib'
)

pytestmark = pytest.mark.skipif(
    not os.path.exists(MODEL_PATH),
    reason="Model file not found - run training first"
)


@pytest.fixture
def client():
    """Create test client."""
    from api.main import app
    return TestClient(app)


class TestHealthEndpoints:
    """Tests for health check endpoints."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint returns API info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data


class TestPredictionEndpoints:
    """Tests for prediction endpoints."""
    
    def test_single_prediction(self, client):
        """Test single customer prediction."""
        customer_data = {
            "customer_id": "TEST001",
            "tenure": 24,
            "monthly_charges": 70.5,
            "total_charges": 1692.0,
            "usage_frequency": 45,
            "complaints_count": 2,
            "payment_delays": 1,
            "satisfaction_score": 3.5,
            "support_tickets": 2,
            "last_interaction_days": 15,
            "avg_call_duration": 12.5,
            "data_usage_gb": 85.0,
            "avg_payment_delay_days": 5.0,
            "contract_type": "Two year",
            "internet_service": "Fiber optic"
        }
        
        response = client.post("/predict", json=customer_data)
        assert response.status_code == 200
        
        data = response.json()
        assert "customer_id" in data
        assert "prediction" in data
        assert "churn_probability" in data
        assert "risk_level" in data
        assert data["customer_id"] == "TEST001"
        assert 0 <= data["churn_probability"] <= 1
    
    def test_batch_prediction(self, client):
        """Test batch prediction endpoint."""
        customers = {
            "customers": [
                {
                    "customer_id": "BATCH001",
                    "tenure": 12,
                    "monthly_charges": 85.0,
                    "total_charges": 1020.0
                },
                {
                    "customer_id": "BATCH002",
                    "tenure": 36,
                    "monthly_charges": 55.0,
                    "total_charges": 1980.0
                }
            ]
        }
        
        response = client.post("/batch-predict", json=customers)
        assert response.status_code == 200
        
        data = response.json()
        assert "predictions" in data
        assert "summary" in data
        assert len(data["predictions"]) == 2
        assert data["summary"]["total_customers"] == 2
    
    def test_invalid_prediction_request(self, client):
        """Test prediction with invalid data."""
        invalid_data = {
            "customer_id": "INVALID",
            # Missing required fields
        }
        
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error


class TestModelInfoEndpoint:
    """Tests for model info endpoint."""
    
    def test_model_info(self, client):
        """Test model info endpoint."""
        response = client.get("/model-info")
        assert response.status_code == 200
        
        data = response.json()
        assert "model_type" in data
        assert "n_features" in data
        assert "feature_names" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
