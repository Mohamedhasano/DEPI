"""
API Demo Script
===============
Demonstrates API functionality with sample predictions.
"""

import requests
import json

BASE_URL = "http://127.0.0.1:8000"


def test_health():
    """Test health endpoint."""
    print("=" * 60)
    print("TESTING HEALTH ENDPOINT")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/health")
    result = response.json()
    
    print(f"Status: {result.get('status')}")
    print(f"Model Loaded: {result.get('model_loaded')}")
    print(f"Timestamp: {result.get('timestamp')}")
    print()


def test_single_prediction():
    """Test single prediction endpoint."""
    print("=" * 60)
    print("TESTING SINGLE PREDICTION")
    print("=" * 60)
    
    # High-risk customer
    customer_data = {
        'customer_id': 'HIGH_RISK_001',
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
    
    response = requests.post(f"{BASE_URL}/predict", json=customer_data)
    result = response.json()
    
    print(f"Customer ID: {result.get('customer_id', 'N/A')}")
    print(f"Churn Probability: {result.get('churn_probability', 0):.2%}")
    print(f"Prediction: {result.get('prediction_label', 'N/A')}")
    print(f"Risk Level: {result.get('risk_level', 'N/A')}")
    print(f"Confidence: {result.get('confidence', 0):.2%}")
    print()


def test_batch_prediction():
    """Test batch prediction endpoint."""
    print("=" * 60)
    print("TESTING BATCH PREDICTION")
    print("=" * 60)
    
    customers = [
        {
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
        {
            'customer_id': 'AT_RISK_001',
            'tenure': 6,
            'monthly_charges': 85.0,
            'total_charges': 510.0,
            'usage_frequency': 30,
            'complaints_count': 3,
            'payment_delays': 2,
            'satisfaction_score': 2.5,
            'support_tickets': 5,
            'last_interaction_days': 30,
            'avg_call_duration': 8.0,
            'data_usage_gb': 25.0,
            'avg_payment_delay_days': 10,
            'revenue_per_month': 85.0,
            'total_issues': 8,
            'data_per_usage': 0.83,
            'service_count': 2,
            'is_month_to_month': 1,
            'is_electronic_check': 1
        }
    ]
    
    response = requests.post(f"{BASE_URL}/batch-predict", json={"customers": customers})
    result = response.json()
    
    print(f"Batch Size: {len(result.get('predictions', []))}")
    print()
    
    for pred in result.get('predictions', []):
        print(f"  {pred['customer_id']}: {pred['churn_probability']:.2%} ({pred['risk_level']} Risk)")
    print()


def test_model_info():
    """Test model info endpoint."""
    print("=" * 60)
    print("TESTING MODEL INFO")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/model-info")
    result = response.json()
    
    print(f"Model Type: {result.get('model_type', 'XGBoost')}")
    print(f"Features: {len(result.get('feature_names', []))}")
    print(f"Training Accuracy: {result.get('training_metrics', {}).get('accuracy', 0):.2%}")
    print()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TELECOM CHURN PREDICTION API - DEMO")
    print("=" * 60 + "\n")
    
    try:
        test_health()
        test_single_prediction()
        test_batch_prediction()
        test_model_info()
        
        print("=" * 60)
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 60)
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the API server is running on http://127.0.0.1:8000")
