"""
Pytest Configuration and Fixtures
=================================
Shared fixtures for all tests.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np
from typing import Dict, Any
import tempfile
import shutil

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))


# =============================================================================
# Fixtures - Sample Data
# =============================================================================

@pytest.fixture
def sample_customer_data() -> Dict[str, Any]:
    """Generate sample customer data for testing."""
    return {
        'customer_id': 'CUST_TEST_001',
        'tenure': 24,
        'monthly_charges': 75.50,
        'total_charges': 1812.0,
        'usage_frequency': 45,
        'complaints_count': 2,
        'payment_delays': 1,
        'satisfaction_score': 3.5,
        'support_tickets': 3,
        'last_interaction_days': 15,
        'avg_call_duration': 12.5,
        'data_usage_gb': 45.0,
        'avg_payment_delay_days': 5,
        'revenue_per_month': 75.50,
        'total_issues': 5,
        'data_per_usage': 1.0,
        'service_count': 3,
        'is_month_to_month': 0,
        'is_electronic_check': 0
    }


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Generate sample DataFrame for testing."""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'customer_id': [f'CUST_{i:04d}' for i in range(n_samples)],
        'tenure': np.random.randint(1, 72, n_samples),
        'monthly_charges': np.random.uniform(20, 100, n_samples),
        'total_charges': np.random.uniform(100, 5000, n_samples),
        'usage_frequency': np.random.randint(0, 100, n_samples),
        'complaints_count': np.random.randint(0, 10, n_samples),
        'payment_delays': np.random.randint(0, 5, n_samples),
        'satisfaction_score': np.random.uniform(1, 5, n_samples),
        'support_tickets': np.random.randint(0, 10, n_samples),
        'last_interaction_days': np.random.randint(0, 60, n_samples),
        'avg_call_duration': np.random.uniform(1, 30, n_samples),
        'data_usage_gb': np.random.uniform(0, 100, n_samples),
        'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        'internet_service': np.random.choice(['Fiber optic', 'DSL', 'No'], n_samples),
        'churn': np.random.randint(0, 2, n_samples)
    }
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_training_data(sample_dataframe) -> tuple:
    """Generate training data (X, y) for testing."""
    df = sample_dataframe.copy()
    
    # Add derived features
    df['avg_payment_delay_days'] = df['payment_delays'] * 5
    df['revenue_per_month'] = df['total_charges'] / np.maximum(df['tenure'], 1)
    df['total_issues'] = df['complaints_count'] + df['support_tickets']
    df['data_per_usage'] = df['data_usage_gb'] / np.maximum(df['usage_frequency'], 1)
    df['service_count'] = 3
    df['is_month_to_month'] = (df['contract_type'] == 'Month-to-month').astype(int)
    df['is_electronic_check'] = 0
    
    # Select numeric features
    feature_cols = [
        'tenure', 'monthly_charges', 'total_charges', 'usage_frequency',
        'complaints_count', 'payment_delays', 'satisfaction_score',
        'support_tickets', 'last_interaction_days', 'avg_call_duration',
        'data_usage_gb', 'avg_payment_delay_days', 'revenue_per_month',
        'total_issues', 'data_per_usage', 'service_count',
        'is_month_to_month', 'is_electronic_check'
    ]
    
    X = df[feature_cols]
    y = df['churn']
    
    return X, y


@pytest.fixture
def temp_data_dir():
    """Create a temporary data directory for tests."""
    temp_dir = tempfile.mkdtemp()
    
    # Create subdirectories
    os.makedirs(os.path.join(temp_dir, 'raw'), exist_ok=True)
    os.makedirs(os.path.join(temp_dir, 'processed'), exist_ok=True)
    
    yield temp_dir
    
    # Cleanup
    shutil.rmtree(temp_dir)


@pytest.fixture
def mock_model_path(temp_data_dir, sample_training_data):
    """Create a mock trained model for testing."""
    from xgboost import XGBClassifier
    import joblib
    
    X, y = sample_training_data
    
    model = XGBClassifier(
        n_estimators=10,
        max_depth=3,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    model.fit(X, y)
    
    model_data = {
        'model': model,
        'feature_names': X.columns.tolist(),
        'best_params': {},
        'training_metrics': {'accuracy': 0.8}
    }
    
    model_path = os.path.join(temp_data_dir, 'processed', 'churn_model.joblib')
    joblib.dump(model_data, model_path)
    
    return model_path


# =============================================================================
# Fixtures - API Testing
# =============================================================================

@pytest.fixture
def test_client():
    """Create test client for FastAPI."""
    from fastapi.testclient import TestClient
    from api.main import app
    
    return TestClient(app)


# =============================================================================
# Fixtures - Configuration
# =============================================================================

@pytest.fixture
def test_config() -> Dict[str, Any]:
    """Test configuration."""
    return {
        'model_path': 'data/processed/churn_model.joblib',
        'data_path': 'data/processed',
        'log_level': 'DEBUG',
        'api_host': '127.0.0.1',
        'api_port': 8000
    }


# =============================================================================
# Pytest Hooks
# =============================================================================

def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "e2e: marks tests as end-to-end tests"
    )


def pytest_collection_modifyitems(config, items):
    """Modify collected test items."""
    # Skip slow tests unless explicitly requested
    if not config.getoption("-m"):
        skip_slow = pytest.mark.skip(reason="need -m 'slow' option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)
