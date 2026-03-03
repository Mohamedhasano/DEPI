"""
Preprocessing Module Tests
==========================
Unit tests for data preprocessing components.
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys

# Add project path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing.data_cleaner import DataCleaner
from preprocessing.feature_engineer import FeatureEngineer


class TestDataCleaner:
    """Tests for DataCleaner class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'customer_id': ['C001', 'C002', 'C003', 'C004', 'C005'],
            'tenure': [12, 24, None, 36, 48],
            'monthly_charges': [50.0, 75.0, 85.0, None, 100.0],
            'contract_type': ['Month-to-month', 'One year', 'Two year', 'Month-to-month', None],
            'churn': [0, 1, 0, 1, 0]
        })
    
    def test_fit_detects_column_types(self, sample_data):
        """Test that fit correctly detects column types."""
        cleaner = DataCleaner()
        cleaner.fit(sample_data)
        
        assert 'tenure' in cleaner.numeric_columns
        assert 'monthly_charges' in cleaner.numeric_columns
        assert 'contract_type' in cleaner.categorical_columns
    
    def test_transform_imputes_missing_numeric(self, sample_data):
        """Test that missing numeric values are imputed."""
        cleaner = DataCleaner()
        df_clean = cleaner.fit_transform(sample_data)
        
        assert df_clean['tenure'].isna().sum() == 0
        assert df_clean['monthly_charges'].isna().sum() == 0
    
    def test_transform_imputes_missing_categorical(self, sample_data):
        """Test that missing categorical values are imputed."""
        cleaner = DataCleaner()
        df_clean = cleaner.fit_transform(sample_data)
        
        # Check no NaN values remain
        assert df_clean['contract_type'].isna().sum() == 0
    
    def test_fit_transform_same_as_separate(self, sample_data):
        """Test that fit_transform produces same result as fit then transform."""
        cleaner1 = DataCleaner()
        df1 = cleaner1.fit_transform(sample_data)
        
        cleaner2 = DataCleaner()
        cleaner2.fit(sample_data)
        df2 = cleaner2.transform(sample_data)
        
        pd.testing.assert_frame_equal(df1, df2)
    
    def test_remove_duplicates(self, sample_data):
        """Test duplicate removal."""
        # Add duplicate row
        df_with_dup = pd.concat([sample_data, sample_data.iloc[[0]]], ignore_index=True)
        
        cleaner = DataCleaner()
        df_no_dup = cleaner.remove_duplicates(df_with_dup)
        
        assert len(df_no_dup) == len(sample_data)


class TestFeatureEngineer:
    """Tests for FeatureEngineer class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'customer_id': ['C001', 'C002', 'C003'],
            'tenure': [12, 24, 36],
            'monthly_charges': [50.0, 75.0, 100.0],
            'total_charges': [600.0, 1800.0, 3600.0],
            'usage_frequency': [30, 50, 70],
            'complaints_count': [1, 2, 0],
            'support_tickets': [2, 1, 0],
            'data_usage_gb': [50.0, 80.0, 100.0],
            'contract_type': ['Month-to-month', 'One year', 'Two year'],
            'online_security': ['Yes', 'No', 'Yes'],
            'churn': [1, 0, 0]
        })
    
    def test_fit_identifies_features(self, sample_data):
        """Test that fit correctly identifies features."""
        engineer = FeatureEngineer()
        engineer.fit(sample_data)
        
        assert 'tenure' in engineer.numeric_features
        assert 'contract_type' in engineer.categorical_features
        assert 'churn' not in engineer.numeric_features
    
    def test_transform_creates_derived_features(self, sample_data):
        """Test that derived features are created."""
        engineer = FeatureEngineer()
        df_transformed = engineer.fit_transform(sample_data)
        
        assert 'revenue_per_month' in df_transformed.columns
        assert 'total_issues' in df_transformed.columns
        assert 'is_month_to_month' in df_transformed.columns
    
    def test_derived_feature_values(self, sample_data):
        """Test that derived feature values are correct."""
        engineer = FeatureEngineer()
        df_transformed = engineer.fit_transform(sample_data)
        
        # Check revenue_per_month calculation
        expected_rpm = sample_data['total_charges'] / sample_data['tenure']
        np.testing.assert_array_almost_equal(
            df_transformed['revenue_per_month'].values,
            expected_rpm.values,
            decimal=2
        )
        
        # Check total_issues
        expected_issues = sample_data['complaints_count'] + sample_data['support_tickets']
        np.testing.assert_array_equal(
            df_transformed['total_issues'].values,
            expected_issues.values
        )
    
    def test_categorical_encoding(self, sample_data):
        """Test that categorical features are encoded."""
        engineer = FeatureEngineer()
        df_transformed = engineer.fit_transform(sample_data)
        
        assert 'contract_type_encoded' in df_transformed.columns
        assert df_transformed['contract_type_encoded'].dtype in ['int64', 'int32']


class TestIntegration:
    """Integration tests for preprocessing pipeline."""
    
    def test_full_pipeline(self):
        """Test complete preprocessing pipeline."""
        # Create test data
        df = pd.DataFrame({
            'customer_id': [f'C{i:03d}' for i in range(10)],
            'tenure': [12, 24, None, 36, 48, 6, 18, 30, 42, 54],
            'monthly_charges': [50.0, 75.0, 85.0, None, 100.0, 45.0, 65.0, 80.0, 95.0, 110.0],
            'total_charges': [600.0, 1800.0, 1020.0, 2880.0, 4800.0, 270.0, 1170.0, 2400.0, 3990.0, 5940.0],
            'usage_frequency': [30, 50, 70, 40, 60, 20, 35, 55, 65, 75],
            'complaints_count': [1, 2, 0, 3, 0, 4, 1, 0, 2, 0],
            'support_tickets': [2, 1, 0, 2, 0, 3, 1, 1, 1, 0],
            'data_usage_gb': [50.0, 80.0, 100.0, 60.0, 90.0, 40.0, 70.0, 85.0, 95.0, 110.0],
            'contract_type': ['Month-to-month', 'One year', 'Two year'] * 3 + ['Month-to-month'],
            'churn': [1, 0, 0, 1, 0, 1, 0, 0, 1, 0]
        })
        
        # Clean data
        cleaner = DataCleaner()
        df_clean = cleaner.fit_transform(df)
        
        # Verify no missing values
        assert df_clean.isna().sum().sum() == 0
        
        # Engineer features
        engineer = FeatureEngineer()
        df_final = engineer.fit_transform(df_clean)
        
        # Verify derived features exist
        assert 'revenue_per_month' in df_final.columns
        assert 'total_issues' in df_final.columns
        
        # Verify shape
        assert len(df_final) == len(df)
        assert len(df_final.columns) > len(df.columns)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
