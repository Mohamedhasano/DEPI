"""
Feature Engineering Module
==========================
Handles feature engineering operations including:
- Feature scaling/normalization
- Categorical encoding
- Feature creation
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import joblib
import os


class FeatureEngineer:
    """
    A class for engineering features for churn prediction model.
    
    Handles:
        - Numerical feature scaling (StandardScaler)
        - Categorical encoding (Label/OneHot)
        - Derived feature creation
    """
    
    def __init__(self, scaling_method: str = 'standard'):
        """
        Initialize FeatureEngineer.
        
        Args:
            scaling_method: 'standard' for StandardScaler, 'minmax' for MinMaxScaler
        """
        self.scaling_method = scaling_method
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_names: List[str] = []
        self.numeric_features: List[str] = []
        self.categorical_features: List[str] = []
        self._is_fitted = False
        
    def fit(self, df: pd.DataFrame,
            numeric_features: Optional[List[str]] = None,
            categorical_features: Optional[List[str]] = None,
            target_col: str = 'churn') -> 'FeatureEngineer':
        """
        Fit the feature engineer on training data.
        
        Args:
            df: Input DataFrame
            numeric_features: List of numeric feature names
            categorical_features: List of categorical feature names
            target_col: Name of target column to exclude from features
            
        Returns:
            self: Fitted FeatureEngineer instance
        """
        # Auto-detect features if not provided
        if numeric_features is None:
            self.numeric_features = df.select_dtypes(
                include=['int64', 'float64', 'int32', 'float32']
            ).columns.tolist()
            # Remove target column
            if target_col in self.numeric_features:
                self.numeric_features.remove(target_col)
        else:
            self.numeric_features = numeric_features
            
        if categorical_features is None:
            self.categorical_features = df.select_dtypes(
                include=['object', 'category']
            ).columns.tolist()
            # Remove ID column
            if 'customer_id' in self.categorical_features:
                self.categorical_features.remove('customer_id')
        else:
            self.categorical_features = categorical_features
        
        # Fit scaler on numeric features
        if self.numeric_features:
            numeric_data = df[self.numeric_features].values
            self.scaler.fit(numeric_data)
        
        # Fit label encoders for categorical features
        for col in self.categorical_features:
            if col in df.columns:
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                self.label_encoders[col] = le
        
        self._is_fitted = True
        return self
    
    def transform(self, df: pd.DataFrame, 
                  include_derived: bool = True) -> pd.DataFrame:
        """
        Transform data using fitted scalers and encoders.
        
        Args:
            df: Input DataFrame
            include_derived: Whether to include derived features
            
        Returns:
            Transformed DataFrame
        """
        if not self._is_fitted:
            raise ValueError("FeatureEngineer must be fitted before transform.")
        
        df_transformed = df.copy()
        
        # Create derived features first
        if include_derived:
            df_transformed = self._create_derived_features(df_transformed)
        
        # Scale numeric features
        if self.numeric_features:
            numeric_cols_present = [c for c in self.numeric_features if c in df_transformed.columns]
            if numeric_cols_present:
                df_transformed[numeric_cols_present] = self.scaler.transform(
                    df_transformed[numeric_cols_present].values
                )
        
        # Encode categorical features
        for col, encoder in self.label_encoders.items():
            if col in df_transformed.columns:
                # Handle unseen categories
                df_transformed[col] = df_transformed[col].astype(str)
                df_transformed[col] = df_transformed[col].apply(
                    lambda x: x if x in encoder.classes_ else encoder.classes_[0]
                )
                df_transformed[col + '_encoded'] = encoder.transform(df_transformed[col])
        
        return df_transformed
    
    def fit_transform(self, df: pd.DataFrame,
                      numeric_features: Optional[List[str]] = None,
                      categorical_features: Optional[List[str]] = None,
                      target_col: str = 'churn',
                      include_derived: bool = True) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            df: Input DataFrame
            numeric_features: List of numeric feature names
            categorical_features: List of categorical feature names
            target_col: Name of target column
            include_derived: Whether to include derived features
            
        Returns:
            Transformed DataFrame
        """
        self.fit(df, numeric_features, categorical_features, target_col)
        return self.transform(df, include_derived)
    
    def _create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features from existing columns.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new derived features
        """
        # Revenue per month
        if 'total_charges' in df.columns and 'tenure' in df.columns:
            df['revenue_per_month'] = df.apply(
                lambda x: x['total_charges'] / x['tenure'] if x['tenure'] > 0 else x['monthly_charges'],
                axis=1
            )
        
        # Total issues (complaints + support tickets)
        if 'complaints_count' in df.columns and 'support_tickets' in df.columns:
            df['total_issues'] = df['complaints_count'] + df['support_tickets']
        
        # Data per usage session
        if 'data_usage_gb' in df.columns and 'usage_frequency' in df.columns:
            df['data_per_usage'] = df.apply(
                lambda x: x['data_usage_gb'] / x['usage_frequency'] if x['usage_frequency'] > 0 else 0,
                axis=1
            )
        
        # Service count (number of additional services)
        service_cols = ['online_security', 'online_backup', 'device_protection', 
                        'tech_support', 'streaming_tv', 'streaming_movies']
        existing_service_cols = [c for c in service_cols if c in df.columns]
        if existing_service_cols:
            df['service_count'] = df[existing_service_cols].apply(
                lambda x: sum(1 for v in x if v == 'Yes'),
                axis=1
            )
        
        # Tenure group
        if 'tenure' in df.columns:
            df['tenure_group'] = pd.cut(
                df['tenure'],
                bins=[0, 12, 24, 48, 72],
                labels=['0-12', '13-24', '25-48', '49-72'],
                include_lowest=True
            )
        
        # Charges category
        if 'monthly_charges' in df.columns:
            df['charges_category'] = pd.cut(
                df['monthly_charges'],
                bins=[0, 35, 70, 100, float('inf')],
                labels=['Low', 'Medium', 'High', 'Premium']
            )
        
        # Risk indicators
        if 'contract_type' in df.columns:
            df['is_month_to_month'] = (df['contract_type'] == 'Month-to-month').astype(int)
        
        if 'payment_method' in df.columns:
            df['is_electronic_check'] = (df['payment_method'] == 'Electronic check').astype(int)
        
        return df
    
    def get_feature_importance_names(self) -> List[str]:
        """
        Get list of all feature names after transformation.
        
        Returns:
            List of feature names
        """
        feature_names = self.numeric_features.copy()
        
        # Add derived features
        derived = ['revenue_per_month', 'total_issues', 'data_per_usage', 
                   'service_count', 'is_month_to_month', 'is_electronic_check']
        feature_names.extend(derived)
        
        # Add encoded categorical features
        for col in self.categorical_features:
            feature_names.append(f'{col}_encoded')
        
        return feature_names
    
    def save(self, filepath: str) -> None:
        """
        Save the fitted feature engineer to disk.
        
        Args:
            filepath: Path to save the object
        """
        if not self._is_fitted:
            raise ValueError("Cannot save unfitted FeatureEngineer")
        
        save_dict = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'numeric_features': self.numeric_features,
            'categorical_features': self.categorical_features,
            'scaling_method': self.scaling_method
        }
        joblib.dump(save_dict, filepath)
        print(f"FeatureEngineer saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'FeatureEngineer':
        """
        Load a fitted feature engineer from disk.
        
        Args:
            filepath: Path to load the object from
            
        Returns:
            Loaded FeatureEngineer instance
        """
        save_dict = joblib.load(filepath)
        
        instance = cls(scaling_method=save_dict['scaling_method'])
        instance.scaler = save_dict['scaler']
        instance.label_encoders = save_dict['label_encoders']
        instance.numeric_features = save_dict['numeric_features']
        instance.categorical_features = save_dict['categorical_features']
        instance._is_fitted = True
        
        return instance


if __name__ == "__main__":
    # Example usage
    from data_cleaner import DataCleaner
    
    # Load sample data
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw')
    
    technical = pd.read_csv(os.path.join(data_path, 'technical_data.csv'))
    behavioral = pd.read_csv(os.path.join(data_path, 'behavioral_data.csv'))
    transaction = pd.read_csv(os.path.join(data_path, 'transaction_data.csv'))
    
    # Merge and clean
    df = technical.merge(behavioral, on='customer_id')
    df = df.merge(transaction, on='customer_id')
    
    cleaner = DataCleaner()
    df_clean = cleaner.fit_transform(df)
    
    # Engineer features
    engineer = FeatureEngineer()
    df_engineered = engineer.fit_transform(df_clean)
    
    print("Engineered DataFrame shape:", df_engineered.shape)
    print("\nFeature names:")
    print(engineer.get_feature_importance_names())
    print("\nSample of engineered data:")
    print(df_engineered.head())
