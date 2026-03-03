"""
Data Cleaner Module
===================
Handles data cleaning operations including:
- Missing value imputation
- Outlier detection and handling
- Data type conversions
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Union


class DataCleaner:
    """
    A class for cleaning and preprocessing raw telecom customer data.
    
    Attributes:
        numeric_columns: List of numerical column names
        categorical_columns: List of categorical column names
        imputation_stats: Dictionary storing imputation values used
    """
    
    def __init__(self):
        self.numeric_columns: List[str] = []
        self.categorical_columns: List[str] = []
        self.imputation_stats: Dict[str, Union[float, str]] = {}
        self._is_fitted = False
    
    def fit(self, df: pd.DataFrame, 
            numeric_cols: Optional[List[str]] = None,
            categorical_cols: Optional[List[str]] = None) -> 'DataCleaner':
        """
        Fit the cleaner on training data to learn imputation values.
        
        Args:
            df: Input DataFrame
            numeric_cols: List of numeric column names (auto-detected if None)
            categorical_cols: List of categorical column names (auto-detected if None)
            
        Returns:
            self: Fitted DataCleaner instance
        """
        # Auto-detect column types if not provided
        if numeric_cols is None:
            self.numeric_columns = df.select_dtypes(
                include=['int64', 'float64', 'int32', 'float32']
            ).columns.tolist()
        else:
            self.numeric_columns = numeric_cols
            
        if categorical_cols is None:
            self.categorical_columns = df.select_dtypes(
                include=['object', 'category', 'bool']
            ).columns.tolist()
        else:
            self.categorical_columns = categorical_cols
        
        # Calculate imputation values for numeric columns (median)
        for col in self.numeric_columns:
            if col in df.columns:
                self.imputation_stats[col] = df[col].median()
        
        # Calculate imputation values for categorical columns (mode)
        for col in self.categorical_columns:
            if col in df.columns:
                mode_values = df[col].mode()
                self.imputation_stats[col] = mode_values[0] if len(mode_values) > 0 else 'Unknown'
        
        self._is_fitted = True
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply cleaning transformations to the data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        if not self._is_fitted:
            raise ValueError("DataCleaner must be fitted before transform. Call fit() first.")
        
        df_clean = df.copy()
        
        # Handle missing values
        df_clean = self._impute_missing(df_clean)
        
        # Handle outliers in numeric columns
        df_clean = self._handle_outliers(df_clean)
        
        # Convert data types
        df_clean = self._convert_types(df_clean)
        
        return df_clean
    
    def fit_transform(self, df: pd.DataFrame,
                      numeric_cols: Optional[List[str]] = None,
                      categorical_cols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            df: Input DataFrame
            numeric_cols: List of numeric column names
            categorical_cols: List of categorical column names
            
        Returns:
            Cleaned DataFrame
        """
        self.fit(df, numeric_cols, categorical_cols)
        return self.transform(df)
    
    def _impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values using stored statistics."""
        for col, value in self.imputation_stats.items():
            if col in df.columns:
                df[col] = df[col].fillna(value)
        return df
    
    def _handle_outliers(self, df: pd.DataFrame, 
                         method: str = 'clip',
                         threshold: float = 3.0) -> pd.DataFrame:
        """
        Handle outliers in numeric columns.
        
        Args:
            df: Input DataFrame
            method: 'clip' to cap values, 'remove' to remove rows
            threshold: Z-score threshold for outlier detection
            
        Returns:
            DataFrame with handled outliers
        """
        for col in self.numeric_columns:
            if col in df.columns and col != 'churn':  # Don't modify target
                mean = df[col].mean()
                std = df[col].std()
                
                if std > 0:  # Avoid division by zero
                    if method == 'clip':
                        lower = mean - threshold * std
                        upper = mean + threshold * std
                        df[col] = df[col].clip(lower=lower, upper=upper)
        
        return df
    
    def _convert_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert columns to appropriate data types."""
        # Ensure numeric columns are float/int
        for col in self.numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Ensure categorical columns are string/category
        for col in self.categorical_columns:
            if col in df.columns:
                df[col] = df[col].astype(str)
        
        return df
    
    def get_missing_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate a report of missing values in the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with missing value statistics
        """
        missing_count = df.isnull().sum()
        missing_percent = (missing_count / len(df)) * 100
        
        report = pd.DataFrame({
            'column': df.columns,
            'missing_count': missing_count.values,
            'missing_percent': missing_percent.values,
            'dtype': df.dtypes.values
        })
        
        return report[report['missing_count'] > 0].sort_values(
            'missing_percent', ascending=False
        )
    
    def remove_duplicates(self, df: pd.DataFrame, 
                          subset: Optional[List[str]] = None,
                          keep: str = 'first') -> pd.DataFrame:
        """
        Remove duplicate rows from the dataset.
        
        Args:
            df: Input DataFrame
            subset: Columns to consider for duplicates
            keep: Which duplicate to keep ('first', 'last', False)
            
        Returns:
            DataFrame without duplicates
        """
        initial_rows = len(df)
        df_clean = df.drop_duplicates(subset=subset, keep=keep)
        removed_rows = initial_rows - len(df_clean)
        
        if removed_rows > 0:
            print(f"Removed {removed_rows} duplicate rows")
        
        return df_clean


if __name__ == "__main__":
    # Example usage
    import os
    
    # Load sample data
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw')
    
    # Load and merge datasets
    technical = pd.read_csv(os.path.join(data_path, 'technical_data.csv'))
    behavioral = pd.read_csv(os.path.join(data_path, 'behavioral_data.csv'))
    transaction = pd.read_csv(os.path.join(data_path, 'transaction_data.csv'))
    
    # Merge datasets
    df = technical.merge(behavioral, on='customer_id')
    df = df.merge(transaction, on='customer_id')
    
    # Clean data
    cleaner = DataCleaner()
    df_clean = cleaner.fit_transform(df)
    
    print("Original shape:", df.shape)
    print("Cleaned shape:", df_clean.shape)
    print("\nMissing values report:")
    print(cleaner.get_missing_report(df))
