"""
Preprocessing Pipeline Module
=============================
Main pipeline that orchestrates data loading, cleaning, and feature engineering.
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple, Optional
import joblib

from .data_cleaner import DataCleaner
from .feature_engineer import FeatureEngineer


class PreprocessingPipeline:
    """
    End-to-end preprocessing pipeline for telecom churn data.
    
    Orchestrates:
        1. Data loading and merging
        2. Data cleaning
        3. Feature engineering
        4. Train/test splitting
        5. Saving processed data
    """
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize the preprocessing pipeline.
        
        Args:
            data_dir: Path to data directory (defaults to project data folder)
        """
        if data_dir is None:
            self.data_dir = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data'
            )
        else:
            self.data_dir = data_dir
            
        self.raw_dir = os.path.join(self.data_dir, 'raw')
        self.processed_dir = os.path.join(self.data_dir, 'processed')
        
        self.cleaner = DataCleaner()
        self.engineer = FeatureEngineer()
        
        self._is_fitted = False
    
    def load_raw_data(self) -> pd.DataFrame:
        """
        Load and merge raw datasets.
        
        Returns:
            Merged DataFrame containing all raw data
        """
        print("Loading raw data...")
        
        # Load individual datasets
        technical_path = os.path.join(self.raw_dir, 'technical_data.csv')
        behavioral_path = os.path.join(self.raw_dir, 'behavioral_data.csv')
        transaction_path = os.path.join(self.raw_dir, 'transaction_data.csv')
        
        technical = pd.read_csv(technical_path)
        behavioral = pd.read_csv(behavioral_path)
        transaction = pd.read_csv(transaction_path)
        
        print(f"  Technical data: {technical.shape}")
        print(f"  Behavioral data: {behavioral.shape}")
        print(f"  Transaction data: {transaction.shape}")
        
        # Merge datasets on customer_id
        df = technical.merge(behavioral, on='customer_id', how='inner')
        df = df.merge(transaction, on='customer_id', how='inner')
        
        print(f"  Merged data: {df.shape}")
        
        return df
    
    def fit(self, df: pd.DataFrame) -> 'PreprocessingPipeline':
        """
        Fit the preprocessing pipeline on training data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            self: Fitted pipeline
        """
        print("\nFitting preprocessing pipeline...")
        
        # Fit cleaner
        self.cleaner.fit(df)
        df_clean = self.cleaner.transform(df)
        
        # Fit engineer
        self.engineer.fit(df_clean)
        
        self._is_fitted = True
        print("Pipeline fitted successfully.")
        
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted pipeline.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Transformed DataFrame
        """
        if not self._is_fitted:
            raise ValueError("Pipeline must be fitted before transform.")
        
        # Clean data
        df_clean = self.cleaner.transform(df)
        
        # Engineer features
        df_engineered = self.engineer.transform(df_clean)
        
        return df_engineered
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Transformed DataFrame
        """
        self.fit(df)
        return self.transform(df)
    
    def prepare_features(self, df: pd.DataFrame, 
                         target_col: str = 'churn') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare feature matrix X and target vector y.
        
        Args:
            df: Transformed DataFrame
            target_col: Name of target column
            
        Returns:
            Tuple of (X, y)
        """
        # Get feature columns (exclude non-feature columns)
        exclude_cols = ['customer_id', target_col, 'tenure_group', 'charges_category']
        exclude_cols.extend(self.engineer.categorical_features)  # Use encoded versions
        
        feature_cols = [col for col in df.columns 
                       if col not in exclude_cols 
                       and not df[col].dtype == 'object'
                       and not str(df[col].dtype) == 'category']
        
        X = df[feature_cols]
        y = df[target_col] if target_col in df.columns else None
        
        return X, y
    
    def split_data(self, df: pd.DataFrame, 
                   test_size: float = 0.2,
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into training and test sets.
        
        Args:
            df: Input DataFrame
            test_size: Proportion for test set
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (train_df, test_df)
        """
        from sklearn.model_selection import train_test_split
        
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state,
            stratify=df['churn'] if 'churn' in df.columns else None
        )
        
        print(f"\nData split:")
        print(f"  Training set: {train_df.shape}")
        print(f"  Test set: {test_df.shape}")
        
        return train_df, test_df
    
    def save_processed_data(self, df: pd.DataFrame, 
                            filename: str = 'features.csv') -> str:
        """
        Save processed data to CSV.
        
        Args:
            df: Processed DataFrame
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        os.makedirs(self.processed_dir, exist_ok=True)
        filepath = os.path.join(self.processed_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"Saved processed data to {filepath}")
        return filepath
    
    def save_pipeline(self, filename: str = 'preprocessing_pipeline.joblib') -> str:
        """
        Save fitted pipeline to disk.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        if not self._is_fitted:
            raise ValueError("Cannot save unfitted pipeline")
        
        os.makedirs(self.processed_dir, exist_ok=True)
        filepath = os.path.join(self.processed_dir, filename)
        
        save_dict = {
            'cleaner': self.cleaner,
            'engineer': self.engineer,
            'data_dir': self.data_dir
        }
        joblib.dump(save_dict, filepath)
        print(f"Saved preprocessing pipeline to {filepath}")
        return filepath
    
    @classmethod
    def load_pipeline(cls, filepath: str) -> 'PreprocessingPipeline':
        """
        Load a fitted pipeline from disk.
        
        Args:
            filepath: Path to saved pipeline
            
        Returns:
            Loaded PreprocessingPipeline instance
        """
        save_dict = joblib.load(filepath)
        
        instance = cls(data_dir=save_dict['data_dir'])
        instance.cleaner = save_dict['cleaner']
        instance.engineer = save_dict['engineer']
        instance._is_fitted = True
        
        return instance
    
    def run(self, save_outputs: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run the complete preprocessing pipeline.
        
        Args:
            save_outputs: Whether to save processed data and pipeline
            
        Returns:
            Tuple of (train_df, test_df)
        """
        print("=" * 60)
        print("TELECOM CHURN - PREPROCESSING PIPELINE")
        print("=" * 60)
        
        # Load raw data
        df = self.load_raw_data()
        
        # Split before fitting to avoid data leakage
        train_raw, test_raw = self.split_data(df)
        
        # Fit on training data only
        self.fit(train_raw)
        
        # Transform both sets
        print("\nTransforming data...")
        train_processed = self.transform(train_raw)
        test_processed = self.transform(test_raw)
        
        # Save outputs
        if save_outputs:
            print("\nSaving outputs...")
            self.save_processed_data(train_processed, 'train_data.csv')
            self.save_processed_data(test_processed, 'test_data.csv')
            self.save_pipeline()
        
        # Print summary
        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETE")
        print("=" * 60)
        print(f"Training samples: {len(train_processed)}")
        print(f"Test samples: {len(test_processed)}")
        print(f"Total features: {len(train_processed.columns)}")
        
        if 'churn' in train_processed.columns:
            print(f"\nChurn distribution (training):")
            print(train_processed['churn'].value_counts(normalize=True))
        
        return train_processed, test_processed


def main():
    """Main entry point for preprocessing pipeline."""
    pipeline = PreprocessingPipeline()
    train_df, test_df = pipeline.run(save_outputs=True)
    
    # Show sample of processed data
    print("\nSample of processed training data:")
    print(train_df.head())


if __name__ == "__main__":
    main()
