"""
Model Prediction Module
=======================
Generate churn predictions using trained model.
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional, List, Union

import joblib

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


class ChurnPredictor:
    """
    Predictor class for customer churn inference.
    
    Features:
        - Single customer prediction
        - Batch prediction
        - Probability scores with confidence
        - Risk categorization
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to saved model file
        """
        if model_path is None:
            self.model_path = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed',
                'churn_model.joblib'
            )
        else:
            self.model_path = model_path
            
        self.model = None
        self.feature_names: List[str] = []
        self.model_metadata: Dict[str, Any] = {}
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the trained model from disk."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Please train the model first using train.py"
            )
        
        model_data = joblib.load(self.model_path)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.model_metadata = {
            'trained_at': model_data.get('trained_at', 'Unknown'),
            'training_metrics': model_data.get('training_metrics', {}),
            'best_params': model_data.get('best_params', {})
        }
        
        print(f"Model loaded from {self.model_path}")
    
    def predict(self, features: Union[Dict[str, Any], pd.DataFrame]) -> Dict[str, Any]:
        """
        Predict churn for a single customer or multiple customers.
        
        Args:
            features: Either a dictionary for single customer or DataFrame for batch
            
        Returns:
            Prediction results with probabilities and risk levels
        """
        if isinstance(features, dict):
            return self._predict_single(features)
        elif isinstance(features, pd.DataFrame):
            return self._predict_batch(features)
        else:
            raise ValueError("Features must be a dictionary or DataFrame")
    
    def _predict_single(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict churn for a single customer.
        
        Args:
            features: Dictionary of feature values
            
        Returns:
            Prediction result
        """
        # Convert to DataFrame
        df = pd.DataFrame([features])
        
        # Ensure all required features are present
        df = self._prepare_features(df)
        
        # Get prediction
        prediction = self.model.predict(df)[0]
        probabilities = self.model.predict_proba(df)[0]
        churn_probability = probabilities[1]
        
        return {
            'customer_id': features.get('customer_id', 'Unknown'),
            'prediction': int(prediction),
            'prediction_label': 'Churn' if prediction == 1 else 'Retain',
            'churn_probability': float(churn_probability),
            'retain_probability': float(probabilities[0]),
            'confidence': float(max(probabilities)),
            'risk_level': self._get_risk_level(churn_probability),
            'predicted_at': datetime.now().isoformat()
        }
    
    def _predict_batch(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict churn for multiple customers.
        
        Args:
            df: DataFrame with customer features
            
        Returns:
            Batch prediction results
        """
        # Store customer IDs if present
        customer_ids = df['customer_id'].tolist() if 'customer_id' in df.columns else list(range(len(df)))
        
        # Prepare features
        df_features = self._prepare_features(df)
        
        # Get predictions
        predictions = self.model.predict(df_features)
        probabilities = self.model.predict_proba(df_features)
        churn_probs = probabilities[:, 1]
        
        # Build results
        results = []
        for i, (cust_id, pred, prob) in enumerate(zip(customer_ids, predictions, churn_probs)):
            results.append({
                'customer_id': cust_id,
                'prediction': int(pred),
                'prediction_label': 'Churn' if pred == 1 else 'Retain',
                'churn_probability': float(prob),
                'confidence': float(max(probabilities[i])),
                'risk_level': self._get_risk_level(prob)
            })
        
        # Summary statistics
        summary = {
            'total_customers': len(results),
            'predicted_churn': int(sum(predictions)),
            'predicted_retain': int(len(predictions) - sum(predictions)),
            'churn_rate': float(sum(predictions) / len(predictions)),
            'avg_churn_probability': float(np.mean(churn_probs)),
            'high_risk_count': sum(1 for r in results if r['risk_level'] == 'High'),
            'medium_risk_count': sum(1 for r in results if r['risk_level'] == 'Medium'),
            'low_risk_count': sum(1 for r in results if r['risk_level'] == 'Low'),
            'predicted_at': datetime.now().isoformat()
        }
        
        return {
            'predictions': results,
            'summary': summary
        }
    
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare feature DataFrame for prediction.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with required features
        """
        # Create a copy with only the required features
        df_features = pd.DataFrame(index=df.index)
        
        for feature in self.feature_names:
            if feature in df.columns:
                df_features[feature] = df[feature]
            else:
                # Fill missing features with 0
                df_features[feature] = 0
                print(f"Warning: Feature '{feature}' not found, using default value 0")
        
        return df_features[self.feature_names]
    
    def _get_risk_level(self, probability: float) -> str:
        """
        Convert probability to risk level category.
        
        Args:
            probability: Churn probability
            
        Returns:
            Risk level string
        """
        if probability >= 0.7:
            return 'High'
        elif probability >= 0.4:
            return 'Medium'
        else:
            return 'Low'
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Model metadata and info
        """
        return {
            'model_path': self.model_path,
            'model_type': type(self.model).__name__,
            'n_features': len(self.feature_names),
            'feature_names': self.feature_names,
            'metadata': self.model_metadata
        }
    
    def predict_with_explanation(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict with feature contribution explanation.
        
        Args:
            features: Dictionary of feature values
            
        Returns:
            Prediction with feature contributions
        """
        # Get base prediction
        result = self._predict_single(features)
        
        # Get feature importances
        importances = self.model.feature_importances_
        
        # Create DataFrame for the input
        df = pd.DataFrame([features])
        df_features = self._prepare_features(df)
        
        # Calculate feature contributions (simplified)
        feature_contributions = []
        for i, (feature, importance) in enumerate(zip(self.feature_names, importances)):
            value = df_features[feature].iloc[0]
            contribution = {
                'feature': feature,
                'value': float(value) if not pd.isna(value) else 0,
                'importance': float(importance),
                'contribution_rank': i + 1
            }
            feature_contributions.append(contribution)
        
        # Sort by importance
        feature_contributions.sort(key=lambda x: x['importance'], reverse=True)
        
        # Add ranks
        for i, fc in enumerate(feature_contributions):
            fc['contribution_rank'] = i + 1
        
        result['feature_contributions'] = feature_contributions[:10]  # Top 10
        
        return result


def main():
    """Main entry point for predictions."""
    print("=" * 60)
    print("TELECOM CHURN - PREDICTION DEMO")
    print("=" * 60)
    
    # Initialize predictor
    predictor = ChurnPredictor()
    
    # Print model info
    print("\nModel Info:")
    model_info = predictor.get_model_info()
    print(f"  Model type: {model_info['model_type']}")
    print(f"  Features: {model_info['n_features']}")
    print(f"  Trained at: {model_info['metadata'].get('trained_at', 'Unknown')}")
    
    # Example single prediction
    print("\n" + "-" * 40)
    print("SINGLE CUSTOMER PREDICTION")
    print("-" * 40)
    
    sample_customer = {
        'customer_id': 'TEST001',
        'tenure': 12,
        'monthly_charges': 85.5,
        'total_charges': 1026.0,
        'usage_frequency': 25,
        'complaints_count': 3,
        'payment_delays': 2,
        'satisfaction_score': 2.5,
        'support_tickets': 4,
        'last_interaction_days': 10,
        'avg_call_duration': 8.5,
        'data_usage_gb': 95.0,
        'avg_payment_delay_days': 12.0,
        'revenue_per_month': 85.5,
        'total_issues': 7,
        'data_per_usage': 3.8,
        'service_count': 2,
        'is_month_to_month': 1,
        'is_electronic_check': 1
    }
    
    result = predictor.predict(sample_customer)
    print(f"\nCustomer ID: {result['customer_id']}")
    print(f"Prediction: {result['prediction_label']}")
    print(f"Churn Probability: {result['churn_probability']:.2%}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Risk Level: {result['risk_level']}")
    
    # Example batch prediction
    print("\n" + "-" * 40)
    print("BATCH PREDICTION")
    print("-" * 40)
    
    # Load test data
    test_path = os.path.join(
        os.path.dirname(__file__), '..', '..', 'data', 'processed', 'test_data.csv'
    )
    
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
        batch_result = predictor.predict(test_df)
        
        print(f"\nBatch Prediction Summary:")
        summary = batch_result['summary']
        print(f"  Total customers: {summary['total_customers']}")
        print(f"  Predicted churn: {summary['predicted_churn']}")
        print(f"  Predicted retain: {summary['predicted_retain']}")
        print(f"  Churn rate: {summary['churn_rate']:.2%}")
        print(f"  High risk: {summary['high_risk_count']}")
        print(f"  Medium risk: {summary['medium_risk_count']}")
        print(f"  Low risk: {summary['low_risk_count']}")
    else:
        print(f"Test data not found at {test_path}")
    
    print("\n" + "=" * 60)
    print("PREDICTION DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
