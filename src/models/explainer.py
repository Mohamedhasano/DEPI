"""
Model Explainability Module
===========================
SHAP-based model explanations for churn predictions.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import joblib

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not installed. Install with: pip install shap")

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class ModelExplainer:
    """
    SHAP-based model explainer for churn predictions.
    
    Features:
        - Feature importance analysis
        - Individual prediction explanations
        - Global model interpretation
        - Visualization generation
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the model explainer.
        
        Args:
            model_path: Path to saved model file
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP not installed. Run: pip install shap")
        
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed',
                'churn_model.joblib'
            )
        
        self.model_path = model_path
        self.model = None
        self.feature_names: List[str] = []
        self.explainer: Optional[shap.Explainer] = None
        self.base_value: float = 0.0
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the trained model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        model_data = joblib.load(self.model_path)
        self.model = model_data['model']
        self.feature_names = model_data.get('feature_names', [])
        
        # Initialize SHAP explainer for tree-based models
        self.explainer = shap.TreeExplainer(self.model)
        self.base_value = float(self.explainer.expected_value)
        
        print(f"Model loaded from {self.model_path}")
        print(f"Base prediction value: {self.base_value:.4f}")
    
    def explain_prediction(self, features: pd.DataFrame) -> Dict[str, Any]:
        """
        Explain a single prediction or batch of predictions.
        
        Args:
            features: DataFrame with feature values
            
        Returns:
            Dictionary with SHAP values and explanations
        """
        # Ensure correct feature order
        if self.feature_names:
            features = features[self.feature_names]
        
        # Calculate SHAP values
        shap_values = self.explainer.shap_values(features)
        
        # Handle binary classification (get values for positive class)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        explanations = []
        
        for idx in range(len(features)):
            # Get feature contributions for this sample
            sample_shap = shap_values[idx]
            sample_features = features.iloc[idx]
            
            # Create contribution list
            contributions = []
            for i, (feature, value) in enumerate(sample_features.items()):
                contributions.append({
                    'feature': feature,
                    'value': float(value),
                    'shap_value': float(sample_shap[i]),
                    'contribution': 'positive' if sample_shap[i] > 0 else 'negative'
                })
            
            # Sort by absolute SHAP value
            contributions.sort(key=lambda x: abs(x['shap_value']), reverse=True)
            
            # Calculate prediction components
            base_value = self.base_value
            prediction_value = base_value + sum(sample_shap)
            
            explanations.append({
                'base_value': float(base_value),
                'prediction_value': float(prediction_value),
                'shap_sum': float(sum(sample_shap)),
                'top_positive_factors': [c for c in contributions if c['contribution'] == 'positive'][:5],
                'top_negative_factors': [c for c in contributions if c['contribution'] == 'negative'][:5],
                'all_contributions': contributions
            })
        
        if len(explanations) == 1:
            return explanations[0]
        
        return {'explanations': explanations}
    
    def get_feature_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate global feature importance using SHAP.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with feature importances
        """
        # Ensure correct feature order
        if self.feature_names:
            X = X[self.feature_names]
        
        # Calculate SHAP values for all samples
        shap_values = self.explainer.shap_values(X)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        # Calculate mean absolute SHAP value per feature
        importance = np.abs(shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names if self.feature_names else X.columns.tolist(),
            'importance': importance,
            'mean_shap': shap_values.mean(axis=0),
            'std_shap': shap_values.std(axis=0)
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def explain_customer(self, customer_features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate human-readable explanation for a customer prediction.
        
        Args:
            customer_features: Dictionary of customer features
            
        Returns:
            Explanation dictionary with natural language insights
        """
        # Convert to DataFrame
        df = pd.DataFrame([customer_features])
        
        # Ensure correct features
        if self.feature_names:
            for feat in self.feature_names:
                if feat not in df.columns:
                    df[feat] = 0
            df = df[self.feature_names]
        
        # Get SHAP explanation
        explanation = self.explain_prediction(df)
        
        # Generate natural language explanation
        insights = []
        
        # Top positive factors (increasing churn risk)
        for factor in explanation['top_positive_factors'][:3]:
            feature = factor['feature']
            value = factor['value']
            impact = abs(factor['shap_value'])
            
            insight = self._generate_insight(feature, value, 'increases', impact)
            if insight:
                insights.append(insight)
        
        # Top negative factors (decreasing churn risk)
        for factor in explanation['top_negative_factors'][:3]:
            feature = factor['feature']
            value = factor['value']
            impact = abs(factor['shap_value'])
            
            insight = self._generate_insight(feature, value, 'decreases', impact)
            if insight:
                insights.append(insight)
        
        return {
            'customer_id': customer_features.get('customer_id', 'Unknown'),
            'base_risk': f"{self.base_value:.2%}",
            'predicted_risk': f"{explanation['prediction_value']:.2%}",
            'risk_change': f"{explanation['shap_sum']:+.2%}",
            'key_insights': insights,
            'detailed_explanation': explanation
        }
    
    def _generate_insight(self, feature: str, value: float, 
                         direction: str, impact: float) -> Optional[str]:
        """Generate natural language insight for a feature."""
        feature_descriptions = {
            'tenure': f"Customer tenure of {value:.0f} months",
            'monthly_charges': f"Monthly charges of ${value:.2f}",
            'complaints_count': f"{value:.0f} complaints filed",
            'payment_delays': f"{value:.0f} payment delays",
            'satisfaction_score': f"Satisfaction score of {value:.1f}",
            'support_tickets': f"{value:.0f} support tickets",
            'usage_frequency': f"Usage frequency of {value:.0f}",
            'is_month_to_month': "Month-to-month contract" if value == 1 else "Long-term contract",
            'total_issues': f"{value:.0f} total issues reported",
            'data_usage_gb': f"Data usage of {value:.1f} GB"
        }
        
        description = feature_descriptions.get(feature, f"{feature} = {value:.2f}")
        
        if impact > 0.05:  # Only significant impacts
            strength = "significantly" if impact > 0.1 else "moderately"
            return f"{description} {strength} {direction} churn risk"
        
        return None
    
    def generate_summary_plot(self, X: pd.DataFrame, 
                              output_path: Optional[str] = None) -> Optional[str]:
        """
        Generate SHAP summary plot.
        
        Args:
            X: Feature DataFrame
            output_path: Path to save plot
            
        Returns:
            Path to saved plot or None
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available for plotting")
            return None
        
        # Ensure correct feature order
        if self.feature_names:
            X = X[self.feature_names]
        
        # Calculate SHAP values
        shap_values = self.explainer.shap_values(X)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        # Create summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X, show=False)
        
        if output_path is None:
            output_path = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed',
                'shap_summary.png'
            )
        
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        print(f"Summary plot saved to {output_path}")
        return output_path
    
    def generate_waterfall_plot(self, features: pd.DataFrame, 
                                 sample_idx: int = 0,
                                 output_path: Optional[str] = None) -> Optional[str]:
        """
        Generate SHAP waterfall plot for a single prediction.
        
        Args:
            features: Feature DataFrame
            sample_idx: Index of sample to explain
            output_path: Path to save plot
            
        Returns:
            Path to saved plot or None
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available for plotting")
            return None
        
        # Ensure correct feature order
        if self.feature_names:
            features = features[self.feature_names]
        
        # Calculate SHAP values
        shap_values = self.explainer(features)
        
        # Create waterfall plot
        plt.figure(figsize=(10, 8))
        shap.waterfall_plot(shap_values[sample_idx], show=False)
        
        if output_path is None:
            output_path = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'processed',
                f'shap_waterfall_{sample_idx}.png'
            )
        
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        print(f"Waterfall plot saved to {output_path}")
        return output_path


def main():
    """Demo SHAP explanations."""
    print("=" * 60)
    print("MODEL EXPLAINABILITY DEMO")
    print("=" * 60)
    
    # Load test data
    test_path = os.path.join(
        os.path.dirname(__file__), '..', '..', 'data', 'processed', 'test_data.csv'
    )
    
    if not os.path.exists(test_path):
        print("Test data not found. Run preprocessing pipeline first.")
        return
    
    test_df = pd.read_csv(test_path)
    
    # Initialize explainer
    explainer = ModelExplainer()
    
    # Get feature columns
    exclude_cols = ['customer_id', 'churn', 'tenure_group', 'charges_category']
    feature_cols = [col for col in test_df.columns 
                   if col not in exclude_cols 
                   and test_df[col].dtype in ['int64', 'float64']]
    
    X_test = test_df[feature_cols]
    
    # Feature importance
    print("\nGlobal Feature Importance:")
    importance_df = explainer.get_feature_importance(X_test.head(100))
    print(importance_df.head(10).to_string(index=False))
    
    # Single explanation
    print("\n" + "-" * 40)
    print("Single Customer Explanation:")
    sample = X_test.iloc[[0]]
    explanation = explainer.explain_prediction(sample)
    
    print(f"  Base value: {explanation['base_value']:.4f}")
    print(f"  Prediction: {explanation['prediction_value']:.4f}")
    print(f"  Top factors increasing risk:")
    for f in explanation['top_positive_factors'][:3]:
        print(f"    - {f['feature']}: {f['shap_value']:+.4f}")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
