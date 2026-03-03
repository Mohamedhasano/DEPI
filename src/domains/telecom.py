"""
Telecom Domain Configuration
============================
Customer churn prediction for telecom services.
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from .base import DomainConfig, Feature, FeatureType


class TelecomDomain(DomainConfig):
    """
    Telecom customer churn prediction domain.
    
    Entity: Customer
    Churn: Service cancellation / switching provider
    """
    
    def __init__(self):
        super().__init__()
        
        # Domain identification
        self.domain_id = "telecom"
        self.domain_name = "Telecom Services"
        self.domain_name_ar = "خدمات الاتصالات"
        
        # Entity information
        self.entity_name = "Customer"
        self.entity_name_ar = "العميل"
        self.entity_id_field = "customer_id"
        
        # Churn definition
        self.churn_label = "churn"
        self.churn_name = "Churn"
        self.churn_name_ar = "إلغاء الخدمة"
        self.churn_description = "Customer cancels or switches telecom service"
        self.churn_description_ar = "العميل يلغي أو يغير مزود خدمة الاتصالات"
        
        # Theme
        self.primary_color = "#14b8a6"
        self.secondary_color = "#8b5cf6"
        self.accent_color = "#f97316"
        self.icon = "📱"
        
        # Features
        self.features = [
            Feature("tenure", "Tenure (months)", "مدة الاشتراك (شهور)", FeatureType.NUMERIC, min_value=0, max_value=72),
            Feature("monthly_charges", "Monthly Charges", "الرسوم الشهرية", FeatureType.NUMERIC, min_value=0),
            Feature("total_charges", "Total Charges", "إجمالي الرسوم", FeatureType.NUMERIC, min_value=0),
            Feature("usage_frequency", "Usage Frequency", "معدل الاستخدام", FeatureType.NUMERIC, min_value=0),
            Feature("complaints_count", "Complaints", "عدد الشكاوى", FeatureType.NUMERIC, min_value=0),
            Feature("payment_delays", "Payment Delays", "تأخيرات الدفع", FeatureType.NUMERIC, min_value=0),
            Feature("satisfaction_score", "Satisfaction Score", "درجة الرضا", FeatureType.NUMERIC, min_value=1, max_value=5),
            Feature("support_tickets", "Support Tickets", "تذاكر الدعم", FeatureType.NUMERIC, min_value=0),
            Feature("data_usage_gb", "Data Usage (GB)", "استخدام البيانات", FeatureType.NUMERIC, min_value=0),
            Feature("contract_type", "Contract Type", "نوع العقد", FeatureType.CATEGORICAL, 
                   categories=["Month-to-month", "One year", "Two year"]),
        ]
    
    @property
    def feature_columns(self) -> List[str]:
        return [f.name for f in self.features]
    
    def get_sample_data(self, n_samples: int = 100) -> pd.DataFrame:
        """Generate sample telecom customer data."""
        np.random.seed(42)
        
        data = {
            'customer_id': [f'CUST_{i:04d}' for i in range(n_samples)],
            'tenure': np.random.randint(1, 72, n_samples),
            'monthly_charges': np.random.uniform(20, 100, n_samples).round(2),
            'total_charges': np.random.uniform(100, 5000, n_samples).round(2),
            'usage_frequency': np.random.randint(10, 100, n_samples),
            'complaints_count': np.random.poisson(2, n_samples),
            'payment_delays': np.random.poisson(1, n_samples),
            'satisfaction_score': np.random.uniform(1, 5, n_samples).round(1),
            'support_tickets': np.random.poisson(3, n_samples),
            'data_usage_gb': np.random.uniform(1, 100, n_samples).round(1),
            'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Generate churn based on features
        churn_prob = (
            0.3 * (df['complaints_count'] > 3).astype(int) +
            0.2 * (df['payment_delays'] > 2).astype(int) +
            0.2 * (df['satisfaction_score'] < 2.5).astype(int) +
            0.15 * (df['contract_type'] == 'Month-to-month').astype(int) +
            0.15 * (df['tenure'] < 12).astype(int)
        )
        df['churn'] = (np.random.random(n_samples) < churn_prob).astype(int)
        
        return df
    
    def get_recommendations(self, risk_level: str, probability: float) -> List[Dict[str, str]]:
        """Get recommendations for telecom customers."""
        recommendations = {
            "high": [
                {"title": "Immediate Outreach", "title_ar": "تواصل فوري",
                 "desc": "Contact customer within 24 hours with retention offer",
                 "desc_ar": "التواصل مع العميل خلال 24 ساعة مع عرض للاحتفاظ به"},
                {"title": "Loyalty Discount", "title_ar": "خصم الولاء",
                 "desc": "Offer 20% discount on next 3 months",
                 "desc_ar": "تقديم خصم 20% على الأشهر الثلاثة القادمة"},
                {"title": "Service Upgrade", "title_ar": "ترقية الخدمة",
                 "desc": "Free upgrade to premium plan for 6 months",
                 "desc_ar": "ترقية مجانية للباقة المميزة لمدة 6 أشهر"},
            ],
            "medium": [
                {"title": "Satisfaction Survey", "title_ar": "استطلاع الرضا",
                 "desc": "Send personalized satisfaction survey",
                 "desc_ar": "إرسال استطلاع رضا مخصص"},
                {"title": "Loyalty Points", "title_ar": "نقاط الولاء",
                 "desc": "Award bonus loyalty points",
                 "desc_ar": "منح نقاط ولاء إضافية"},
            ],
            "low": [
                {"title": "Regular Monitoring", "title_ar": "متابعة منتظمة",
                 "desc": "Continue standard monitoring",
                 "desc_ar": "الاستمرار في المتابعة المعتادة"},
            ]
        }
        return recommendations.get(risk_level, [])
