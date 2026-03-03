"""
Supply Domain Configuration
===========================
Subsidy card inactivity prediction for Ministry of Supply.

وزارة التموين - توقف المواطنين عن استخدام البطاقة التموينية
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from .base import DomainConfig, Feature, FeatureType


class SupplyDomain(DomainConfig):
    """
    Supply subsidy card inactivity prediction domain.
    
    Entity: Citizen (صاحب البطاقة)
    Churn: Card inactivity (عدم استخدام الدعم)
    
    Features:
    - Monthly consumption
    - Family size
    - Income level
    - Geographic location
    """
    
    def __init__(self):
        super().__init__()
        
        # Domain identification
        self.domain_id = "supply"
        self.domain_name = "Ministry of Supply"
        self.domain_name_ar = "وزارة التموين"
        
        # Entity information
        self.entity_name = "Citizen"
        self.entity_name_ar = "صاحب البطاقة"
        self.entity_id_field = "card_id"
        
        # Churn definition
        self.churn_label = "inactive"
        self.churn_name = "Card Inactivity"
        self.churn_name_ar = "عدم استخدام البطاقة"
        self.churn_description = "Citizen stops using subsidy card"
        self.churn_description_ar = "المواطن يتوقف عن استخدام البطاقة التموينية"
        
        # Theme - Supply amber/orange
        self.primary_color = "#f59e0b"
        self.secondary_color = "#ea580c"
        self.accent_color = "#16a34a"
        self.icon = "🛒"
        
        # Features
        self.features = [
            Feature("monthly_consumption", "Monthly Consumption", "الاستهلاك الشهري", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("months_since_last_use", "Months Since Last Use", "شهور منذ آخر استخدام", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("family_size", "Family Size", "عدد أفراد الأسرة", 
                   FeatureType.NUMERIC, min_value=1),
            Feature("monthly_quota", "Monthly Quota (EGP)", "الحصة الشهرية (جنيه)", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("quota_utilization", "Quota Utilization (%)", "نسبة استخدام الحصة (%)", 
                   FeatureType.NUMERIC, min_value=0, max_value=100),
            Feature("income_level", "Income Level", "مستوى الدخل", 
                   FeatureType.CATEGORICAL, categories=["Very Low", "Low", "Medium", "Above Medium"]),
            Feature("card_type", "Card Type", "نوع البطاقة", 
                   FeatureType.CATEGORICAL, categories=["Full Support", "Partial Support", "Bread Only"]),
            Feature("district", "District", "الحي", 
                   FeatureType.CATEGORICAL, categories=["Urban", "Rural", "Slum"]),
            Feature("governorate", "Governorate", "المحافظة", 
                   FeatureType.CATEGORICAL, categories=["Cairo", "Alexandria", "Giza", "Aswan", "Luxor", "Other"]),
            Feature("employment_status", "Employment Status", "حالة التوظيف", 
                   FeatureType.CATEGORICAL, categories=["Employed", "Unemployed", "Retired", "Informal"]),
            Feature("complaints_filed", "Complaints Filed", "الشكاوى المقدمة", 
                   FeatureType.NUMERIC, min_value=0),
        ]
    
    @property
    def feature_columns(self) -> List[str]:
        return [f.name for f in self.features]
    
    def get_sample_data(self, n_samples: int = 100) -> pd.DataFrame:
        """Generate sample subsidy card holder data."""
        np.random.seed(42)
        
        data = {
            'card_id': [f'CARD_{i:08d}' for i in range(n_samples)],
            'monthly_consumption': np.random.uniform(50, 500, n_samples).round(2),
            'months_since_last_use': np.random.exponential(1, n_samples).astype(int),
            'family_size': np.random.poisson(4, n_samples).clip(1, 10),
            'monthly_quota': np.random.choice([50, 100, 150, 200], n_samples),
            'quota_utilization': np.clip(np.random.normal(80, 20, n_samples), 0, 100).round(1),
            'income_level': np.random.choice(['Very Low', 'Low', 'Medium', 'Above Medium'], n_samples, p=[0.2, 0.4, 0.3, 0.1]),
            'card_type': np.random.choice(['Full Support', 'Partial Support', 'Bread Only'], n_samples, p=[0.5, 0.3, 0.2]),
            'district': np.random.choice(['Urban', 'Rural', 'Slum'], n_samples, p=[0.5, 0.35, 0.15]),
            'governorate': np.random.choice(['Cairo', 'Alexandria', 'Giza', 'Aswan', 'Luxor', 'Other'], n_samples),
            'employment_status': np.random.choice(['Employed', 'Unemployed', 'Retired', 'Informal'], n_samples, p=[0.3, 0.2, 0.2, 0.3]),
            'complaints_filed': np.random.poisson(0.5, n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Generate inactivity based on features
        inactive_prob = (
            0.3 * (df['months_since_last_use'] > 2).astype(int) +
            0.2 * (df['quota_utilization'] < 30).astype(int) +
            0.15 * (df['income_level'] == 'Above Medium').astype(int) +
            0.15 * (df['complaints_filed'] > 2).astype(int) +
            0.1 * (df['card_type'] == 'Bread Only').astype(int) +
            0.1 * (df['family_size'] <= 2).astype(int)
        )
        df['inactive'] = (np.random.random(n_samples) < inactive_prob).astype(int)
        
        return df
    
    def get_recommendations(self, risk_level: str, probability: float) -> List[Dict[str, str]]:
        """Get recommendations for inactive card holders."""
        recommendations = {
            "high": [
                {"title": "Outreach Call", "title_ar": "مكالمة تواصل",
                 "desc": "Contact citizen to understand reason for inactivity",
                 "desc_ar": "التواصل مع المواطن لفهم سبب عدم الاستخدام"},
                {"title": "Service Review", "title_ar": "مراجعة الخدمة",
                 "desc": "Check if card services match citizen's needs",
                 "desc_ar": "التحقق من تطابق خدمات البطاقة مع احتياجات المواطن"},
                {"title": "Outlet Accessibility", "title_ar": "إمكانية الوصول للمنافذ",
                 "desc": "Verify nearby outlet availability and quality",
                 "desc_ar": "التأكد من توفر المنافذ القريبة وجودتها"},
                {"title": "Income Reassessment", "title_ar": "إعادة تقييم الدخل",
                 "desc": "Schedule income reassessment if status changed",
                 "desc_ar": "تحديد موعد لإعادة تقييم الدخل إذا تغيرت الحالة"},
            ],
            "medium": [
                {"title": "SMS Reminder", "title_ar": "رسالة تذكير",
                 "desc": "Send SMS about available quota and benefits",
                 "desc_ar": "إرسال رسالة عن الحصة المتاحة والمزايا"},
                {"title": "New Outlets Info", "title_ar": "معلومات المنافذ الجديدة",
                 "desc": "Inform about new nearby distribution outlets",
                 "desc_ar": "الإعلام عن منافذ التوزيع الجديدة القريبة"},
            ],
            "low": [
                {"title": "Regular Monitoring", "title_ar": "متابعة منتظمة",
                 "desc": "Continue monitoring usage patterns",
                 "desc_ar": "الاستمرار في مراقبة أنماط الاستخدام"},
            ]
        }
        return recommendations.get(risk_level, [])
